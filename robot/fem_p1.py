"""Éléments finis linéaires des pièces de la jambe du P1 avec les charges de nos moteurs (25-11-2026 : « tenir les 320 N·m de l'ENCOS
avec 10 mm de PA-CF n'est pas vérifié »).

Ce que fait le programme, par pièce (côté droit; la gauche en est le miroir) :
  1. maillage en tétraèdres (TetGen sur la STL de `stl/`, mm) et élasticité linéaire (scikit-fem);
  2. la LIAISON D'ENTRÉE (bride du moteur du dessus, ou celle de la taille sur le bassin) est encastrée : les nœuds de l'anneau de ses vis
     et goupilles, sur toute l'épaisseur de la plaque;
  3. sur la LIAISON DE SORTIE (siège du moteur suivant, ou pivot de la cheville sur le tibia), chaque cas de charge est appliqué comme un
     torseur réparti sur les nœuds de son anneau : le moment M autour de l'axe avec des forces f_i = M·(a × ρ_i)/Σ|ρ_i|² et la force F à parts égales;
  4. on enregistre la contrainte de von Mises nodale (p99,9 et maximum; et les mêmes à plus de 8 mm des liaisons, « loin », qui est celle
     qui compte : près d'un anneau rigide, la contrainte est un artefact du modèle), la flèche maximale et le déplacement moyen de la liaison
     de sortie. Contrainte nodale = moyenne des tétraèdres qui touchent le nœud, pondérée par le volume. Facteur = admissible / p99,5 loin.
     Le calcul étant linéaire, la contrainte est proportionnelle à la charge : le couple que tient chaque pièce est facteur × pic.

Cas de charge (tous au pic du catalogue, rien de la commande) :
  - « motor_salida » : le couple de pic du moteur qui s'appuie sur la pièce, autour de son axe (ce que la pièce doit reprendre);
  - « motor_entrada » : le couple de pic du moteur du dessus, autour de son axe, transmis par la pièce jusqu'à la liaison de sortie;
  - « apoyo_2.5g » : le robot avec 30 kg sur UNE jambe à 2,5 g (82,37 kg × 9,81 × 2,5 = 2 020 N vertical) ramené de la semelle
    (0, −176,2, −1072) à la liaison de sortie (force + son moment), plus le couple de pic du moteur de sortie (DÉCISION : charge de
    conception prudente; la simulation ne donne pas encore les torseurs d'impact par pièce).

Matériau (DÉCISION, fiche du fabricant) : PA6-CF, fiche technique V3.0 (https://wiki.bambulab.com/filament-acc/petcf-ppacf/
c750bddfb8e44af6ae9f7dd9625fa458.pdf, lue le 25-11-2026) : E 4 430 MPa en X-Y et 2 170 en Z, résistance 102 MPa en X-Y et 48 en Z.
Calcul isotrope avec E = 4 430 MPa et ν = 0,35 (ν non publié : valeur typique d'un polyamide, DÉCISION) et la contrainte est comparée à
celle en Z (48 MPa : on ne sait pas encore comment chaque pièce sera orientée dans l'imprimante) avec un coefficient 2 → admissible
24 MPa. L'humidité divise la résistance par deux (PA6-CF20 sec 109 / humide 55 MPa en X-Y) : les pièces sont séchées et protégées;
sans cela, l'admissible ne vaut pas.

Limites (déclarées) : les liaisons boulonnées sont modélisées comme des anneaux rigides (on ne voit ni la concentration à chaque perçage
ni le matage sous la tête); linéaire et statique (sans fatigue ni fluage du nylon); isotrope.

Éléments : tétraèdres linéaires sur le maillage fin que TetGen tire de la STL (~10⁵ nœuds); résolution par gradient conjugué et
multigrille algébrique (pyamg). Les éléments linéaires sont un peu rigides en flexion : la contrainte peut sortir un peu sous la
réelle.

Utilisation (environnement avec numpy, scipy, trimesh, tetgen, scikit-fem, pyamg, gmsh (si TetGen ne maille pas une STL); matplotlib
pour les figures) :
    python fem_p1.py [pièce …]           → 6061-T6 : ../calculo/fem_p1_6061.json, ../renders/fem_p1_6061_<pièce>.png
    python fem_p1.py --pa-cf [pièce …]   → PA-CF (25-11) : ../calculo/fem_p1.json, ../renders/fem_p1_<pièce>.png
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
P1 = AQUI.parent

# Matériau (26-11-2026 : BX7 a choisi l'aluminium 6061 pour le bassin, les maillons de la hanche, le fémur et le tibia). Le PA-CF du
# premier calcul (25-11) reste disponible avec --pa-cf. 6061-T6 : E 68 900 MPa, ν 0,33, limite élastique 276 MPa;
# admissible 276 / 2 = 138 MPa. Avec ces conditions aux limites (encastrement + forces), la contrainte ne dépend pas de E; la flèche oui (∝ 1/E).
MATERIALES = {
    "6061": dict(E=68900.0, nu=0.33, admisible=276.0 / 2.0, sufijo="_6061",
                 texto="Al 6061-T6: E 68 900 MPa, ν 0.33, límite elástico 276 MPa", criterio="von Mises p99.5 nodal a más de 8 mm de las uniones ≤ 276 / 2"),
    "pa-cf": dict(E=4430.0, nu=0.35, admisible=48.0 / 2.0, sufijo="",
                  texto="Bambu Lab PA6-CF (TDS V3.0): E 4430 MPa isótropo, ν 0.35", criterio="von Mises p99.5 nodal a más de 8 mm de las uniones ≤ 48 MPa (Z) / 2"),
}
MAT = MATERIALES["pa-cf" if "--pa-cf" in sys.argv else "6061"]
E_MPA, NU, ADMISIBLE = MAT["E"], MAT["nu"], MAT["admisible"]
C_PICO, B_PICO = 320.0, 132.0
F_APOYO = 82.37 * 9.81 * 2.5
SUELA = np.array([0.0, -176.2, -1072.0])
EX, EY, EZ = np.eye(3)

# Liaisons (centre de la face en mm, axe, anneau radial [r_in, r_out], demi-largeur axiale de la fenêtre) : calculo/montaje.json
ANILLO = {"C_asiento": (68.0, 86.0), "C_brida": (14.0, 34.0), "B_asiento": (31.0, 43.0), "B_brida": (9.0, 21.0)}


def union(c, eje, tipo, ventana=12.0):
    return dict(c=np.array(c, float), a=np.array(eje, float), r=ANILLO[tipo], w=ventana, tipo=tipo)


PIEZAS = {
    "pelvis": dict(
        entrada=union([20.0, 0.0, 0.0], EX, "B_brida", 14.0),
        salida=[union([0.0, -67.8, -157.8], EY, "C_asiento")],
        casos={"motor_salida": (C_PICO, EY), "motor_entrada": (B_PICO, EX)}),
    "cabeceo_a_balanceo": dict(
        entrada=union([0.0, -79.2, -157.8], EY, "C_brida"),
        salida=[union([31.2, -176.2, -212.8], EX, "C_asiento")],
        casos={"motor_salida": (C_PICO, EX), "motor_entrada": (C_PICO, EY)}),
    "balanceo_a_guinada": dict(
        entrada=union([42.7, -176.2, -212.8], EX, "C_brida"),
        salida=[union([0.0, -176.2, -351.8], EZ, "B_asiento")],
        casos={"motor_salida": (B_PICO, EZ), "motor_entrada": (C_PICO, EX)}),
    "femur": dict(
        entrada=union([0.0, -176.2, -373.8], EZ, "B_brida"),
        salida=[union([0.0, -179.0, -597.4], EY, "C_asiento")],
        casos={"motor_salida": (C_PICO, EY), "motor_entrada": (B_PICO, EZ)}),
    # tibia : le couple du genou entre par la bride de l'ENCOS; il sort par les deux sièges des GIM de la cheville et par le pivot du cardan
    # (axe de tangage de la cheville, tobillo_p1.E_PITCH), qui est le chemin par où arrive l'appui
    "tibia": dict(
        entrada=union([0.0, -190.5, -597.4], EY, "C_brida"),
        salida=[union([0.0, -190.5, -741.6], EY, "B_asiento"), union([0.0, -161.0, -880.3], EY, "B_asiento")],
        pivote=dict(c=np.array([0.0, -175.75, -1005.456]), a=EY, r=(0.0, 22.0), w=40.0, tipo="pivote"),
        casos={"motor_salida": (B_PICO, EY), "motor_entrada": (C_PICO, EY)}),
}


def nodos_union(X, u):
    d = X - u["c"]
    ax = d @ u["a"]
    rad = np.linalg.norm(d - np.outer(ax, u["a"]), axis=1)
    return np.where((np.abs(ax) <= u["w"]) & (rad >= u["r"][0]) & (rad <= u["r"][1]))[0]


def torsor(X, idx, c, a, M, F):
    """Forces nodales (N) sur idx dont la somme donne la force F (N) et le moment M·a (N·mm) par rapport à c."""
    f = np.zeros((len(idx), 3))
    if M:
        rho = X[idx] - c
        rho = rho - np.outer(rho @ a, a)
        f += M * np.cross(a, rho) / np.sum(rho ** 2)
    f += np.asarray(F, float) / len(idx)
    return f


def malla(nombre, vol_max):
    """Tétraèdres de la STL de `stl/`. TetGen tourne dans un processus séparé avec une limite de temps : avec une STL à la peau douteuse, il
    peut se bloquer au lieu d'échouer, et dans le même processus il laisse la mémoire corrompue pour la pièce suivante. S'il ne la maille
    pas, seule la PEAU est refaite avec gmsh (il classe les faces de la STL à 40° et les retriangule avec un côté ≤ h; volume ±0,3 %) et
    TetGen remplit."""
    import trimesh
    m = trimesh.load(P1 / "stl" / f"p1_{nombre}.stl")
    assert m.is_watertight, nombre
    r = tetgen_aparte(m, vol_max)
    if r is not None:
        return r[0], r[1], dict(remallada=False)
    for h in (3.0, 3.5, 2.5, 4.0):
        try:
            t = piel_gmsh(m, h)
        except Exception:
            continue
        r = tetgen_aparte(t, vol_max)
        if r is not None:
            return r[0], r[1], dict(remallada=f"piel gmsh h={h} mm", volumen_stl_cm3=round(float(m.volume) / 1e3, 2),
                                    volumen_malla_cm3=round(float(t.volume) / 1e3, 2))
    raise RuntimeError(f"TetGen no malla {nombre} ni con la piel de gmsh")


def tetgen_aparte(m, vol_max, limite_s=600):
    """TetGen de qualité dans un processus séparé; None s'il échoue ou dépasse limite_s."""
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f, o = Path(d) / "m.npz", Path(d) / "t.npz"
        np.savez(f, v=np.asarray(m.vertices, float), f=np.asarray(m.faces, np.int32))
        cod = ("import numpy as np, tetgen, sys; z = np.load(sys.argv[1]); t = tetgen.TetGen(z['v'], z['f'])\n"
               f"n, e = t.tetrahedralize(order=1, minratio=1.5, maxvolume={vol_max}, quality=True, verbose=0)[:2]\n"
               "np.savez(sys.argv[2], n=n, e=e)")
        try:
            r = subprocess.run([sys.executable, "-c", cod, str(f), str(o)], cwd=d, capture_output=True, timeout=limite_s)
        except subprocess.TimeoutExpired:
            return None
        if r.returncode != 0 or not o.exists():
            return None
        z = np.load(o)
        return z["n"], z["e"]


def piel_gmsh(m, h):
    """Nouvelle peau du maillage m : gmsh classe ses faces (angle 40°), crée la géométrie et triangule avec un côté ≤ h mm."""
    import math
    import tempfile
    import gmsh
    import trimesh
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "m.stl"
        m.export(f)
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.merge(str(f))
            gmsh.model.mesh.removeDuplicateNodes()
            gmsh.model.mesh.classifySurfaces(math.radians(40), True, True, math.pi)
            gmsh.model.mesh.createGeometry()
            gmsh.model.geo.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", h)
            gmsh.option.setNumber("Mesh.MeshSizeMin", h / 5)
            gmsh.model.mesh.generate(2)
            nt, X, _ = gmsh.model.mesh.getNodes()
            idx = {t: i for i, t in enumerate(nt)}
            _, _, nn = gmsh.model.mesh.getElements(2)
            T = np.array([idx[t] for t in np.concatenate(nn)]).reshape(-1, 3)
            X = X.reshape(-1, 3)
        finally:
            gmsh.finalize()
    t = trimesh.Trimesh(X, T, process=True)
    t.fix_normals()
    assert t.is_watertight and abs(t.volume / m.volume - 1) < 0.01
    return t


def resolver(nombre, cfg, vol_max=20.0, orden=1):
    from skfem import Basis, ElementTetP1, ElementTetP2, ElementVector, MeshTet, asm
    from skfem.models.elasticity import lame_parameters, linear_elasticity
    t0 = time.time()
    nodes, elems, remalla = malla(nombre, vol_max)
    mesh = MeshTet(nodes.T, elems.T.astype(np.int64))
    basis = Basis(mesh, ElementVector(ElementTetP2() if orden == 2 else ElementTetP1()))
    K = asm(linear_elasticity(*lame_parameters(E_MPA, NU)), basis)
    # coordonnées de chaque ddl (P2 vectoriel : x, y, z intercalés par nœud)
    ix, iy, iz = basis.split_indices()               # ddl de chaque composante, dans le même ordre de points
    comp = np.stack([ix, iy, iz], axis=1)            # (npoints, 3)
    Xn = basis.doflocs[:, ix].T                      # coordonnées de chaque point du maillage P2 (mm)
    nd = len(ix)
    ndof = basis.N
    ent = nodos_union(Xn, cfg["entrada"])
    sal = [nodos_union(Xn, u) for u in cfg["salida"]]
    piv = nodos_union(Xn, cfg["pivote"]) if "pivote" in cfg else None
    info = dict(malla=remalla, nodos_entrada=int(len(ent)), nodos_salida=[int(len(s)) for s in sal],
                nodos_pivote=None if piv is None else int(len(piv)))
    assert len(ent) > 20 and all(len(s) > 20 for s in sal) and (piv is None or len(piv) > 20), info
    fijos = comp[ent].ravel()
    libres = np.setdiff1d(np.arange(ndof), fijos)

    def cargas(caso):
        f = np.zeros((nd, 3))
        M, a = cfg["casos"].get(caso, (None, None)) if caso != "apoyo_2.5g" else cfg["casos"]["motor_salida"]
        if caso == "motor_salida":
            for u, s in zip(cfg["salida"], sal):
                f[s] += torsor(Xn, s, u["c"], u["a"], M * 1e3, 0.0)
        elif caso == "motor_entrada":
            u, s = cfg["salida"][-1], sal[-1]
            f[s] += torsor(Xn, s, u["c"], a, M * 1e3, 0.0)
        else:                                        # appui : réaction du sol transportée + couple de pic du moteur de sortie
            R = np.array([0.0, 0.0, F_APOYO])
            if piv is not None:
                u, s = cfg["pivote"], piv
            else:
                u, s = cfg["salida"][-1], sal[-1]
            Mr = np.cross(SUELA - u["c"], R)        # N·mm (0 si la semelle est à la verticale de la liaison)
            Mn = np.linalg.norm(Mr)
            f[s] += torsor(Xn, s, u["c"], Mr / Mn if Mn > 1e-6 else EX, Mn if Mn > 1e-6 else 0.0, R)
            for uu, ss in zip(cfg["salida"], sal):
                f[ss] += torsor(Xn, ss, uu["c"], uu["a"], M * 1e3, 0.0)
        b = np.zeros(ndof)
        for k in range(3):
            b[comp[:, k]] = f[:, k]
        return b

    Kl = K[libres][:, libres].tocsr()
    # modes de corps rigide (espace quasi nul) pour la multigrille algébrique
    B = np.zeros((ndof, 6))
    for k in range(3):
        B[comp[:, k], k] = 1.0
    c0 = Xn.mean(axis=0)
    r = (Xn - c0) / 100.0
    for j, (a, b_) in enumerate(((0, 1), (1, 2), (2, 0))):
        B[comp[:, a], 3 + j] = -r[:, b_]
        B[comp[:, b_], 3 + j] = r[:, a]
    Bl = B[libres]
    # nœuds à plus de 8 mm de toute liaison : loin des anneaux rigides (Saint-Venant), là où la contrainte n'est pas un artefact du modèle
    from scipy.spatial import cKDTree
    borde = np.concatenate([ent] + sal + ([piv] if piv is not None else []))
    lejos = cKDTree(Xn[borde]).query(mesh.p.T, k=1)[0] > 8.0
    res = {}
    for caso in ("motor_salida", "motor_entrada", "apoyo_2.5g"):
        b = cargas(caso)
        x = np.zeros(ndof)
        x[libres] = solve_amg(Kl, b[libres], Bl)
        vm = von_mises(basis, x)
        U = np.stack([x[comp[:, k]] for k in range(3)], axis=1)
        flecha = float(np.linalg.norm(U, axis=1).max())
        s_sal = sal[-1] if caso != "apoyo_2.5g" or piv is None else piv
        vl = vm[lejos]
        res[caso] = dict(vm_lejos_p995=round(float(np.percentile(vl, 99.5)), 2), vm_lejos_p999=round(float(np.percentile(vl, 99.9)), 2), vm_lejos_max=round(float(vl.max()), 2),
                         vm_p999=round(float(np.percentile(vm, 99.9)), 2), vm_max=round(float(vm.max()), 2),
                         flecha_max_mm=round(flecha, 3), desplaz_union_salida_mm=round(float(np.linalg.norm(U[s_sal], axis=1).mean()), 3),
                         factor=round(ADMISIBLE / float(np.percentile(vl, 99.5)), 2), nodos_lejos=int(lejos.sum()))
        res[caso]["_vm"] = vm
    info.update(tetraedros=int(mesh.t.shape[1]), dofs=int(ndof), segundos=round(time.time() - t0, 1))
    return mesh, basis, res, info


def solve_amg(A, b, B):
    import pyamg
    from scipy.sparse.linalg import cg
    if not hasattr(solve_amg, "cache") or solve_amg.cache[0] is not A:
        ml = pyamg.smoothed_aggregation_solver(A, B=B, max_coarse=2000)
        solve_amg.cache = (A, ml.aspreconditioner(cycle="V"))
    x, info = cg(A, b, rtol=1e-8, maxiter=3000, M=solve_amg.cache[1])
    assert info == 0, f"CG no converge ({info})"
    return x


def von_mises(basis, x):
    """von Mises nodal (MPa) par projection L2 de la contrainte de chaque élément."""
    from skfem.helpers import sym_grad
    lam = E_MPA * NU / ((1 + NU) * (1 - 2 * NU))
    mu = E_MPA / (2 * (1 + NU))
    w = basis.interpolate(x)
    eps = sym_grad(w)                         # (3, 3, nel, nqp)
    tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
    s = 2 * mu * eps
    for i in range(3):
        s[i, i] = s[i, i] + lam * tr
    vm = np.sqrt(0.5 * ((s[0, 0] - s[1, 1]) ** 2 + (s[1, 1] - s[2, 2]) ** 2 + (s[2, 2] - s[0, 0]) ** 2)
                 + 3 * (s[0, 1] ** 2 + s[1, 2] ** 2 + s[0, 2] ** 2))
    vm_el = vm.mean(axis=1)                   # moyenne aux points de quadrature de chaque tétraèdre
    mesh = basis.mesh
    # nodal = moyenne des tétraèdres qui le touchent, pondérée par le volume (un tétraèdre écharde ne domine pas le nœud)
    P = mesh.p.T
    T = mesh.t.T
    vol = np.abs(np.einsum("ij,ij->i", np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), P[T[:, 3]] - P[T[:, 0]])) / 6.0
    num = np.zeros(len(P))
    den = np.zeros(len(P))
    for i in range(4):
        np.add.at(num, T[:, i], vm_el * vol)
        np.add.at(den, T[:, i], vol)
    return num / np.maximum(den, 1e-30)


def figura(nombre, mesh, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    caso = max(res, key=lambda k: res[k]["vm_lejos_p995"])
    vm = res[caso]["_vm"]
    p = mesh.p.T
    caras = mesh.boundary_facets()
    tri = mesh.facets[:, caras].T
    col = np.clip(vm[tri].mean(axis=1) / ADMISIBLE, 0, 1.5)
    fig = plt.figure(figsize=(12, 5), dpi=110)
    vistas = [("face (−x)", (0, 180)), ("côté (−y)", (0, -90)), ("perspective", (20, -135))]
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    cmap = plt.get_cmap("turbo")
    for k, (tit, (el, az)) in enumerate(vistas):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        pc = Poly3DCollection(p[tri], facecolors=cmap(col / 1.5), edgecolor="none")
        ax.add_collection3d(pc)
        lo, hi = p.min(0), p.max(0)
        c, r = (lo + hi) / 2, (hi - lo).max() / 2
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_zlim(c[2] - r, c[2] + r)
        ax.view_init(el, az)
        ax.set_axis_off()
        ax.set_title(tit, fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1.5 * ADMISIBLE))
    fig.colorbar(sm, ax=fig.axes, shrink=0.6, label=f"contrainte de von Mises (MPa); admissible {ADMISIBLE:g}")
    NF = {"pelvis": "bassin", "femur": "fémur", "tibia": "tibia", "cabeceo_a_balanceo": "pièce tangage → roulis", "balanceo_a_guinada": "pièce roulis → lacet"}
    CF = {"motor_salida": "couple de sortie du moteur", "motor_entrada": "couple d'entrée du moteur", "apoyo_2.5g": "appui au sol à 2,5 g"}
    v = lambda x: f"{x:g}".replace(".", ",")
    fig.suptitle(f"BX7-170-P1 · {NF.get(nombre, nombre)} · cas « {CF.get(caso, caso)} » : 99,5e centile loin des jonctions "
                 f"{v(res[caso]['vm_lejos_p995'])} MPa, flèche {v(res[caso]['flecha_max_mm'])} mm", fontsize=10)
    out = P1 / "renders" / f"fem_p1{MAT['sufijo']}_{nombre}.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main():
    piezas = [a for a in sys.argv[1:] if not a.startswith("--")] or list(PIEZAS)
    f = P1 / "calculo" / f"fem_p1{MAT['sufijo']}.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    out.update(fecha=time.strftime("%Y-%m-%d %H:%M"), material=MAT["texto"],
               admisible_MPa=ADMISIBLE, criterio=MAT["criterio"], F_apoyo_N=round(F_APOYO, 1))
    out.setdefault("piezas", {})
    for n in piezas:
        mesh, basis, res, info = resolver(n, PIEZAS[n])
        png = figura(n, mesh, res)
        for r in res.values():
            r.pop("_vm")
        out["piezas"][n] = dict(info=info, casos=res, figura=str(png.relative_to(P1)))
        peor = min(r["factor"] for r in res.values())
        print(n, info, {k: (v["vm_lejos_p995"], v["vm_lejos_p999"], v["flecha_max_mm"], v["nodos_lejos"]) for k, v in res.items()}, "factor", peor, flush=True)
        f.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f)


if __name__ == "__main__":
    main()
