"""Maillages maison des 10 pièces de rechange du catalogue (cotes de `catalogo.json`; aucun maillage de fabricant).

Chaque pièce est construite en mm avec trimesh (révolutions, extrusions et booléennes avec manifold3d) et enregistrée en mètres en STL
dans `cache/mallas/<sku>[_<variante>].stl`. Approximations déclarées :
  - filetages : anneaux en dents de scie (sans hélice); à 0,3–1 m, la caméra ne résout pas l'hélice;
  - rainure de l'accouplement : 3 rainures inclinées au lieu d'une hélice continue;
  - denture de la poulie et de l'engrenage : trapèzes (pas une développante exacte);
  - la courroie a trois formes au repos (anneau, ovale et huit aplati), avec les dents à l'intérieur.
La COLLISION de MuJoCo utilise l'enveloppe convexe (une rondelle ne laisse rien entrer par son trou); cela ne touche que la façon dont
les pièces se posent dans le bac, pas ce que voit la caméra.

Utilisation : python piezas.py  → cache/mallas/*.stl et cache/mallas/indice.json
"""
import json
import math
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Polygon

AQUI = Path(__file__).resolve().parent
CAT = json.loads((AQUI / "catalogo.json").read_text())
SALIDA = AQUI / "cache" / "mallas"


def revolucion(perfil_rz, secciones=96):
    """Profil fermé [(r, z)] → solide de révolution autour de Z."""
    p = np.asarray(perfil_rz, float)
    if np.any(p[0] != p[-1]):
        p = np.vstack([p, p[:1]])
    # trimesh a besoin du profil dans le sens antihoraire en (r, z) pour que les normales pointent vers l'extérieur
    area = 0.5 * np.sum(p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1])
    if area < 0:
        p = p[::-1]
    return trimesh.creation.revolve(p, sections=secciones)


def cilindro(r, h, z0=0.0, secciones=96):
    c = trimesh.creation.cylinder(radius=r, height=h, sections=secciones)
    c.apply_translation([0, 0, z0 + h / 2])
    return c


def anillo(r_in, r_out, h, z0=0.0, secciones=96):
    return revolucion([(r_in, z0), (r_out, z0), (r_out, z0 + h), (r_in, z0 + h)], secciones)


def prisma(poligono, h, z0=0.0):
    m = trimesh.creation.extrude_polygon(poligono, h)
    m.apply_translation([0, 0, z0])
    return m


def hexagono(s, r_agujero=None):
    """Hexagone de surplat s (avec trou facultatif)."""
    R = s / math.sqrt(3)
    ext = [(R * math.cos(math.pi / 3 * i), R * math.sin(math.pi / 3 * i)) for i in range(6)]
    if r_agujero:
        hole = [(r_agujero * math.cos(2 * math.pi * i / 64), r_agujero * math.sin(2 * math.pi * i / 64)) for i in range(64)]
        return Polygon(ext, [hole[::-1]])
    return Polygon(ext)


def dentado(z, r_cabeza, r_pie, frac_cabeza=0.35, frac_pie=0.45, r_agujero=None):
    """Contour de roue dentée en trapèzes."""
    pts = []
    for i in range(z):
        a0 = 2 * math.pi * i / z
        p = 2 * math.pi / z
        for f, r in ((0.0, r_pie), (frac_pie / 2, r_pie), ((1 - frac_cabeza) / 2 + frac_pie / 4, r_cabeza),
                     ((1 + frac_cabeza) / 2 - frac_pie / 4, r_cabeza), (1 - frac_pie / 2, r_pie)):
            pts.append((r * math.cos(a0 + f * p), r * math.sin(a0 + f * p)))
    hole = None
    if r_agujero:
        hole = [[(r_agujero * math.cos(2 * math.pi * i / 64), r_agujero * math.sin(2 * math.pi * i / 64)) for i in range(64)][::-1]]
    return Polygon(pts, hole)


def rodamiento(c):
    d, D, B = c["d"], c["D"], c["B"]
    e = (D - d) / 2
    r_i2, r_o1 = d / 2 + 0.28 * e, D / 2 - 0.22 * e          # épaulement de la bague intérieure et de la bague extérieure
    rb = 0.8                                                  # chanfrein
    ext = revolucion([(r_o1, 0.25), (r_o1, B - 0.25), (D / 2 - rb, B), (D / 2, B - rb), (D / 2, rb), (D / 2 - rb, 0)])
    inte = revolucion([(d / 2, rb), (d / 2, B - rb), (d / 2 + rb, B), (r_i2, B - 0.25), (r_i2, 0.25), (d / 2 + rb, 0)])
    tapa = anillo(r_i2 - 0.05, r_o1 + 0.05, B - 0.9, 0.45)    # les deux flasques 2Z, enfoncés de 0,45 mm
    canal = anillo(r_i2 + 0.6, r_i2 + 1.1, B - 0.7, 0.35)    # saillie du bord du flasque
    return trimesh.util.concatenate([ext, inte, tapa, canal])


def rosca(d, L, paso, z0):
    """Tige filetée : anneaux en dents de scie (sans hélice)."""
    r_ext, r_int = d / 2, d / 2 - 0.6134 * paso
    n = max(int(L / paso), 1)
    pts = [(0, z0)]
    for i in range(n):
        z = z0 + i * paso
        pts += [(r_int, z), (r_ext, z + 0.45 * paso), (r_ext, z + 0.55 * paso)]
    pts += [(r_int, z0 + L - 0.3), (r_int - 0.3, z0 + L), (0, z0 + L)]
    return revolucion(pts, 64)


def tornillo(c):
    d, L, dk, k, s = c["d"], c["L"], c["dk"], c["k"], c["s"]
    paso = {5: 0.8, 8: 1.25}[d]
    cab = revolucion([(0, 0), (dk / 2 - 0.4, 0), (dk / 2, 0.4), (dk / 2, k - 0.5), (dk / 2 - 0.5, k), (0, k)])
    hueco = prisma(hexagono(s), 0.6 * k + 0.01, k - 0.6 * k)
    cab = cab.difference(hueco, engine="manifold")
    can = rosca(d, L, paso, -L)
    m = trimesh.util.concatenate([cab, can])
    m.apply_translation([0, 0, L / 2 - k / 2])
    return m


def tuerca(c):
    s, m_, d = c["s"], c["m"], c["d"]
    cuerpo = prisma(hexagono(s, r_agujero=d / 2 - 0.5), m_)
    # chanfrein de 30° sur les deux faces : intersection avec un double cône
    R = s / math.sqrt(3)
    cono = revolucion([(0, -0.01), (s / 2 * 0.95, -0.01), (R + 0.3, 0.8), (R + 0.3, m_ - 0.8), (s / 2 * 0.95, m_ + 0.01), (0, m_ + 0.01)])
    cuerpo = cuerpo.intersection(cono, engine="manifold")
    cuerpo.apply_translation([0, 0, -m_ / 2])
    return cuerpo


def arandela(c):
    a = anillo(c["d1"] / 2, c["d2"] / 2, c["h"])
    a.apply_translation([0, 0, -c["h"] / 2])
    return a


def polea_gt2(c):
    L, Dv, Dd, b = c["L"], c["D_valona"], c["D_dientes"], c["bore"] / 2
    z = c["z"]
    h_val, h_dent = 1.0, 7.0                                 # ESTIMATION : collerette 1, denture 7 (courroie de 6), moyeu le reste
    h_cubo = L - h_dent - 2 * h_val
    cubo = anillo(b, Dv / 2 - 0.3, h_cubo)
    v1 = anillo(b, Dv / 2, h_val, h_cubo)
    den = prisma(dentado(z, Dd / 2, Dd / 2 - 0.75, 0.45, 0.35, r_agujero=b), h_dent, h_cubo + h_val)
    v2 = anillo(b, Dv / 2, h_val, h_cubo + h_val + h_dent)
    tor = trimesh.creation.cylinder(radius=1.5, height=Dv, sections=24)
    tor.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    tor.apply_translation([0, Dv / 4, h_cubo / 2])
    m = trimesh.boolean.union([cubo, v1, den, v2], engine="manifold").difference(tor, engine="manifold")
    m.apply_translation([0, 0, -L / 2])
    return m


def acoplamiento(c):
    D, L = c["D"], c["L"]
    b1, b2 = c["bores"][0] / 2, c["bores"][1] / 2
    m = revolucion([(b1, 0), (D / 2, 0), (D / 2, L), (b2, L), (b2, L / 2), (b1, L / 2)])
    cortes = []
    for i, zc in enumerate((L / 2 - 3.0, L / 2, L / 2 + 3.0)):
        ranura = trimesh.creation.box([D * 1.2, D * 1.2, 0.8])
        ranura.apply_transform(trimesh.transformations.rotation_matrix(math.radians(8), [1, 0, 0]))
        ranura.apply_translation([D * 0.42 * (1 if i % 2 else -1), 0, zc])
        cortes.append(ranura)
    for zc in (3.5, L - 3.5):                               # vis de pression
        t = trimesh.creation.cylinder(radius=1.25, height=D, sections=24)
        t.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
        t.apply_translation([0, D / 2, zc])
        cortes.append(t)
    m = m.difference(trimesh.boolean.union(cortes, engine="manifold"), engine="manifold")
    m.apply_translation([0, 0, -L / 2])
    return m


def correa(c, forma):
    """Anneau de 200 mm de périmètre; forme : aro | ovalo | ocho."""
    L, b, e = c["L"], c["b"], c["espesor"]
    n = 200
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    if forma == "aro":
        R = L / (2 * np.pi)
        cx, cy = R * np.cos(t), R * np.sin(t)
    elif forma == "ovalo":
        a, bb = 1.0, 0.45
        cx, cy = a * np.cos(t), bb * np.sin(t)
    else:                                                    # huit aplati (lemniscate douce)
        cx, cy = np.sin(t), 0.55 * np.sin(t) * np.cos(t) + 0.08 * np.cos(t)
    if forma != "aro":
        per = np.sum(np.hypot(np.diff(np.r_[cx, cx[0]]), np.diff(np.r_[cy, cy[0]])))
        cx, cy = cx * L / per, cy * L / per
    P = np.c_[cx, cy]
    T = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    N = np.c_[T[:, 1], -T[:, 0]]
    # profil de la section (dans le plan normale-z) : bande d'épaisseur e avec des dents de 0,75 à l'intérieur tous les 2 mm
    arco = np.r_[0, np.cumsum(np.hypot(*np.diff(np.r_[P, P[:1]], axis=0).T))][:-1]
    diente = (np.mod(arco, 2.0) < 1.0) * 0.75
    if forma == "ocho":
        z_off = 2.0 * np.sin(t / 2) ** 2                     # le croisement est surélevé pour ne pas se traverser
    else:
        z_off = np.zeros(n)
    V, F = [], []
    for i in range(n):
        for (u, w) in ((0, 0), (e, 0), (e, b), (0, b), (-diente[i], 0.3), (-diente[i], b - 0.3)):
            V.append([P[i, 0] + N[i, 0] * u, P[i, 1] + N[i, 1] * u, w + z_off[i] * b / 2])
    k = 6
    caras = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 4), (4, 0)]   # contour de la section : 0-1-2-3-5-4
    for i in range(n):
        j = (i + 1) % n
        for a, bq in caras:
            F += [[i * k + a, j * k + a, j * k + bq], [i * k + a, j * k + bq, i * k + bq]]
    m = trimesh.Trimesh(np.array(V), np.array(F), process=True)
    m.fix_normals()
    m.apply_translation(-m.bounds.mean(0))
    return m


def engranaje(c):
    m_, z, b, bore = c["m"], c["z"], c["b"], c["bore"] / 2
    ra, rf = (z + 2) * m_ / 2, (z - 2.5) * m_ / 2
    den = prisma(dentado(z, ra, rf, 0.28, 0.42, r_agujero=bore), b)
    cubo = anillo(bore, c["D_cubo"] / 2, c["L_cubo"], b)
    tor = trimesh.creation.cylinder(radius=2.0, height=c["D_cubo"], sections=24)
    tor.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    tor.apply_translation([0, c["D_cubo"] / 4, b + c["L_cubo"] / 2])
    m = trimesh.boolean.union([den, cubo], engine="manifold").difference(tor, engine="manifold")
    m.apply_translation([0, 0, -(b + c["L_cubo"]) / 2])
    return m


def construir_todas():
    SALIDA.mkdir(parents=True, exist_ok=True)
    indice = {}
    for p in CAT["piezas"]:
        c, sku = p["cotas_mm"], p["sku"]
        if sku.startswith("rodamiento"):
            mallas = {"": rodamiento(c)}
        elif sku.startswith("tornillo"):
            mallas = {"": tornillo(c)}
        elif sku.startswith("tuerca"):
            mallas = {"": tuerca(c)}
        elif sku.startswith("arandela"):
            mallas = {"": arandela(c)}
        elif sku.startswith("polea"):
            mallas = {"": polea_gt2(c)}
        elif sku.startswith("acoplamiento"):
            mallas = {"": acoplamiento(c)}
        elif sku.startswith("correa"):
            mallas = {f"_{f}": correa(c, f) for f in ("aro", "ovalo", "ocho")}
        elif sku.startswith("engranaje"):
            mallas = {"": engranaje(c)}
        else:
            raise ValueError(sku)
        indice[sku] = []
        for suf, m in mallas.items():
            m = m.copy()
            m.apply_scale(1e-3)
            f = SALIDA / f"{sku}{suf}.stl"
            m.export(f)
            ext = (m.bounds[1] - m.bounds[0]) * 1e3
            indice[sku].append(dict(archivo=f.name, extension_mm=[round(float(x), 2) for x in ext], caras=int(len(m.faces)),
                                    volumen_mm3=round(float(abs(m.volume)) * 1e9, 1), estanca=bool(m.is_watertight)))
            print(f"  {f.name:28s} {np.round(ext, 1)} mm  {len(m.faces):6d} caras  estanca={m.is_watertight}")
    (SALIDA / "indice.json").write_text(json.dumps(indice, indent=1))
    return indice




# Distracteurs : pièces semblables qui NE sont PAS au catalogue (le réseau doit apprendre à ne pas les étiqueter : H5)
DISTRACTORES = {
    "rodamiento_6000": ("rodamiento", {"d": 10, "D": 26, "B": 8}),
    "rodamiento_6202": ("rodamiento", {"d": 15, "D": 35, "B": 11}),
    "tornillo_m8x16": ("tornillo", {"d": 8, "L": 16, "dk": 13, "k": 8, "s": 6}),
    "tornillo_m5x30": ("tornillo", {"d": 5, "L": 30, "dk": 8.5, "k": 5, "s": 4}),
    "tuerca_m5": ("tuerca", {"d": 5, "s": 8, "m": 4.0}),
    "tuerca_m12": ("tuerca", {"d": 12, "s": 19, "m": 10.0}),
    "arandela_m5": ("arandela", {"d1": 5.3, "d2": 10, "h": 1.0}),
    "arandela_m12": ("arandela", {"d1": 13, "d2": 24, "h": 2.5}),
    "engranaje_m1_z36": ("engranaje", {"m": 1, "z": 36, "d_primitivo": 36, "bore": 8, "D_cubo": 20, "b": 10, "L_cubo": 8}),
}


def construir_distractores():
    SALIDA.mkdir(parents=True, exist_ok=True)
    f = {"rodamiento": rodamiento, "tornillo": tornillo, "tuerca": tuerca, "arandela": arandela, "engranaje": engranaje}
    for nombre, (tipo, c) in DISTRACTORES.items():
        m = f[tipo](c)
        m.apply_scale(1e-3)
        m.export(SALIDA / f"{nombre}.stl")
    print(f"  {len(DISTRACTORES)} distractores")


def asegurar():
    """Génère les maillages s'ils manquent (le cache n'est pas versionné)."""
    if not (SALIDA / "indice.json").exists() or not all((SALIDA / f"{n}.stl").exists() for n in DISTRACTORES):
        construir_todas()
        construir_distractores()
    return json.loads((SALIDA / "indice.json").read_text())


if __name__ == "__main__":
    construir_todas()
    construir_distractores()
