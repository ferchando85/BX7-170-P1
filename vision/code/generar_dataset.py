"""Jeu de données synthétique au format YOLO : images de la caméra de la tête du P1 dans des entrepôts aléatoires, étiquetées avec la segmentation.

Par image (randomisation du domaine) :
  - pose : le P1 dans une vraie posture de sa marche (`cache/posturas_marcha.npz`), dans l'allée, à 0,35–1,2 m de la face de l'étagère,
    tourné vers un bac (70 % de bacs avec des pièces du catalogue) ou le long de l'allée, le cou orienté (± bruit);
  - éclairage : position, intensité et température de couleur des 4 lumières du plafond, lumière ambiante;
  - couleurs : étagères, tablettes, bacs, murs et sol; les pièces avec leur matériau ± variation (brillance, teinte);
  - capteur (`camara_rgb.efectos_sensor`) : exposition, balance des blancs, gamma, bruit, flou de mise au point ou de bougé, JPEG.
Étiquette = boîte 2D des pixels VISIBLES de chaque pièce (segmentation du moteur de rendu). On étiquette si ≥ 20 pixels sont visibles et
au moins 25 % de sa silhouette n'est pas masquée (silhouette = enveloppe convexe des sommets projetés); ce qui est trop masqué n'est pas
étiqueté. Les distracteurs (pièces hors catalogue et primitives) ne sont jamais étiquetés.
Validation = entrepôts différents de ceux de l'entraînement (semences séparées), pour que la même scène ne s'y glisse pas.

Utilisation : python generar_dataset.py --n 5000 [--por-almacen 25] [--salida cache/dataset] [--escala 1.0] [--procesos 4]
"""
import argparse
import json
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

import almacen as A  # noqa: E402
import camara_rgb as CAM  # noqa: E402

AQUI = Path(__file__).resolve().parent
NOMBRES = [p["sku"] for p in A.CAT]
MIN_PX, MIN_VISIBLE = 20, 0.25
PESO_CLASE = {"arandela_m8": 4.0, "tuerca_m8": 2.5, "correa_gt2_200": 2.0, "tornillo_m5x16": 1.5, "rodamiento_608": 1.3}


def temperatura_color(k):
    """RGB approximatif d'un corps noir à k kelvins (2700–6500 K), normalisé au maximum."""
    t = k / 100.0
    r = 255 if t <= 66 else 329.7 * (t - 60) ** -0.1332
    g = 99.47 * math.log(t) - 161.1 if t <= 66 else 288.1 * (t - 60) ** -0.0755
    b = 255 if t >= 66 else (0 if t <= 19 else 138.5 * math.log(t - 10) - 305.0)
    c = np.clip([r, g, b], 0, 255) / 255.0
    return c / c.max()


class Aleatorizador:
    def __init__(self, a):
        self.a, m = a, a.m
        self.m = m
        self.rgba0 = m.geom_rgba.copy()
        self.luz0 = m.light_pos.copy()
        self.grupos = {"estante": [], "tablero": [], "caja": [], "pared": [], "suelo": [], "pieza": []}
        for g in range(m.ngeom):
            n = m.geom(g).name
            if n.startswith("est") and ("poste" in n or "larguero" in n or n.endswith("balda0")):
                self.grupos["estante"].append(g)
            elif n.startswith("est") and "balda" in n:
                self.grupos["tablero"].append(g)
            elif n.startswith("caja"):
                self.grupos["caja"].append(g)
            elif n.startswith(("pared", "techo")) or n.endswith("_fondo"):
                self.grupos["pared"].append(g)
            elif n == "suelo":
                self.grupos["suelo"].append(g)
            elif n.startswith("pz"):
                self.grupos["pieza"].append(g)
        self.cajas_geom = {}
        for g in self.grupos["caja"]:
            self.cajas_geom.setdefault(m.geom(g).name.split("_")[0], []).append(g)
        self.est_geom = {}
        for g in self.grupos["estante"] + self.grupos["tablero"]:
            self.est_geom.setdefault((m.geom(g).name.split("_")[0], g in self.grupos["tablero"]), []).append(g)

    def aplicar(self, rng):
        m = self.m
        m.geom_rgba[:] = self.rgba0
        for (_, tablero), gs in self.est_geom.items():                  # chaque module a sa couleur
            if tablero:
                c = rng.uniform([0.35, 0.25, 0.15], [0.85, 0.75, 0.6]) if rng.random() < 0.6 else rng.uniform(0.3, 0.9, 3)
            else:
                c = rng.uniform(0.05, 0.95, 3) if rng.random() < 0.5 else self.rgba0[gs[0], :3] * rng.uniform(0.7, 1.2)
            m.geom_rgba[gs, :3] = np.clip(c, 0, 1)
        for gs in self.cajas_geom.values():
            m.geom_rgba[gs, :3] = rng.uniform(0.03, 0.95, 3) if rng.random() < 0.5 else \
                np.clip(self.rgba0[gs[0], :3] * rng.uniform(0.7, 1.25), 0, 1)
        m.geom_rgba[self.grupos["pared"], :3] = rng.uniform(0.3, 0.95, 3)
        if self.grupos["suelo"]:
            m.geom_rgba[self.grupos["suelo"], :3] = rng.uniform(0.25, 0.8) * rng.uniform(0.85, 1.0, 3)
        gp = np.array(self.grupos["pieza"])
        if len(gp):
            m.geom_rgba[gp, :3] = np.clip(self.rgba0[gp, :3] * rng.uniform(0.75, 1.25, (len(gp), 1)) +
                                          rng.normal(0, 0.03, (len(gp), 3)), 0, 1)
        k = rng.uniform(2700, 6500)
        col = temperatura_color(k)
        for i in range(m.nlight):
            m.light_pos[i] = self.luz0[i] + rng.uniform([-0.6, -1.5, -0.8], [0.6, 1.5, 0.3])
            m.light_diffuse[i] = col * rng.uniform(0.15, 0.85)
            m.light_specular[i] = col * rng.uniform(0.05, 0.4)
            m.light_active[i] = rng.random() > 0.15
        if not m.light_active.any():
            m.light_active[0] = 1
        m.vis.map.shadowclip = 0.1        # sans cela, les ombres des projecteurs sortent rayées (acné) dans une scène de 20 m
        m.vis.headlight.ambient[:] = rng.uniform(0.05, 0.35)
        m.vis.headlight.diffuse[:] = rng.uniform(0.0, 0.3)


def pose_aleatoria(a, rng, posturas, objetivo=None):
    """Le P1 dans l'allée, tourné vers un bac (ou le long de l'allée)."""
    cajas = a.cajas
    con = [c for c in cajas if any(t[0] == "pieza" for t in c["contenido"])]
    if objetivo is not None:
        c = objetivo
    elif con and rng.random() < 0.7:
        # on regarde plus souvent les bacs des pièces les moins vues (petites et plates) : poids = 1 / fréquence du premier lot
        w = np.array([max(PESO_CLASE.get(t[1], 1.0) for t in c["contenido"] if t[0] == "pieza") for c in con])
        c = con[rng.choice(len(con), p=w / w.sum())]
    else:
        c = cajas[rng.integers(len(cajas))]
    e = a.estanterias[c["estanteria"]]
    lado = e["lado"]
    d_cara = rng.uniform(0.35, 1.2)
    y = e["y_cara"] - lado * d_cara
    y = float(np.clip(y, -a.ancho_pasillo / 2 + 0.3, a.ancho_pasillo / 2 - 0.3))
    x = c["centro"][0] + rng.uniform(-0.6, 0.6)
    q = posturas[rng.integers(len(posturas))] if posturas is not None else None
    dx, dy = c["centro"][0] - x, c["centro"][1] - y
    rumbo_caja = math.atan2(dy, dx)
    if rng.random() < 0.25:                                   # en marchant le long de l'allée, en tournant la tête
        yaw = rng.choice([0.0, math.pi]) + rng.uniform(-0.3, 0.3)
    else:
        yaw = rumbo_caja + rng.uniform(-0.45, 0.45)
    cy = float(np.clip(math.atan2(math.sin(rumbo_caja - yaw), math.cos(rumbo_caja - yaw)) + rng.normal(0, 0.12), -1.3, 1.3))
    h = math.hypot(dx, dy)
    z_cam = 1.73
    cp = float(np.clip(math.atan2(z_cam - (c["centro"][2] + 0.03), h) + rng.normal(0, 0.12), -0.15, 0.7))
    return dict(x=float(x), y=y, yaw=float(yaw), cuello_yaw=cy, cuello_pitch=cp, postura=q, caja=c["id"])


def etiquetas(a, cam, d, seg):
    """Boîtes YOLO des pièces visibles (vérité du simulateur; le réseau ne voit jamais `seg`)."""
    m = a.m
    ids = seg[..., 0]
    es_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    H, W = ids.shape
    t, R = cam.pose(d)
    out = []
    visibles = np.unique(ids[es_geom])
    for g in visibles:
        p = a.geom_pieza.get(int(g))
        if p is None or p["clase"] < 0:
            continue
        mask = (ids == g) & es_geom
        n = int(mask.sum())
        if n < MIN_PX:
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        Vw = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        Vc = (Vw - t) @ R
        Vc = Vc[Vc[:, 2] > 0.05]
        if len(Vc) < 4:
            continue
        uv = (cam.K @ (Vc / Vc[:, 2:3]).T).T[:, :2]
        uv = np.clip(uv, [0, 0], [W, H])
        try:
            area = ConvexHull(uv).volume
        except Exception:
            continue
        frac = n / max(area, 1.0)
        if frac < MIN_VISIBLE:
            continue
        ys, xs = np.nonzero(mask)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        out.append(dict(clase=p["clase"], pieza=p["id"], caja=[int(x0), int(y0), int(x1), int(y1)], px=n, visible=round(min(frac, 1.0), 3)))
    return out


def lote(args):
    semilla, n_img, salida, particion, escala, perfil = args
    rng = np.random.default_rng(10_000 + semilla)
    a = A.Almacen(semilla, perfil=perfil, log=lambda *x: None)
    f = AQUI / "cache" / "posturas_marcha.npz"
    posturas = np.load(f)["qpos"] if f.exists() else None
    cam = CAM.CamaraCabeza(a.m, perfil, escala=escala)
    d = mujoco.MjData(a.m)
    al = Aleatorizador(a)
    dimg, dlab = salida / "images" / particion, salida / "labels" / particion
    filas = []
    for k in range(n_img):
        al.aplicar(rng)
        pz = pose_aleatoria(a, rng, posturas)
        A.poner_robot(a.m, d, pz["x"], pz["y"], pz["yaw"], pz["cuello_yaw"], pz["cuello_pitch"], pz["postura"])
        rgb = cam.rgb(d)
        seg = cam.segmentacion(d)
        ets = etiquetas(a, cam, d, seg)
        img = CAM.efectos_sensor(rgb, rng)
        nombre = f"a{semilla:05d}_{k:03d}"
        Image.fromarray(img).save(dimg / f"{nombre}.jpg", quality=95)
        H, W = rgb.shape[:2]
        with open(dlab / f"{nombre}.txt", "w") as fh:
            for e in ets:
                x0, y0, x1, y1 = e["caja"]
                fh.write(f"{e['clase']} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n")
        t, R = cam.pose(d)
        filas.append(dict(imagen=nombre, almacen=semilla, caja_mirada=pz["caja"], cam_t=t.round(4).tolist(),
                          etiquetas=[{kk: vv for kk, vv in e.items()} for e in ets]))
    cam.cerrar()
    return filas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--por-almacen", type=int, default=25)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--salida", default=str(AQUI / "cache" / "dataset"))
    ap.add_argument("--escala", type=float, default=1.0)
    ap.add_argument("--perfil", default="gemini_335l")
    ap.add_argument("--procesos", type=int, default=os.cpu_count())
    ap.add_argument("--semilla0", type=int, default=1000)
    a = ap.parse_args()
    salida = Path(a.salida)
    for p in ("train", "val"):
        (salida / "images" / p).mkdir(parents=True, exist_ok=True)
        (salida / "labels" / p).mkdir(parents=True, exist_ok=True)
    n_alm = math.ceil(a.n / a.por_almacen)
    n_val = max(1, round(n_alm * a.val))
    trabajos = []
    for i in range(n_alm):
        part = "val" if i < n_val else "train"
        trabajos.append((a.semilla0 + i, min(a.por_almacen, a.n - i * a.por_almacen), salida, part, a.escala, a.perfil))
    t0 = time.time()
    filas = []
    with Pool(a.procesos, maxtasksperchild=1) as pool:
        for i, f in enumerate(pool.imap_unordered(lote, trabajos)):
            filas += f
            if i % 10 == 0:
                print(f"  {i + 1}/{n_alm} almacenes, {len(filas)} imágenes, {time.time() - t0:.0f} s", flush=True)
    (salida / "data.yaml").write_text(f"path: {salida}\ntrain: images/train\nval: images/val\nnames:\n" +
                                      "".join(f"  {i}: {n}\n" for i, n in enumerate(NOMBRES)))
    with open(salida / "meta.jsonl", "w") as fh:
        for f in filas:
            fh.write(json.dumps(f) + "\n")
    cuenta = np.zeros(len(NOMBRES), int)
    for f in filas:
        for e in f["etiquetas"]:
            cuenta[e["clase"]] += 1
    resumen = dict(imagenes=len(filas), almacenes=n_alm, almacenes_val=n_val, perfil=a.perfil, escala=a.escala,
                   etiquetas_por_clase=dict(zip(NOMBRES, cuenta.tolist())),
                   imagenes_sin_etiquetas=sum(1 for f in filas if not f["etiquetas"]), segundos=round(time.time() - t0, 1),
                   semilla0=a.semilla0)
    (salida / "resumen.json").write_text(json.dumps(resumen, indent=1))
    print(json.dumps(resumen, indent=1))


if __name__ == "__main__":
    main()
