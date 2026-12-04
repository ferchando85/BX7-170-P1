"""Boîte 2D + profondeur alignée → point 3D de la pièce dans le monde (H3).

Méthode : dans la boîte, les pixels avec une donnée de profondeur; la pièce est DEVANT le fond du bac, on prend donc la médiane des 40 %
les plus proches (et non la médiane de tout : dans la boîte d'une vis couchée en diagonale, la plupart des pixels sont le fond du bac).
Le rayon du centre de la boîte à cette profondeur donne le point de la SURFACE vue; on y ajoute, le long du rayon, la moitié de l'épaisseur
de la pièce la plus mince de sa classe (des maillages, `cache/mallas/indice.json`) pour viser son centre.
Avec la pose de la caméra (celle de la tête : raccourci 1, sans dérive d'odométrie), on passe au repère du monde.

H3 (ce script) : 200 pièces vues depuis la tête du P1 à 0,8–1,2 m (et, à part, à 0,4–0,8 et 1,2–1,6 m), avec les boîtes 2D de la
segmentation (pour mesurer SEULEMENT la localisation; avec celles du détecteur, `--pesos`) et la profondeur avec le bruit de la fiche
technique (`camara_rgb.CamaraCabeza.profundidad`). Erreur = distance au vrai centre de la pièce (geom_xpos, que MuJoCo place au centre de
masse du maillage). Seuil : médiane ≤ 2 cm à 1 m.

Utilisation : python localizar_3d.py [--n 200] [--pesos cache/modelos/x.pt]  → resultados/h3_localizacion.json
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
FRAC_CERCANA = 0.4


def medio_espesor(sku, indice=None):
    if indice is None:
        f = AQUI / "cache" / "mallas" / "indice.json"
        indice = json.loads(f.read_text()) if f.exists() else {}
    ext = indice.get(sku)
    if not ext:
        return 0.0
    return min(min(e["extension_mm"]) for e in ext) / 2 / 1000.0


def localizar(caja, z, K, t, R, medio=0.0):
    """boîte (x0, y0, x1, y1) en pixels; z (H, W) en m, 0 = sans donnée; K 3×3; (t, R) caméra→monde (OpenCV).
    Renvoie (point_monde (3,), info) ou (None, info) s'il n'y a pas de profondeur valide."""
    H, W = z.shape
    x0, y0, x1, y1 = [int(round(v)) for v in caja]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    trozo = z[y0:y1, x0:x1]
    v = trozo[trozo > 0]
    if v.size < 3:
        return None, dict(validos=int(v.size))
    v = np.sort(v)
    zc = float(np.median(v[:max(3, int(len(v) * FRAC_CERCANA))]))
    u, w = (x0 + x1) / 2, (y0 + y1) / 2
    rayo = np.linalg.inv(K) @ np.array([u, w, 1.0])            # z = 1
    p_sup = rayo * zc
    p = p_sup + rayo / np.linalg.norm(rayo) * medio
    return R @ p + t, dict(validos=int(v.size), z=zc)


def medir(n, pesos=None, rango=(0.8, 1.2), semilla=0, log=print):
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import almacen as A
    import camara_rgb as CAM
    import generar_dataset as G
    rng = np.random.default_rng(semilla)
    indice = json.loads((AQUI / "cache" / "mallas" / "indice.json").read_text())
    medio = {s: medio_espesor(s, indice) for s in indice}
    post = np.load(AQUI / "cache" / "posturas_marcha.npz")["qpos"]
    det = None
    if pesos:
        from ultralytics import YOLO
        det = YOLO(pesos)
    filas, k_alm = [], 0
    while len(filas) < n:
        a = A.Almacen(50_000 + semilla * 100 + k_alm, log=lambda *x: None)
        k_alm += 1
        m, d = a.m, mujoco.MjData(a.m)
        cam = CAM.CamaraCabeza(m)
        al = G.Aleatorizador(a)
        con = [c for c in a.cajas if any(tt[0] == "pieza" for tt in c["contenido"])]
        for _ in range(12):
            if len(filas) >= n:
                break
            al.aplicar(rng)
            c = con[rng.integers(len(con))]
            # le robot à la distance demandée du bac (à l'horizontale + hauteur : distance caméra–bac dans la plage)
            for _ in range(20):
                pz = G.pose_aleatoria(a, rng, post, objetivo=c)
                A.poner_robot(m, d, pz["x"], pz["y"], pz["yaw"], pz["cuello_yaw"], pz["cuello_pitch"], pz["postura"])
                t, R = cam.pose(d)
                dist = float(np.linalg.norm(np.array(c["centro"]) - t))
                if rango[0] <= dist <= rango[1]:
                    break
            else:
                continue
            seg = cam.segmentacion(d)
            zv = cam.profundidad_verdad(d)
            z = cam.profundidad(d, rng, zv)
            ets = G.etiquetas(a, cam, d, seg)
            cajas_det = None
            if det is not None:
                r = det.predict(cam.rgb(d), imgsz=1280, conf=0.25, verbose=False)[0]
                cajas_det = [(int(cc), bb.tolist()) for cc, bb in zip(r.boxes.cls.cpu().numpy(), r.boxes.xyxy.cpu().numpy())]
            for e in ets:
                p = a.piezas[e["pieza"]]
                verdad = d.geom_xpos[p["geom"]].copy()
                caja = e["caja"]
                fuente = "segmentacion"
                if cajas_det is not None:                     # la boîte du détecteur de sa classe qui chevauche le plus
                    mejor, iou_m = None, 0.0
                    for cc, bb in cajas_det:
                        if cc != e["clase"]:
                            continue
                        ix = max(0, min(bb[2], caja[2]) - max(bb[0], caja[0]))
                        iy = max(0, min(bb[3], caja[3]) - max(bb[1], caja[1]))
                        i = ix * iy
                        u = (bb[2] - bb[0]) * (bb[3] - bb[1]) + (caja[2] - caja[0]) * (caja[3] - caja[1]) - i
                        if u > 0 and i / u > iou_m:
                            mejor, iou_m = bb, i / u
                    if mejor is None or iou_m < 0.3:
                        continue
                    caja, fuente = mejor, "detector"
                q, info = localizar(caja, z, cam.K, t, R, medio[p["nombre"]])
                if q is None:
                    continue
                filas.append(dict(sku=p["nombre"], dist_cam=round(float(np.linalg.norm(verdad - t)), 3),
                                  error_m=round(float(np.linalg.norm(q - verdad)), 4), fuente=fuente, visible=e["visible"], px=e["px"]))
                if len(filas) >= n:
                    break
        cam.cerrar()
    return filas


def resumir(filas):
    e = np.array([f["error_m"] for f in filas])
    por = {}
    for s in sorted({f["sku"] for f in filas}):
        es = np.array([f["error_m"] for f in filas if f["sku"] == s])
        por[s] = dict(n=len(es), mediana_cm=round(float(np.median(es)) * 100, 2), p90_cm=round(float(np.percentile(es, 90)) * 100, 2))
    return dict(n=len(e), mediana_cm=round(float(np.median(e)) * 100, 2), p90_cm=round(float(np.percentile(e, 90)) * 100, 2),
                media_cm=round(float(e.mean()) * 100, 2), por_pieza=por)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--pesos")
    a = ap.parse_args()
    t0 = time.time()
    out = dict(hito="H3", fecha=time.strftime("%Y-%m-%d %H:%M"), metodo=f"mediana del {int(FRAC_CERCANA * 100)} % más cercano + medio espesor",
               cajas="detector " + a.pesos if a.pesos else "segmentación (verdad)", ruido="ficha Gemini 335L: σ = 0.004 z², huecos en bordes",
               umbral="mediana ≤ 2 cm a 1 m (0.8–1.2 m)")
    for k, (nombre, rango, n) in enumerate((("a_1m", (0.8, 1.2), a.n), ("cerca", (0.4, 0.8), a.n // 2), ("lejos", (1.2, 1.6), a.n // 2))):
        filas = medir(n, a.pesos, rango, semilla=k + 1)
        out[nombre] = dict(rango_m=rango, **resumir(filas))
        print(nombre, json.dumps({k: v for k, v in out[nombre].items() if k != "por_pieza"}), flush=True)
    out["cumple"] = bool(out["a_1m"]["mediana_cm"] <= 2.0)
    out["segundos"] = round(time.time() - t0, 1)
    f = AQUI / "resultados" / ("h3_localizacion.json" if not a.pesos else f"h3_localizacion_{Path(a.pesos).stem}.json")
    f.write_text(json.dumps(out, indent=1))
    print("->", f, "cumple" if out["cumple"] else "NO cumple")


if __name__ == "__main__":
    main()
