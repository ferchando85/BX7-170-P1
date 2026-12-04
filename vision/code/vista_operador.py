"""Vue de l'opérateur : l'étagère dessinée de face, avec le bac où se trouve la pièce mis en évidence, ou les zones impossibles à voir.

C'est l'écran que regarde une personne près du robot : pas les boîtes de l'image, mais l'étagère. Entrée : le manifeste de l'entrepôt
(étagères, tablettes, bacs; `almacen.py`) et la réponse de la mission (`buscar_pieza.py` ou `/buscar`) :
  · « trouvée »             → le bac le plus proche du point 3D, en VERT, avec la pièce, la confiance et les images qui l'ont confirmée;
  · « impossible de voir »  → les étagères des zones sans images aptes, en ORANGE, avec le motif;
  · « absente »             → tout en gris, avec le nombre d'images aptes regardées par zone.
Facultatif : l'extrait de la caméra dans le coin. Zones : e<i><izq|der> = station i (centre de la i-ème étagère selon x) et côté izq (+y)
ou der (−y), comme dans buscar_pieza.py.

Utilisation : python vista_operador.py --mision resultados/h4_mision_kaggle_t4_80ep.jsonl --caso 0 --salida renders/vista_0.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

AQUI = Path(__file__).resolve().parent
VERDE, NARANJA, GRIS, NEGRO, BLANCO = (40, 160, 70), (235, 140, 30), (150, 150, 150), (30, 30, 30), (255, 255, 255)
ESC = 260          # px par mètre
# Texte affiché à l'écran, en français (les clés internes restent celles du code)
REP_FR = {"encontrada": "TROUVÉE", "no se pudo ver": "IMPOSSIBLE DE VOIR", "no está": "ABSENTE"}
PIECE_FR = {"rodamiento_608": "roulement 608", "rodamiento_6204": "roulement 6204", "tornillo_m5x16": "vis M5×16",
            "tornillo_m8x30": "vis M8×30", "tuerca_m8": "écrou M8", "arandela_m8": "rondelle M8", "polea_gt2_20t": "poulie GT2",
            "acoplamiento_5_8": "accouplement 5-8", "correa_gt2_200": "courroie GT2", "engranaje_m1_z20": "engrenage 20 dents"}


def _motif_fr(m):
    """Traduit le motif renvoyé par la mission pour l'écran."""
    m = m or ""
    for a, b in (("zonas sin cuadros aptos:", "zones sans image exploitable :"), ("candidata sin confirmar", "candidate non confirmée"),
                 ("de cerca no se confirmó", "non confirmée de près"), ("cuadros", "images")):
        m = m.replace(a, b)
    for a, b in PIECE_FR.items():
        m = m.replace(a, b)
    import re
    return re.sub(r"e(\d+)(izq|der)", lambda z: f"station {z[1]} {'gauche' if z[2] == 'izq' else 'droite'}", m)


def caja_de(punto, man, margen=0.05):
    """Bac dont le volume (avec marge) contient le point; sinon, celui dont le centre est le plus proche. → (bac, distance en m)."""
    p = np.asarray(punto, float)
    mejor, dmin = None, 9e9
    for c in man["cajas"]:
        cen, tam = np.asarray(c["centro"]), np.asarray(c["tam"])
        dentro = np.all(np.abs(p[:2] - cen[:2]) <= tam[:2] / 2 + margen) and cen[2] - margen <= p[2] <= cen[2] + tam[2] + 0.15
        d = 0.0 if dentro else float(np.linalg.norm(p - cen))
        if d < dmin:
            mejor, dmin = c, d
    return mejor, dmin


def zonas(man):
    """{zone : [ids d'étagère]} avec la même convention que buscar_pieza.py."""
    xs = sorted({round((e["x"][0] + e["x"][1]) / 2, 3) for e in man["estanterias"]})
    z = {}
    for i, x in enumerate(xs):
        for lado, nom in ((1, "izq"), (-1, "der")):
            z[f"e{i}{nom}"] = [e["id"] for e in man["estanterias"] if e["lado"] == lado and abs((e["x"][0] + e["x"][1]) / 2 - x) < 1e-3]
    return z


def _fuente(t):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", t)
    except OSError:
        return ImageFont.load_default()


def dibujar(man, res, recorte=None):
    """→ image PIL. res : dict avec sku, réponse et, selon le cas, point, confiance, cuadros_pista, motif, aptos_por_zona."""
    x0 = min(e["x"][0] for e in man["estanterias"]) - 0.1
    x1 = max(e["x"][1] for e in man["estanterias"]) + 0.1
    zmax = max(max(e["baldas"]) for e in man["estanterias"]) + 0.4
    W, Hp = int((x1 - x0) * ESC) + 40, int(zmax * ESC)
    cab = 70
    im = Image.new("RGB", (W, cab + 2 * Hp + 40), BLANCO)
    d = ImageDraw.Draw(im)
    f, fg = _fuente(14), _fuente(20)
    resp = res.get("respuesta")
    objetivo, ciegas = None, set()
    if resp == "encontrada" and res.get("punto"):
        objetivo, dist = caja_de(res["punto"], man)
    if resp == "no se pudo ver":
        zs = zonas(man)
        for z, n in (res.get("aptos_por_zona") or {}).items():
            if n < 2:
                ciegas |= set(zs.get(z, []))
    color_resp = {"encontrada": VERDE, "no se pudo ver": NARANJA}.get(resp, GRIS)
    nom = PIECE_FR.get(res.get("sku"), res.get("sku", "?"))
    titulo = f"{nom} : {REP_FR.get(resp, '?')}"
    if resp == "encontrada":
        titulo += f"  ·  bac {objetivo['id']} (étagère {objetivo['estanteria']}, tablette {objetivo['balda']})"
        sub = (f"confiance {res.get('confianza', 0):.2f} sur {res.get('cuadros_pista', '?')} images · point "
               f"({', '.join(f'{v:.2f}' for v in res['punto'])}) m").replace(".", ",")
    elif resp == "no se pudo ver":
        sub = _motif_fr(res.get("motivo")) + (f" → étagère(s) {', '.join(f'E{i}' for i in sorted(ciegas))} : regarder de nouveau" if ciegas else "")
    else:
        apt = res.get("aptos_por_zona") or {}
        sub = f"regardé avec {sum(apt.values())} images exploitables dans {len(apt)} zones" if apt else ""
    d.rectangle([0, 0, W, cab - 10], fill=color_resp)
    d.text((14, 8), titulo, fill=BLANCO, font=fg)
    d.text((14, 36), sub, fill=BLANCO, font=f)

    def px(x, z, fila):
        # chaque côté est dessiné comme le voit une personne dans l'allée qui le regarde : le droit, avec x inversé
        u = (x - x0) if fila == 0 else (x1 - x)
        return 20 + u * ESC, cab + fila * (Hp + 20) + Hp - z * ESC

    for fila, (lado, cote) in enumerate(((1, "côté gauche (vu depuis l'allée)"), (-1, "côté droit (vu depuis l'allée)"))):
        d.text((20, cab + fila * (Hp + 20) + 2), cote, fill=NEGRO, font=f)
        for e in (e for e in man["estanterias"] if e["lado"] == lado):
            a, b = px(e["x"][0], max(e["baldas"]) + 0.15, fila), px(e["x"][1], 0, fila)
            a, b = (min(a[0], b[0]), a[1]), (max(a[0], b[0]), b[1])
            ciega = e["id"] in ciegas
            d.rectangle([a, b], outline=NARANJA if ciega else NEGRO, width=4 if ciega else 2,
                        fill=(253, 236, 214) if ciega else None)
            for z in e["baldas"]:
                d.line([px(e["x"][0], z, fila), px(e["x"][1], z, fila)], fill=NEGRO, width=2)
            d.text(((a[0] + b[0]) / 2 - 10, a[1] - 18), f"E{e['id']}", fill=NARANJA if ciega else NEGRO, font=f)
        for c in (c for c in man["cajas"] if man["estanterias"][c["estanteria"]]["lado"] == lado):
            cx, cz = c["centro"][0], c["centro"][2]
            a, b = px(cx - c["tam"][0] / 2, cz + c["tam"][2], fila), px(cx + c["tam"][0] / 2, cz, fila)
            a, b = (min(a[0], b[0]), a[1]), (max(a[0], b[0]), b[1])
            es = objetivo is not None and c["id"] == objetivo["id"]
            d.rectangle([a, b], outline=VERDE if es else GRIS, width=5 if es else 1, fill=(200, 240, 205) if es else (238, 238, 238))
            if es:
                d.text((a[0], a[1] - 18), f"{nom} {res.get('confianza', 0):.2f}".replace(".", ","), fill=VERDE, font=f)
    if recorte is not None:
        r = Image.fromarray(recorte) if not isinstance(recorte, Image.Image) else recorte
        r.thumbnail((220, 220))
        im.paste(r, (W - r.width - 10, cab + 5))
        d.rectangle([W - r.width - 10, cab + 5, W - 10, cab + 5 + r.height], outline=color_resp, width=3)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mision", required=True, help="jsonl de buscar_pieza.py")
    ap.add_argument("--caso", type=int, default=0)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--todos", action="store_true", help="toutes les « trouvée » du jsonl : le bac mis en évidence contient-il la pièce?")
    a = ap.parse_args()
    import almacen as A
    if a.todos:
        filas = []
        for k, res in enumerate(json.loads(l) for l in Path(a.mision).read_text().splitlines() if l.strip()):
            if res.get("respuesta") != "encontrada":
                continue
            alm = A.Almacen(res["semilla"], robot=False, log=lambda *x: None)
            man = json.loads(json.dumps(alm.manifiesto, default=float))
            c, dist = caja_de(res["punto"], man)
            cv = sorted({p["caja"] for p in man["piezas"] if p.get("nombre") == res["sku"]})
            filas.append(dict(caso=k, sku=res["sku"], caja=c["id"], dentro=dist == 0.0, caja_correcta=c["id"] in cv,
                              error_pieza_m=res.get("error_pieza_m")))
        out = dict(mision=Path(a.mision).name, encontradas=len(filas), caja_correcta=sum(f["caja_correcta"] for f in filas),
                   punto_dentro_de_una_caja=sum(f["dentro"] for f in filas),
                   caja_correcta_si_error_le_10cm=sum(f["caja_correcta"] for f in filas if (f["error_pieza_m"] or 9) <= 0.10),
                   error_le_10cm=sum(1 for f in filas if (f["error_pieza_m"] or 9) <= 0.10), casos=filas)
        Path(a.salida).write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print(json.dumps({k: v for k, v in out.items() if k != "casos"}, ensure_ascii=False))
        return
    res = [json.loads(l) for l in Path(a.mision).read_text().splitlines() if l.strip()][a.caso]
    alm = A.Almacen(res["semilla"], omitir=(res["sku"],) if res.get("ausente") else (), robot=False, log=lambda *x: None)
    man = json.loads(json.dumps(alm.manifiesto, default=float))
    im = dibujar(man, res)
    Path(a.salida).parent.mkdir(parents=True, exist_ok=True)
    im.save(a.salida)
    if res.get("respuesta") == "encontrada":
        c, dist = caja_de(res["punto"], man)
        verdad = [p for p in man["piezas"] if p.get("nombre") == res["sku"]]
        cv = {p["caja"] for p in verdad}
        print(json.dumps(dict(caja=c["id"], dist_m=round(dist, 3), caja_correcta=c["id"] in cv, cajas_con_la_pieza=sorted(cv))))
    print(a.salida)


if __name__ == "__main__":
    main()
