"""Cycle d'amélioration du détecteur : quelles images vont en révision, quels modèles existent, quand un nouveau remplace celui en
service et comment on l'essaie en mode fantôme.

  · RÉVISION (`motivos_revision`, `ColaRevision`) : une image de service est conservée pour qu'une personne la regarde et l'étiquette si
      - elle n'est pas apte (calidad.py : floue, sombre, brûlée) : elle dit quelque chose sur la caméra ou l'éclairage;
      - elle est DOUTEUSE : la détection la plus sûre est entre CONF_BAJA et CONF_DUDA (le détecteur « voit presque » quelque chose);
      - il y a un CONFLIT : deux classes différentes sur la même pièce (IoU ≥ IOU_CONFLICTO) : une paire critique en direct.
    Mesuré en val (resultados/ciclo_revision.json, 750 images) : les trois règles ensemble envoient 21 % des images et attrapent 20 % des
    erreurs, autant que le hasard; seul le CONFLIT concentre les erreurs (1,38 pièce confondue par image contre 0,32 en moyenne, ×4,3).
    Les pièces NON VUES, l'erreur principale, ne laissent aucune trace dans les détections : aucune règle ne les attrape. C'est pourquoi
    la file garde aussi un échantillon AU HASARD (AZAR = 2 %), seule façon de mesurer ce que le détecteur ne voit pas. Plafond TOPE pour
    ne pas remplir le disque.
  · REGISTRE (`Registro` → resultados/registro_modelos.json) : chaque modèle avec sa fiche mesurée (H1 global et par classe, H5, latence
    sur processeur), son état (candidat, fantôme, service, retiré) et son historique.
  · BARRIÈRE DE PROMOTION (`puerta`) : un candidat passe en service seulement si les mesures sont COMPARABLES (mêmes données, partition,
    taille d'image; mêmes cas de mission; même machine pour la latence) et si
      - mAP50-95 global ≥ l'actuel − TOL_MAP,
      - aucune classe ne baisse de plus de CAIDA_CLASE_MAX (une amélioration moyenne peut cacher une pièce qui n'est plus vue),
      - les réussites de H5 (pièce absente) ≥ celles de l'actuel,
      - la latence médiane ≤ LAT_MAX_FACTOR × celle de l'actuel.
    Si quelque chose ne peut pas être comparé, il NE passe PAS : « non comparable » est un non, pas un oui.
  · FANTÔME (`acuerdo_sombra`) : le candidat voit les mêmes images que celui en service sans commander; on mesure leur concordance.

Utilisation :
  python ciclo_mejora.py registrar --version v1 --h1 resultados/h1_x.json --h5 … --h6 …
  python ciclo_mejora.py puerta --actual v1 --candidato v2
  python ciclo_mejora.py medir-revision [--n 750]      (val : combien d'erreurs la file attrape par rapport au nombre d'images envoyées)
  python ciclo_mejora.py medir-sombra --actual <poids> --candidato <poids> [--n 100]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
REGISTRO = AQUI / "resultados" / "registro_modelos.json"
CONF_BAJA, CONF_DUDA, IOU_CONFLICTO, TOPE, AZAR = 0.25, 0.50, 0.5, 5000, 0.02
TOL_MAP, CAIDA_CLASE_MAX, LAT_MAX_FACTOR = 0.005, 0.03, 1.10
ESTADOS = ("candidato", "sombra", "servicio", "retirado")


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(x1 - x0, 0) * max(y1 - y0, 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


# ------------------------------------------------------------------------------------------------------------------ révision
def motivos_revision(dets, motivo_calidad=None):
    """dets : [(classe, conf, (x0, y0, x1, y1))] avec conf ≥ CONF_BAJA → liste de motifs (vide = pas besoin de la réviser)."""
    m = []
    if motivo_calidad:
        m.append(f"no apta: {motivo_calidad}")
    if dets and CONF_BAJA <= max(c for _, c, _ in dets) < CONF_DUDA:
        m.append("dudosa")
    for i in range(len(dets)):
        for j in range(i + 1, len(dets)):
            if dets[i][0] != dets[j][0] and _iou(dets[i][2], dets[j][2]) >= IOU_CONFLICTO:
                m.append("conflicto")
                return m
    return m


class ColaRevision:
    def __init__(self, carpeta, tope=TOPE, azar=AZAR, semilla=None):
        import random
        self.d, self.tope, self.azar, self.rng = Path(carpeta), tope, azar, random.Random(semilla)
        self.d.mkdir(parents=True, exist_ok=True)
        self.n = sum(1 for _ in self.d.glob("*.jpg"))

    def quizas(self, rgb, dets, modelo, motivo_calidad=None):
        """Conserve l'image si elle a des motifs et qu'il reste de la place; renvoie les motifs."""
        m = motivos_revision(dets, motivo_calidad)
        if not m and self.rng.random() < self.azar:
            m = ["azar"]
        if not m or self.n >= self.tope:
            return m
        from PIL import Image
        nombre = f"{time.strftime('%Y%m%d_%H%M%S')}_{self.n:05d}"
        Image.fromarray(rgb).save(self.d / f"{nombre}.jpg", quality=92)       # PIL n'écrit pas d'EXIF si on ne lui en donne pas
        with open(self.d / "cola.jsonl", "a") as f:
            f.write(json.dumps(dict(imagen=f"{nombre}.jpg", modelo=modelo, motivos=m,
                                    detecciones=[dict(clase=int(c), conf=round(float(k), 3), caja=[round(float(v), 1) for v in b])
                                                 for c, k, b in dets])) + "\n")
        self.n += 1
        return m


# ------------------------------------------------------------------------------------------------------------------ registre
def ficha(h1=None, h5=None, h6=None):
    f = {}
    if h1:
        d = json.loads(Path(h1).read_text())
        f["h1"] = dict(fichero=str(h1), datos=d["datos"], particion=d["particion"], imgsz=d["imgsz"], map50_95=d["metricas"]["map50_95"],
                       por_clase={k: v["map50_95"] for k, v in d["por_clase"].items()})
    if h5:
        d = json.loads(Path(h5).read_text())
        f["h5"] = dict(fichero=str(h5), casos=d["casos"], ok=d["ok"])
    if h6:
        d = json.loads(Path(h6).read_text())
        f["h6_cpu"] = dict(fichero=str(h6), imgsz=d["imgsz"], hilos=d["hilos"], cpu=d["cpu"], mediana_ms=d["pytorch"]["mediana_ms"])
    return f


class Registro:
    def __init__(self, fichero=REGISTRO):
        self.f = Path(fichero)
        self.d = json.loads(self.f.read_text()) if self.f.exists() else {"modelos": {}, "historia": []}

    def guardar(self):
        self.f.write_text(json.dumps(self.d, indent=1, ensure_ascii=False))

    def _hist(self, **k):
        self.d["historia"].append(dict(fecha=time.strftime("%Y-%m-%d %H:%M"), **k))

    def registrar(self, version, pesos, f, estado="candidato"):
        self.d["modelos"][version] = dict(pesos=pesos, estado=estado, ficha=f)
        self._hist(accion="registrar", version=version, estado=estado)

    def en_servicio(self):
        return next((v for v, m in self.d["modelos"].items() if m["estado"] == "servicio"), None)

    def estado(self, version, estado, motivo=""):
        assert estado in ESTADOS
        if estado == "servicio":
            for v, m in self.d["modelos"].items():
                if m["estado"] == "servicio" and v != version:
                    m["estado"] = "retirado"
                    self._hist(accion="retirar", version=v, motivo=f"sustituido por {version}")
        self.d["modelos"][version]["estado"] = estado
        self._hist(accion=estado, version=version, motivo=motivo)


def puerta(actual, cand):
    """actuel, candidat : fiches → (passe, [raisons]). Tout ce qui ne peut pas être comparé est un non."""
    r, ok = [], True

    def no(t):
        nonlocal ok
        ok = False
        r.append("NO · " + t)

    a1, c1 = actual.get("h1"), cand.get("h1")
    if not (a1 and c1) or any(a1[k] != c1[k] for k in ("datos", "particion", "imgsz")):
        no("H1 no comparable (faltan o difieren datos, partición o tamaño de imagen)")
    else:
        dm = c1["map50_95"] - a1["map50_95"]
        (r.append if dm >= -TOL_MAP else lambda t: no(t))(f"mAP50-95 {a1['map50_95']:.3f} → {c1['map50_95']:.3f} ({dm:+.3f})")
        caidas = {k: round(c1["por_clase"].get(k, 0) - v, 3) for k, v in a1["por_clase"].items()
                  if c1["por_clase"].get(k, 0) - v < -CAIDA_CLASE_MAX}
        if caidas:
            no(f"clases que caen más de {CAIDA_CLASE_MAX}: {caidas}")
        else:
            r.append(f"ninguna clase cae más de {CAIDA_CLASE_MAX}")
    a5, c5 = actual.get("h5"), cand.get("h5")
    if not (a5 and c5) or a5["casos"] != c5["casos"]:
        no("H5 no comparable (faltan o difieren los casos)")
    else:
        (r.append if c5["ok"] >= a5["ok"] else lambda t: no(t))(f"H5 {a5['ok']}/{a5['casos']} → {c5['ok']}/{c5['casos']}")
    a6, c6 = actual.get("h6_cpu"), cand.get("h6_cpu")
    if not (a6 and c6) or any(a6[k] != c6[k] for k in ("imgsz", "hilos", "cpu")):
        no("latencia no comparable (otra máquina, hilos o tamaño)")
    else:
        f = c6["mediana_ms"] / a6["mediana_ms"]
        (r.append if f <= LAT_MAX_FACTOR else lambda t: no(t))(f"latencia {a6['mediana_ms']} → {c6['mediana_ms']} ms (×{f:.2f})")
    return ok, r


# ------------------------------------------------------------------------------------------------------------------ fantôme
def acuerdo_sombra(prod, cand, iou=0.5):
    """prod, cand : [(classe, conf, boîte)] de la même image → compteurs de concordance."""
    usados, c = set(), dict(coinciden=0, clase_distinta=0, solo_servicio=0, solo_candidato=0)
    for cl, _, b in prod:
        j = max(((k, _iou(b, q[2])) for k, q in enumerate(cand) if k not in usados), key=lambda t: t[1], default=(None, 0))
        if j[0] is None or j[1] < iou:
            c["solo_servicio"] += 1
            continue
        usados.add(j[0])
        c["coinciden" if cand[j[0]][0] == cl else "clase_distinta"] += 1
    c["solo_candidato"] = len(cand) - len(usados)
    return c


# ------------------------------------------------------------------------------------------------------------------ mesures
def _val(n):
    ds = AQUI / "cache" / "dataset"
    for p in sorted((ds / "images" / "val").glob("*.jpg"))[:n]:
        g = np.array([[float(v) for v in l.split()] for l in (ds / "labels" / "val" / (p.stem + ".txt")).read_text().splitlines()
                      if l.strip()]).reshape(-1, 5)
        yield p, g


def _pred(modelo, img):
    r = modelo.predict(img, imgsz=1280, conf=CONF_BAJA, verbose=False)[0]
    return [(int(c), float(k), tuple(float(v) for v in b)) for c, k, b in
            zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy())]


def medir_revision(pesos, n):
    """En val (avec vérité) : les images que la file enverrait en révision sont-elles celles qui ont des erreurs?"""
    import cv2
    from ultralytics import YOLO
    import calidad as Q
    import pares_criticos as PC
    m = YOLO(pesos)
    filas = []
    for p, g in _val(n):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        d = _pred(m, img)
        mot = motivos_revision(d, Q.motivo(Q.medir(img)))
        gb = np.c_[(g[:, 1] - g[:, 3] / 2) * w, (g[:, 2] - g[:, 4] / 2) * h, (g[:, 1] + g[:, 3] / 2) * w, (g[:, 2] + g[:, 4] / 2) * h]
        pb = np.array([b for *_, b in d]).reshape(-1, 4)
        no_vistas = falsas = confundidas = 0
        if len(gb) and len(pb):
            I = PC.iou_m(gb, pb)
            for gi in range(len(gb)):
                pi = int(np.argmax(I[gi]))
                if I[gi, pi] < PC.IOU:
                    no_vistas += 1
                elif d[pi][0] != int(g[gi, 0]):
                    confundidas += 1
            falsas = int((I.max(0) < PC.IOU).sum())
        else:
            no_vistas, falsas = len(gb), len(pb)
        filas.append(dict(imagen=p.name, motivos=mot, errores=no_vistas + falsas + confundidas, no_vistas=no_vistas, falsas=falsas,
                          confundidas=confundidas))
    env = [f for f in filas if f["motivos"]]
    total_err = sum(f["errores"] for f in filas)
    con_err = [f for f in filas if f["errores"]]
    out = dict(pesos=Path(pesos).name, imagenes=len(filas), enviadas=len(env), frac_enviadas=round(len(env) / len(filas), 4),
               errores_total=total_err, errores_en_enviadas=sum(f["errores"] for f in env),
               frac_errores_cazados=round(sum(f["errores"] for f in env) / max(total_err, 1), 4),
               imagenes_con_error=len(con_err), imagenes_con_error_enviadas=sum(1 for f in con_err if f["motivos"]),
               errores_por_imagen_enviada=round(sum(f["errores"] for f in env) / max(len(env), 1), 3),
               errores_por_imagen_no_enviada=round(sum(f["errores"] for f in filas if not f["motivos"]) / max(len(filas) - len(env), 1), 3),
               motivos={k: sum(1 for f in env if any(x.startswith(k) for x in f["motivos"])) for k in ("no apta", "dudosa", "conflicto")})
    for tipo in ("no_vistas", "falsas", "confundidas"):
        t = sum(f[tipo] for f in filas)
        out[tipo] = dict(total=t, en_enviadas=sum(f[tipo] for f in env), frac_cazados=round(sum(f[tipo] for f in env) / max(t, 1), 4))
    out["por_motivo"] = {}
    for k in ("no apta", "dudosa", "conflicto"):
        e = [f for f in env if any(x.startswith(k) for x in f["motivos"])]
        out["por_motivo"][k] = dict(imagenes=len(e), **{t: round(sum(f[t] for f in e) / max(len(e), 1), 3)
                                                         for t in ("no_vistas", "falsas", "confundidas")})
    out["media_por_imagen"] = {t: round(sum(f[t] for f in filas) / len(filas), 3) for t in ("no_vistas", "falsas", "confundidas")}
    (AQUI / "resultados" / "ciclo_revision.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


def medir_sombra(actual, candidato, n):
    import cv2
    from ultralytics import YOLO
    ma, mc = YOLO(actual), YOLO(candidato)
    tot = dict(coinciden=0, clase_distinta=0, solo_servicio=0, solo_candidato=0)
    for p, _ in _val(n):
        img = cv2.imread(str(p))
        for k, v in acuerdo_sombra(_pred(ma, img), _pred(mc, img)).items():
            tot[k] += v
    base = tot["coinciden"] + tot["clase_distinta"] + tot["solo_servicio"] + tot["solo_candidato"]
    out = dict(servicio=Path(actual).name, candidato=Path(candidato).name, imagenes=n, **tot,
               frac_acuerdo=round(tot["coinciden"] / max(base, 1), 4))
    (AQUI / "resultados" / "ciclo_sombra.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="accion", required=True)
    r = s.add_parser("registrar")
    r.add_argument("--version", required=True)
    r.add_argument("--pesos", required=True)
    r.add_argument("--h1")
    r.add_argument("--h5")
    r.add_argument("--h6")
    r.add_argument("--estado", default="candidato", choices=ESTADOS)
    p = s.add_parser("puerta")
    p.add_argument("--actual")
    p.add_argument("--candidato", required=True)
    p.add_argument("--promover", action="store_true")
    m = s.add_parser("medir-revision")
    m.add_argument("--pesos", default=str(AQUI / "cache" / "modelos" / "kaggle_t4_80ep.pt"))
    m.add_argument("--n", type=int, default=750)
    o = s.add_parser("medir-sombra")
    o.add_argument("--actual", required=True)
    o.add_argument("--candidato", required=True)
    o.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    if a.accion == "registrar":
        R = Registro()
        R.registrar(a.version, a.pesos, ficha(a.h1, a.h5, a.h6), a.estado)
        R.guardar()
    elif a.accion == "puerta":
        R = Registro()
        act = a.actual or R.en_servicio()
        ok, razones = puerta(R.d["modelos"][act]["ficha"], R.d["modelos"][a.candidato]["ficha"])
        print(("PASA" if ok else "NO PASA") + f": {a.candidato} frente a {act}\n  " + "\n  ".join(razones))
        R._hist(accion="puerta", version=a.candidato, frente_a=act, pasa=ok, razones=razones)
        if ok and a.promover:
            R.estado(a.candidato, "servicio", f"puerta superada frente a {act}")
        R.guardar()
    elif a.accion == "medir-revision":
        medir_revision(a.pesos, a.n)
    else:
        medir_sombra(a.actual, a.candidato, a.n)


if __name__ == "__main__":
    main()
