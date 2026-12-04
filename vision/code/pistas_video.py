"""Suivi des pièces d'une image vidéo à l'autre, avec le P1 qui MARCHE dans l'allée et la tête tournée vers les tablettes.

La mission (`buscar_pieza.py`) s'arrête à chaque station et fusionne des images isolées en 3D (`seguimiento.py`). Ici, on regarde
l'autre régime : des images consécutives (≈ 17 par seconde) pendant que le robot marche, pour décider « quelle pièce c'est » avec une
piste par objet et non avec une seule image.

Cinq suiveurs sur LES MÊMES détections (le détecteur tourne une fois par image, conf ≥ CONF_DET) :
  · iou        association par IoU avec la dernière boîte de chaque piste (seuil IOU_MIN), nouvelle piste s'il n'y a pas de paire;
  · iou_mf     la même chose, mais chaque piste avance sa boîte avec le Median Flow d'OpenCV (flux optique de Lucas-Kanade avec
               vérification aller-retour) AVANT d'associer, et si le détecteur la perd, Median Flow la maintient jusqu'à MAX_PERDIDOS
               images. C'est le nôtre;
  · bytetrack  et · botsort (avec compensation du mouvement de la caméra) d'Ultralytics, avec leur configuration par défaut;
  · mundo_3d   chaque détection → point 3D avec la profondeur du capteur et la pose de la tête, associé dans le monde (≤ RADIO_3D) :
               ce que permet un robot avec caméra de profondeur, et non une caméra 2D seule.
Les deux suiveurs maison associent par IoU ou, pour des boîtes de 6-20 px, par proximité des centres (D_CENTRO).
Dans tous : les pistes avec moins de N_MIN images détectées sont écartées, et la CLASSE FINALE de la piste est celle qui a le meilleur
score moyen sur ses images (chaque détection apporte sa confiance à sa classe). On la compare à la classe de la dernière image et au
vote par image.

Arbitre (le robot ne le lit pas) : la segmentation du moteur de rendu donne, à chaque image, la boîte de vérité de chaque pièce visible du
catalogue (même règle que les étiquettes du jeu de données : ≥ 20 px et ≥ 25 % de la silhouette) avec son identité. Une boîte de piste
s'apparie avec une de vérité si IoU ≥ 0,5 (algorithme hongrois par image). Mesures :
  · ids_duplicados : Σ par pièce de vérité (pistes distinctes qui l'ont couverte − 1) : la même pièce comptée deux fois;
  · cambios_id : changements de piste entre images appariées consécutives d'une même pièce (IDSW);
  · pistas_falsas : pistes (après le filtre) qui ne s'apparient à aucune pièce dans la majorité de leurs images;
  · cubiertas : pièces de vérité (vues dans ≥ N_MIN images) avec au moins une piste de leur classe;
  · acierto_clase : parmi les pistes appariées, combien ont la classe de leur pièce, avec chaque règle de décision.
Les entrepôts (germes 7000+) n'ont pas servi à l'entraînement (train : 1000-1169, val : 1170-1199).

Utilisation : python pistas_video.py grabar [--semillas 7000 7001 …]          → cache/videos/s<germe>_<côté>/ (images .jpg + verdad.json)
              python pistas_video.py evaluar --pesos cache/modelos/x.pt         → resultados/seguimiento_video_<poids>.json
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np  # noqa: E402

AQUI = Path(__file__).resolve().parent
VIDEOS = AQUI / "cache" / "videos"
CADA = 3                 # pas de la politique (50 Hz) entre les images : 16,7 images/s
CUELLO = dict(yaw=1.2, pitch=0.4)
CONF_DET = 0.1           # détections que voit le suiveur (ByteTrack utilise celles de faible confiance à son deuxième tour)
CONF_NUEVA = 0.25        # confiance minimale pour ouvrir une piste (celle de ByteTrack par défaut)
IOU_MIN = 0.3
RADIO_3D = 0.04          # m : deux pièces identiques dans un bac sont à 11 cm (mesuré); 4 cm les sépare et absorbe le bruit de 2 cm à 1 m
D_CENTRO = 0.75          # en plus de l'IoU : centres à ≤ 0,75 diagonale (seulement dans les suiveurs maison)
MAX_PERDIDOS = 8         # images (~0,5 s) pendant lesquelles Median Flow maintient une piste sans détection
N_MIN = 3                # images avec détection pour qu'une piste compte (le même N que la règle de confirmation)
IOU_VERDAD = 0.5
SEGUIDORES = ("iou", "iou_mf", "bytetrack", "botsort", "mundo_3d")
BORDE = 0.0              # fraction de chaque bord où l'on n'ouvre PAS de pistes (--borde) : une pièce qui entre dans l'image ou en sort est vue coupée
ANCHO, ALTO = 1280, 800  # Gemini 335L


def en_borde(caja):
    """Le centre de la boîte tombe-t-il dans la bande BORDE d'un des côtés? On n'y ouvre pas de nouvelle piste (on continue d'en suivre une qui existe)."""
    if BORDE <= 0:
        return False
    cx, cy = (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2
    return not (BORDE * ANCHO <= cx <= (1 - BORDE) * ANCHO and BORDE * ALTO <= cy <= (1 - BORDE) * ALTO)


# ------------------------------------------------------------------ enregistrer
def grabar(semilla, lado, log=print):
    from PIL import Image
    import buscar_pieza as BP
    import camara_rgb as CAM
    import detector as DET
    import generar_dataset as G
    rng = np.random.default_rng(semilla * 10 + (lado > 0))
    rng_z = np.random.default_rng(semilla * 10 + (lado > 0) + 5)
    mi = BP.Mision(semilla, DET.SKUS[0], False, DET.DetectorFalso(fijas=[]), rng)
    car = VIDEOS / f"s{semilla}_{'izq' if lado > 0 else 'der'}"
    car.mkdir(parents=True, exist_ok=True)
    x_fin = max(e["x"][1] for e in mi.a.estanterias) + 0.2
    verdad, k, n = [], 0, 0
    cuello = (lado * CUELLO["yaw"], CUELLO["pitch"])
    for _ in range(int(1.0 / mi.M.dt)):                       # le cou arrive à sa place à l'arrêt
        mi.paso(0.0, mi.seguir_linea(0.0), cuello)
    while mi.pelvis()[0] < x_fin and mi.t < 90:
        mi.paso(BP.VX_LENTO, mi.seguir_linea(0.0), cuello)
        k += 1
        if k % CADA:
            continue
        img = CAM.efectos_sensor(mi.cam.rgb(mi.d), rng, fuerte=0.5)
        Image.fromarray(img).save(car / f"{n:04d}.jpg", quality=92)
        z = mi.cam.profundidad(mi.d, rng_z)                   # celle du capteur, avec son bruit : en mm, 16 bits
        Image.fromarray(np.clip(z * 1000, 0, 65535).astype(np.uint16)).save(car / f"{n:04d}_z.png")
        tc, Rc = mi.cam.pose(mi.d)
        verdad.append(dict(cuadro=n, t=round(mi.t, 3), cam_t=tc.round(5).tolist(), cam_R=Rc.round(6).tolist(), objetos=[dict(pieza=e["pieza"], clase=e["clase"], caja=e["caja"], px=e["px"])
                                                               for e in G.etiquetas(mi.a, mi.cam, mi.d, mi.cam.segmentacion(mi.d))]))
        n += 1
    (car / "verdad.json").write_text(json.dumps(dict(semilla=semilla, lado=lado, fps=round(1 / (CADA * mi.M.dt), 2), cuello=cuello,
                                                     K=mi.cam.K.tolist(),
                                                     choques=len(mi.choques), cuadros=verdad)))
    mi.cam.cerrar()
    log(f"{car.name}: {n} cuadros, {sum(len(c['objetos']) for c in verdad)} cajas de verdad, {len(mi.choques)} choques")
    return car


def _grabar(args):
    try:
        return str(grabar(*args, log=lambda *x: print(*x, flush=True)))
    except Exception as e:   # noqa: BLE001 (una caída en un vídeo no tira los demás)
        print("fallo", args, repr(e), flush=True)
        return None


# ------------------------------------------------------------------ suiveurs
def iou(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    x0, y0 = np.maximum(a[..., 0], b[..., 0]), np.maximum(a[..., 1], b[..., 1])
    x1, y1 = np.minimum(a[..., 2], b[..., 2]), np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda c: (c[..., 2] - c[..., 0]) * (c[..., 3] - c[..., 1])  # noqa: E731
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def matriz_iou(A, B):
    if not len(A) or not len(B):
        return np.zeros((len(A), len(B)))
    return iou(np.asarray(A)[:, None, :], np.asarray(B)[None, :, :])


def emparejar(A, B, umbral, d_centro=None):
    """Algorithme hongrois sur l'IoU; renvoie [(i, j)] avec IoU ≥ seuil. Avec d_centro, les paires dont les centres sont à
    ≤ d_centro × la diagonale de la plus grande boîte valent aussi (pièces de 8-20 px : un demi-pas de caméra les laisse sans recouvrement)."""
    from scipy.optimize import linear_sum_assignment
    M = matriz_iou(A, B)
    if not M.size:
        return []
    ok = M >= umbral
    S = M.copy()
    if d_centro is not None:
        A, B = np.asarray(A, float), np.asarray(B, float)
        ca, cb = (A[:, :2] + A[:, 2:]) / 2, (B[:, :2] + B[:, 2:]) / 2
        diag = np.maximum(np.hypot(*(A[:, 2:] - A[:, :2]).T)[:, None], np.hypot(*(B[:, 2:] - B[:, :2]).T)[None, :])
        dn = np.linalg.norm(ca[:, None] - cb[None], axis=2) / np.maximum(diag, 1e-6)
        cerca = dn <= d_centro
        ok |= cerca
        S = S + np.where(cerca, 1.0 - dn / d_centro, 0.0) * 0.5
    f, c = linear_sum_assignment(-np.where(ok, S, -1.0))
    return [(i, j) for i, j in zip(f, c) if ok[i, j]]


class Pista:
    def __init__(self, ident, cuadro, caja, clase, conf, nc):
        self.id, self.caja = ident, list(caja)
        self.cajas = {cuadro: list(caja)}                     # boîte par image (détectée ou maintenue)
        self.detectada = {cuadro}
        self.suma = np.zeros(nc)
        self.n_clase = np.zeros(nc)
        self.ultima_clase = clase
        self.perdidos = 0
        self.mf = None
        self.anadir(cuadro, caja, clase, conf)

    def anadir(self, cuadro, caja, clase, conf):
        self.caja = list(caja)
        self.cajas[cuadro] = list(caja)
        self.detectada.add(cuadro)
        self.suma[clase] += conf
        self.n_clase[clase] += 1
        self.ultima_clase, self.ultima_conf = clase, conf
        self.perdidos = 0


def _mf_nuevo(gris, caja):
    import cv2
    t = cv2.legacy.TrackerMedianFlow_create()
    x0, y0, x1, y1 = caja
    t.init(gris, (float(x0), float(y0), float(max(x1 - x0, 2)), float(max(y1 - y0, 2))))
    return t


class SeguidorIoU:
    def __init__(self, nc, median_flow=False):
        self.nc, self.mf = nc, median_flow
        self.activas, self.todas, self.sig = [], [], 0

    def actualizar(self, cuadro, gris, dets):
        if self.mf:                                           # 1. chaque piste avance sa boîte avec le flux optique
            for p in self.activas:
                ok, b = p.mf.update(gris) if p.mf is not None else (False, None)
                p.mf_ok = bool(ok)
                if ok:
                    x, y, w, h = b
                    p.caja = [x, y, x + w, y + h]
        pares = emparejar([p.caja for p in self.activas], [d["caja"] for d in dets], IOU_MIN, D_CENTRO)
        usadas_p, usadas_d = set(), set()
        for i, j in pares:
            p, d = self.activas[i], dets[j]
            p.anadir(cuadro, d["caja"], d["clase"], d["conf"])
            usadas_p.add(i)
            usadas_d.add(j)
        for i, p in enumerate(self.activas):                  # 2. sans détection : Median Flow la maintient quelques images
            if i in usadas_p:
                continue
            p.perdidos += 1
            if not getattr(p, "mf_ok", False):                # si le flux ne la suit pas (l'aller et le retour ne concordent pas), elle est considérée perdue :
                p.perdidos = MAX_PERDIDOS + 1                 # maintenir une boîte immobile pendant que la caméra marche la laisse au mauvais endroit
            if self.mf and p.perdidos <= MAX_PERDIDOS:
                p.cajas[cuadro] = list(p.caja)
        self.activas = [p for i, p in enumerate(self.activas) if i in usadas_p or (self.mf and p.perdidos <= MAX_PERDIDOS)]
        for j, d in enumerate(dets):                          # 3. nouvelles pistes avec les détections sûres restantes
            if j not in usadas_d and d["conf"] >= CONF_NUEVA and not en_borde(d["caja"]):
                p = Pista(self.sig, cuadro, d["caja"], d["clase"], d["conf"], self.nc)
                self.sig += 1
                self.activas.append(p)
                self.todas.append(p)
        if self.mf:                                           # 4. Median Flow démarre sur la boîte détectée de cette image
            for p in self.activas:
                if cuadro in p.detectada:
                    p.mf = _mf_nuevo(gris, p.caja)


class Seguidor3D:
    """Association dans le MONDE, pas dans l'image : chaque détection → point 3D avec la profondeur du capteur et la pose de la tête
    (`localizar_3d.localizar`, comme dans la mission), et elle rejoint la piste dont le point moyen est à ≤ RADIO_3D (sans regarder la
    classe : la classe est décidée à la fin par le score moyen). Le pas de la caméra ne déplace pas les pièces dans le monde, il n'y a
    donc rien à prédire."""

    def __init__(self, nc, K):
        self.nc, self.K = nc, np.asarray(K)
        self.todas, self.sig = [], 0

    def actualizar(self, cuadro, zyp, dets):
        import localizar_3d as L3
        import detector as DET
        z, tc, Rc = zyp
        libres = list(self.todas)
        for d in sorted(dets, key=lambda d: -d["conf"]):
            P, _ = L3.localizar(d["caja"], z, self.K, tc, Rc, L3.medio_espesor(DET.SKUS[d["clase"]]))
            if P is None:
                continue
            mejor, dmin = None, RADIO_3D
            for p in libres:
                dd = float(np.linalg.norm(p.punto - P))
                if dd <= dmin:
                    mejor, dmin = p, dd
            if mejor is None:
                if d["conf"] < CONF_NUEVA or en_borde(d["caja"]):
                    continue
                mejor = Pista(self.sig, cuadro, d["caja"], d["clase"], d["conf"], self.nc)
                mejor.puntos = [P]
                self.sig += 1
                self.todas.append(mejor)
            else:
                mejor.anadir(cuadro, d["caja"], d["clase"], d["conf"])
                mejor.puntos.append(P)
            mejor.punto = np.mean(mejor.puntos, 0)
            libres.remove(mejor) if mejor in libres else None   # une détection par piste et par image


class SeguidorUltralytics:
    """ByteTrack ou BoT-SORT d'Ultralytics alimentés avec les mêmes détections; récupérés comme Pistas pour mesurer de la même façon."""

    def __init__(self, nc, tipo, fps):
        from ultralytics.trackers import BOTSORT, BYTETracker
        from ultralytics.utils import ROOT, YAML, IterableSimpleNamespace
        cfg = IterableSimpleNamespace(**YAML.load(ROOT / "cfg" / "trackers" / f"{tipo}.yaml"))
        self.t = (BYTETracker if tipo == "bytetrack" else BOTSORT)(cfg)   # track_buffer est en images (30 ≈ 1,8 s à 16,7 images/s)
        self.nc, self.pistas = nc, {}

    def actualizar(self, cuadro, imagen, dets):
        r = _Cajas(dets)
        salida = self.t.update(r, imagen)
        for fila in salida:                                   # x0, y0, x1, y1, id, conf, classe, index de la détection
            x0, y0, x1, y1, ident, conf, clase, idx = fila[:8]
            ident, clase, idx = int(ident), int(clase), int(idx)
            caja = [float(x0), float(y0), float(x1), float(y1)]
            p = self.pistas.get(ident)
            d = dets[idx] if 0 <= idx < len(dets) else dict(clase=clase, conf=float(conf))
            if p is None:
                self.pistas[ident] = Pista(ident, cuadro, caja, d["clase"], d["conf"], self.nc)
            else:
                p.anadir(cuadro, caja, d["clase"], d["conf"])

    @property
    def todas(self):
        return list(self.pistas.values())


class _Cajas:
    """Le minimum de `Results.boxes` dont ont besoin les suiveurs d'Ultralytics."""

    def __init__(self, dets, idx=None):
        self.xyxy = np.array([d["caja"] for d in dets], np.float32).reshape(-1, 4)
        self.conf = np.array([d["conf"] for d in dets], np.float32)
        self.cls = np.array([d["clase"] for d in dets], np.float32)
        self._idx = np.arange(len(dets)) if idx is None else idx

    @property
    def xywh(self):
        c = self.xyxy
        return np.stack([(c[:, 0] + c[:, 2]) / 2, (c[:, 1] + c[:, 3]) / 2, c[:, 2] - c[:, 0], c[:, 3] - c[:, 1]], 1)

    @property
    def data(self):
        return np.concatenate([self.xyxy, self.conf[:, None], self.cls[:, None]], 1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, m):
        o = object.__new__(_Cajas)
        o.xyxy, o.conf, o.cls, o._idx = self.xyxy[m], self.conf[m], self.cls[m], self._idx[m]
        return o


# ------------------------------------------------------------------ arbitre
def clase_final(p, regla):
    if regla == "media":
        media = np.divide(p.suma, len(p.detectada))
        return int(np.argmax(media))
    if regla == "voto":
        return int(np.argmax(p.n_clase))
    return int(p.ultima_clase)


def medir(pistas, verdad):
    pistas = [p for p in pistas if len(p.detectada) >= N_MIN]
    por_cuadro = {c["cuadro"]: c["objetos"] for c in verdad["cuadros"]}
    clase_pieza = {o["pieza"]: o["clase"] for c in verdad["cuadros"] for o in c["objetos"]}
    vistas = {}
    for c in verdad["cuadros"]:
        for o in c["objetos"]:
            vistas[o["pieza"]] = vistas.get(o["pieza"], 0) + 1
    seq = {}                                                  # pièce → [(image, id de piste)]
    votos = {p.id: {} for p in pistas}
    for cuadro, objs in por_cuadro.items():
        act = [p for p in pistas if cuadro in p.cajas]
        for i, j in emparejar([p.cajas[cuadro] for p in act], [o["caja"] for o in objs], IOU_VERDAD):
            pz = objs[j]["pieza"]
            seq.setdefault(pz, []).append((cuadro, act[i].id))
            if cuadro in act[i].detectada:                    # la pièce d'une piste est décidée avec ses images détectées
                votos[act[i].id][pz] = votos[act[i].id].get(pz, 0) + 1
    piezas = [pz for pz, n in vistas.items() if n >= N_MIN]
    dup = sum(max(len({i for _, i in seq.get(pz, [])}) - 1, 0) for pz in piezas)
    idsw = sum(sum(1 for (_, a), (_, b) in zip(s, s[1:]) if a != b) for s in (sorted(seq.get(pz, [])) for pz in piezas))
    n_det = {p.id: len(p.detectada) for p in pistas}
    asignada = {pid: max(v, key=v.get) for pid, v in votos.items() if v and max(v.values()) * 2 >= n_det[pid]}   # majorité de ses images
    falsas = len(pistas) - len(asignada)
    out = dict(piezas=len(piezas), pistas=len(pistas), pistas_falsas=falsas, ids_duplicados=dup, cambios_id=idsw)
    for regla in ("media", "voto", "ultima"):
        ok = sum(clase_final(p, regla) == clase_pieza[asignada[p.id]] for p in pistas if p.id in asignada)
        out[f"acierto_clase_{regla}"] = [ok, len(asignada)]
        cub = {asignada[p.id] for p in pistas if p.id in asignada and clase_final(p, regla) == clase_pieza[asignada[p.id]]}
        out[f"cubiertas_{regla}"] = [len(cub & set(piezas)), len(piezas)]
    return out


def detecciones(car, det):
    f = car / f"det_{det.version}.json"
    if f.exists():
        return json.loads(f.read_text())
    from PIL import Image
    out = []
    for img in sorted(car.glob("*.jpg")):
        rgb = np.asarray(Image.open(img).convert("RGB"))
        out.append([dict(clase=d.clase, conf=round(d.conf, 4), caja=[round(v, 1) for v in d.caja]) for d in det.detectar(rgb)])
    f.write_text(json.dumps(out))
    return out


def acierto_por_cuadro(dets, verdad):
    """Classe des détections isolées (conf ≥ 0,5) qui s'apparient avec une pièce de vérité : ce que déciderait une seule image."""
    ok = n = 0
    for c, ds in zip(verdad["cuadros"], dets):
        ds = [d for d in ds if d["conf"] >= 0.5]
        objs = c["objetos"]
        for i, j in emparejar([d["caja"] for d in ds], [o["caja"] for o in objs], IOU_VERDAD):
            n += 1
            ok += ds[i]["clase"] == objs[j]["clase"]
    return [ok, n]


def evaluar(pesos, carpetas):
    import cv2
    import detector as DET
    det = DET.DetectorYOLO(pesos, conf=CONF_DET)
    nc = len(DET.SKUS)
    filas = []
    for car in carpetas:
        verdad = json.loads((car / "verdad.json").read_text())
        dets = detecciones(car, det)
        fila = dict(video=car.name, cuadros=len(dets), fps=verdad["fps"], por_cuadro=acierto_por_cuadro(dets, verdad))
        for nombre in SEGUIDORES:
            t0 = time.time()
            if nombre == "mundo_3d":
                s = Seguidor3D(nc, verdad["K"])
            elif nombre.startswith("iou"):
                s = SeguidorIoU(nc, median_flow=nombre == "iou_mf")
            else:
                s = SeguidorUltralytics(nc, nombre, verdad["fps"])
            for k, ds in enumerate(dets):
                if nombre == "mundo_3d":
                    c = verdad["cuadros"][k]
                    z = cv2.imread(str(car / f"{k:04d}_z.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
                    s.actualizar(k, (z, np.array(c["cam_t"]), np.array(c["cam_R"])), ds)
                    continue
                img = cv2.imread(str(car / f"{k:04d}.jpg"))
                s.actualizar(k, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if nombre.startswith("iou") else img, ds)
            fila[nombre] = medir(s.todas, verdad) | dict(ms_por_cuadro=round(1000 * (time.time() - t0) / max(len(dets), 1), 1))
        print(json.dumps(fila, ensure_ascii=False), flush=True)
        filas.append(fila)
    total = {}
    for nombre in SEGUIDORES:
        t = {}
        for f in filas:
            for k, v in f[nombre].items():
                if isinstance(v, list):
                    t[k] = [a + b for a, b in zip(t.get(k, [0, 0]), v)]
                elif k != "ms_por_cuadro":
                    t[k] = t.get(k, 0) + v
        t["ms_por_cuadro"] = round(float(np.mean([f[nombre]["ms_por_cuadro"] for f in filas])), 1)
        total[nombre] = t
    pc = [sum(f["por_cuadro"][0] for f in filas), sum(f["por_cuadro"][1] for f in filas)]
    out = dict(fecha=time.strftime("%Y-%m-%d %H:%M"), pesos=Path(pesos).name, videos=len(filas), cuadros=sum(f["cuadros"] for f in filas),
               parametros=dict(borde=BORDE, conf_det=CONF_DET, conf_nueva=CONF_NUEVA, iou_min=IOU_MIN, max_perdidos=MAX_PERDIDOS, n_min=N_MIN,
                               iou_verdad=IOU_VERDAD, d_centro=D_CENTRO, cuello=CUELLO, cada_pasos=CADA),
               acierto_clase_cuadro_suelto=pc, total=total, por_video=filas)
    dest = AQUI / "resultados" / f"seguimiento_video_{Path(pesos).stem}{f'_borde{int(BORDE * 100)}' if BORDE > 0 else ''}.json"
    dest.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(dict(total=total, acierto_clase_cuadro_suelto=pc), indent=1, ensure_ascii=False))
    print("->", dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("accion", choices=["grabar", "evaluar"])
    ap.add_argument("--semillas", type=int, nargs="+", default=list(range(7000, 7005)))
    ap.add_argument("--procesos", type=int, default=2)
    ap.add_argument("--pesos")
    ap.add_argument("--borde", type=float, default=0.0, help="fraction de chaque bord sans nouvelles pistes (0,15 = 15 %%)")
    a = ap.parse_args()
    global BORDE
    BORDE = a.borde
    if a.accion == "grabar":
        from multiprocessing import Pool
        trabajos = [(s, l) for s in a.semillas for l in (1, -1)]
        with Pool(a.procesos) as pool:
            print(pool.map(_grabar, trabajos))
    else:
        carpetas = sorted(c for c in VIDEOS.glob("s*_*") if (c / "verdad.json").exists() and int(c.name[1:].split("_")[0]) in a.semillas)
        evaluar(a.pesos, carpetas)


if __name__ == "__main__":
    main()
