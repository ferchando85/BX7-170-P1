"""Service du détecteur pour le robot (FastAPI). Sur le Jetson, il tourne dans un conteneur (Dockerfile.l4t, TensorRT); le reste du robot
lui parle en HTTP local. Ainsi, le modèle change de version sans toucher à la commande.

  POST /detectar               image (jpg/png)                           → boîtes, classe, confiance, version du modèle, ms
  POST /buscar?pieza=<sku>     image + profondeur (.npy en m, ou png 16 bits en mm) + intrinsèques et pose de la caméra (JSON)
                                                                        → trouvée ou non, point 3D, confiance
  GET  /salud                  modèle chargé et version
  GET  /metricas               format Prometheus : latence, confiance moyenne par classe, images sans détection, requêtes; qualité
                               d'image (moyenne mobile de netteté, luminosité, zones sombres, zones brûlées), images inaptes, alertes de
                               dérive par rapport à la référence (calidad.Vigia), images envoyées en révision et accord avec le modèle fantôme
 POST /vista                  JSON {almacen : manifeste, resultado : réponse de la mission} → PNG avec l'étagère et le bac mis en évidence
                               (ou les étagères impossibles à voir) : l'écran de l'opérateur (vista_operador.py)
  GET  /deriva                 alertes de dérive en JSON (mesure, valeur actuelle, référence)

Variables : P22_PESOS (chemin du .pt/.onnx/.engine; sans elle, faux détecteur pour les tests), P22_IMGSZ (1280), P22_CONF (0.25),
P22_DISPOSITIVO (cpu | 0), P22_PESOS_SOMBRA (candidat qui voit la même chose sans commander : ciclo_mejora.py), P22_REVISION (dossier
de la file de révision; sans elle, rien n'est enregistré), P22_REF_CALIDAD (référence de la dérive; par défaut resultados/calidad_referencia.json).
Utilisation : uvicorn servicio.app:app --host 0.0.0.0 --port 8022   (depuis le dossier de la vision)
"""
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse, Response
from PIL import Image

AQUI = Path(__file__).resolve().parent.parent
if str(AQUI) not in sys.path:
    sys.path.insert(0, str(AQUI))
import calidad as Q  # noqa: E402
import ciclo_mejora as CM  # noqa: E402
import detector as DET  # noqa: E402
import localizar_3d as L3  # noqa: E402
import vista_operador as VO  # noqa: E402

app = FastAPI(title="BX7 · visión de piezas", version="0.1")
CUBOS_MS = (10, 25, 50, 100, 250, 500, 1000, 2500)


class Metricas:
    def __init__(self):
        self.lat = np.zeros(len(CUBOS_MS) + 1, int)
        self.lat_suma, self.n = 0.0, 0
        self.vacios = 0
        self.conf_suma = np.zeros(len(DET.SKUS))
        self.conf_n = np.zeros(len(DET.SKUS), int)
        self.peticiones = {}
        ref = Path(os.environ.get("P22_REF_CALIDAD", AQUI / "resultados" / "calidad_referencia.json"))
        self.vigia = Q.Vigia(Q.cargar_referencia(ref)) if ref.exists() else None
        self.calidad_ultima = {}
        self.no_aptos = {}
        self.revision = {}
        self.sombra = dict(coinciden=0, clase_distinta=0, solo_servicio=0, solo_candidato=0)

    def registrar_calidad(self, m, mot):
        self.calidad_ultima = m
        if mot:
            self.no_aptos[mot] = self.no_aptos.get(mot, 0) + 1
        if self.vigia is not None:
            self.vigia.anadir(m)

    def registrar_revision(self, motivos):
        for x in motivos:
            k = x.split(":")[0]
            self.revision[k] = self.revision.get(k, 0) + 1

    def alertas(self):
        return self.vigia.alertas() if self.vigia is not None else []

    def registrar(self, ruta, ms, dets):
        self.peticiones[ruta] = self.peticiones.get(ruta, 0) + 1
        self.n += 1
        self.lat_suma += ms
        self.lat[np.searchsorted(CUBOS_MS, ms)] += 1
        if not dets:
            self.vacios += 1
        for d in dets:
            self.conf_suma[d.clase] += d.conf
            self.conf_n[d.clase] += 1

    def texto(self, version):
        L = ["# HELP p22_latencia_ms Latencia de detección (ms)", "# TYPE p22_latencia_ms histogram"]
        acum = np.cumsum(self.lat)
        for c, v in zip(CUBOS_MS, acum):
            L.append(f'p22_latencia_ms_bucket{{le="{c}"}} {v}')
        L += [f'p22_latencia_ms_bucket{{le="+Inf"}} {acum[-1]}', f"p22_latencia_ms_sum {self.lat_suma:.3f}", f"p22_latencia_ms_count {self.n}",
              "# HELP p22_confianza_media Confianza media por clase (una caída avisa de deriva: luz, cámara sucia, pieza nueva)",
              "# TYPE p22_confianza_media gauge"]
        for i, s in enumerate(DET.SKUS):
            if self.conf_n[i]:
                L.append(f'p22_confianza_media{{pieza="{s}"}} {self.conf_suma[i] / self.conf_n[i]:.4f}')
        L += ["# TYPE p22_detecciones_total counter"] + [f'p22_detecciones_total{{pieza="{s}"}} {self.conf_n[i]}'
                                                         for i, s in enumerate(DET.SKUS)]
        L += ["# TYPE p22_cuadros_sin_deteccion_total counter", f"p22_cuadros_sin_deteccion_total {self.vacios}",
              "# TYPE p22_peticiones_total counter"] + [f'p22_peticiones_total{{ruta="{r}"}} {n}' for r, n in self.peticiones.items()]
        if self.vigia is not None and self.vigia.hist:
            L.append("# HELP p22_calidad_media Media móvil de la calidad de imagen (calidad.py) en los últimos cuadros")
            L.append("# TYPE p22_calidad_media gauge")
            for k in self.vigia.ref:
                L.append(f'p22_calidad_media{{medida="{k}"}} {np.mean([h[k] for h in self.vigia.hist]):.4f}')
        L += ["# TYPE p22_cuadros_no_aptos_total counter"] + [f'p22_cuadros_no_aptos_total{{motivo="{k}"}} {n}' for k, n in self.no_aptos.items()]
        al = self.alertas()
        L += ["# HELP p22_deriva_alerta 1 si la media móvil de esa medida se aleja de la referencia (cámara sucia, luz distinta)",
              "# TYPE p22_deriva_alerta gauge"] + [f'p22_deriva_alerta{{medida="{k}"}} {int(any(a["medida"] == k for a in al))}'
                                                   for k in (self.vigia.ref if self.vigia is not None else {})]
        L += ["# TYPE p22_revision_total counter"] + [f'p22_revision_total{{motivo="{k}"}} {n}' for k, n in self.revision.items()]
        L += ["# TYPE p22_sombra_total counter"] + [f'p22_sombra_total{{resultado="{k}"}} {n}' for k, n in self.sombra.items()]
        L += ["# TYPE p22_modelo_info gauge", f'p22_modelo_info{{version="{version}"}} 1']
        return "\n".join(L) + "\n"


def cargar_detector():
    p = os.environ.get("P22_PESOS")
    if not p:
        return DET.DetectorFalso()
    return DET.DetectorYOLO(p, imgsz=int(os.environ.get("P22_IMGSZ", 1280)), conf=float(os.environ.get("P22_CONF", 0.25)),
                            dispositivo=os.environ.get("P22_DISPOSITIVO", "cpu"))


ESTADO = {"detector": None, "metricas": Metricas(), "sombra": None, "cola": None}


def sombra():
    p = os.environ.get("P22_PESOS_SOMBRA")
    if p and ESTADO["sombra"] is None:
        ESTADO["sombra"] = DET.DetectorYOLO(p, imgsz=int(os.environ.get("P22_IMGSZ", 1280)), conf=float(os.environ.get("P22_CONF", 0.25)),
                                            dispositivo=os.environ.get("P22_DISPOSITIVO", "cpu"))
    return ESTADO["sombra"]


def cola():
    p = os.environ.get("P22_REVISION")
    if p and ESTADO["cola"] is None:
        ESTADO["cola"] = CM.ColaRevision(p)
    return ESTADO["cola"]


def _tuplas(dets):
    return [(d.clase, d.conf, tuple(d.caja)) for d in dets]


def vigilar(rgb, dets):
    """Après chaque détection : qualité et dérive, file de révision, modèle fantôme. Renvoie (motif de qualité, motifs de révision)."""
    M = ESTADO["metricas"]
    m = Q.medir(rgb)
    mot = Q.motivo(m)
    M.registrar_calidad(m, mot)
    t = _tuplas(dets)
    rev = CM.motivos_revision(t, mot)
    M.registrar_revision(rev)
    if rev and cola() is not None:
        cola().quizas(rgb, t, detector().version, mot)
    if sombra() is not None:
        for k, v in CM.acuerdo_sombra(t, _tuplas(sombra().detectar(rgb))).items():
            M.sombra[k] += v
    return mot, rev


def detector():
    if ESTADO["detector"] is None:
        ESTADO["detector"] = cargar_detector()
    return ESTADO["detector"]


def leer_imagen(datos):
    try:
        return np.asarray(Image.open(io.BytesIO(datos)).convert("RGB"))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"imagen ilegible: {e}") from e


def leer_profundidad(datos, nombre):
    if nombre.endswith(".npy"):
        z = np.load(io.BytesIO(datos)).astype(np.float32)
    else:
        z = np.asarray(Image.open(io.BytesIO(datos))).astype(np.float32) / 1000.0     # png 16 bits en mm (ce que donne l'Orbbec)
    if z.ndim != 2:
        raise HTTPException(400, "la profundidad tiene que ser 2D")
    return z


@app.get("/salud")
def salud():
    d = detector()
    return {"ok": True, "modelo": d.version, "falso": isinstance(d, DET.DetectorFalso), "clases": DET.SKUS}


@app.get("/metricas", response_class=PlainTextResponse)
def metricas():
    return ESTADO["metricas"].texto(detector().version)


@app.post("/vista")
def vista(cuerpo: dict):
    try:
        im = VO.dibujar(cuerpo["almacen"], cuerpo["resultado"])
    except (KeyError, TypeError, ValueError) as e:
        raise HTTPException(400, f"vista: falta o sobra algo en almacen/resultado ({e})") from e
    b = io.BytesIO()
    im.save(b, format="PNG")
    return Response(b.getvalue(), media_type="image/png")


@app.get("/deriva")
def deriva():
    v = ESTADO["metricas"].vigia
    return {"referencia": v is not None, "cuadros": len(v.hist) if v else 0, "ventana": v.n if v else 0,
            "alertas": ESTADO["metricas"].alertas()}


@app.post("/detectar")
async def detectar(imagen: UploadFile = File(...)):
    rgb = leer_imagen(await imagen.read())
    t0 = time.perf_counter()
    dets = detector().detectar(rgb)
    ms = (time.perf_counter() - t0) * 1000
    ESTADO["metricas"].registrar("detectar", ms, dets)
    mot, rev = vigilar(rgb, dets)
    return {"modelo": detector().version, "ms": round(ms, 2), "ancho": rgb.shape[1], "alto": rgb.shape[0],
            "apta": mot is None, "calidad": mot, "revision": rev, "detecciones": [d.dict() for d in dets]}


@app.post("/buscar")
async def buscar(pieza: str = Query(...), imagen: UploadFile = File(...), profundidad: UploadFile = File(...),
                 camara: str = Form(..., description='{"K": [[fx,0,cx],[0,fy,cy],[0,0,1]], "t": [x,y,z], "R": 3×3 caméra→monde (OpenCV)}'),
                 conf_min: float = Query(0.5)):
    if pieza not in DET.SKUS:
        raise HTTPException(404, f"pieza desconocida: {pieza}; catálogo: {DET.SKUS}")
    rgb = leer_imagen(await imagen.read())
    z = leer_profundidad(await profundidad.read(), profundidad.filename or "")
    if z.shape != rgb.shape[:2]:
        raise HTTPException(400, f"profundidad {z.shape} y color {rgb.shape[:2]} no están alineadas")
    try:
        c = json.loads(camara)
        K, t, R = np.array(c["K"], float), np.array(c["t"], float), np.array(c["R"], float)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"camara mal formada: {e}") from e
    t0 = time.perf_counter()
    dets = detector().detectar(rgb)
    ms = (time.perf_counter() - t0) * 1000
    ESTADO["metricas"].registrar("buscar", ms, dets)
    mot, _ = vigilar(rgb, dets)
    clase = DET.SKUS.index(pieza)
    cand = sorted([d for d in dets if d.clase == clase and d.conf >= conf_min], key=lambda d: -d.conf)
    for d in cand:
        p, info = L3.localizar(d.caja, z, K, t, R, L3.medio_espesor(pieza))
        if p is not None:
            return {"encontrada": True, "pieza": pieza, "punto": [round(float(v), 4) for v in p], "confianza": round(d.conf, 4),
                    "caja": d.dict()["caja"], "modelo": detector().version, "ms": round(ms, 2), "otras": len(cand) - 1}
    return {"encontrada": False, "pieza": pieza, "modelo": detector().version, "ms": round(ms, 2),
            "apta": mot is None,
            "motivo": (f"imagen no apta ({mot}): no sirve para decir que no está" if mot else
                       "sin detección de esa clase" if not cand else "sin profundidad válida en la caja")}
