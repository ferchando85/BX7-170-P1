"""Le service avec le faux détecteur (sans poids ni GPU) : /salud, /detectar, /buscar, /metricas et les erreurs."""
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from servicio import app as APP

K = [[600.0, 0, 320], [0, 600.0, 200], [0, 0, 1]]


@pytest.fixture()
def cliente(monkeypatch):
    monkeypatch.delenv("P22_PESOS", raising=False)
    APP.ESTADO["detector"] = None
    monkeypatch.delenv("P22_PESOS_SOMBRA", raising=False)
    monkeypatch.delenv("P22_REVISION", raising=False)
    APP.ESTADO.update(metricas=APP.Metricas(), sombra=None, cola=None)
    return TestClient(APP.app)


def png(rgb):
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, format="PNG")
    return b.getvalue()


def escena():
    rgb = np.random.default_rng(0).integers(60, 120, (400, 640, 3)).astype(np.uint8)   # texture : un fond uni serait « flou »
    rgb[180:220, 300:340] = (255, 0, 0)                    # le faux détecteur voit ceci comme la classe 0 (rodamiento_608)
    z = np.full((400, 640), 1.2, np.float32)
    z[180:220, 300:340] = 1.0
    return rgb, z


def test_salud(cliente):
    r = cliente.get("/salud").json()
    assert r["ok"] and r["falso"] and len(r["clases"]) == 10


def test_detectar(cliente):
    rgb, _ = escena()
    r = cliente.post("/detectar", files={"imagen": ("a.png", png(rgb), "image/png")}).json()
    assert r["modelo"] == "falso-1" and len(r["detecciones"]) == 1
    d = r["detecciones"][0]
    assert d["sku"] == "rodamiento_608" and d["caja"] == [300.0, 180.0, 340.0, 220.0]


def test_buscar_encuentra_y_localiza(cliente):
    rgb, z = escena()
    b = io.BytesIO()
    np.save(b, z)
    cam = json.dumps({"K": K, "t": [0, 0, 0], "R": np.eye(3).tolist()})
    r = cliente.post("/buscar?pieza=rodamiento_608", files={"imagen": ("a.png", png(rgb), "image/png"),
                                                            "profundidad": ("z.npy", b.getvalue(), "application/octet-stream")},
                     data={"camara": cam}).json()
    assert r["encontrada"]
    assert abs(r["punto"][2] - (1.0 + 0.0035)) < 1e-3       # surface à 1,0 m + demi-épaisseur du 608 (7 mm / 2)


def test_buscar_otra_pieza_no_esta(cliente):
    rgb, z = escena()
    b = io.BytesIO()
    np.save(b, z)
    cam = json.dumps({"K": K, "t": [0, 0, 0], "R": np.eye(3).tolist()})
    r = cliente.post("/buscar?pieza=tuerca_m8", files={"imagen": ("a.png", png(rgb), "image/png"),
                                                       "profundidad": ("z.npy", b.getvalue(), "application/octet-stream")},
                     data={"camara": cam}).json()
    assert r["encontrada"] is False and r["motivo"] == "sin detección de esa clase"


def test_errores(cliente):
    rgb, z = escena()
    b = io.BytesIO()
    np.save(b, z[:100])
    cam = json.dumps({"K": K, "t": [0, 0, 0], "R": np.eye(3).tolist()})
    f = {"imagen": ("a.png", png(rgb), "image/png"), "profundidad": ("z.npy", b.getvalue(), "application/octet-stream")}
    assert cliente.post("/buscar?pieza=no_existe", files=f, data={"camara": cam}).status_code == 404
    assert cliente.post("/buscar?pieza=tuerca_m8", files=f, data={"camara": cam}).status_code == 400
    assert cliente.post("/detectar", files={"imagen": ("a.png", b"no es una imagen", "image/png")}).status_code == 400


def test_metricas(cliente):
    rgb, _ = escena()
    cliente.post("/detectar", files={"imagen": ("a.png", png(rgb), "image/png")})
    cliente.post("/detectar", files={"imagen": ("a.png", png(np.zeros((40, 60, 3), np.uint8)), "image/png")})
    t = cliente.get("/metricas").text
    assert "p22_latencia_ms_count 2" in t
    assert "p22_cuadros_sin_deteccion_total 1" in t
    assert 'p22_confianza_media{pieza="rodamiento_608"} 0.9000' in t
    assert 'p22_modelo_info{version="falso-1"} 1' in t


def test_calidad_revision_y_deriva(cliente, tmp_path, monkeypatch):
    import calidad as Q
    monkeypatch.setenv("P22_REVISION", str(tmp_path / "revision"))
    M = APP.ESTADO["metricas"]
    assert M.vigia is not None                                         # référence des vidéos de l'allée
    M.vigia = Q.Vigia(M.vigia.ref, n=3)
    rgb, _ = escena()
    r = cliente.post("/detectar", files={"imagen": ("a.png", png(rgb), "image/png")}).json()
    assert r["apta"] and r["revision"] == []                           # nette, une détection sûre : ne va pas en révision
    oscura = (rgb * 0.05).astype(np.uint8)
    for _ in range(3):
        r = cliente.post("/detectar", files={"imagen": ("a.png", png(oscura), "image/png")}).json()
    assert not r["apta"] and r["calidad"] == "oscura" and r["revision"][0].startswith("no apta")
    assert len(list((tmp_path / "revision").glob("*.jpg"))) == 3      # les trois sombres, dans la file
    al = cliente.get("/deriva").json()["alertas"]
    assert any(a["medida"] == "brillo" for a in al)                    # trois images dans le noir : dérive de luminosité
    t = cliente.get("/metricas").text
    assert 'p22_cuadros_no_aptos_total{motivo="oscura"} 3' in t
    assert 'p22_deriva_alerta{medida="brillo"} 1' in t
    assert 'p22_revision_total{motivo="no apta"} 3' in t


def test_sombra(cliente):
    import detector as DET
    APP.ESTADO["sombra"] = DET.DetectorFalso(fijas=[])                 # un candidat qui ne voit rien
    rgb, _ = escena()
    cliente.post("/detectar", files={"imagen": ("a.png", png(rgb), "image/png")})
    t = cliente.get("/metricas").text
    assert 'p22_sombra_total{resultado="solo_servicio"} 1' in t and 'p22_sombra_total{resultado="coinciden"} 0' in t


def test_vista_operador(cliente):
    man = {"estanterias": [{"id": 0, "lado": 1, "x": [0.0, 1.0], "baldas": [0.1, 0.6, 1.0]},
                           {"id": 1, "lado": -1, "x": [0.0, 1.0], "baldas": [0.1, 0.6, 1.0]}],
           "cajas": [{"id": 0, "estanteria": 0, "balda": 1, "centro": [0.3, 0.8, 0.6], "tam": [0.3, 0.3, 0.08]},
                     {"id": 1, "estanteria": 1, "balda": 1, "centro": [0.7, -0.8, 0.6], "tam": [0.3, 0.3, 0.08]}]}
    import vista_operador as VO
    assert VO.caja_de([0.71, -0.8, 0.63], man)[0]["id"] == 1
    assert VO.zonas(man) == {"e0izq": [0], "e0der": [1]}
    r = cliente.post("/vista", json={"almacen": man, "resultado": {"sku": "tuerca_m8", "respuesta": "encontrada",
                                                                   "punto": [0.71, -0.8, 0.63], "confianza": 0.8, "cuadros_pista": 3}})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    im = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
    assert ((np.abs(im.astype(int) - (40, 160, 70)).sum(-1)) < 10).sum() > 500       # en-tête et bac en vert
    r = cliente.post("/vista", json={"almacen": man, "resultado": {"sku": "tuerca_m8", "respuesta": "no se pudo ver",
                                                                   "aptos_por_zona": {"e0izq": 0, "e0der": 9}}})
    im = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
    assert ((np.abs(im.astype(int) - (235, 140, 30)).sum(-1)) < 10).sum() > 500      # orange : l'étagère aveugle
    assert cliente.post("/vista", json={"almacen": {}, "resultado": {}}).status_code == 400
