"""Trois réponses de la mission et qualité d'image : « trouvée », « absente », « impossible de voir »."""
import cv2
import numpy as np

import calidad as Q
import seguimiento as SG


def seg_con(vistas):
    s = SG.Seguidor()
    for cuadro, clase, punto in vistas:
        s.anadir(cuadro, clase, punto, 0.9)
    return s


def test_encontrada():
    s = seg_con([(k, 3, (1.0, 0.5, 0.8)) for k in range(3)])
    assert SG.decidir(s, 3, {"e0izq": 9})[0] == "encontrada"


def test_no_esta_solo_si_todo_se_vio():
    s = seg_con([(0, 3, (1.0, 0.5, 0.8))])                       # une vue isolée : du bruit, pas un doute
    assert SG.decidir(s, 3, {"e0izq": 9, "e0der": 9})[0] == "no está"


def test_zona_ciega_es_no_se_pudo_ver():
    r, _, motivo = SG.decidir(seg_con([]), 3, {"e0izq": 9, "e1der": 0})
    assert r == "no se pudo ver" and "e1der" in motivo


def test_candidata_sin_confirmar_es_no_se_pudo_ver():
    s = seg_con([(0, 3, (1.0, 0.5, 0.8)), (1, 3, (1.01, 0.5, 0.8))])  # 2 images : ni confirmée ni écartée
    r, _, motivo = SG.decidir(s, 3, {"e0izq": 9})
    assert r == "no se pudo ver" and "candidata" in motivo


def test_otra_clase_no_cuenta():
    s = seg_con([(k, 5, (1.0, 0.5, 0.8)) for k in range(2)])
    assert SG.decidir(s, 3, {"e0izq": 9})[0] == "no está"


def escena():
    r = np.random.default_rng(0)
    img = np.clip(r.normal(120, 30, (400, 640, 3)), 0, 255).astype(np.uint8)
    for k in range(12):
        cv2.rectangle(img, (40 + 50 * k, 100), (70 + 50 * k, 300), (200, 60, 30), -1)
    return img


def test_calidad_normal_apta():
    assert Q.motivo(Q.medir(escena())) is None


def test_calidad_rechaza_degradadas():
    im = escena()
    assert Q.motivo(Q.medir((im * 0.08).astype(np.uint8))) == "oscura"
    assert Q.motivo(Q.medir(np.clip(im.astype(int) * 4, 0, 255).astype(np.uint8))) == "quemada"
    plano = cv2.GaussianBlur(np.full_like(im, 120) + (im // 8), (0, 0), 6)
    assert Q.motivo(Q.medir(plano)) == "movida"


def test_vigia_avisa_de_deriva():
    v = Q.Vigia({"brillo": (120.0, 15.0)}, n=50)
    for _ in range(50):
        v.anadir(dict(brillo=120.0))
    assert v.alertas() == []
    for _ in range(50):
        v.anadir(dict(brillo=80.0))
    assert v.alertas() and v.alertas()[0]["medida"] == "brillo"
