"""Tests rapides du simulateur d'ultrasons et de la règle BX7-UT-1 (projet 23). Sans MuJoCo : python -m pytest pruebas -q"""
import numpy as np

import soldadura as S
import ultrasonido as U


def test_acoplamiento():
    assert U.acoplamiento(0.0, 0.0) == 0.0
    assert U.acoplamiento(13.5, 0.0) == 1.0
    assert 0.3 < U.acoplamiento(13.5, 3.0) < 0.4          # 3° d'inclinaison : on perd plus de la moitié
    assert U.acoplamiento(13.5, 0.0, acoplante=False) == 0.0


def test_probeta_reproducible():
    a, b = S.Soldadura(7, union="tope"), S.Soldadura(7, union="tope")
    assert a.T == b.T and a.defectos == b.defectos


def test_sin_acoplar_es_no_concluyente():
    w = S.Soldadura(1000, union="tope", solo_internos=True)
    r = U.inspeccionar(w, np.random.default_rng(0), c=0.0)
    assert r["veredicto"] == "no concluyente"


def test_buenas_se_aceptan():
    """Aucune éprouvette sans défaut rejetable ne sort « non conforme » avec la sonde idéale (semences d'évaluation, 1000+)."""
    n = 0
    for s in range(1000, 1030):
        w = S.Soldadura(s, union="tope", solo_internos=True)
        if w.juzgar()["veredicto"] == "apta":
            n += 1
            assert U.inspeccionar(w, np.random.default_rng(s))["veredicto"] == "apta", s
    assert n >= 5


def test_falta_de_penetracion_grande_se_rechaza():
    for s in range(1000, 1200):
        w = S.Soldadura(s, union="tope", solo_internos=True)
        if any(d["tipo"] == "falta_penetracion" and d["alto"] >= 1.0 and d["y1"] - d["y0"] >= 15 for d in w.defectos):
            assert U.inspeccionar(w, np.random.default_rng(s))["veredicto"] == "no apta", s
            return
    raise AssertionError("ninguna probeta con falta de penetración grande en 200 semillas")
