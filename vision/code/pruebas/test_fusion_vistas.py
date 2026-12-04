import json

import fusion_vistas as F

A = dict(id="cab", respuesta="encontrada", punto=[1.0, 0.5, 0.8], conf=0.9, zona="e0izq", zonas_aptas=["e0izq"])


def test_dos_vistas_coinciden():
    b = dict(A, id="mano", punto=[1.03, 0.5, 0.8], conf=0.6)
    r = F.fusionar([A, b])
    assert r["estado"] == "encontrada" and len(r["vistas_a_favor"]) == 2 and r["motivo"] is None


def test_otra_vista_miro_y_no_la_vio_bloquea(tmp_path):
    b = dict(id="mano", respuesta="no está", zonas_aptas=["e0izq", "e1izq"])
    r = F.fusionar([A, b])
    assert r["estado"] == "bloqueado" and "mano" in r["motivo"]
    f = tmp_path / "discrepancias.jsonl"
    assert F.registrar("reten", [A, b], r, f)
    assert json.loads(f.read_text())["pieza"] == "reten"


def test_otra_vista_no_miro_esa_zona():
    b = dict(id="mano", respuesta="no está", zonas_aptas=["e1izq"])
    r = F.fusionar([A, b])
    assert r["estado"] == "encontrada" and r["motivo"] == "una sola vista de respaldo"


def test_sitios_distintos_bloquea():
    b = dict(A, id="mano", punto=[2.0, 0.5, 0.8])
    assert F.fusionar([A, b])["estado"] == "bloqueado"


def test_nadie_la_ve():
    v = [dict(id="cab", respuesta="no está", zonas_aptas=["e0izq"]), dict(id="mano", respuesta="no se pudo ver", zonas_aptas=[])]
    assert F.fusionar(v, zonas_todas=["e0izq"])["estado"] == "no está"
    assert F.fusionar(v, zonas_todas=["e0izq", "e0der"])["estado"] == "no se pudo ver"


def test_clase_por_vistas():
    from fusion_vistas import clase_por_vistas as C
    a, b, nada = dict(clase=3, conf=0.9), dict(clase=7, conf=0.4), dict(clase=None, conf=0.0)
    assert C([a, dict(clase=3, conf=0.5)], "acuerdo") == (3, "decidida")
    assert C([a, nada], "acuerdo") == (None, "bloqueado")                  # l'autre vue masquée : la règle d'accord ne décide pas
    assert C([a, nada], "segura") == (3, "decidida")                       # une vue sûre décide même si l'autre a un reflet
    assert C([dict(clase=3, conf=0.6), nada], "segura") == (None, "bloqueado")
    assert C([a, b], "votacion") == (3, "decidida")
    assert C([a, dict(clase=7, conf=0.8)], "segura") == (None, "bloqueado")  # deux vues sûres en désaccord
    assert C([nada, nada], "votacion") == (None, "bloqueado")
