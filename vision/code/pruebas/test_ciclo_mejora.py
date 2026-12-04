"""Cycle d'amélioration : ce qui va en révision, la barrière de promotion (et que « non comparable » soit un non), le registre et le mode fantôme."""
import ciclo_mejora as CM

A = (0, 0, 10, 10)


def test_motivos_revision():
    assert CM.motivos_revision([(0, 0.9, A)]) == []
    assert CM.motivos_revision([(0, 0.4, A)]) == ["dudosa"]
    assert CM.motivos_revision([(0, 0.9, A), (3, 0.8, (1, 1, 10, 10))]) == ["conflicto"]
    assert CM.motivos_revision([(0, 0.9, A), (0, 0.8, (1, 1, 10, 10))]) == []          # même classe deux fois : ce n'est pas un conflit
    assert CM.motivos_revision([], "oscura") == ["no apta: oscura"]


def _ficha(m, clases, ok, ms, imgsz=1280):
    return dict(h1=dict(datos="d.yaml", particion="val", imgsz=imgsz, map50_95=m, por_clase=clases),
                h5=dict(casos=10, ok=ok), h6_cpu=dict(imgsz=1280, hilos=4, cpu="x86_64", mediana_ms=ms))


def test_puerta():
    act = _ficha(0.40, {"a": 0.5, "b": 0.3}, 9, 100)
    assert CM.puerta(act, _ficha(0.45, {"a": 0.55, "b": 0.35}, 9, 105))[0]
    ok, r = CM.puerta(act, _ficha(0.45, {"a": 0.65, "b": 0.25}, 9, 100))                # amélioration moyenne, mais « b » baisse de 0,05
    assert not ok and any("clases que caen" in x for x in r)
    assert not CM.puerta(act, _ficha(0.45, {"a": 0.55, "b": 0.35}, 8, 100))[0]          # H5 pire
    assert not CM.puerta(act, _ficha(0.45, {"a": 0.55, "b": 0.35}, 9, 130))[0]          # 30 % plus lent
    ok, r = CM.puerta(act, _ficha(0.60, {"a": 0.7, "b": 0.5}, 10, 50, imgsz=640))      # meilleur partout, mais mesuré à une autre taille
    assert not ok and any("no comparable" in x for x in r)
    assert not CM.puerta(act, {})[0]


def test_registro_retira_al_anterior(tmp_path):
    R = CM.Registro(tmp_path / "r.json")
    R.registrar("v1", "v1.pt", {}, "servicio")
    R.registrar("v2", "v2.pt", {})
    R.estado("v2", "servicio", "prueba")
    R.guardar()
    R2 = CM.Registro(tmp_path / "r.json")
    assert R2.en_servicio() == "v2" and R2.d["modelos"]["v1"]["estado"] == "retirado"
    assert [h["accion"] for h in R2.d["historia"]] == ["registrar", "registrar", "retirar", "servicio"]


def test_acuerdo_sombra():
    c = CM.acuerdo_sombra([(0, 0.9, A), (1, 0.9, (50, 50, 60, 60)), (2, 0.9, (100, 100, 110, 110))],
                          [(0, 0.8, (0, 0, 10, 11)), (4, 0.8, (50, 50, 60, 60)), (5, 0.7, (200, 200, 210, 210))])
    assert c == dict(coinciden=1, clase_distinta=1, solo_servicio=1, solo_candidato=1)


def test_cola_muestra_al_azar(tmp_path):
    import numpy as np
    c = CM.ColaRevision(tmp_path / "c", azar=0.5, semilla=0)
    img = np.zeros((20, 20, 3), np.uint8)
    m = [c.quizas(img, [(0, 0.9, A)], "v") for _ in range(200)]
    n = sum(x == ["azar"] for x in m)
    assert 70 < n < 130 and len(list((tmp_path / "c").glob("*.jpg"))) == n
    assert CM.ColaRevision(tmp_path / "d", azar=0).quizas(img, [(0, 0.9, A)], "v") == []
