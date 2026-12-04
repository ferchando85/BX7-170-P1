"""Règle de décision : 3 images, confiance ≥ 0,5, 5 cm."""
import seguimiento as SG


def test_confirma_con_tres_cuadros():
    s = SG.Seguidor()
    for k in range(2):
        s.anadir(k, 3, [1.0, 0.8, 1.0 + 0.01 * k], 0.9)
    assert s.mejor(3) is None
    s.anadir(2, 3, [1.01, 0.8, 1.0], 0.7)
    p = s.mejor(3)
    assert p is not None and len(p.cuadros) == 3
    assert abs(p.punto[0] - 1.0) < 0.01


def test_el_mismo_cuadro_no_cuenta_dos_veces():
    s = SG.Seguidor()
    for _ in range(5):
        s.anadir(0, 1, [0, 0, 0], 0.9)
    assert s.mejor(1) is None


def test_confianza_baja_no_cuenta():
    s = SG.Seguidor()
    for k in range(5):
        s.anadir(k, 1, [0, 0, 0], 0.3)
    assert s.mejor(1) is None and not s.pistas


def test_lejos_son_dos_pistas_y_clases_aparte():
    s = SG.Seguidor()
    for k in range(3):
        s.anadir(k, 1, [0, 0, 0], 0.9)
        s.anadir(k, 1, [0.2, 0, 0], 0.9)
        s.anadir(k, 2, [0, 0, 0], 0.9)
    assert len(s.confirmadas(1)) == 2 and len(s.confirmadas(2)) == 1
