"""localizar_3d avec des cas synthétiques : plan de fond et pièce devant."""
import numpy as np

import localizar_3d as L3

K = np.array([[600.0, 0, 320], [0, 600.0, 200], [0, 0, 1]])


def test_pieza_delante_del_fondo():
    z = np.full((400, 640), 1.20, np.float32)              # fond du bac à 1,2 m
    z[180:220, 300:340] = 1.00                             # la pièce, 20 cm devant, au centre
    t, R = np.zeros(3), np.eye(3)
    caja = (290, 170, 350, 230)                            # boîte un peu plus grande que la pièce : le fond y entre
    p, info = L3.localizar(caja, z, K, t, R)
    assert abs(info["z"] - 1.00) < 1e-6
    assert np.allclose(p, [0, 0, 1.0], atol=1e-6)


def test_pose_de_la_camara_y_medio_espesor():
    z = np.full((400, 640), 0.8, np.float32)
    R = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])    # caméra tournée vers +x du monde, et y de l'image vers −z
    t = np.array([1.0, 2.0, 1.5])
    p, _ = L3.localizar((310, 190, 330, 210), z, K, t, R, medio=0.01)
    assert np.allclose(p, [1.0 + 0.81, 2.0, 1.5], atol=1e-6)


def test_sin_profundidad():
    z = np.zeros((400, 640), np.float32)
    p, info = L3.localizar((0, 0, 50, 50), z, K, np.zeros(3), np.eye(3))
    assert p is None and info["validos"] == 0
