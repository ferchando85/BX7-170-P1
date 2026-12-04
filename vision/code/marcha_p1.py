"""La marche du P1 pour ce projet : la politique A de terrain (bras actifs), celle qu'utilise `modelos/08-BX7-170-P1/sim/c_terreno.py`
pour marcher sans charge, avec son démarrage et son contrôle de cap (`control_rl.MarchaRL`, tel quel).

`Marcha(xml)` charge un MJCF qui contient le P1 (p. ex. celui de `almacen.py`) et fournit `paso(vx, psi)` à 50 Hz.
`grabar()` enregistre de vraies postures de marche (qpos toutes les 0,1 s, relatives au bassin) pour que le jeu de données place le robot
dans de vraies postures de marche : bras, balancement du bassin et hauteur de la tête (→ `cache/posturas_marcha.npz`).

Utilisation : python marcha_p1.py  (enregistre 40 s à 0,3–0,6 m/s avec des changements de cap)
"""
import math
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
P1_SIM = RAIZ / "modelos" / "08-BX7-170-P1" / "sim"
if str(P1_SIM) not in sys.path:
    sys.path.insert(0, str(P1_SIM))

import c_terreno as CT  # noqa: E402
import validar_p1 as V  # noqa: E402

ONNX, TAREA = CT.A_T


class Marcha:
    def __init__(self, xml, vx=0.0):
        self.VP = V.preparar()
        import control_rl as CR
        self.CR = CR
        disp = V.disposicion(str(ONNX), TAREA)
        self.corr = self.VP.Corredor(Path(xml), self.VP.Politica(None, disp["accion"]["dim"]), disp, vx=vx)
        self.m, self.d = self.corr.m, self.corr.d
        self.c = CR.MarchaRL(self.m, self.d, None, disp, politica=self.VP.Politica(str(ONNX), disp["accion"]["dim"]))
        self.c.orden(vx, 0.0, psi=0.0)
        self.pelvis = self.c.pelvis
        self.dt = self.VP.DT_POLITICA

    def paso(self, vx, psi, vy=0.0, wz=None):
        """psi = cap visé (boucle PI de control_rl); avec wz, rotation à vitesse fixe (psi est ignoré)."""
        self.c.orden(vx, vy, psi=None if wz is not None else psi, wz=wz)
        self.c.paso_control()
        self.c.avanzar()
        return self.c.t_total

    def rumbo(self):
        return self.c.rumbo()

    def caido(self):
        return self.c.caido()


def grabar(seg=40.0):
    M = Marcha(P1_SIM / "p1_casa.xml")
    m, d = M.m, M.d
    j = m.joint("root").qposadr[0]
    Q, t_sig = [], 2.0
    rng = np.random.default_rng(0)
    vx, psi = 0.4, 0.0
    k = 0
    while True:
        t = M.paso(vx, psi)
        k += 1
        if k % int(2.0 / M.dt) == 0:
            vx = float(rng.uniform(0.0, 0.6))
            psi = M.rumbo() + float(rng.uniform(-0.6, 0.6))
        if M.caido():
            raise RuntimeError(f"el P1 cae a los {t:.1f} s grabando posturas")
        if t >= t_sig:
            q = d.qpos.copy()
            q[j:j + 2] = 0.0                      # x, y relatifs
            yaw = math.atan2(2 * (q[j + 3] * q[j + 6] + q[j + 4] * q[j + 5]), 1 - 2 * (q[j + 5] ** 2 + q[j + 6] ** 2))
            qy = np.array([math.cos(-yaw / 2), 0, 0, math.sin(-yaw / 2)])
            qq = np.zeros(4)
            import mujoco
            mujoco.mju_mulQuat(qq, qy, q[j + 3:j + 7])
            q[j + 3:j + 7] = qq                   # sans le cap : le jeu de données met le sien
            Q.append(q)
            t_sig += 0.1
        if t >= seg:
            break
    f = AQUI / "cache" / "posturas_marcha.npz"
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, qpos=np.array(Q), nombres=[m.joint(i).name for i in range(m.njnt)])
    print(f"{len(Q)} posturas → {f}")
    return f


if __name__ == "__main__":
    grabar()
