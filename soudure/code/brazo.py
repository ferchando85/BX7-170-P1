"""Bras droit du P1 avec l'outil : cinématique inverse pour appuyer le sabot et carte de portée (projet 23).

`ik(m, d, punto, normal, haz)` cherche les 7 angles du bras (épaule ×3, coude, poignet ×3) qui placent la face de contact du sabot
(`punta_nominal`, guide non comprimé) au `punto`, la face tournée contre `normal` (la surface) et le faisceau (+z de l'outil) le long de
`haz`. Moindres carrés amortis sur le jacobien de MuJoCo, avec les limites des articulations. Le reste du robot reste là où il est dans `d`
(debout, dans la posture que lui laisse la politique de marche).

`mapa_alcance` : avec le P1 debout (posture mesurée avec la politique), pour chaque hauteur de tôle et distance au robot, le sabot
arrive-t-il à plat sur la tôle avec le faisceau vers l'avant (passe A) et vers l'arrière (passe B)? → resultados/alcance_brazo.json

Utilisation : python brazo.py mapa
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

AQUI = Path(__file__).resolve().parent
ART = ["hombro_pitch_der", "hombro_roll_der", "hombro_yaw_der", "codo_pitch_der", "muneca_roll_der", "muneca_pitch_der", "muneca_yaw_der"]
TOL_POS, TOL_ANG = 0.003, math.radians(3.0)


def indices(m):
    jid = [m.joint(n).id for n in ART]
    return jid, [int(m.jnt_qposadr[j]) for j in jid], [int(m.jnt_dofadr[j]) for j in jid], np.array([m.jnt_range[j] for j in jid])


EJE_HAZ = "y"     # axe de l'outil par lequel sort le faisceau (choisi avec la carte de portée)


def _rot_objetivo(normal, haz, eje=None):
    eje = eje or EJE_HAZ
    x = -np.asarray(normal, float)
    x /= np.linalg.norm(x)
    h = np.asarray(haz, float) - x * float(np.dot(haz, x))
    h /= np.linalg.norm(h)
    if eje == "z":
        return np.column_stack([x, np.cross(h, x), h])    # colonnes = axes de l'outil dans le monde
    return np.column_stack([x, h, np.cross(x, h)])


def ik(m, d, punto, normal, haz, q0=None, iters=300, amort=0.02, sitio="punta_nominal"):
    """Modifie une COPIE de d; renvoie (q des 7 articulations, erreur de position en m, erreur d'angle en rad, ok)."""
    dd = mujoco.MjData(m)
    dd.qpos[:] = d.qpos
    jid, qadr, dadr, rng = indices(m)
    if q0 is not None:
        dd.qpos[qadr] = q0
    sid = m.site(sitio).id
    Rd = _rot_objetivo(normal, haz)
    jp = np.zeros((3, m.nv))
    jr = np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(m, dd)
        mujoco.mj_comPos(m, dd)
        p = dd.site_xpos[sid]
        R = dd.site_xmat[sid].reshape(3, 3)
        ep = np.asarray(punto) - p
        Re = Rd @ R.T
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Re.flatten())
        er = np.zeros(3)
        mujoco.mju_quat2Vel(er, q, 1.0)
        if np.linalg.norm(ep) < TOL_POS * 0.3 and np.linalg.norm(er) < TOL_ANG * 0.3:
            break
        mujoco.mj_jacSite(m, dd, jp, jr, sid)
        J = np.vstack([jp[:, dadr], 0.3 * jr[:, dadr]])
        e = np.concatenate([ep, 0.3 * er])
        dq = J.T @ np.linalg.solve(J @ J.T + amort ** 2 * np.eye(6), e)
        dq = np.clip(dq, -0.2, 0.2)
        dd.qpos[qadr] = np.clip(dd.qpos[qadr] + dq, rng[:, 0] + 1e-3, rng[:, 1] - 1e-3)
    mujoco.mj_kinematics(m, dd)
    p = dd.site_xpos[sid]
    R = dd.site_xmat[sid].reshape(3, 3)
    epos = float(np.linalg.norm(np.asarray(punto) - p))
    eang = math.acos(float(np.clip((np.trace(Rd @ R.T) - 1) / 2, -1, 1)))
    return dd.qpos[qadr].copy(), epos, eang, (epos <= TOL_POS and eang <= TOL_ANG)


def ik_robusto(m, d, punto, normal, haz, semillas=None, n_azar=12, valido=None):
    """Plusieurs postures de départ (la cinématique inverse est locale); garde la meilleure. `valido(q)` écarte des solutions (p. ex. le bras
    contre le corps)."""
    semillas = semillas or [None, [0.3, -0.3, 0.0, 1.2, 0, 0, 0], [-0.4, -0.2, 0.3, 1.5, 0, 0.5, 0], [-0.8, -0.1, -0.3, 1.0, 0.5, 0.8, 0],
                            [0.0, -0.6, 0.6, 1.8, -0.5, 0.5, 0.5], [-1.2, -0.3, 0.0, 0.6, 0, 1.0, 0]]
    rng = np.random.default_rng(0)
    _, _, _, lim = indices(m)
    semillas = list(semillas) + [list(rng.uniform(lim[:, 0] * 0.8, lim[:, 1] * 0.8)) for _ in range(n_azar)]
    mejor = None
    for s in semillas:
        r = ik(m, d, punto, normal, haz, q0=s)
        if r[3] and valido is not None and not valido(r[0]):
            r = (r[0], r[1], r[2], False)
        if mejor is None or (r[3], -(r[1] + 0.05 * r[2])) > (mejor[3], -(mejor[1] + 0.05 * mejor[2])):
            mejor = r
        if r[3]:
            break
    return mejor


def postura_de_pie(m, d, seg=3.0):
    """La posture que laisse la politique A immobile (pour la carte de portée) : fait tourner la marche à l'arrêt pendant `seg` s."""
    sys.path.insert(0, str(AQUI.parents[0] / "22-vision-piezas-yolo"))
    import marcha_p1 as MP
    return MP


def mapa_alcance():
    import taller as TL
    import soldadura as S
    w = S.Soldadura(3, union="tope", solo_internos=True)
    spec, _ = TL.escena(w, x_borde=5.0)               # table loin : cinématique seulement
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    pel = d.xpos[m.body("pelvis").id].copy()
    filas = []
    for z in np.arange(0.80, 1.31, 0.05):
        for x in np.arange(0.20, 0.61, 0.05):
            for y in (-0.30, -0.20, -0.10, 0.0):
                fila = dict(z=round(float(z), 2), x=round(float(x), 2), y=round(float(y), 2))
                for nom, haz in (("A", [1, 0, 0]), ("B", [-1, 0, 0])):
                    q, ep, ea, ok = ik_robusto(m, d, pel + [x, y, 0] * np.array([1, 1, 0]) + [0, 0, z - pel[2]], [0, 0, 1], haz)
                    fila[nom] = bool(ok)
                filas.append(fila)
        print(round(float(z), 2), sum(f["A"] for f in filas if f["z"] == round(float(z), 2)),
              sum(f["B"] for f in filas if f["z"] == round(float(z), 2)), flush=True)
    res = dict(nota="P1 en qpos0 (pelvis a %.3f m); x, y respecto a la pelvis; z = altura de la cara de la chapa sobre el suelo; "
                    "A = haz hacia delante, B = hacia atrás; zapata plana (normal +z), tolerancia 3 mm y 3°" % pel[2], filas=filas)
    (AQUI / "resultados").mkdir(exist_ok=True)
    (AQUI / "resultados" / "alcance_brazo.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    if sys.argv[1:] == ["mapa"]:
        mapa_alcance()
