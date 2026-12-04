"""Limites articulaires RÉELLES du P1 : chaque articulation est balayée seule (les autres en posture zéro), de 0 vers chaque extrémité de
la plage de Primo, avec les vrais maillages de la CAO (pas les enveloppes convexes), jusqu'à la première collision avec une pièce ou un
moteur qui ne bouge pas avec elle (sauf le moteur qui l'actionne, dont la bride de sortie tourne avec l'enfant). Limite = dernier angle
libre − 0,02 rad de marge, ramené à la plage de Primo. Seulement le côté droit et le centre; le gauche en est le miroir (mêmes valeurs,
car les axes de Primo sont réfléchis).

Collision = volume commun > 20 mm³ (les peaux des remplissages et les ajustements nominaux des goupilles ne comptent pas); ce qui se touche
déjà en posture zéro (brides vissées, pied-tibia par les bielles) ne compte pas. Pas de 0,1 rad, puis affinage par bissection à 0,01 rad.

Utilisation : python limites_p1.py → limites_p1.json (lu par generar_mjcf.py)
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "cad"))
import casco as H     # noqa: E402

UMBRAL = 20.0       # mm³
MARGEN = 0.02


def cargar():
    m = mujoco.MjModel.from_xml_path(str(AQUI / "p1.xml"))
    d = mujoco.MjData(m)
    mallas = {}
    for g in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        if n and (AQUI / "meshes" / f"{n}.stl").exists():
            mallas[g] = trimesh.load(AQUI / "meshes" / f"{n}.stl", force="mesh")
    return m, d, mallas


def subarbol(m, b0):
    return {b for b in range(m.nbody) if b == b0 or any(p == b0 for p in _ancestros(m, b))}


def _ancestros(m, b):
    out = []
    while b != 0:
        b = m.body_parentid[b]
        out.append(b)
    return out


def puestas(m, d, mallas, geoms):
    out = []
    for g in geoms:
        b = m.geom_bodyid[g]
        T = np.eye(4)
        T[:3, :3] = d.xmat[b].reshape(3, 3)
        T[:3, 3] = d.xpos[b]
        mm = mallas[g].copy()
        mm.apply_transform(T)
        mm.apply_scale(1000.0)
        out.append(mm)
    return out


def choque(m, d, mallas, mov, fij, base):
    """Paires (mobile, fixe) avec un volume commun > UMBRAL qui n'existaient pas déjà en posture zéro."""
    A = puestas(m, d, mallas, mov)
    B = puestas(m, d, mallas, fij)
    for ga, a in zip(mov, A):
        for gb, b in zip(fij, B):
            if (ga, gb) in base:
                continue
            if np.any(a.bounds[0] > b.bounds[1]) or np.any(b.bounds[0] > a.bounds[1]):
                continue
            v = H.booleana("inter", [a, b]).volume
            if v > UMBRAL:
                return (ga, gb, v)
    return None


def main():
    m, d, mallas = cargar()
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    todos = list(mallas)
    res = {}
    nombres = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
    for j, n in enumerate(nombres):
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or n.startswith("left_"):
            continue
        b = m.jnt_bodyid[j]
        sub = subarbol(m, b)
        mov = [g for g in todos if m.geom_bodyid[g] in sub]
        # le moteur qui actionne CETTE articulation (dans le corps parent et coaxial à l'axe) ne compte pas : son fantôme est un solide qui inclut
        # la bride de sortie, qui en réalité tourne avec l'enfant (ses goupilles et saillies restent dans les perçages de l'enfant)
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        padre = m.body_parentid[b]
        p0, ej = d.xanchor[j].copy(), d.xaxis[j].copy()
        propio = set()
        for g in todos:          # dans le parent (le cas normal) ou dans le corps lui-même (roulis de la taille : carter sur la bride, sortie sur le bassin)
            if m.geom_bodyid[g] not in (padre, b) or not np.allclose(m.geom_rgba[g][:3], [0.85, 0.35, 0.1], atol=0.02):
                continue
            c = puestas(m, d, mallas, [g])[0].centroid / 1000.0
            r = (c - p0) - np.dot(c - p0, ej) * ej
            if np.linalg.norm(r) < 0.010:
                propio.add(g)
        fij = [g for g in todos if m.geom_bodyid[g] not in sub and g not in propio]
        mov = [g for g in mov if g not in propio]
        # ce qui se touche déjà en posture zéro
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        base = set()
        A, B = puestas(m, d, mallas, mov), puestas(m, d, mallas, fij)
        for ga, a in zip(mov, A):
            for gb, bb in zip(fij, B):
                if np.any(a.bounds[0] > bb.bounds[1]) or np.any(bb.bounds[0] > a.bounds[1]):
                    continue
                if H.booleana("inter", [a, bb]).volume > UMBRAL:
                    base.add((ga, gb))
        lo, hi = m.jnt_range[j]
        fila = dict(primo=[float(lo), float(hi)])
        for lado, extremo in (("hi", hi), ("lo", lo)):
            s = np.sign(extremo)

            def libre(a):
                mujoco.mj_resetData(m, d)
                d.qpos[m.jnt_qposadr[j]] = a
                mujoco.mj_forward(m, d)
                return choque(m, d, mallas, mov, fij, base)

            a_ok, hallado = 0.0, None
            pasos = list(np.arange(0.1, abs(extremo), 0.1) * s) + [extremo]
            for a in pasos:
                c = libre(a)
                if c is None:
                    a_ok = a
                else:
                    hallado = (a, c)
                    break
            if hallado is None:
                fila[lado] = float(extremo)
                fila[f"{lado}_choque"] = None
            else:
                a_mal = hallado[0]
                while abs(a_mal - a_ok) > 0.01:
                    mid = 0.5 * (a_ok + a_mal)
                    if libre(mid) is None:
                        a_ok = mid
                    else:
                        a_mal = mid
                ga, gb, v = hallado[1]
                fila[lado] = float(a_ok - s * MARGEN) if abs(a_ok) > MARGEN else 0.0
                fila[f"{lado}_choque"] = f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, ga)} × {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gb)}"
        res[n] = fila
        print(f"{n:28s} Primo [{lo:+.2f}, {hi:+.2f}] → P1 [{fila['lo']:+.2f}, {fila['hi']:+.2f}]  "
              f"{fila.get('lo_choque') or ''} | {fila.get('hi_choque') or ''}", flush=True)
    # le gauche, miroir du droit
    for n in list(res):
        if n.startswith("right_"):
            res[n.replace("right_", "left_")] = dict(res[n], espejo_de=n)
    (AQUI / "limites_p1.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
