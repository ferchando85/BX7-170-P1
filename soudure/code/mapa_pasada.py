"""D'où le P1 doit-il s'arrêter pour parcourir tout le cordon avec le sabot? (projet 23)

Pour chaque position du cordon par rapport au bassin (dx devant, dy à droite), parcourt les deux passes (±75 mm le long du cordon : le
tronçon de 15 cm d'un arrêt, sabot à plat, faisceau vers le cordon) avec la cinématique inverse de `brazo.py` comme dans la mission
(posture précédente comme point de départ; si elle bloque, nouvelle posture à partir de zéro) et compte la fraction parcourue où la
cinématique inverse atteint la cible (3 mm, 3°) **et où le bras ne touche pas le corps** (l'avant-bras contre la taille et le coude contre
le torse sont les collisions apparues dans la mission avec dx = 0,19 m). Cinématique seulement, avec le P1 dans la posture debout que
laisse la marche près de la table (`cache/postura_parada.npy`, enregistrée par la mission).

Utilisation : python mapa_pasada.py  → resultados/mapa_pasada.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import brazo as B  # noqa: E402
import soldadura as S  # noqa: E402
import taller as TL  # noqa: E402

XP, ALTURA = 0.022, 0.95
YS = np.arange(-0.075, 0.0751, 0.015)


def _modelo():
    w = S.Soldadura(1000, union="tope", solo_internos=True)
    spec, _ = TL.escena(w, x_borde=5.0)
    m = spec.compile()
    d = mujoco.MjData(m)
    pos = AQUI / "cache" / "postura_parada.npy"       # VRAIE posture debout près de la table (laissée par `mision.py`); celle de repos du
    if pos.exists():                                  # modèle a le bassin 2,7 cm plus haut et trompe la carte (mesuré)
        d.qpos[:] = np.load(pos)
    mujoco.mj_forward(m, d)
    b0 = m.body("brazo_der").id
    brazo = set()
    for b in range(m.nbody):
        x = b
        while x > 0:
            if x == b0:
                brazo.add(b)
                break
            x = m.body_parentid[x]
    return m, d, brazo


def choca(m, d, q, brazo):
    dd = mujoco.MjData(m)
    dd.qpos[:] = d.qpos
    _, qadr, _, _ = B.indices(m)
    dd.qpos[qadr] = q
    mujoco.mj_forward(m, dd)
    for i in range(dd.ncon):
        b1, b2 = m.geom_bodyid[dd.contact[i].geom1], m.geom_bodyid[dd.contact[i].geom2]
        if (b1 in brazo) != (b2 in brazo) and dd.contact[i].dist < 0.005:
            return True
    return False


def celda(args):
    dx, dy = args
    m, d, brazo = _modelo()
    pel = d.xpos[m.body("pelvis").id]
    Z = ALTURA - 0.006
    out = {}
    for nom, h in (("A", 1), ("B", -1)):
        q, buenos = None, 0
        for y in YS:
            P = np.array([pel[0] + dx - h * XP, pel[1] + dy + y, Z])
            r = B.ik(m, d, P, [0, 0, 1], [h, 0, 0], q0=q) if q is not None else (None, 0, 0, False)
            if not r[3] or choca(m, d, r[0], brazo):
                r = B.ik_robusto(m, d, P, [0, 0, 1], [h, 0, 0])
            if r[3] and not choca(m, d, r[0], brazo):
                buenos += 1
                q = r[0]
            else:
                q = None
        out[nom] = round(buenos / len(YS), 2)
    return dict(dx=dx, dy=dy, **out)


def main():
    rej = [(round(float(dx), 2), round(float(dy), 2)) for dx in np.arange(0.18, 0.301, 0.03) for dy in np.arange(-0.12, -0.301, -0.03)]
    with Pool(4) as p:
        filas = p.map(celda, rej)
    for f in sorted(filas, key=lambda f: -(f["A"] + f["B"]))[:10]:
        print(f)
    (AQUI / "resultados" / "mapa_pasada.json").write_text(json.dumps(dict(nota=__doc__.split("\n\n")[1], filas=filas), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
