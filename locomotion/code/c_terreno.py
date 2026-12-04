"""Politique C de terrain du P1 sans dépenser de GPU : les deux politiques de terrain déjà entraînées (A de terrain, bras actifs; B de
terrain, bras immobiles) et un sélecteur qui décide seul d'après la masse portée dans les mains (le même signal que l'observation de la C
sur le plat).

Pourquoi ainsi (22-11) : la C4 sur le plat tombe sans charge dans le parcours mixte (22,8 s) et entraîner sa version de terrain demande
environ 2 h de T4. Les A et B de terrain réussissent déjà le parcours (sans charge et avec 30 kg) à 0,5 m/s. La seule nouveauté est le
PASSAGE de l'une à l'autre, là où un robot peut tomber : on le mesure ici en prenant et en déposant 30 kg au milieu du parcours.

Sélecteur : charge totale dans les mains > 4 kg → B (bras immobiles); < 2 kg → A (balancement); entre les deux, celle qui était active
(hystérésis). Au changement, la politique entrante démarre avec sa « dernière action » égale à la posture actuelle (et non à celle d'il y a
quelques secondes), pour que l'observation ne saute pas. Sur le vrai robot, la masse sera estimée par le couple des épaules et des coudes
(À FAIRE : non mesuré ici; on utilise la vraie masse, comme à l'entraînement de la C).

Cas (modèle maillé, enveloppe et losange, 0,5 m/s, 30 s, critère de validar_p1) :
  les 9 des politiques de terrain (parcours, parcours avec charge, plat, dalles, charge, 4 poussées) et trois de changement dans le
  parcours mixte : prendre (0 → 30 kg en 1 s à 8 s), déposer (30 → 0 kg à 8 s) et prendre puis déposer (prend à 6 s, dépose à 18 s).

Utilisation : python c_terreno.py [--vx 0.5] [--casos …] [--video nom]  → resultados/c_terreno_validacion.json
"""
import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
P1 = AQUI.parent
RAIZ = AQUI.parents[2]
RL = RAIZ / "herramientas" / "21-rl-mjlab"
POL = RL / "politicas"
A_T = (POL / "P1-Terreno-Brazos_08-BX7-170-P1_2026-11-12.onnx", "P1-Terreno-Brazos")
B_T = (POL / "P1-Terreno-Carga_08-BX7-170-P1_2026-11-12.onnx", "P1-Terreno-Carga")
SUBE, BAJA = 4.0, 2.0          # kg au total dans les mains (hystérésis)
CASOS = ["curso", "cursocarga", "plano", "losas", "carga", "empujon_frente_8.0", "empujon_frente_8.25", "empujon_lado_8.0",
         "empujon_lado_8.25", "recoger", "soltar", "recoger_soltar"]
XML = {"curso": "p1_casa_cursocarga.xml", "cursocarga": "p1_casa_cursocarga.xml", "plano": "p1_casa.xml", "losas": "p1_casa_losas.xml",
       "carga": "p1_casa_carga.xml", "recoger": "p1_casa_cursocarga.xml", "soltar": "p1_casa_cursocarga.xml",
       "recoger_soltar": "p1_casa_cursocarga.xml"}
# « curso » utilise le xml avec charge et masse à 0 : même terrain et même arbre de corps que « cursocarga » (et que les cas de changement)


def perfil_masa(nombre, t):
    """kg dans CHAQUE main à l'instant t."""
    rampa = lambda t0: float(np.clip((t - t0) / 1.0, 0.0, 1.0))        # noqa: E731   1 s para coger o soltar
    if nombre in ("cursocarga", "carga"):
        return 15.0
    if nombre == "recoger":
        return 15.0 * rampa(8.0)
    if nombre == "soltar":
        return 15.0 * (1.0 - rampa(8.0))
    if nombre == "recoger_soltar":
        return 15.0 * (rampa(6.0) - rampa(18.0))
    return 0.0


class Selector:
    """Deux MarchaRL sur le même (m, d); l'active selon la masse dans les mains."""

    def __init__(self, m, d, VP, CR, vx):
        import validar_p1 as V
        self.m, self.d = m, d
        self.ctl = {}
        for k, (onnx, tarea) in (("A", A_T), ("B", B_T)):
            disp = V.disposicion(str(onnx), tarea)
            c = CR.MarchaRL(m, d, None, disp, politica=VP.Politica(str(onnx), disp["accion"]["dim"]))
            c.orden(vx, 0.0, psi=0.0)
            self.ctl[k] = c
        self.activa = "A"
        self.cambios = []

    @property
    def c(self):
        return self.ctl[self.activa]

    def elegir(self, kg_total, t):
        nueva = "B" if kg_total > SUBE else "A" if kg_total < BAJA else self.activa
        if nueva != self.activa:
            c_old, c_new = self.ctl[self.activa], self.ctl[nueva]
            q = self.d.qpos[c_new.qadr]
            c_new.ultima = ((q - c_new.q0)[c_new.idx_accion] / c_new.escala).astype(np.float64)
            c_new.q_des = c_old.q_des.copy()
            c_new.t_total, c_new.pasos = c_old.t_total, c_old.pasos
            c_new._i_rumbo = getattr(c_old, "_i_rumbo", 0.0)
            self.activa = nueva
            self.cambios.append((round(t, 2), nueva))


def caso(args):
    nombre, vx, seg, video, lamina = args
    import validar_p1 as V
    VP = V.preparar()
    import control_rl as CR
    import cargas_170 as K
    import qp_cargas as Q
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(AQUI / XML.get(nombre, "p1_casa.xml")))
    # le même démarrage que validar_politica.Corredor (debout dans la posture par défaut, plantes à z = 0)
    disp0 = V.disposicion(str(A_T[0]), A_T[1])
    c0 = VP.Corredor(AQUI / XML.get(nombre, "p1_casa.xml"), VP.Politica(None, disp0["accion"]["dim"]), disp0, vx=vx)
    m, d = c0.m, c0.d
    cargas = [m.body(n).id for n in ("carga_util_izq", "carga_util_der") if n in [m.body(i).name for i in range(m.nbody)]]
    I0 = {b: m.body_inertia[b].copy() / max(float(m.body_mass[b]), 1e-9) for b in cargas}

    def poner_masa(kg):
        for b in cargas:
            mm = max(kg, 1e-4)
            m.body_mass[b] = mm
            m.body_inertia[b] = I0[b] * mm
    poner_masa(perfil_masa(nombre, 0.0))
    mujoco.mj_forward(m, d)
    S = Selector(m, d, VP, CR, vx)
    S.elegir(2 * perfil_masa(nombre, 0.0), 0.0)
    F = 80.0 * float(m.body_subtreemass[1]) / 28.478
    if cargas:
        F = 80.0 * (float(m.body_subtreemass[1]) - sum(float(m.body_mass[b]) for b in cargas)) / 28.478 if nombre == "curso" else F
    emp = None
    if nombre.startswith("empujon"):
        _, direc, te = nombre.split("_")
        emp = (direc, float(te))
    med = K.Medidor(m)

    class _C:
        pass
    cc = _C()
    cc.m = m
    cc.joints = [dict(name=m.joint(j).name, qpos=int(m.jnt_qposadr[j]), act=[a for a in range(m.nu) if m.actuator_trnid[a][0] == j][0])
                 for j in range(m.njnt) if m.jnt_type[j] == 3 and any(m.actuator_trnid[a][0] == j for a in range(m.nu))]
    tob = Q.Tobillo(cc)
    rec = None
    if video:
        import subprocess
        r = mujoco.Renderer(m, 720, 960)
        cam = mujoco.MjvCamera()
        cam.distance, cam.azimuth, cam.elevation = 3.2, 135, -12
        rec = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "960x720", "-r", "25",
                                "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "26", str(P1 / "renders" / f"{video}.mp4")],
                               stdin=subprocess.PIPE)
    pelvis = S.c.pelvis
    L = None
    if lamina:
        from lamina_sim import Lamina
        L = Lamina(m, f"BX7-170-P1 · C de terreno (selector por carga) · {nombre} · {vx} m/s · modelo de mallas, envolvente y rombo")
        fotos = {4.0: "sin carga, braceo (A de terreno)"}
        for t0, txt in ((7.2 if nombre == "recoger_soltar" else 9.2, "con 30 kg, brazos quietos (B de terreno)"),
                        (19.2, "ha soltado la carga: vuelve a bracear (A)"), (29.0, "final")):
            fotos[t0] = txt
    x0, y0 = float(d.xpos[1][0]), float(d.xpos[pelvis][1])
    BRZ = ("hombro_pitch_der", "hombro_pitch_izq")
    adr = {n: int(m.jnt_qposadr[m.joint(n).id]) for n in BRZ}
    fases = {}                       # course de l'épaule par phase (avec et sans charge)
    t = 0.0
    for k in range(int(seg / VP.DT_POLITICA)):
        kg = perfil_masa(nombre, t)
        poner_masa(kg)
        S.elegir(2 * kg, t)
        c = S.c
        if c.psi is not None:
            c.psi = float(np.clip(-math.atan2(float(d.xpos[pelvis][1]) - y0, CR.L_LINEA), -CR.PSI_LINEA_MAX, CR.PSI_LINEA_MAX))
        c.paso_control()
        if emp:
            vec = np.array([1.0, 0, 0]) if emp[0] == "frente" else np.array([0, 1.0, 0])
            d.xfrc_applied[pelvis, :3] = F * vec if emp[1] <= c.t_total < emp[1] + 0.1 else 0.0
        c.avanzar()
        t = c.t_total
        if t > 2.0:
            f = "con_carga" if kg > 7.5 else "sin_carga"
            fz = fases.setdefault(f, {n: [9.0, -9.0] for n in BRZ})
            for n in BRZ:
                v = float(d.qpos[adr[n]])
                fz[n] = [min(fz[n][0], v), max(fz[n][1], v)]
        if L is not None:
            for t0 in [t0 for t0 in fotos if t0 <= t]:
                L.foto(d, d.xpos[pelvis], f"t = {t:.1f} s · {kg * 2:.0f} kg · política {S.activa} · {fotos.pop(t0)}")
        if rec is not None and k % 2 == 0:
            cam.lookat[:] = [d.xpos[pelvis][0], d.xpos[pelvis][1], 0.85]
            r.update_scene(d, cam)
            rec.stdin.write(r.render().tobytes())
        if c.caido():
            break
    if L is not None:
        L.guardar(P1 / "renders" / f"p1_C_terreno_{nombre}_lamina.png")
    if rec is not None:
        rec.stdin.close()
        rec.wait()
    tob.cerrar()
    med.cerrar()
    res, _ = med.resumen()
    dist = float(d.xpos[1][0]) - x0
    ok = (not S.c.caido()) or (nombre == "losas" and dist >= 19.5)
    return nombre, dict(ok=bool(ok), dist=round(dist, 2), t=round(t, 1), cambios=S.cambios,
                        hombro_recorrido={f: {n: round(v[1] - v[0], 3) for n, v in fz.items()} for f, fz in fases.items()},
                        art={n: dict(p995=v["p995"], rms_30s=v["rms_30s"], pico=v["pico"]) for n, v in res.items()},
                        tobillo_motores=tob.motores())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vx", type=float, default=0.5)
    p.add_argument("--casos", default=",".join(CASOS))
    p.add_argument("--seg", type=float, default=30.0)
    p.add_argument("--video")
    p.add_argument("--sufijo", default="")
    p.add_argument("--lamina", default="recoger_soltar", help="cas avec planche de 4 vues (séparés par des virgules), ou vide")
    a = p.parse_args()
    casos = a.casos.split(",")
    lam = set(a.lamina.split(",")) if a.lamina else set()
    args = [(n, a.vx, a.seg, (a.video if (a.video and n == casos[0]) else None), n in lam) for n in casos]
    t0 = time.time()
    with Pool(min(len(args), 4)) as pool:
        res = dict(pool.map(caso, args))
    sys.path.insert(0, str(AQUI))
    import qp_cargas as Q
    filas = Q.resumir(res)
    out = dict(fecha=time.strftime("%Y-%m-%d %H:%M"), politicas=[A_T[0].name, B_T[0].name], selector=dict(sube_kg=SUBE, baja_kg=BAJA),
               vx=a.vx, casos={k: {kk: vv for kk, vv in v.items() if kk != "art"} for k, v in res.items()}, demanda=filas,
               criterio="como validar_p1: 1.5 × p99.5 / 1.25 × RMS 30 s, peor caso de los que no caen; envolvente y rombo; modelo de mallas")
    f = P1 / "resultados" / f"c_terreno_validacion{a.sufijo}.json"
    f.write_text(json.dumps(out, indent=1, default=float))
    for k, v in out["casos"].items():
        print(f"  {k:22s} ok={v['ok']} dist={v['dist']} t={v['t']} cambios={v['cambios']} hombro={v['hombro_recorrido']}")
    for g, fl in filas.items():
        print(f"  {g:18s} {str(fl['monta']):>14s} pide {str(fl['pide']):>16s} ×{fl['margen'][0]:.2f}/×{fl['margen'][1]:.2f}")
    print("->", f, f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
