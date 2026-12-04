"""Valide une politique du P1 entraînée dans mjlab dans NOTRE MuJoCo (étapes 5-8 du plan) : le modèle MAILLÉ du P1 (sim/p1_casa*.xml, et
non celui en boîtes de l'entraînement), avec l'enveloppe couple-vitesse de nos moteurs et le losange de la cheville par moteur
(talla_p1), la même observation et le même PD que mjlab (validar_politica.Corredor et control_rl.MarchaRL, tels quels) et les mêmes cas et
critère que le QP (qp_cargas.py) : plat, dalles ±2 cm, avec 30 kg (15 par main), 4 poussées; demande = 1,5 × p99,5 et 1,25 × valeur
efficace sur 30 s.

Utilisation : python validar_p1.py --onnx <policy.onnx> --tarea P1-Velocidad-Brazos [--vx 0.5] [--casos plano,losas,carga,...] [--video nom]
     → <onnx>_validacion_p1.json à côté de la politique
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
RAIZ = AQUI.parents[2]
RL = RAIZ / "herramientas" / "21-rl-mjlab"
CASOS = ["plano", "losas", "carga", "empujon_frente_8.0", "empujon_frente_8.25", "empujon_lado_8.0", "empujon_lado_8.25"]
MODELOS = {"plano": "p1_casa.xml", "losas": "p1_casa_losas.xml", "carga": "p1_casa_carga.xml", "curso": "p1_casa_curso.xml",
           "cursocarga": "p1_casa_cursocarga.xml"}
# terrain (12-11) : « curso » et « cursocarga » = le parcours mixte des jalons du Mk2 (boîtes jusqu'à 13,6 cm), sans charge et avec 30 kg.
# Ils ne sont pas dans CASOS par défaut : on les demande avec --casos pour les politiques de terrain.


def preparar():
    for p in (str(RL), str(RAIZ / "modelos" / "07-BX7-170-Mk2"), str(AQUI)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import talla_p1  # noqa: F401  envolvente + rombo en ESTE proceso
    import validar_politica as VP
    VP.PLANTA_Z = -0.05265
    return VP


def disposicion(onnx, tarea):
    f = Path(onnx).with_name(Path(onnx).stem + "_disposicion.json")
    if f.exists():
        return json.loads(f.read_text())
    return json.loads((RL / "resultados" / f"disposicion_{tarea}_08-BX7-170-P1.json").read_text())


def caso(args):
    nombre, onnx, tarea, vx, seg, video = args
    VP = preparar()
    import control_rl as CR
    import cargas_170 as K
    import qp_cargas as Q
    disp = disposicion(onnx, tarea)
    pol = VP.Politica(None if onnx == "cero" else onnx, disp["accion"]["dim"])     # « cero » : test de plomberie (doit tomber)
    xml = AQUI / MODELOS.get(nombre.split("_")[0] if not nombre.startswith("empujon") else "plano", "p1_casa.xml")
    c = VP.Corredor(xml, pol, disp, vx=vx)
    m, d = c.m, c.d
    if "masa_manos" in c.terminos:        # politique C : l'observation inclut la masse dans chaque main (kg/15), à la fin
        assert c.terminos[-1] == "masa_manos", c.terminos
        c.terminos = c.terminos[:-1]
        nombres = [mujoco_nombre for mujoco_nombre in ("carga_util_izq", "carga_util_der")]
        masas = np.array([float(m.body(n).mass[0]) if n in [m.body(i).name for i in range(m.nbody)] else 0.0 for n in nombres]) / 15.0
        _obs = c.obs
        c.obs = lambda: np.concatenate([_obs(), masas]).astype(np.float32)
    F = 80.0 * float(m.body_subtreemass[1]) / 28.478
    emp = None
    if nombre.startswith("empujon"):
        _, direc, te = nombre.split("_")
        emp = (direc, float(te))
    seg = seg or 30.0
    med = K.Medidor(m)

    class _C:      # ce dont Q.Tobillo a besoin d'une commande : articulations avec qpos et act
        pass
    cc = _C()
    cc.m = m
    cc.joints = [dict(name=m.joint(j).name, qpos=int(m.jnt_qposadr[j]), act=[a for a in range(m.nu) if m.actuator_trnid[a][0] == j][0])
                 for j in range(m.njnt) if m.jnt_type[j] == 3 and any(m.actuator_trnid[a][0] == j for a in range(m.nu))]
    tob = Q.Tobillo(cc)
    rec = None
    if video:
        import mujoco
        import subprocess
        r = mujoco.Renderer(m, 720, 960)
        cam = mujoco.MjvCamera()
        cam.distance, cam.azimuth, cam.elevation = 3.2, 135, -12
        rec = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "960x720", "-r", "25", "-i", "-",
                                "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "26", str(AQUI.parent / "renders" / f"{video}.mp4")],
                               stdin=subprocess.PIPE)
    x0, y0 = float(d.xpos[1][0]), float(d.xpos[c.pelvis][1])
    t0 = time.time()
    k = 0
    BRZ = [n for n in ("hombro_pitch_der", "hombro_pitch_izq", "hombro_roll_der", "hombro_roll_izq", "codo_der", "codo_izq")
           if n in [m.joint(j).name for j in range(m.njnt)]]
    adr = {n: int(m.jnt_qposadr[m.joint(n).id]) for n in BRZ}
    qmin = {n: 9.0 for n in BRZ}
    qmax = {n: -9.0 for n in BRZ}
    rod = [int(m.jnt_qposadr[j]) for j in range(m.njnt) if m.joint(j).name.startswith("rodilla")]
    suma_z, suma_rod, nmed = 0.0, 0.0, 0
    for k in range(int(seg / VP.DT_POLITICA)):
        if c.psi is not None:
            c.psi = float(np.clip(-math.atan2(float(d.xpos[c.pelvis][1]) - y0, CR.L_LINEA), -CR.PSI_LINEA_MAX, CR.PSI_LINEA_MAX))
        c.paso_control()
        if emp:
            vec = np.array([1.0, 0, 0]) if emp[0] == "frente" else np.array([0, 1.0, 0])
            d.xfrc_applied[c.pelvis, :3] = F * vec if emp[1] <= c.t_total < emp[1] + 0.1 else 0.0
        c.avanzar()
        if c.t_total > 2.0:
            suma_z += float(d.xpos[c.pelvis][2])
            suma_rod += float(np.mean([d.qpos[a] for a in rod])) if rod else 0.0
            nmed += 1
        if c.t_total > 2.0:          # course des bras (politique C : immobiles avec charge, balancement sans charge)
            for n in BRZ:
                v = float(d.qpos[adr[n]])
                qmin[n], qmax[n] = min(qmin[n], v), max(qmax[n], v)
        if rec is not None and k % 2 == 0:
            cam.lookat[:] = [d.xpos[c.pelvis][0], d.xpos[c.pelvis][1], 0.85]
            r.update_scene(d, cam)
            rec.stdin.write(r.render().tobytes())
        if c.caido():
            break
    if rec is not None:
        rec.stdin.close()
        rec.wait()
    tob.cerrar()
    med.cerrar()
    res, tot = med.resumen()
    dist = float(d.xpos[1][0]) - x0
    ok = (not c.caido()) or (nombre == "losas" and dist >= 19.5)
    return nombre, dict(ok=bool(ok), dist=round(dist, 2), t=round(c.t_total, 1), pasos=c.pasos, masa=round(float(m.body_subtreemass[1]), 2),
                        wall_s=round(time.time() - t0, 1), art={n: dict(p995=v["p995"], rms_30s=v["rms_30s"], pico=v["pico"]) for n, v in res.items()},
                        tobillo_motores=tob.motores(), brazos_recorrido={n: round(qmax[n] - qmin[n], 3) for n in BRZ},
                        pelvis_z_media=round(suma_z / max(nmed, 1), 3), rodilla_media_rad=round(suma_rod / max(nmed, 1), 3))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--tarea", required=True)
    p.add_argument("--vx", type=float, default=0.5)
    p.add_argument("--casos", default=",".join(CASOS))
    p.add_argument("--seg", type=float, default=30.0)
    p.add_argument("--video")
    p.add_argument("--sufijo", default="", help="nom du json : <onnx>_validacion_p1<suffixe>.json (pour ne pas écraser la validation principale)")
    a = p.parse_args()
    casos = a.casos.split(",")
    args = [(n, a.onnx, a.tarea, a.vx, a.seg, (a.video if (a.video and n == casos[0]) else None)) for n in casos]
    with Pool(min(len(args), 8)) as pool:
        res = dict(pool.map(caso, args))
    sys.path.insert(0, str(AQUI))
    import qp_cargas as Q
    filas = Q.resumir(res)
    out = dict(fecha=time.strftime("%Y-%m-%d %H:%M"), onnx=str(a.onnx), tarea=a.tarea, vx=a.vx,
               casos={k: {kk: vv for kk, vv in v.items() if kk != "art"} for k, v in res.items()}, demanda=filas,
               criterio="como qp_cargas.py: 1.5 × p99.5 / 1.25 × RMS 30 s, peor caso de los que no caen; envolvente y rombo activos; modelo de mallas")
    sys.path.insert(0, str(AQUI.parent / "cad"))
    import comun
    f = (comun.CACHE if a.onnx == "cero" else Path(a.onnx).parent) / (Path(a.onnx).stem + f"_validacion_p1{a.sufijo}.json")
    f.write_text(json.dumps(out, indent=1, default=float))
    for k, v in out["casos"].items():
        print(f"  {k:22s} ok={v['ok']} dist={v['dist']} t={v['t']} pasos={v['pasos']} pelvis={v.get('pelvis_z_media')} rodilla={v.get('rodilla_media_rad')}")
    for g, fl in filas.items():
        print(f"  {g:18s} {str(fl['monta']):>14s} pide {str(fl['pide']):>16s} ×{fl['margen'][0]:.2f}/×{fl['margen'][1]:.2f} {'OK' if min(fl['margen']) >= 1 else 'NO'}")
    print("->", f)


if __name__ == "__main__":
    main()
