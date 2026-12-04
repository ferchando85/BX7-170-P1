"""Valide une politique de marche entraînée dans mjlab LÀ OÙ ÇA COMPTE : dans le MuJoCo du projet (modèles du robot choisi, par défaut le
Mk2 `07-BX7-170-Mk2`), avec l'enveloppe couple-vitesse des vrais moteurs (BX7_MOTOR_REAL=1, installée par talla.py) et les mêmes cas
que le bloc de vérification de `verificar_170.py` : plat 30 s, dalles A/B/C 30 s, marche avec 25 kg et avec 10 kg, 4 poussées.
Même critère de réussite : ne pas tomber (bassin > 0,55 m) ou, sur les dalles, atteindre 19,5 m.

Sim2sim exact de la tâche de vitesse de mjlab (velocity_env_cfg + bx7_mjlab) :
  observation = v_lin (3) et ω (3) du bassin dans son repère · gravité projetée (3) · q − q0 (toutes) · q̇ (toutes)
                · dernière action (12) · consigne [vx, vy, ωz] (3), dans l'ordre des articulations du modèle;
  action (12) = jambes, dans l'ordre enregistré par la disposition de la tâche : q_des = q0 + échelle·a;
  PD = kp(q_des − q) − kd q̇ avec les kp, kd et limites de couple compilés par mjlab (disposition de la tâche :
  `resultados/disposicion_<tâche>_<robot>.json`, écrit par comprobar_tarea.py); les autres articulations sont tenues en q0 par leur PD
  (dans la tâche avec charge, bras fermes); politique à 50 Hz, PD à chaque pas de physique.
  ωz : contrôle de cap de mjlab (0,5 · erreur de cap, limité à ±0,5 rad/s), cap visé 0.
Corrige le 05-11 deux défauts du banc du 30-10 : la vitesse linéaire était celle du centre de masse de l'arbre (et non celle de l'origine
du bassin, que lit le vélocimètre de mjlab) et le robot était toujours le 170B.
N'utilise pas mjlab (tourne dans l'environnement du dépôt, avec onnxruntime).

Utilisation :
  python validar_politica.py --onnx policy.onnx --tarea BX7-Velocidad-Carga [--robot 07-BX7-170-Mk2] [--vx 0.5] [--casos plano,carga] [sortie.json]
  ... --politica cero   # test de plomberie sans politique (action 0 : le robot doit tomber en ~2 s)
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
DT_POLITICA = 0.02
PLANTA_Z = -0.066
CASOS = ["plano", "losas_A", "losas_B", "losas_C", "carga", "carga10", "empujon_frente_8.0", "empujon_frente_8.25", "empujon_lado_8.0", "empujon_lado_8.25"]


def preparar(robot: str):
    os.environ["BX7_TALLA"] = "170"
    os.environ["BX7_DIR"] = robot
    os.environ["BX7_MOTOR_REAL"] = "1"
    os.environ["BX7_CARGA_UTIL"] = "25"
    os.environ["BX7_QP_SOLVER"] = "daqp"
    for p in (str(RAIZ / "herramientas" / "13-caminata-clasica"), str(RAIZ / "herramientas" / "15-suelo-irregular"),
              str(RAIZ / "herramientas" / "17-levantarse-piernas"), str(RAIZ / "modelos" / robot)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    return RAIZ / "modelos" / robot


class Politica:
    def __init__(self, onnx=None, n_accion=12):
        """onnx = None : action nulle (test de plomberie)."""
        self.sess, self.n = None, n_accion
        if onnx:
            import onnxruntime as ort
            self.sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
            self.entrada = self.sess.get_inputs()[0]
            self.meta = self.sess.get_modelmeta().custom_metadata_map

    def __call__(self, obs):
        if self.sess is None:
            return np.zeros(self.n, dtype=np.float64)
        return np.asarray(self.sess.run(None, {self.entrada.name: obs[None, :].astype(np.float32)})[0])[0].astype(np.float64)


class Corredor:
    """Le BX7 avec le PD et l'observation de mjlab sur notre modèle : control_rl.MarchaRL (observation de la tâche, avec la grille de
    hauteurs si la politique l'utilise) sur un modèle chargé depuis le xml, debout en q0 avec les plantes à z = 0; cap visé 0 (contrôle de
    cap de mjlab). Même résultat bit à bit que le banc du matin du 05-11."""

    def __new__(cls, xml, politica, disp, vx=0.5, vy=0.0):
        import mujoco
        import control_rl as CR
        m = mujoco.MjModel.from_xml_path(str(xml))
        if os.environ.get("BX7_RL_FISICA_CADENA") == "1":     # la physique de la série de jalons (ControlWBC) : 0,25 ms, 300 itérations
            m.opt.timestep, m.opt.iterations = 0.00025, 300
        d = mujoco.MjData(m)
        hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        qadr = np.array([m.jnt_qposadr[j] for j in hinges])
        d.qpos[qadr] = np.array(disp["default_joint_pos"])
        mujoco.mj_kinematics(m, d)
        zs = [(d.xpos[m.body(c).id] + d.xmat[m.body(c).id].reshape(3, 3) @ [0, 0, PLANTA_Z])[2] for c in ("tobillo_izq", "tobillo_der")]
        d.qpos[2] = -min(zs) + float(d.qpos[2])
        mujoco.mj_forward(m, d)
        c = CR.MarchaRL(m, d, None, disp, politica=politica)
        c.orden(vx, vy, psi=0.0)
        c.mj = mujoco
        return c


def modelo_caso(nombre, P):
    import talla
    from losas import modelo_xml
    if nombre.startswith("losas"):
        f = P / "modelos" / f"losas_{nombre[-1]}_170.xml"
        if not f.exists():
            f.write_text(modelo_xml(nombre[-1], str(talla.MODELO)))
        return f
    if nombre == "carga":
        return P / "modelos" / "bx7_170_carga.xml"
    if nombre == "carga10":
        return P / "modelos" / "bx7_170_carga10.xml"
    return talla.MODELO


def caso(nombre, politica, vx, disp, P, seg=None, medir=False, x_fin=None):
    import mujoco
    c = Corredor(modelo_caso(nombre, P), politica, disp, vx=vx)
    m, d = c.m, c.d
    F = 80.0 * float(m.body_subtreemass[1]) / 28.478       # comme verificar_170 (F ∝ masse, 80 N sur le BX7-120)
    emp = None
    if nombre.startswith("empujon"):
        _, direc, te = nombre.split("_"); emp = (direc, float(te))
    seg = seg or (12.0 if emp else 30.0)
    med = None
    if medir:
        import cargas_170 as K
        med = K.Medidor(m)
    x0 = float(d.xpos[1][0]); y0 = float(d.xpos[c.pelvis][1]); t0 = time.time()
    postura = []
    import control_rl as CR
    for _ in range(int(seg / DT_POLITICA)):
        if c.psi is not None:       # la ligne droite de départ, comme ControlPieRL sans psi_obj (journal 84 : celle de terrain dérive de côté)
            c.psi = float(np.clip(-math.atan2(float(d.xpos[c.pelvis][1]) - y0, CR.L_LINEA), -CR.PSI_LINEA_MAX, CR.PSI_LINEA_MAX))
        if medir:
            postura.append([float(d.xpos[c.pelvis][2])] + [float(d.qpos[m.jnt_qposadr[m.joint(n).id]]) for n in ("rodilla_pitch_izq", "rodilla_pitch_der", "cadera_pitch_izq", "tobillo_pitch_izq")])
        c.paso_control()
        if emp:
            vec = np.array([1.0, 0, 0]) if emp[0] == "frente" else np.array([0, 1.0, 0])
            d.xfrc_applied[c.pelvis, :3] = F * vec if emp[1] <= c.t_total < emp[1] + 0.1 else 0.0
        c.avanzar()
        if c.caido() or (x_fin is not None and float(d.xpos[1][0]) - x0 >= x_fin):
            break
    dist = float(d.xpos[1][0]) - x0
    ok = (not c.caido()) or (nombre.startswith("losas") and dist >= 19.5)
    r = dict(ok=bool(ok), dist=round(dist, 2), t=round(c.t_total, 1), pasos=c.pasos, masa=round(float(m.body_subtreemass[1]), 2),
             desvio_lateral=round(float(d.xpos[1][1]), 2), wall_s=round(time.time() - t0, 1))
    if med is not None:
        med.cerrar()
        res, tot = med.resumen()
        r["art"] = {j: {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()} for j, v in res.items()}   # tout ce que mesure le Medidor (p_mec, tau2 : batterie)
        r["t_medido"] = round(tot, 2)
        P_ = np.array(postura[int(2.0 / DT_POLITICA):])          # sans les 2 s de démarrage
        r["postura"] = dict(pelvis_z_media=round(float(P_[:, 0].mean()), 3), rodilla_media=round(float(P_[:, 1:3].mean()), 3),
                            rodilla_p05=round(float(np.percentile(P_[:, 1:3], 5)), 3), rodilla_p95=round(float(np.percentile(P_[:, 1:3], 95)), 3),
                            cadera_pitch_media=round(float(P_[:, 3].mean()), 3), tobillo_pitch_media=round(float(P_[:, 4].mean()), 3))
    return r


def _caso_aislado(args):
    """Un cas dans un nouveau processus (règle 40, E-s03-3 : un processus qui enchaîne plusieurs cas traîne un état)."""
    nombre, onnx, vx, tarea, robot, seg, medir = args[:7]
    x_fin = args[7] if len(args) > 7 else None
    P = preparar(robot)
    import talla  # noqa: F401  (envolvente en ESTE proceso)
    disp = _disposicion(onnx, tarea, robot)
    return nombre, caso(nombre, Politica(onnx, disp["accion"]["dim"]), vx, disp, P, seg=seg, medir=medir, x_fin=x_fin)


def _disposicion(onnx, tarea, robot):
    """La disposition AVEC LAQUELLE la politique a été entraînée : <politique>_disposicion.json à côté de l'ONNX s'il existe (celles de
    politicas/), sinon celle de la tâche dans resultados/ (qui change quand le modèle du robot change)."""
    f = Path(onnx).with_name(Path(onnx).stem + "_disposicion.json") if onnx else None
    if f is not None and f.exists():
        return json.loads(f.read_text())
    return json.loads((AQUI / "resultados" / f"disposicion_{tarea}_{robot}.json").read_text())


def correr_casos(lista, procesos=4):
    """liste de (nom, onnx, vx, tâche, robot, s, mesurer[, x_fin]) → {clé : résultat}, chacun dans son processus.
    La clé est le nom, ou (nom, i) s'il se répète."""
    from multiprocessing import Pool
    with Pool(min(procesos, len(lista)), maxtasksperchild=1) as pool:
        return dict(pool.map(_caso_aislado, lista))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("salida", nargs="?")
    p.add_argument("--onnx"); p.add_argument("--politica", default="onnx", choices=["onnx", "cero"])
    p.add_argument("--tarea", default="BX7-Velocidad-Carga"); p.add_argument("--robot", default=os.environ.get("BX7_RL_DIR", "07-BX7-170-Mk2"))
    p.add_argument("--vx", type=float, default=0.5); p.add_argument("--casos", default=",".join(CASOS))
    p.add_argument("--procesos", type=int, default=5)
    a = p.parse_args()
    P = preparar(a.robot)
    import talla  # noqa: F401  (instala la envolvente con BX7_MOTOR_REAL=1)
    disp = _disposicion(a.onnx if a.politica == "onnx" else None, a.tarea, a.robot)
    pol = Politica(a.onnx if a.politica == "onnx" else None, disp["accion"]["dim"])
    if a.politica == "onnx": assert a.onnx, "--onnx ruta/policy.onnx"
    entorno = {k: v for k, v in os.environ.items() if k.startswith("BX7_")}
    print("entorno:", " ".join(f"{k}={v}" for k, v in sorted(entorno.items())), flush=True)
    out = dict(fecha=time.strftime("%Y-%m-%d %H:%M"), onnx=os.path.relpath(a.onnx, AQUI) if a.onnx else None, tarea=a.tarea, robot=a.robot,
               vx=a.vx, entorno=entorno, casos={})
    c0 = Corredor(talla.MODELO, pol, disp, vx=a.vx)
    out["orden_accion"] = [c0.nombres[i] for i in c0.idx_accion]; out["n_obs"] = int(c0.obs().shape[0])
    if pol.sess is not None:
        assert out["n_obs"] == pol.entrada.shape[1], f"observación de {out['n_obs']} y la política espera {pol.entrada.shape[1]}"
    print("obs", out["n_obs"], "| acción:", out["orden_accion"])
    onnx = a.onnx if a.politica == "onnx" else None
    res = correr_casos([(n, onnx, a.vx, a.tarea, a.robot, None, False) for n in a.casos.split(",")], procesos=a.procesos)
    for nombre in a.casos.split(","):
        out["casos"][nombre] = res[nombre]; print(nombre, res[nombre], flush=True)
    out["aprobados"] = f"{sum(1 for r in out['casos'].values() if r['ok'])}/{len(out['casos'])}"
    salida = Path(a.salida) if a.salida else AQUI / "resultados" / "validacion" / f"marcha_{time.strftime('%Y-%m-%d_%H%M')}.json"
    salida.parent.mkdir(parents=True, exist_ok=True); salida.write_text(json.dumps(out, indent=1))
    print("->", salida, out["aprobados"])


if __name__ == "__main__":
    main()
