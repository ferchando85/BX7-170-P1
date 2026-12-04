"""Le BX7 (Mk2 par défaut, ou le Mk1-B) comme entité de mjlab.

Robot : `BX7_RL_DIR` (dossier des modèles; par défaut `07-BX7-170-Mk2` = BX7-170 Mk2, l'architecture en vigueur depuis le 04-11-2026;
`03-BX7-170-Mk1-B` = Mk1-B, gelé) et `BX7_RL_MODELO` (fichier de son dossier `modelos/`; par défaut `bx7_170_autocol.xml`, le modèle
de référence AVEC autocollision). Qui entraîne ou valide exporte les deux explicitement (kaggle_run.py les écrit dans config.json et
le noyau les exporte).

Part du modèle du projet sans le modifier : `get_spec()` le charge et lui applique en mémoire les changements dont mjlab a besoin (même
schéma que les exemples de mjlab 1.6) :

- retire le sol et la lumière (mjlab met son propre terrain);
- retire les <motor> de couple (mjlab crée des actionneurs de position avec PD);
- nomme les boîtes de collision (`<corps>_col<i>`), et celles des pieds `pie_izq_col` / `pie_der_col`, et redirige vers ces noms les
  <pair> d'autocollision du modèle (s'il en a);
- ajoute les sites `imu` (bassin) et `pie_izq` / `pie_der` (plante) et les capteurs `imu_lin_vel`, `imu_ang_vel` et `root_angmom`
  que lit la tâche de vitesse.

Gains : comme dans les exemples de mjlab, kp = armature·ω² et kd = 2ζ·armature·ω avec ω = 10 Hz et ζ = 2, avec l'armature de chaque
articulation du modèle. Limites de couple : les pics gelés de `<robot>/resultados/diseno_170.json` (« picos »), lus à cet endroit.
L'enveloppe couple-vitesse des moteurs n'est pas modélisée ici (la validation se fait avec elle dans notre MuJoCo : validar_*.py).
"""

import json
import os
import re
from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

RAIZ = Path(__file__).resolve().parents[3]
ROBOT_DIR = os.environ.get("BX7_RL_DIR", "07-BX7-170-Mk2")
PROYECTO = RAIZ / "modelos" / ROBOT_DIR
BX7_XML = PROYECTO / "modelos" / os.environ.get("BX7_RL_MODELO", "bx7_170_autocol.xml")
DISENO_JSON = PROYECTO / "resultados" / "diseno_170.json"
assert BX7_XML.exists(), f"no existe el modelo {BX7_XML} (BX7_RL_DIR / BX7_RL_MODELO)"

PIES = {"izq": "tobillo_izq", "der": "tobillo_der"}
# Données mjlab propres au robot (12-11-2026, BX7-170-P1) : si son diseno_170.json contient « mjlab », la plante du pied et la posture
# de repos en viennent; sinon (Mk1-B, Mk2), tout reste comme avant.
_MJLAB = json.loads(DISENO_JSON.read_text()).get("mjlab", {}) if DISENO_JSON.exists() else {}
PLANTA_Z = float(_MJLAB.get("planta_z", -0.066))  # boîte du pied : centre à -0,033, demi-hauteur 0,033 (pareil sur Mk1-B et Mk2); P1 : -0,05265


def get_spec(xml: Path | str | None = None) -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(xml or BX7_XML))

  for act in list(spec.actuators):
    spec.delete(act)
  for geom in list(spec.worldbody.geoms):
    spec.delete(geom)
  for light in list(spec.worldbody.lights):
    spec.delete(light)

  renombre: dict[str, str] = {}
  for body in spec.bodies:
    if body.name == "world":
      continue
    i = 0
    for geom in body.geoms:
      if geom.contype == 0 and geom.conaffinity == 0:
        continue  # masse du moteur, sans collision
      nuevo = f"{body.name}_col{i}"
      if geom.name:
        renombre[geom.name] = nuevo
      geom.name = nuevo
      i += 1

  for lado, cuerpo in PIES.items():
    body = spec.body(cuerpo)
    pie = [g for g in body.geoms if g.name.startswith(f"{cuerpo}_col")]
    assert len(pie) == 1, f"{cuerpo}: se esperaba una caja de pie, hay {len(pie)}"
    for viejo, nuevo in renombre.items():
      if nuevo == pie[0].name:
        renombre[viejo] = f"pie_{lado}_col"
    pie[0].name = f"pie_{lado}_col"
    body.add_site(name=f"pie_{lado}", pos=(0.0, 0.0, PLANTA_Z), size=(0.01, 0, 0))

  # paires d'autocollision du modèle (bx7_170_autocol.xml) : vers les nouveaux noms
  for par in spec.pairs:
    for campo in ("geomname1", "geomname2"):
      viejo = getattr(par, campo)
      assert viejo in renombre, f"el par {par.name or ''} apunta a {viejo}, que no es una caja colisionable"
      setattr(par, campo, renombre[viejo])

  spec.body("pelvis").add_site(name="imu", pos=(0.0, 0.0, 0.0), size=(0.01, 0, 0))
  spec.add_sensor(
    name="imu_ang_vel",
    type=mujoco.mjtSensor.mjSENS_GYRO,
    objtype=mujoco.mjtObj.mjOBJ_SITE,
    objname="imu",
  )
  spec.add_sensor(
    name="imu_lin_vel",
    type=mujoco.mjtSensor.mjSENS_VELOCIMETER,
    objtype=mujoco.mjtObj.mjOBJ_SITE,
    objname="imu",
  )
  spec.add_sensor(
    name="root_angmom",
    type=mujoco.mjtSensor.mjSENS_SUBTREEANGMOM,
    objtype=mujoco.mjtObj.mjOBJ_BODY,
    objname="pelvis",
  )
  return spec


##
# Actionneurs.
##

OMEGA = float(_MJLAB.get("omega_hz", 10.0)) * 2.0 * 3.1415926535  # 10 Hz (Mk1-B, Mk2); le robot peut donner la sienne (P1 : 15 Hz)
ZETA = 2.0

# Articulation du modèle -> clé de « picos » dans diseno_170.json.
CLAVE_PICO = (
  (r"cadera_yaw_.*", "cadera_yaw"),
  (r"cadera_roll_.*", "cadera_roll"),
  (r"cadera_pitch_.*", "cadera_pitch"),
  (r"rodilla_pitch_.*", "rodilla"),
  (r"tobillo_pitch_.*", "tobillo_pitch"),
  (r"tobillo_roll_.*", "tobillo_roll"),
  (r"cintura_yaw", "cintura_yaw"),
  (r"cintura_roll", "cintura_roll"),     # BX7-170-P1 (taille en roulis); les autres robots ne l'ont pas
  (r"cintura_pitch", "cintura_pitch"),
  (r"cuello_.*", "cuello"),
  (r"hombro_pitch_.*", "hombro_pitch"),
  (r"hombro_roll_.*", "hombro_roll"),
  (r"hombro_yaw_.*", "hombro_yaw"),
  (r"codo_.*", "codo"),
  (r"muneca_.*", "muneca"),
)


def _grupos() -> list[tuple[str, float, float]]:
  """(expression, armature, couple de pic) par groupe, du modèle et de diseno_170.json."""
  picos = json.loads(DISENO_JSON.read_text())["picos"]
  armature = {
    j.name: float(j.armature)
    for j in mujoco.MjSpec.from_file(str(BX7_XML)).joints
    if j.type == mujoco.mjtJoint.mjJNT_HINGE
  }
  grupos = []
  for expr, clave in CLAVE_PICO:
    arms = {a for n, a in armature.items() if re.fullmatch(expr, n)}
    if not arms:
      continue  # le robot n'a pas ce groupe (Mk2 : sans cou ni taille en tangage)
    assert len(arms) == 1, f"{expr}: armature distinto entre lados"
    grupos.append((expr, arms.pop(), float(picos[clave])))
  sin_grupo = [n for n in armature if not any(re.fullmatch(e, n) for e, _, _ in grupos)]
  assert not sin_grupo, f"articulaciones sin grupo en CLAVE_PICO: {sin_grupo}"
  return grupos


GRUPOS = _grupos()

# Retard de la commande politique -> moteur, en pas de physique (5 ms) : bus CAN à
# 250 Hz + cycle de commande à 100 Hz (randomisation, bloc 3 du 03-11).
RETARDO_PASOS = (0, 3)

ACTUADORES = tuple(
  BuiltinPositionActuatorCfg(
    target_names_expr=(expr,),
    stiffness=arm * OMEGA**2,
    damping=2.0 * ZETA * arm * OMEGA,
    effort_limit=par,
    armature=arm,
    delay_min_lag=RETARDO_PASOS[0],
    delay_max_lag=RETARDO_PASOS[1],
  )
  for expr, arm, par in GRUPOS
)

# Bras fermes (tâche avec la charge dans les mains) : le QP de cargas_170.py tient les bras avec une tâche
# d'accélération kp = 200 s⁻², kd = 2·√200 s⁻¹ (« brazos_firmes »); l'équivalent en couple est kp·I et kd·I avec
# I = inertie effective de l'articulation avec la charge (diagonale de la matrice de masse, bras pendants).
# Sans cela, 12,7 kg par main pendraient d'un PD de ~62 N·m/rad : un pendule avec ζ ≈ 0,08 (05-11).
KP_ACC_BRAZOS, KD_ACC_BRAZOS = 200.0, 2.0 * 200.0 ** 0.5
BRAZOS_FIRMES = (r"hombro_pitch_.*", r"hombro_roll_.*", r"codo_.*")


def _inercia_diag(xml, expr: str) -> float:
  """Plus grande diagonale de la matrice de masse parmi les articulations du groupe `expr` (posture de repos)."""
  m = mujoco.MjModel.from_xml_path(str(xml))
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  M = __import__("numpy").zeros((m.nv, m.nv))
  mujoco.mj_fullM(m, d, M)
  js = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and re.fullmatch(expr, m.joint(j).name)]
  assert js, f"{expr}: sin articulaciones en {xml}"
  return float(max(M[m.jnt_dofadr[j], m.jnt_dofadr[j]] for j in js))


def actuadores(xml=None, brazos_firmes: bool = False) -> tuple:
  """Actionneurs de position par groupe; avec brazos_firmes, épaule (tangage/roulis) et coude avec kp/kd
  équivalents à la tâche des bras du QP sur l'inertie chargée du modèle `xml`."""
  out = []
  for expr, arm, par in GRUPOS:
    kp, kd = arm * OMEGA**2, 2.0 * ZETA * arm * OMEGA
    if brazos_firmes and expr in BRAZOS_FIRMES:
      inercia = _inercia_diag(xml or BX7_XML, expr)
      kp, kd = max(kp, KP_ACC_BRAZOS * inercia), max(kd, KD_ACC_BRAZOS * inercia)
    out.append(BuiltinPositionActuatorCfg(
      target_names_expr=(expr,), stiffness=kp, damping=kd, effort_limit=par, armature=arm,
      delay_min_lag=RETARDO_PASOS[0], delay_max_lag=RETARDO_PASOS[1]))
  return tuple(out)


# Seules les jambes apprennent au début; le reste est tenu dans sa
# posture par le PD (bras et taille gelés).
PIERNAS = (r"cadera_.*", r"rodilla_.*", r"tobillo_.*")

# a = 0,25·couple/kp, comme les exemples de mjlab (seulement les groupes des JAMBES).
ESCALA_ACCION: dict[str, float] = {
  expr: 0.25 * par / (arm * OMEGA**2)
  for expr, arm, par in GRUPOS
  if expr.split("_")[0] in ("cadera", "rodilla", "tobillo")
}
# Toutes les articulations (tâche de se relever : les bras poussent sur le sol).
ESCALA_ACCION_TODAS: dict[str, float] = {
  expr: 0.25 * par / (arm * OMEGA**2) for expr, arm, par in GRUPOS
}

##
# Posture initiale (genoux un peu fléchis).
##

# C1 (BX7, 05-11) : au repos, l'épaule est ouverte de ±0,25 rad pour que les pinces pendantes n'entrent pas dans
# les ENCOS du genou (talla.HOMBRO_ROLL_REPOSO dans le QP). La politique tient les bras dans cette posture.
HOMBRO_ROLL_REPOSO = float(os.environ.get("BX7_HOMBRO_ROLL_REPOSO", "0.25"))
POSTURA = _MJLAB.get("postura") or {
  r"cadera_pitch_.*": -0.25,
  r"rodilla_pitch_.*": 0.50,
  r"tobillo_pitch_.*": -0.25,
  r"hombro_roll_izq": HOMBRO_ROLL_REPOSO,
  r"hombro_roll_der": -HOMBRO_ROLL_REPOSO,
}


def altura_pelvis(xml: Path | str | None = None) -> float:
  """Hauteur du bassin qui laisse les plantes en z = 0 avec POSTURA (cinématique du modèle)."""
  m = mujoco.MjModel.from_xml_path(str(xml or BX7_XML))
  d = mujoco.MjData(m)
  for j in range(m.njnt):
    if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
      continue
    for patron, valor in POSTURA.items():
      if re.fullmatch(patron, m.joint(j).name):
        d.qpos[m.jnt_qposadr[j]] = valor
  d.qpos[:3] = 0.0
  mujoco.mj_kinematics(m, d)
  zs = [(d.xpos[m.body(c).id] + d.xmat[m.body(c).id].reshape(3, 3) @ [0.0, 0.0, PLANTA_Z])[2] for c in PIES.values()]
  return round(-min(zs), 4)


ALTURA_PELVIS = altura_pelvis()  # Mk1-B : 0,880; Mk2 : celle de sa cinématique (comprobar.py l'affiche)

INICIO = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, ALTURA_PELVIS),
  joint_pos={**POSTURA},
  joint_vel={".*": 0.0},
)

##
# Collisions avec le sol. Autocollision : seulement les <pair> du modèle (73 sur le Mk2).
#  - marche : seulement les pieds avec friction (condim 3); le reste, condim 1 (toucher le sol, c'est tomber);
#  - sol complet (se relever) : tout le corps avec condim 3 et la friction de notre modèle
#    (1,0) : dos, genoux et mains poussent sur le sol; sans friction, ce n'est pas notre façon de se relever.
##

COLISIONES = CollisionCfg(
  geom_names_expr=(r".*_col\d*$",),
  contype=0,
  conaffinity=1,
  condim={r"^pie_.*_col$": 3, r".*": 1},
  priority={r"^pie_.*_col$": 1, r".*": 0},
  friction={r"^pie_.*_col$": (0.8,)},
)

COLISIONES_SUELO = CollisionCfg(
  geom_names_expr=(r".*_col\d*$",),
  contype=0,
  conaffinity=1,
  condim={r".*": 3},
  priority={r"^pie_.*_col$": 1, r".*": 0},
  friction={r".*": (1.0,)},
)

ARTICULACION = EntityArticulationInfoCfg(
  actuators=ACTUADORES,
  soft_joint_pos_limit_factor=0.9,
)


def get_bx7_robot_cfg(xml: Path | str | None = None, suelo_completo: bool = False, brazos_firmes: bool = False) -> EntityCfg:
  """xml : un autre modèle du même dossier (p. ex. bx7_170_carga.xml, 25 kg dans les mains)."""
  inicio = INICIO if xml is None else EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, altura_pelvis(xml)), joint_pos={**POSTURA}, joint_vel={".*": 0.0})
  articulacion = ARTICULACION if not brazos_firmes else EntityArticulationInfoCfg(
    actuators=actuadores(xml, brazos_firmes=True), soft_joint_pos_limit_factor=0.9)
  return EntityCfg(
    init_state=inicio,
    collisions=(COLISIONES_SUELO if suelo_completo else COLISIONES,),
    spec_fn=(lambda: get_spec(xml)),
    articulation=articulacion,
  )
