"""Tâche de vitesse du BX7, basée sur la tâche d'exemple de mjlab 1.6.

Changements par rapport à la tâche d'exemple : noms des corps, sites et pieds du BX7; seulement les
12 articulations des jambes dans l'action; sans capteur ni récompense d'autocollision (le modèle n'a pas
l'autocollision activée ici).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

import re

import mujoco

from . import aleatorizacion as DR
from .robot import BX7_XML, ESCALA_ACCION, PIERNAS, PROYECTO, get_bx7_robot_cfg

SITIOS_PIE = ("pie_izq", "pie_der")
GEOMS_PIE = ("pie_izq_col", "pie_der_col")
TORSO = "cintura"
MODELO_CARGA = PROYECTO / "modelos" / "bx7_170_carga.xml"   # 12,5 kg dans chaque main (cas marcha_carga)


def _articulaciones(xml=None) -> list[str]:
  m = mujoco.MjModel.from_xml_path(str(xml or BX7_XML))
  return [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]


def _existentes(std: dict, nombres: list[str]) -> dict:
  """Retire les motifs qui ne correspondent à aucune articulation (le Mk2 n'a pas de cou)."""
  return {p: v for p, v in std.items() if any(re.fullmatch(p, n) for n in nombres)}


def _masa_manos() -> tuple[tuple[str, str], tuple[float, float]]:
  """(corps, (minimum, maximum)) de la charge utile de chaque main. Modèle de la CAO (05-11 au soir) : la charge est dans son propre
  corps `carga_util_<côté>` (12,5 kg, enfant du poignet) -> on randomise ce corps de 0,01 à 12,5 kg. Ancien modèle : la charge était
  ajoutée au poignet -> la masse du poignet entre vide et chargé."""
  carga = mujoco.MjModel.from_xml_path(str(MODELO_CARGA))
  try:
    i = carga.body("carga_util_izq").id
    return ("carga_util_izq", "carga_util_der"), (0.01, float(carga.body_mass[i]))
  except KeyError:
    vacia = mujoco.MjModel.from_xml_path(str(BX7_XML))
    return ("muneca_izq", "muneca_der"), (float(vacia.body_mass[vacia.body("muneca_izq").id]),
                                          float(carga.body_mass[carga.body("muneca_izq").id]))


def bx7_rough_env_cfg(play: bool = False, carga_en_manos: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 70

  cfg.scene.entities = {"robot": get_bx7_robot_cfg(MODELO_CARGA, brazos_firmes=True) if carga_en_manos else get_bx7_robot_cfg()}

  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = "pelvis"
    if sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=s, entity="robot") for s in SITIOS_PIE
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.05, num_samples=6)

  pies_suelo = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree", pattern=r"^(tobillo_izq|tobillo_der)$", entity="robot"
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (pies_suelo,)

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  accion = cfg.actions["joint_pos"]
  assert isinstance(accion, JointPositionActionCfg)
  accion.actuator_names = PIERNAS
  accion.scale = ESCALA_ACCION

  cfg.viewer.body_name = TORSO

  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.viz.z_offset = 1.25

  # Randomisation du BX7 : friction, masses, charge utile,
  # centre de masse, gains, armature, biais d'encodeur et poussées.
  if carga_en_manos:   # 0–12,5 kg par main, bras pendants (posture 0, comme marcha_carga du QP)
    DR.aplicar(cfg, geoms_pie=GEOMS_PIE, carga_util="manos", masa_manos=_masa_manos(), empujones=not play)
  else:
    DR.aplicar(cfg, geoms_pie=GEOMS_PIE, carga_util="torso", empujones=not play)

  nombres = _articulaciones(MODELO_CARGA if carga_en_manos else None)
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
  cfg.rewards["pose"].params["std_walking"] = {
    r".*cadera_pitch.*": 0.3,
    r".*cadera_roll.*": 0.15,
    r".*cadera_yaw.*": 0.15,
    r".*rodilla.*": 0.35,
    r".*tobillo_pitch.*": 0.25,
    r".*tobillo_roll.*": 0.1,
    r".*cintura.*": 0.1,
    r".*cuello.*": 0.2,
    r".*hombro.*": 0.15,
    r".*codo.*": 0.15,
    r".*muneca.*": 0.3,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*cadera_pitch.*": 0.5,
    r".*cadera_roll.*": 0.2,
    r".*cadera_yaw.*": 0.2,
    r".*rodilla.*": 0.6,
    r".*tobillo_pitch.*": 0.35,
    r".*tobillo_roll.*": 0.15,
    r".*cintura.*": 0.2,
    r".*cuello.*": 0.3,
    r".*hombro.*": 0.5,
    r".*codo.*": 0.35,
    r".*muneca.*": 0.3,
  }

  for clave in ("std_walking", "std_running"):
    cfg.rewards["pose"].params[clave] = _existentes(cfg.rewards["pose"].params[clave], nombres)

  cfg.rewards["upright"].params["asset_cfg"].body_names = (TORSO,)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (TORSO,)
  for nombre in ("foot_clearance", "foot_slip"):
    cfg.rewards[nombre].params["asset_cfg"].site_names = SITIOS_PIE

  cfg.rewards["body_ang_vel"].weight = -0.05
  cfg.rewards["angular_momentum"].weight = -0.02
  cfg.rewards["air_time"].weight = 0.0

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    DR.quitar(cfg)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain, mode="reset", params={}
    )
    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
      cfg.scene.terrain.terrain_generator.curriculum = False
      cfg.scene.terrain.terrain_generator.num_cols = 5
      cfg.scene.terrain.terrain_generator.num_rows = 5
      cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def bx7_flat_env_cfg(play: bool = False, carga_en_manos: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = bx7_rough_env_cfg(play=play, carga_en_manos=carga_en_manos)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist = cfg.commands["twist"]
    assert isinstance(twist, UniformVelocityCommandCfg)
    twist.ranges.lin_vel_x = (-1.0, 1.5)
    twist.ranges.ang_vel_z = (-0.7, 0.7)

  return cfg


def bx7_carga_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Marche sur le plat avec la charge utile dans les mains (bx7_170_carga.xml : 12,5 kg par main, bras pendants), randomisée de 0 à
  12,5 kg par main. C'est le cas qui dimensionne le genou du Mk2 (marcha_carga de cargas_170.py : pointe et continu) : avec cette
  politique, on mesure si l'apprentissage par renforcement réduit cette demande (medir_rodilla_rl.py, dans notre MuJoCo avec l'enveloppe)."""
  return bx7_flat_env_cfg(play=play, carga_en_manos=True)


def bx7_pistas_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Marche avec PERCEPTION du terrain (la grille de hauteurs de mjlab : 1,6 × 1,0 m tous les 0,1 m autour du bassin, alignée sur son
  lacet) et la charge utile dans les mains (0–12,5 kg par main, bras fermes), sur un terrain comme celui des pistes des jalons du Mk2
  (curso_mixto.py : tronçons lisses, rugueux ±1 cm, bases de +3/+4 cm, marches jusqu'à 5 cm et trois boîtes de 5–12 cm en travers qu'il
  faut enjamber). La politique de BX7-Velocidad-Carga (plat) y tombe (0/8 pistes, journal 79). Curriculum de terrain de mjlab : la
  difficulté augmente les hauteurs dans chaque plage. Vérification dans NOTRE MuJoCo : la grille est émulée avec mj_ray sur les groupes
  de géométrie du terrain (control_rl)."""
  from mjlab.terrains import config as T
  cfg = bx7_rough_env_cfg(play=play, carga_en_manos=True)
  tg = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
  assert tg is not None
  tg.sub_terrains = {
    "llano": T.flat(proportion=0.15),
    "subir": T.pyramid_stairs(proportion=0.20, step_height_range=(0.03, 0.14), step_width=0.40, platform_width=2.5),
    "bajar": T.pyramid_stairs_inv(proportion=0.15, step_height_range=(0.03, 0.14), step_width=0.40, platform_width=2.5),
    "cajas": T.discrete_obstacles(proportion=0.25, obstacle_height_mode="fixed", obstacle_height_range=(0.03, 0.14),
                                  obstacle_width_range=(0.3, 0.6), num_obstacles=24, platform_width=1.5),
    "rugoso": T.random_rough(proportion=0.15, noise_range=(0.0, 0.03)),
    "bases": T.box_random_grid(proportion=0.10, grid_width=0.5, grid_height_range=(0.0, 0.05), platform_width=1.5),
  }
  return cfg


def bx7_pistas_brazos_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """BX7-Velocidad-Pistas avec les BRAS en mouvement (mdp_brazos.py) : en bas, contre la poitrine (25 kg : épaule −1,0, coude 1,9),
  tendus (épaule −π/2) ou au hasard, avec la charge dans les mains; pour que la même politique tienne les cas de charge dans les bras
  de la vérification (debout, consigne nulle)."""
  from mjlab.managers.event_manager import EventTermCfg as EvCfg
  from . import mdp_brazos as B
  cfg = bx7_pistas_env_cfg(play=play)
  cfg.events["brazos_reset"] = EvCfg(func=B.brazos_reset, mode="reset")
  cfg.events["brazos_paso"] = EvCfg(func=B.brazos_paso, mode="step")
  return cfg


def bx7_pistas_ciega_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """BX7-Velocidad-Pistas-Brazos SANS la grille de hauteurs (ni dans l'acteur ni dans le critique) : l'observation est celle de
  BX7-Velocidad-Carga (70 / la même pour le critique); on peut donc partir du point de contrôle de la politique sur le plat, qui marche
  déjà bien, et l'ajuster sur le terrain des pistes avec les bras en mouvement (journal 80 : les deux politiques avec grille entraînées
  à partir de zéro ont fini par ne plus suivre la vitesse sur le plat)."""
  cfg = bx7_pistas_brazos_env_cfg(play=play)
  cfg.scene.sensors = tuple(s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan")
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]
  return cfg


def bx7_pistas_gradual_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Le terrain des pistes SANS grille de hauteurs et SANS bras en mouvement (bras pendants avec 0-12,5 kg par main, comme
  BX7-Velocidad-Carga, qui marche), avec le curriculum de terrain à partir du niveau 0 et sans curriculum de consignes (journal 84,
  E70) : l'aveugle avec tout à la fois -environnements répartis d'entrée dans les niveaux 0-5 (max_init_terrain_level 5 de mjlab),
  bras tendus avec jusqu'à 12,5 kg par main et consignes jusqu'à 2 m/s dès l'itération 5 000- a fini immobile (0,00 m/s quelle que
  soit la consigne dans notre MuJoCo; niveau de terrain moyen 0,006). Même observation que celle du plat et que l'aveugle."""
  cfg = bx7_pistas_env_cfg(play=play)
  cfg.scene.sensors = tuple(s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan")
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]
  if not play:
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.curriculum.pop("command_vel", None)
  return cfg


# tolérance de posture EN MARCHANT plus serrée pour la suite bien droite (journal 84) : la progressive marche accroupie (bassin à
# 0,74-0,78 m sans charge, 0,62-0,65 avec 25 kg, contre 0,85 pour celle du plat) et, avec 25 kg, franchit le seuil de chute de la
# série de jalons (0,61 m, talla.py); accroupie, elle demande en plus davantage de couple au genou et à la cheville
STD_ANDAR_ERGUIDA = {r".*cadera_pitch.*": 0.2, r".*rodilla.*": 0.2, r".*tobillo_pitch.*": 0.15}


def bx7_pistas_gradual_erguida_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """BX7-Velocidad-Pistas-Gradual avec une posture de marche plus proche de la référence (hanche et genou 0,2 rad, cheville 0,15;
  avant 0,3 / 0,35 / 0,25) : pour poursuivre la progressive sans qu'elle marche accroupie."""
  cfg = bx7_pistas_gradual_env_cfg(play=play)
  std = dict(cfg.rewards["pose"].params["std_walking"])
  for patron, valor in STD_ANDAR_ERGUIDA.items():
    if patron in std:
      std[patron] = valor
  cfg.rewards["pose"].params["std_walking"] = std
  return cfg


DESPEJE_ALTO = 0.15


def bx7_pistas_ciega_alta_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """BX7-Velocidad-Pistas-Ciega avec un dégagement du pied de 0,15 m (0,10 dans mjlab) dans `foot_clearance` et `foot_swing_height`
  (journal 83) : la politique du plat lève la plante de 4,3 cm en moyenne pendant le vol (Metrics/peak_height_mean 0,043) et les pistes
  ont des boîtes de 5-12 cm à enjamber sans les voir. Même observation que l'aveugle : on l'ajuste à partir du même point de contrôle du
  plat; candidate en parallèle avec l'aveugle."""
  cfg = bx7_pistas_ciega_env_cfg(play=play)
  for nombre in ("foot_clearance", "foot_swing_height"):
    cfg.rewards[nombre].params["target_height"] = DESPEJE_ALTO
  return cfg
