"""Tâches du BX7-170-P1 (étapes 5-8 du plan de simulation). Elles ne sont enregistrées qu'avec BX7_RL_DIR=08-…
(bx7_mjlab/__init__.py) : le Mk2 et le Mk1-B ne les voient pas.

Exigence produit (BX7, 12-11-2026) : « quand il marche sans charge ou quand il court, il doit pouvoir bouger les bras, et quand il porte
quelque chose, non ».
  P1-Velocidad-Brazos       (politique A) sans charge; la politique bouge les JAMBES ET LES BRAS (épaule et coude) : balancement libre.
  P1-Velocidad-Carga        (politique B) avec 0–15 kg dans chaque main; seulement les jambes; bras immobiles et fermes en bas (la tâche
                            de charge maison, bx7_carga_env_cfg, appliquée au P1).
  P1-Velocidad-Carga-Brazos (politique C, celle que demande le produit) une seule politique : l'observation porte la masse dans les mains
                            et l'action inclut les bras; avec charge, les bras sont récompensés immobiles dans leur posture; sans charge, libres.
  P1-Velocidad-Correr       (étape 8) la A avec des consignes de vitesse élevées.
Sur terrain plat pour commencer (le terrain accidenté, dans une deuxième série avec le même code : rough_env_cfg).
"""
import torch

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from mjlab.envs.mdp.terminations import root_height_below_minimum
from mjlab.managers.termination_manager import TerminationTermCfg

from .env_cfg import STD_ANDAR_ERGUIDA, bx7_carga_env_cfg, bx7_flat_env_cfg, bx7_rough_env_cfg
from .robot import ESCALA_ACCION, ESCALA_ACCION_TODAS, PIERNAS

BRAZOS = (r"hombro_pitch_.*", r"hombro_roll_.*", r"hombro_yaw_.*", r"codo_.*")
MANOS = ("carga_util_izq", "carga_util_der")


def _base(play: bool, carga: bool, terreno: bool):
  """Plat (maison : bx7_flat / bx7_carga) ou TERRAIN. Terrain = la recette qui a fonctionné sur le Mk2 (bx7_pistas_gradual_env_cfg) :
  le terrain des pistes (plat, escaliers montants et descendants de 3-14 cm, boîtes, rugueux ±3 cm, socles de 0-5 cm) SANS grille de
  hauteurs (même observation que sur le plat : on repart de la politique de plat qui marche déjà), curriculum de terrain depuis le
  niveau 0 et sans curriculum de consignes. Construit ici (et non avec bx7_pistas_gradual_env_cfg) parce que celle-ci met toujours le
  modèle avec charge dans les mains, et la politique A va sans charge."""
  if not terreno:
    return bx7_carga_env_cfg(play=play) if carga else bx7_flat_env_cfg(play=play)
  from mjlab.terrains import config as T
  cfg = bx7_rough_env_cfg(play=play, carga_en_manos=carga)
  tg = cfg.scene.terrain.terrain_generator
  tg.sub_terrains = {
    "llano": T.flat(proportion=0.15),
    "subir": T.pyramid_stairs(proportion=0.20, step_height_range=(0.03, 0.14), step_width=0.40, platform_width=2.5),
    "bajar": T.pyramid_stairs_inv(proportion=0.15, step_height_range=(0.03, 0.14), step_width=0.40, platform_width=2.5),
    "cajas": T.discrete_obstacles(proportion=0.25, obstacle_height_mode="fixed", obstacle_height_range=(0.03, 0.14),
                                  obstacle_width_range=(0.3, 0.6), num_obstacles=24, platform_width=1.5),
    "rugoso": T.random_rough(proportion=0.15, noise_range=(0.0, 0.03)),
    "bases": T.box_random_grid(proportion=0.10, grid_width=0.5, grid_height_range=(0.0, 0.05), platform_width=1.5),
  }
  cfg.scene.sensors = tuple(x for x in (cfg.scene.sensors or ()) if x.name != "terrain_scan")
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]
  if not play:
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.curriculum.pop("command_vel", None)
  return cfg


def _accion_con_brazos(cfg):
  accion = cfg.actions["joint_pos"]
  assert isinstance(accion, JointPositionActionCfg)
  accion.actuator_names = PIERNAS + BRAZOS
  # jambes avec leur échelle maison (0,25·couple/kp par groupe); bras avec la même règle
  accion.scale = {**ESCALA_ACCION, **{e: v for e, v in ESCALA_ACCION_TODAS.items() if e in BRAZOS}}
  return cfg


BRACEO = ("hombro_pitch_der", "hombro_pitch_izq", "cadera_pitch_der", "cadera_pitch_izq")


def braceo(env, command_name: str = "twist", ganancia: float = 0.8, std: float = 0.25, v_min: float = 0.2,
           asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """Récompense (0..1) de balancement des bras en marchant : chaque bras accompagne la jambe OPPOSÉE (épaule_droite ≈ gain · hanche_gauche
  et inversement, en écart à la posture de repos; dans la convention maison, les deux sont négatifs vers l'avant). Seulement quand la
  consigne demande de bouger (> v_min); à l'arrêt, rien. Sans ce terme, la politique A (12-11, 3000 itérations) gardait les bras presque
  immobiles (0,04-0,07 rad de course d'épaule) : les bouger ne lui apportait rien."""
  asset = env.scene[asset_cfg.name]
  nombres = list(asset.joint_names)
  ids = [nombres.index(n) for n in BRACEO]
  q = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
  hd, hi, cd, ci = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  err = torch.square(hd - ganancia * ci) + torch.square(hi - ganancia * cd)
  orden = env.command_manager.get_command(command_name)
  moviendo = torch.linalg.norm(orden[:, :2], dim=1) > v_min
  return torch.where(moviendo, torch.exp(-err / std ** 2), torch.zeros_like(err))


def _con_braceo(cfg, peso: float = 0.5, ganancia: float = 2.0):
  """Balancement avec un gain de 2 (12-11, deuxième série de A) : avec 0,8, la politique le satisfaisait en bougeant la hanche de
  seulement 0,13 rad et les épaules de 0,05-0,09 rad, à petits pas rapides, bras collés. Avec 2, le bras parcourt le double de la hanche
  opposée. Et la récompense de temps en l'air de mjlab (laissée à 0 dans la tâche maison) à 0,5, avec un vol de 0,05-0,6 s, pour
  allonger le pas."""
  cfg.rewards["braceo"] = RewardTermCfg(func=braceo, weight=peso, params={"ganancia": ganancia})
  cfg.rewards["air_time"].weight = 0.5
  cfg.rewards["air_time"].params["threshold_max"] = 0.6
  return cfg


def p1_brazos_env_cfg(play: bool = False, terreno: bool = False):
  """Politique A : sans charge utile (ni dans le tronc ni dans les mains), jambes et bras dans l'action, avec récompense de balancement."""
  cfg = _base(play, carga=False, terreno=terreno)
  cfg.events.pop("carga_util", None)
  return _postura_fija(_con_braceo(_accion_con_brazos(cfg)))


def postura_fuera_de_accion(env, env_ids, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
  """Cible de position des articulations qui NE sont PAS dans l'action = leur posture par défaut, à chaque pas. mjlab met à 0 la cible
  de toutes au redémarrage (entity/data.py) et seule l'action réécrit les siennes : avec le coude du P1 au repos à π/2 et l'épaule
  ouverte de ±0,15 (avec charge), la politique B s'entraînait avec les avant-bras qui montaient vers l'avant avec 15 kg (coude de 1,57 à
  0,54 en 0,2 s) et, dans notre MuJoCo, qui les maintient dans leur posture, elle tombait (E-P1-10). Ce que tient le validateur est ce
  qu'il faut entraîner."""
  asset = env.scene[asset_cfg.name]
  st = getattr(env, "_p1_fuera_accion", None)
  if st is None:
    accion = env.action_manager.get_term("joint_pos")
    en_accion = set(int(i) for i in accion._target_ids.tolist()) if hasattr(accion._target_ids, "tolist") else set()
    ids = torch.tensor([i for i in range(len(asset.joint_names)) if i not in en_accion], device=env.device, dtype=torch.long)
    st = env._p1_fuera_accion = ids
  if len(st):
    asset.set_joint_position_target(asset.data.default_joint_pos[:, st], joint_ids=st)


def _postura_fija(cfg):
  from mjlab.managers.event_manager import EventTermCfg as EvCfg
  cfg.events["postura_fuera_de_accion"] = EvCfg(func=postura_fuera_de_accion, mode="step")
  cfg.events["postura_fuera_de_accion_reset"] = EvCfg(func=postura_fuera_de_accion, mode="reset")
  return cfg


PELVIS_MIN_M = 0.80     # P1 debout : bassin à 1,046 m; le QP marche à 0,86-0,90 (genou à 31°)


def _erguida(cfg):
  """Contre le raccourci « tenir accroupi » (mesuré sur la première politique B, 12-11 : récompense de posture 0,0045 contre 0,48 pour la
  A, et dans notre MuJoCo les genoux cèdent à 1,4 rad et il tombe en 1,5 s) : une posture de marche plus serrée, comme la posture droite
  maison (STD_ANDAR_ERGUIDA), et l'épisode se termine si le bassin descend sous PELVIS_MIN_M (mjlab ne terminait qu'au basculement
  de 70°)."""
  std = dict(cfg.rewards["pose"].params["std_walking"])
  for patron, valor in STD_ANDAR_ERGUIDA.items():
    if patron in std:
      std[patron] = valor
  cfg.rewards["pose"].params["std_walking"] = std
  cfg.terminations["pelvis_baja"] = TerminationTermCfg(func=root_height_below_minimum, params={"minimum_height": PELVIS_MIN_M})
  return cfg


HOMBRO_ABIERTO_CARGA = 0.15


def _brazos_abiertos(cfg, ang: float = HOMBRO_ABIERTO_CARGA):
  """Avec charge, les bras pendent avec l'épaule ouverte de ±0,15 rad (gauche +, droite −), comme la règle C1 du Mk2 (BX7, 05-11 : épaule
  ouverte de 0,25 pour que les pinces n'entrent pas dans les ENCOS du genou). Sur le P1, l'ENCOS de roulis de la hanche est sur la pièce
  qui tourne avec le tangage de la hanche : en marchant, il heurtait les mains (la première B valide dans mjlab tombait dans notre MuJoCo
  parce que les mains heurtaient la hanche à 0,14 s; mjlab ne modélise pas ce contact). Mesuré sur le modèle maillé, avec le tangage de
  hanche de −0,9 à 0,7 rad : bras fermés −14,6 mm (contact), 0,10 → 28,5 mm, 0,15 → 55 mm, 0,25 → 110 mm."""
  robot = cfg.scene.entities["robot"]
  robot.init_state.joint_pos.update({r"hombro_roll_izq": ang, r"hombro_roll_der": -ang})
  return cfg


def p1_carga_env_cfg(play: bool = False, terreno: bool = False):
  """Politique B : la tâche de charge maison sur le P1 (0–15 kg par main, bras fermes en bas, jambes seulement), posture droite."""
  return _postura_fija(_brazos_abiertos(_erguida(_base(play, carga=True, terreno=terreno))))


# ---------------------------------------------------------------- politique C : une seule politique qui sait si elle porte une charge
def masa_manos(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=MANOS)) -> torch.Tensor:
  """Observation : masse dans chaque main (kg/15), celle du modèle de chaque environnement (la randomisation de la charge la change au
  démarrage; elle est lue comme mjlab la lit en randomisant, dr._core). Sur le vrai robot, c'est le signal de mode charge (ou
  l'estimation par le couple d'épaule)."""
  from mjlab.envs.mdp.dr._core import _get_entity_indices
  asset = env.scene[asset_cfg.name]
  idx = _get_entity_indices(asset.indexing, asset_cfg, "body", False)
  return env.sim.model.body_mass[:, idx] / 15.0


def brazos_quietos_con_carga(env, asset_cfg: SceneEntityCfg, manos_cfg: SceneEntityCfg, umbral_kg: float = 1.0,
                             std: float = 0.1) -> torch.Tensor:
  """Récompense (0..1) : avec charge dans les mains (> seuil), bras dans leur posture par défaut; sans charge, rien (bras libres)."""
  asset = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  q0 = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  err = torch.sum(torch.square(q - q0), dim=1)
  carga = masa_manos(env, manos_cfg).sum(dim=1) * 15.0 > umbral_kg
  return torch.where(carga, torch.exp(-err / std ** 2), torch.zeros_like(err))


FRACCION_VACIA_C = 0.5


def carga_manos_c(env, env_ids, ranges, asset_cfg: SceneEntityCfg, fraccion_vacia: float = FRACCION_VACIA_C):
  """Charge dans les mains pour la politique C : celle de la tâche maison (uniforme 0–15 kg par main) et, sur une fraction des robots,
  mains VIDES (0,01 kg). Avec l'uniforme seule, la somme des deux mains descend sous 1 kg sur ~0,4 % des robots : la C1 n'a presque
  jamais vu le cas sans charge, où elle doit balancer les bras (E-P1-11)."""
  from mjlab.envs.mdp import dr
  dr.body_mass(env, env_ids, ranges=ranges, asset_cfg=asset_cfg, operation="abs")
  ids = env_ids if env_ids is not None else torch.arange(env.num_envs, device=env.device)
  vacios = ids[torch.rand(len(ids), device=ids.device) < fraccion_vacia]
  if len(vacios):
    dr.body_mass(env, vacios, ranges=(0.01, 0.01), asset_cfg=asset_cfg, operation="abs")


def _fijar_campos(func):
  from mjlab.envs.mdp import dr
  func.model_fields, func.recompute = dr.body_mass.model_fields, dr.body_mass.recompute
  return func


_fijar_campos(carga_manos_c)


def p1_carga_brazos_env_cfg(play: bool = False, terreno: bool = False):
  cfg = _postura_fija(_brazos_abiertos(_erguida(_base(play, carga=True, terreno=terreno))))
  ev = cfg.events.get("carga_util")     # en « play », la tâche maison ne randomise pas
  if ev is not None:
    ev.func = carga_manos_c
    ev.params = {"asset_cfg": ev.params["asset_cfg"], "ranges": ev.params["ranges"]}
  _accion_con_brazos(cfg)
  for grupo in ("actor", "critic"):
    cfg.observations[grupo].terms["masa_manos"] = ObservationTermCfg(func=masa_manos,
                                                                     params={"asset_cfg": SceneEntityCfg("robot", body_names=MANOS)})
  # C2 (12-11) : avec un poids de 1,0 et sans balancement, la C1 a appris à rester IMMOBILE (suivi de vitesse 0,56-0,68 contre 1,25-1,31 pour
  # la B6; dans notre MuJoCo, 0,05 m en 30 s) : rester debout bras immobiles rapportait plus que marcher (E-P1-11). Poids 0,3, et le balancement
  # de la A (gain 2) seulement sans charge, poids 0,3 : avec charge, immobiles; sans charge, balancement.
  cfg.rewards["brazos_quietos_con_carga"] = RewardTermCfg(
    func=brazos_quietos_con_carga, weight=PESO_QUIETOS_C,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=BRAZOS), "manos_cfg": SceneEntityCfg("robot", body_names=MANOS),
            "std": STD_QUIETOS_C})
  cfg.rewards["braceo_sin_carga"] = RewardTermCfg(func=braceo_sin_carga, weight=PESO_BRACEO_C, params={"ganancia": 2.0, "manos_cfg": SceneEntityCfg("robot", body_names=MANOS)})
  return cfg


PESO_QUIETOS_C = 0.5      # C4 : bras plus immobiles avec charge (C3 : 0,11 rad d'épaule à 1 m/s)
PESO_BRACEO_C = 1.0      # C4 (12-11) : avec 0,6, la C3 balance sans charge de 0,17 rad à 1 m/s (A : 0,20-0,30) et avec charge de 0,11 : elle distingue, mais peu
STD_QUIETOS_C = 0.25     # C3 : avec 0,1 (somme de 8 articulations), la récompense de la C2 restait à 0,035 : pas de gradient


def braceo_sin_carga(env, ganancia: float = 2.0, umbral_kg: float = 1.0,
                     manos_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=MANOS)) -> torch.Tensor:
  """Le balancement de la A seulement quand les mains sont vides (≤ seuil) : l'autre moitié de l'exigence de la politique C."""
  vacio = masa_manos(env, manos_cfg).sum(dim=1) * 15.0 <= umbral_kg
  return torch.where(vacio, braceo(env, ganancia=ganancia), torch.zeros(env.num_envs, device=env.device))


def p1_correr_env_cfg(play: bool = False):
  """Étape 8 : la politique A avec des consignes de vitesse jusqu'à 2,5 m/s (courir); celles de la pose « running » de mjlab relâchent déjà la posture."""
  cfg = p1_brazos_env_cfg(play=play)
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.ranges.lin_vel_x = (-0.5, 2.5)
  return cfg
