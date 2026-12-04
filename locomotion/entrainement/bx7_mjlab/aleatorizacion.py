"""Randomisation du domaine et retard d'actionneur du BX7 (bloc 3, 03-11-2026).

La STRUCTURE (ce qui est randomisé) suit la recette des robots qui marchent par apprentissage par renforcement : friction du pied, masse
et centre de masse du torse, masse des segments, gains PD, armature, biais d'encodeur, retard de commande et poussées. Les CHIFFRES sont
les nôtres : ils viennent de ce que nous savons (et ne savons pas) du robot et sont justifiés un à un.
"""

from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

import math

TORSO = "cintura"          # corps du tronc (batterie + calcul + charge utile)
ESLABONES = r"^(pierna|rodilla|tobillo|brazo|codo|muneca)_(izq|der)$"
ESLABONES_SIN_MANOS = r"^(pierna|rodilla|tobillo|brazo|codo)_(izq|der)$"   # avec la charge dans les mains
MANOS = ("muneca_izq", "muneca_der")

# --- tableau (min, max) -------------------------------------------------------
FRICCION_PIES = (0.4, 1.2)        # semelle en caoutchouc sur béton/parquet/carrelage mouillé
MASA_ESLABONES = (0.85, 1.15)     # la CAO v1 pesait +10 kg par rapport à l'inventaire (journal 61) : ±15 % par segment
# masse et inertie ensemble (pseudo-inertie de mjlab : masse × e^{2α}); body_mass ne changerait que la masse (05-11)
ALFA_ESLABONES = (0.5 * math.log(MASA_ESLABONES[0]), 0.5 * math.log(MASA_ESLABONES[1]))
CARGA_UTIL_KG = (0.0, 25.0)       # spécification arrêtée : jusqu'à 25 kg dans le torse
COM_TORSO = {0: (-0.03, 0.03), 1: (-0.03, 0.03), 2: (-0.05, 0.05)}   # m : batterie de 140 mm, charge mal centrée
GANANCIAS_PD = (0.85, 1.15)       # kp/kd du PD dans le moteur : ajustés sur banc; ±15 %
ARMADURA = (0.8, 1.2)             # armature = J·N² du catalogue, non mesurée
SESGO_ENCODER = (-0.01, 0.01)     # rad : zéro par goupilles d'étalonnage (±0,5°)
RETARDO_PASOS = (0, 3)            # pas de physique de 5 ms : CAN 250 Hz (4 ms) + commande 100 Hz (10 ms) → 0–15 ms
EMPUJON = {                       # Δv imposée au bassin (0,5 m/s · 63 kg ≈ 32 N·s)
  "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.2, 0.2),
  "roll": (-0.52, 0.52), "pitch": (-0.52, 0.52), "yaw": (-0.78, 0.78),
}
INTERVALO_EMPUJON_S = (1.0, 4.0)


def aplicar(cfg, *, geoms_pie, carga_util="torso", empujones=True, masa_manos=None):
  """Ajoute (ou remplace) les événements de randomisation dans un ManagerBasedRlEnvCfg.

  carga_util : "torso" (0–25 kg ajoutés au tronc), "manos" (la masse de chaque main entre `masa_manos` = (vide, avec 12,5 kg) : le
  modèle bx7_170_carga.xml porte la charge utile dans les mains, comme le cas marcha_carga de cargas_170.py) ou None.
  True/False = "torso"/None."""
  if carga_util is True:
    carga_util = "torso"
  ev = cfg.events
  ev["foot_friction"] = EventTermCfg(
    mode="startup", func=dr.geom_friction,
    params={"asset_cfg": SceneEntityCfg("robot", geom_names=geoms_pie),
            "operation": "abs", "ranges": FRICCION_PIES, "shared_random": True},
  )
  manos, rango_manos = (masa_manos if masa_manos and isinstance(masa_manos[0], (tuple, list)) else (MANOS, masa_manos))
  carga_en_munecas = carga_util == "manos" and tuple(manos) == MANOS      # ancien modèle : la charge ajoutée au poignet
  ev["masa_eslabones"] = EventTermCfg(
    mode="startup", func=dr.pseudo_inertia,
    params={"asset_cfg": SceneEntityCfg("robot", body_names=ESLABONES_SIN_MANOS if carga_en_munecas else ESLABONES),
            "alpha_range": ALFA_ESLABONES},
  )
  if carga_util == "torso":
    ev["carga_util"] = EventTermCfg(
      mode="startup", func=dr.body_mass,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=(TORSO,)),
              "operation": "add", "ranges": CARGA_UTIL_KG},
    )
  elif carga_util == "manos":
    assert masa_manos, "carga en las manos: masa_manos = (mano vacía, mano con su mitad de la carga) en kg"
    # la boîte de charge est presque ponctuelle (10 cm) et se trouve au centre de masse de la main chargée :
    # body_mass (sans toucher à l'inertie) correspond à une masse ponctuelle
    ev["carga_util"] = EventTermCfg(
      mode="startup", func=dr.body_mass,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=tuple(manos)), "operation": "abs", "ranges": tuple(rango_manos)},
    )
  ev["base_com"] = EventTermCfg(
    mode="startup", func=dr.body_com_offset,
    params={"asset_cfg": SceneEntityCfg("robot", body_names=(TORSO,)),
            "operation": "add", "ranges": COM_TORSO},
  )
  ev["ganancias_pd"] = EventTermCfg(
    mode="startup", func=dr.pd_gains,
    params={"asset_cfg": SceneEntityCfg("robot"), "kp_range": GANANCIAS_PD,
            "kd_range": GANANCIAS_PD, "operation": "scale"},
  )
  ev["armadura"] = EventTermCfg(
    mode="startup", func=dr.joint_armature,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            "operation": "scale", "ranges": ARMADURA},
  )
  ev["encoder_bias"] = EventTermCfg(
    mode="startup", func=dr.encoder_bias,
    params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": SESGO_ENCODER},
  )
  if empujones:
    ev["push_robot"].interval_range_s = INTERVALO_EMPUJON_S
    ev["push_robot"].params["velocity_range"] = dict(EMPUJON)
  else:
    ev.pop("push_robot", None)
  return cfg


def quitar(cfg):
  """Mode play/validation : sans randomisation ni poussées."""
  for k in ("masa_eslabones", "carga_util", "ganancias_pd", "armadura", "encoder_bias", "push_robot"):
    cfg.events.pop(k, None)
  return cfg
