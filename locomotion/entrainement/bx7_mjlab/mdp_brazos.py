"""Bras qui bougent pendant la marche (tâche BX7-Velocidad-Pistas-Brazos, journal 79).

La politique de marche commande les 12 articulations des jambes; les bras (et la taille) sont tenus par leur PD. Dans la série de jalons
du Mk2, il y a des cas DEBOUT avec la charge utile dans les mains qui bougent les bras (cargas_170.py : carga_brazos = 25 kg contre la
poitrine avec l'épaule à −1,0 rad et le coude à 1,9 rad; carga_brazos_ext = 10 kg bras tendus, épaule à −π/2), et la politique ne les
tient que si elle a appris à s'équilibrer avec les bras dans une autre posture et la charge loin du corps. Cet événement (« step » : à
chaque pas, tous les environnements) déplace la CIBLE du PD des bras vers une posture visée à vitesse limitée et change cette posture
toutes les 3 à 8 s : en bas, contre la poitrine, tendus ou au hasard dans la plage. La politique voit la vraie posture des bras dans son
observation (joint_pos).
"""
import math

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

# posture visée (rad, absolue : le q0 des bras est 0) par articulation; les côtés sont nommés avec {l}
POSTURAS = {
  "abajo": {},
  "pecho": {"hombro_pitch_{l}": -1.0, "codo_pitch_{l}": 1.9},
  "extendidos": {"hombro_pitch_{l}": -math.pi / 2, "codo_pitch_{l}": 0.0},
}
PROB = (0.40, 0.25, 0.15, 0.20)      # en bas, poitrine, tendus, au hasard
AZAR = {"hombro_pitch_{l}": (-1.7, 0.3), "codo_pitch_{l}": (0.0, 2.1)}
AZAR_ROLL = {"izq": (-0.1, 0.3), "der": (-0.3, 0.1)}      # roulis de l'épaule, vers l'extérieur (plage en miroir)
ARTICULACIONES = tuple(f"{j}_{l}" for l in ("izq", "der") for j in ("hombro_pitch", "hombro_roll", "codo_pitch"))


def _estado(env, asset):
  st = getattr(env, "_bx7_brazos", None)
  if st is None:
    ids, nombres = asset.find_joints(ARTICULACIONES, preserve_order=True)
    n, k = env.num_envs, len(ids)
    dev = env.device
    st = dict(ids=torch.tensor(ids, dtype=torch.long, device=dev), nombres=list(nombres),
              meta=torch.zeros(n, k, device=dev), act=torch.zeros(n, k, device=dev),
              t=torch.zeros(n, device=dev))
    env._bx7_brazos = st
  return st


def _nueva_meta(st, env_ids, dev):
  m = len(env_ids)
  if m == 0:
    return
  meta = torch.zeros(m, len(st["ids"]), device=dev)
  u = torch.rand(m, device=dev)
  cortes = torch.cumsum(torch.tensor(PROB, device=dev), 0)
  clase = torch.bucketize(u, cortes)
  for i, nombre in enumerate(st["nombres"]):
    lado = nombre.rsplit("_", 1)[1]
    clave = nombre.replace(f"_{lado}", "_{l}")
    for c, post in enumerate(("abajo", "pecho", "extendidos")):
      v = POSTURAS[post].get(clave)
      if v is not None:
        meta[clase == c, i] = v
    sel = clase == 3
    if clave in AZAR:
      a, b = AZAR[clave]
      meta[sel, i] = a + (b - a) * torch.rand(int(sel.sum()), device=dev)
    elif clave == "hombro_roll_{l}":
      a, b = AZAR_ROLL[lado]
      meta[sel, i] = a + (b - a) * torch.rand(int(sel.sum()), device=dev)
  st["meta"][env_ids] = meta


def brazos_paso(env, env_ids, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), t_cambio=(3.0, 8.0), vel_max=1.5):
  """À chaque pas : compte à rebours, nouvelle posture visée au besoin, cible vers la posture visée à ≤ vel_max rad/s."""
  asset = env.scene[asset_cfg.name]
  st = _estado(env, asset)
  dt = env.step_dt
  st["t"] -= dt
  cambiar = torch.nonzero(st["t"] <= 0.0).flatten()
  if len(cambiar):
    _nueva_meta(st, cambiar, env.device)
    st["t"][cambiar] = t_cambio[0] + (t_cambio[1] - t_cambio[0]) * torch.rand(len(cambiar), device=env.device)
  st["act"] += torch.clamp(st["meta"] - st["act"], -vel_max * dt, vel_max * dt)
  asset.set_joint_position_target(st["act"], joint_ids=st["ids"])


def brazos_reset(env, env_ids, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
  """Au début d'un épisode : bras en bas et première posture visée dans 1 à 4 s."""
  asset = env.scene[asset_cfg.name]
  st = _estado(env, asset)
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  st["act"][env_ids] = 0.0
  st["meta"][env_ids] = 0.0
  st["t"][env_ids] = 1.0 + 3.0 * torch.rand(len(env_ids), device=env.device)
  asset.set_joint_position_target(st["act"][env_ids], joint_ids=st["ids"], env_ids=env_ids)
