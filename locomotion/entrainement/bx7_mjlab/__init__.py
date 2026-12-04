"""Tâches mjlab du BX7. Importer ce paquet les enregistre."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfg import bx7_carga_env_cfg, bx7_flat_env_cfg, bx7_pistas_brazos_env_cfg, bx7_pistas_ciega_alta_env_cfg, bx7_pistas_ciega_env_cfg, bx7_pistas_env_cfg, bx7_pistas_gradual_env_cfg, bx7_pistas_gradual_erguida_env_cfg, bx7_rough_env_cfg
from .rl_cfg import bx7_ppo_runner_cfg

register_mjlab_task(
  task_id="BX7-Velocidad-Plano",
  env_cfg=bx7_flat_env_cfg(),
  play_env_cfg=bx7_flat_env_cfg(play=True),
  rl_cfg=bx7_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="BX7-Velocidad-Terreno",
  env_cfg=bx7_rough_env_cfg(),
  play_env_cfg=bx7_rough_env_cfg(play=True),
  rl_cfg=bx7_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Marche sur le plat avec 0–25 kg dans les mains (le cas qui dimensionne le genou du Mk2).
register_mjlab_task(
  task_id="BX7-Velocidad-Carga",
  env_cfg=bx7_carga_env_cfg(),
  play_env_cfg=bx7_carga_env_cfg(play=True),
  rl_cfg=bx7_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Marche avec perception du terrain et charge dans les mains sur un terrain comme celui des pistes des jalons (journal 79).
register_mjlab_task(
  task_id="BX7-Velocidad-Pistas",
  env_cfg=bx7_pistas_env_cfg(),
  play_env_cfg=bx7_pistas_env_cfg(play=True),
  rl_cfg=bx7_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="BX7-Velocidad-Pistas-Brazos",
  env_cfg=bx7_pistas_brazos_env_cfg(),
  play_env_cfg=bx7_pistas_brazos_env_cfg(play=True),
  rl_cfg=bx7_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="BX7-Velocidad-Pistas-Ciega",
  env_cfg=bx7_pistas_ciega_env_cfg(),
  play_env_cfg=bx7_pistas_ciega_env_cfg(play=True),
  rl_cfg=bx7_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Le terrain des pistes sans grille et sans bras en mouvement, avec des curriculums progressifs (journal 84).
register_mjlab_task(
  task_id="BX7-Velocidad-Pistas-Gradual",
  env_cfg=bx7_pistas_gradual_env_cfg(),
  play_env_cfg=bx7_pistas_gradual_env_cfg(play=True),
  rl_cfg=bx7_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# La progressive avec une posture de marche plus serrée, pour la poursuivre bien droite (journal 84).
register_mjlab_task(
  task_id="BX7-Velocidad-Pistas-Erguida",
  env_cfg=bx7_pistas_gradual_erguida_env_cfg(),
  play_env_cfg=bx7_pistas_gradual_erguida_env_cfg(play=True),
  rl_cfg=bx7_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# L'aveugle avec un dégagement du pied de 0,15 m (journal 83) : candidate en parallèle.
register_mjlab_task(
  task_id="BX7-Velocidad-Pistas-Ciega-Alta",
  env_cfg=bx7_pistas_ciega_alta_env_cfg(),
  play_env_cfg=bx7_pistas_ciega_alta_env_cfg(play=True),
  rl_cfg=bx7_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)



# BX7-170-P1 (12-11-2026) : ses tâches n'existent qu'avec son robot (BX7_RL_DIR=08-…); le Mk2 et le Mk1-B ne les voient pas.
from .robot import ROBOT_DIR as _ROBOT_DIR  # noqa: E402

if _ROBOT_DIR.startswith("08-"):
  from .p1_env_cfg import p1_brazos_env_cfg, p1_carga_brazos_env_cfg, p1_carga_env_cfg, p1_correr_env_cfg  # noqa: E402

  for _tid, _fn in (("P1-Velocidad-Brazos", p1_brazos_env_cfg), ("P1-Velocidad-Carga", p1_carga_env_cfg),
                    ("P1-Velocidad-Carga-Brazos", p1_carga_brazos_env_cfg), ("P1-Velocidad-Correr", p1_correr_env_cfg)):
    register_mjlab_task(task_id=_tid, env_cfg=_fn(), play_env_cfg=_fn(play=True), rl_cfg=bx7_ppo_runner_cfg(),
                        runner_cls=VelocityOnPolicyRunner)
  # terrain (12-11) : les trois mêmes, aveugles, sur le terrain des pistes; elles repartent de leur point de contrôle sur le plat
  for _tid, _fn in (("P1-Terreno-Brazos", p1_brazos_env_cfg), ("P1-Terreno-Carga", p1_carga_env_cfg),
                    ("P1-Terreno-Carga-Brazos", p1_carga_brazos_env_cfg)):
    register_mjlab_task(task_id=_tid, env_cfg=_fn(terreno=True), play_env_cfg=_fn(play=True, terreno=True),
                        rl_cfg=bx7_ppo_runner_cfg(), runner_cls=VelocityOnPolicyRunner)

