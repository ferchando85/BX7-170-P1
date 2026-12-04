"""Entraîne le BX7 avec mjlab : enregistre les tâches du BX7 et appelle le `train` de mjlab.

  python train.py BX7-Velocidad-Plano --env.scene.num-envs 2048

Accepte les mêmes arguments que `uv run train` de mjlab (python train.py --help).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bx7_mjlab  # noqa: E402,F401  registra BX7-Velocidad-*
from mjlab.scripts.train import main  # noqa: E402

if __name__ == "__main__":
  main()
