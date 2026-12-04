"""Rejoue une politique entraînée du BX7 avec le `play` de mjlab (fonctionne sous macOS).

  python play.py BX7-Velocidad-Plano --checkpoint-file chemin/model_1500.pt
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bx7_mjlab  # noqa: E402,F401  registra BX7-Velocidad-*
from mjlab.scripts.play import main  # noqa: E402

if __name__ == "__main__":
  main()
