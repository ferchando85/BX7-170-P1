"""Vitesse demandée par chaque articulation du P1 (25-11-2026, pour arrêter le choix des moteurs : MOTORES_P1.md).

validar_p1.py et c_terreno.py enregistrent le couple (pointe, p99,5, valeur efficace sur 30 s), mais pas la vitesse. Ce script refait les
mêmes cas avec les mêmes politiques, le même modèle maillé, l'enveloppe couple-vitesse et le losange de la cheville (validar_p1.caso tel
quel) et enregistre, par articulation, la vitesse p99,5 et maximale (rad/s) que calcule déjà cargas_170.Medidor, ainsi que celle de chaque
GIM de la cheville à travers le losange (angle de chaque manivelle, tobillo_p1.manivela, dérivé dans le temps).

Cas :
  - les deux politiques de terrain à 0,5 m/s (celles qu'utilise le sélecteur C : c_terreno.py) : A de terrain sans charge (plat, dalles,
    parcours, 4 poussées) et B de terrain avec 30 kg (charge, parcours avec charge);
  - A5 sur le plat à 1,76 m/s (consigne 2,0, la croisière thermique) et à 2,01 m/s (consigne 2,35, le sprint de SPRINT_TERMICO.md).

Utilisation : python velocidades_p1.py  → resultados/velocidades_p1.json
Note : l'enveloppe est active; une articulation ne peut donc pas dépasser la vitesse à vide de son moteur. Si le p99,5 l'atteint,
l'articulation est à la limite (et non qu'elle « en demande plus »).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
P1 = AQUI.parent
sys.path.insert(0, str(AQUI))
import validar_p1 as V  # noqa: E402

POL = V.RL / "politicas"
CASOS = [
    ("P1-Terreno-Brazos_08-BX7-170-P1_2026-11-12.onnx", "P1-Terreno-Brazos", 0.5,
     ["plano", "losas", "curso", "empujon_frente_8.0", "empujon_frente_8.25", "empujon_lado_8.0", "empujon_lado_8.25"]),
    ("P1-Terreno-Carga_08-BX7-170-P1_2026-11-12.onnx", "P1-Terreno-Carga", 0.5, ["carga", "cursocarga"]),
    ("P1-Velocidad-Brazos_08-BX7-170-P1_2026-11-12f.onnx", "P1-Velocidad-Brazos", 2.0, ["plano"]),
    ("P1-Velocidad-Brazos_08-BX7-170-P1_2026-11-12f.onnx", "P1-Velocidad-Brazos", 2.35, ["plano"]),
]


def p995(x, dt):
    o = np.argsort(x)
    c = np.cumsum(dt[o]) / max(dt.sum(), 1e-9)
    return float(x[o][min(np.searchsorted(c, 0.995), len(o) - 1)])


def un_caso(onnx, tarea, vx, nombre):
    V.preparar()
    import cargas_170 as K
    import qp_cargas as Q
    import talla_p1 as T
    import tobillo_p1 as TB
    cap = {}
    Med0, Tob0 = K.Medidor, Q.Tobillo

    class Med(Med0):
        def resumen(self):
            r = super().resumen()
            cap["art"] = r[0]
            return r

    class Tob(Tob0):
        def motores(self):
            out = super().motores()
            vel = {}
            for s, reg in self.reg.items():
                R = np.array(reg)
                sg = T.NOMBRES[("right" if s == "der" else "left") + "_ankle_pitch_joint"]["signo"]
                sr = T.NOMBRES[("right" if s == "der" else "left") + "_ankle_roll_joint"]["signo"]
                p, r, dt = sg * R[:, 0], sr * R[:, 1], R[:, 4]
                if s == "izq":
                    r = -r
                sel = np.arange(0, len(R), 5)
                th = np.array([[TB.manivela(k, p[i], r[i]) for k in ("sup", "inf")] for i in sel])
                tt = np.cumsum(dt)[sel]
                w = np.abs(np.diff(th, axis=0) / np.diff(tt)[:, None])
                dd = np.diff(tt)
                for k, n in enumerate(("gim_sup", "gim_inf")):
                    vel[f"{n}_{s}"] = dict(w_p995=round(p995(w[:, k], dd), 2), w_max=round(float(w[:, k].max()), 2))
            cap["tobillo_vel"] = vel
            return out

    K.Medidor, Q.Tobillo = Med, Tob
    try:
        _, res = V.caso((nombre, str(POL / onnx), tarea, vx, 30.0, None))
    finally:
        K.Medidor, Q.Tobillo = Med0, Tob0
    art = {n: dict(w_p995=round(v["w_p995"], 2), w_max=round(v["w_max"], 2), w_rms=round(v["w_rms"], 2)) for n, v in cap["art"].items()}
    return dict(ok=res["ok"], dist=res["dist"], t=res["t"], v_media=round(res["dist"] / max(res["t"] - 2.0, 1e-9), 2) if res["t"] > 2 else None,
                art=art, tobillo_motores=cap.get("tobillo_vel", {}))


def main():
    out = dict(fecha=time.strftime("%Y-%m-%d %H:%M"), criterio="p99.5 y máximo de |velocidad| (rad/s), envolvente y rombo activos",
               casos={})
    for onnx, tarea, vx, casos in CASOS:
        for n in casos:
            clave = f"{tarea}@{vx}:{n}"
            t0 = time.time()
            out["casos"][clave] = un_caso(onnx, tarea, vx, n)
            print(clave, out["casos"][clave]["ok"], out["casos"][clave]["dist"], f"{time.time() - t0:.0f} s", flush=True)
    f = P1 / "resultados" / "velocidades_p1.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f)


if __name__ == "__main__":
    main()
