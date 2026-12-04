"""Sprint et croisière du P1 gouvernés par la température ESTIMÉE de la cheville (BX7, 12-11 et 22-11).

Gouverneur (sans rien entraîner : la politique A5 marche déjà de 0 à 2,2 m/s; ce qui change, c'est la consigne de vitesse qu'elle reçoit) :
  1. Estimateur : le modèle à deux nœuds de termico_p1 sur chacun des 4 GIM de la cheville, alimenté par le couple que le robot envoie à
     chaque moteur (jacobien du losange, toutes les 2 ms). C'est ce dont disposerait le vrai robot avec le courant de chaque moteur.
  2. Carte : pour chaque consigne candidate, le couple quadratique moyen de chaque moteur en régime établi (balayage de termico_p1, mesuré).
  3. Toutes les 0,5 s, pour chaque consigne candidate ≤ celle de l'opérateur, prédit la température des 4 bobinages dans H s si l'on passait
     à cette consigne à partir des températures estimées MAINTENANT, et choisit la plus rapide qui ne dépasse pas T_lim − 2 K (pour la
     consigne en cours, le couple des 3 dernières secondes s'il est pire que celui de la carte : démarrages et freinages chauffent plus que
     le régime établi). Si aucune ne convient, la plus froide.
     C'est pourquoi il décide selon la température : à froid, le sprint dure plus longtemps qu'avec le moteur chaud (après une rampe), et en
     allant lentement, la réserve se reconstitue d'elle-même.
  4. Hystérésis : pour REVENIR à une consigne plus rapide, il faut qu'elle tienne H_subir = 30 s avec 3 K de marge de plus et 5 s depuis
     le dernier changement (sinon, ça monte et descend toutes les quelques secondes).
  5. Transition : la consigne réelle s'approche de celle choisie à 0,4 m/s² au maximum (ralentir d'un coup, c'est là qu'un robot trébuche).

Scénarios (plat, modèle maillé, enveloppe et losange, 35 °C ambiant, hypothèses S1-S6 de termico_p1) :
  frio       l'opérateur demande 2 m/s pendant 300 s, moteurs froids
  caliente   la même chose avec les moteurs à 65 °C au départ (comme après une rampe ou un tronçon avec charge)
  recupera   2 m/s 150 s, puis 0,45 m/s 60 s (lentement), puis 2 m/s 90 s
  recupera_parado   la même chose, mais à l'arrêt (consigne 0) pendant les 60 s du milieu

Utilisation : python sprint_termico.py [--escenarios frio,caliente,recupera] [--video] → resultados/sprint_termico.json, renders/p1_sprint_*.png
"""
import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import termico_p1 as TM

AQUI = Path(__file__).resolve().parent
P1 = AQUI.parent
RES = P1 / "resultados"
H, H_SUBIR, MARGEN, ACEL, CADA = 15.0, 30.0, 2.0, 0.4, 0.5
SUBIR_EXTRA, ESPERA = 3.0, 5.0      # pour monter de consigne : 3 K de marge de plus et 5 s depuis le dernier changement
SPRINT, LENTO = 2.35, 0.5            # consignes de la A5 qui donnent 2,01 et 0,45 m/s réels


def mapa():
    """{consigne : τ² de régime par moteur (4)} du balayage de la A5 (les lignes de 60 s l'emportent sur celles de 30 s)."""
    filas = {}
    for f in ("termico_barrido_P1-Velocidad-Brazos_2026-11-12f.json", "termico_barrido_A5_60s.json"):
        for r in json.loads((RES / f).read_text())["filas"]:
            if not r["cae"]:
                filas[r["orden"]] = dict(v=r["v_real"], tau2=np.array([r["rms_sim"][k] ** 2 for k in TM.TOB]))
    return dict(sorted(filas.items()))


def predecir(motores, tau2_de, desde, hasta, h, dt=0.25):
    """Température maximale de bobinage des 4 moteurs dans h s si la consigne passe de « desde » à « hasta » avec la rampe ACEL (en passant
    par les consignes intermédiaires, qui peuvent chauffer davantage : avec la A5, de 0,66 à 1,40 m/s), puis s'y maintient; depuis l'état actuel."""
    Tb = np.array([g.Tb for g in motores])
    Tc = np.array([g.Tc for g in motores])
    Ta = motores[0].T_amb
    f2 = TM.SUP["factor_par"] ** 2
    peor = Tb.max()
    o = desde
    for _ in range(int(h / dt)):
        o += float(np.clip(hasta - o, -ACEL * dt, ACEL * dt))
        P = TM.p_cobre(f2 * tau2_de(o), Tb)
        q_bc = (Tb - Tc) / TM.R_BC
        Tb = Tb + dt * (P - q_bc) / TM.SUP["C_bob"]
        Tc = Tc + dt * (q_bc - (Tc - Ta) / TM.R_CA) / TM.SUP["C_cuerpo"]
        peor = max(peor, Tb.max())
    return float(peor)


def operador(esc, t):
    if esc == "recupera":
        return SPRINT if t < 150 or t >= 210 else LENTO
    if esc == "recupera_parado":
        return SPRINT if t < 150 or t >= 210 else 0.0
    return SPRINT


class Gobernador:
    def __init__(self, M, T0=None):
        self.M = M
        self.motores = [TM.Gim(T0=T0) for _ in range(4)]
        self.elegida = 0.0
        self.orden = 0.0
        self.t_ult = -1.0
        self.ordenes = np.array(list(M))
        self.tabla = np.array([M[o]["tau2"] for o in M])
        self.ultimos = []                 # τ² mesurés sur les 3 dernières secondes (la marche ACTUELLE, avec ses démarrages et freinages)

    def estimar(self, tau2, dt):
        if abs(self.orden - self.elegida) > 1e-6:
            self.ultimos = []             # en rampe : la mesure n'est pas la marche en régime établi
        self.ultimos = (self.ultimos + [np.asarray(tau2)])[-150:]
        return [g.paso(t2, dt) for g, t2 in zip(self.motores, tau2)]

    def tau2(self, o):
        """Carte de régime interpolée sur la consigne; sur la consigne en cours (depuis 3 s), le pire entre la carte et la mesure."""
        os_ = self.ordenes
        t2 = np.array([np.interp(o, os_, self.tabla[:, i]) for i in range(4)])
        if abs(o - self.orden) < 0.02 and abs(self.orden - self.elegida) < 1e-6 and len(self.ultimos) >= 150:
            t2 = np.maximum(t2, np.mean(self.ultimos, axis=0))
        return t2

    def decidir(self, t, v_op):
        if t - self.t_ult >= CADA:
            self.t_ult = t
            cand = [o for o in self.M if o <= v_op + 1e-9]
            lim = TM.SUP["T_lim"] - MARGEN
            puede_subir = t - getattr(self, "t_cambio", -1e9) >= ESPERA

            def vale(o):
                if o > self.elegida:
                    return puede_subir and predecir(self.motores, self.tau2, self.orden, o, H_SUBIR) <= lim - SUBIR_EXTRA
                return predecir(self.motores, self.tau2, self.orden, o, H) <= lim
            buenas = [o for o in cand if vale(o)]
            antes = self.elegida
            if buenas:
                self.elegida = max(buenas)
            else:
                self.elegida = min(cand, key=lambda o: predecir(self.motores, self.tau2, self.orden, o, H))
            if self.elegida != antes:
                self.t_cambio = t
        paso = ACEL * 0.02
        self.orden += float(np.clip(self.elegida - self.orden, -paso, paso))
        return self.orden


def escenario(args):
    esc, seg, video = args
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    M = mapa()
    mc = TM.Marcha(vx0=0.0)
    gob = Gobernador(M, T0=65.0 if esc == "caliente" else None)
    reg = []
    E = 0.0
    L = None
    rec = None
    from lamina_sim import Lamina
    L = Lamina(mc.c.m, f"BX7-170-P1 · sprint térmico · escenario «{esc}» · A5 en llano · 35 °C · modelo de mallas, envolvente y rombo")
    if video:
        import mujoco
        import subprocess
        rr = mujoco.Renderer(mc.c.m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.distance, cam.azimuth, cam.elevation = 3.4, 120, -12
        rec = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x480", "-r", "12.5",
                                "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "28",
                                str(P1 / "renders" / f"p1_sprint_{esc}.mp4")], stdin=subprocess.PIPE)
    fotos_hechas = set()
    gob_t_baja = 0.0
    t = 0.0
    x_prev = 0.0
    v_f = 0.0
    for k in range(int(seg / 0.02)):
        v_op = operador(esc, t)
        o = gob.decidir(t, v_op)
        r = mc.paso(o)
        Tb = gob.estimar(r["tau2"], 0.02)
        E += (r["P_motores"] + 110.0) * 0.02
        t += 0.02
        x = mc.x()
        v_f += 0.02 / 1.0 * ((x - x_prev) / 0.02 - v_f)          # vitesse filtrée (1 s)
        x_prev = x
        if k % 10 == 0:
            reg.append([round(t, 2), round(v_op, 2), round(gob.elegida, 2), round(o, 3), round(v_f, 3), round(x, 2)]
                       + [round(v, 2) for v in Tb])
        if True:
            clave = None
            if t > 30 and "sprint" not in fotos_hechas and gob.elegida >= SPRINT:
                clave = "sprint"
            elif "baja" not in fotos_hechas and gob.elegida < SPRINT and t > 5 and o < SPRINT - 0.15:
                clave = "baja"
            elif "baja" in fotos_hechas and "crucero" not in fotos_hechas and t > gob_t_baja + 20:
                clave = "crucero"
            elif esc.startswith("recupera") and "despacio" not in fotos_hechas and t > 190:
                clave = "despacio"
            elif esc.startswith("recupera") and "segundo sprint" not in fotos_hechas and t > 225:
                clave = "segundo sprint"
            elif "final" not in fotos_hechas and t > seg - 0.5:
                clave = "final"
            if clave:
                if clave == "baja":
                    gob_t_baja = t
                fotos_hechas.add(clave)
                L.foto(mc.c.d, mc.c.d.xpos[mc.c.pelvis], f"t = {t:.1f} s · {clave} · orden {o:.2f} · v {v_f:.2f} m/s · T máx bobinado "
                                                          f"{max(Tb):.1f} °C")
        if rec is not None and k % 4 == 0:
            cam.lookat[:] = [mc.c.d.xpos[mc.c.pelvis][0], mc.c.d.xpos[mc.c.pelvis][1], 0.85]
            rr.update_scene(mc.c.d, cam)
            rec.stdin.write(rr.render().tobytes())
        if mc.caido():
            break
    if rec is not None:
        rec.stdin.close()
        rec.wait()
    L.guardar(P1 / "renders" / f"p1_sprint_{esc}_lamina.png")
    R = np.array(reg)
    Tmax = R[:, 6:].max(axis=1)
    sprint = R[:, 2] >= SPRINT
    # durée du premier tronçon de sprint (depuis que la consigne choisie est celle du sprint jusqu'à ce que le gouverneur la quitte)
    i0 = int(np.argmax(sprint)) if sprint.any() else None
    i1 = (i0 + int(np.argmax(~sprint[i0:]))) if i0 is not None and (~sprint[i0:]).any() else None
    return esc, dict(cae=bool(mc.caido()), t=round(t, 1), dist=round(mc.x(), 1), T_max=round(float(Tmax.max()), 2),
                     sprint_s=(round(float(R[i1, 0] - R[i0, 0]), 1) if i1 is not None else None) if i0 is not None else 0.0,
                     T_al_bajar=round(float(Tmax[i1]), 2) if i1 is not None else None,
                     v_crucero=round(float(np.mean(R[(R[:, 0] > (R[i1, 0] + 20 if i1 else 1e9)) & (R[:, 1] >= SPRINT), 4])), 3)
                     if i1 is not None and ((R[:, 0] > R[i1, 0] + 20) & (R[:, 1] >= SPRINT)).any() else None,
                     energia_Wh=round(E / 3600, 1), serie=reg)


def resumen_recupera(r):
    """Deuxième sprint du scénario « recupera » : sa durée après 60 s à basse vitesse."""
    R = np.array(r["serie"])
    tras = R[R[:, 0] >= 210]
    s = tras[:, 2] >= SPRINT
    if not s.any():
        return dict(segundo_sprint_s=0.0)
    i0 = int(np.argmax(s))
    i1 = i0 + int(np.argmax(~s[i0:])) if (~s[i0:]).any() else len(s) - 1
    lento = R[(R[:, 0] >= 150) & (R[:, 0] < 210)]
    return dict(T_antes_de_lento=round(float(R[R[:, 0] < 150][-1, 6:].max()), 2), T_tras_lento=round(float(lento[-1, 6:].max()), 2),
                segundo_sprint_s=round(float(tras[i1, 0] - tras[i0, 0]), 1), segundo_sprint_hasta_el_final=bool(s[i1]))


def grafica(res, ruta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, len(res), figsize=(5.2 * len(res), 6.4), sharex="col", squeeze=False)
    for j, (esc, r) in enumerate(res.items()):
        R = np.array(r["serie"])
        a = ax[0, j]
        a.plot(R[:, 0], R[:, 1], color="#999999", lw=1, ls="--", label="consigne de l'opérateur")
        a.plot(R[:, 0], R[:, 3], color="#1f5fa8", lw=1.5, label="consigne du gouverneur")
        a.plot(R[:, 0], R[:, 4], color="#d9822b", lw=1, label="vitesse réelle (moyenne 1 s)")
        a.set_title(f"«{esc}»" + (" · CHUTE" if r["cae"] else ""))
        a.set_ylabel("m/s")
        a.grid(alpha=0.3)
        a.set_ylim(0, 2.8)
        b = ax[1, j]
        for i, n in enumerate(TM.TOB):
            b.plot(R[:, 0], R[:, 6 + i], lw=1.2, label=f"moteur {n.replace('_', ' ')}")
        b.axhline(TM.SUP["T_lim"], color="#b00020", lw=1, ls=":", label="limite 80 °C")
        b.set_ylabel("bobinage estimé (°C)")
        b.set_xlabel("temps (s)")
        b.grid(alpha=0.3)
        b.set_ylim(30, 85)
    ax[0, 0].legend(fontsize=8, loc="lower right")
    ax[1, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("BX7-170-P1 : sprint gouverné par la température estimée des moteurs de la cheville (politique A, sol plat, 35 °C, hypothèses S1-S6)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--escenarios", default="frio,caliente,recupera")
    ap.add_argument("--seg", type=float, default=300.0)
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    escs = a.escenarios.split(",")
    with Pool(len(escs)) as pool:
        res = dict(pool.map(escenario, [(e, a.seg, a.video) for e in escs]))
    for e in ("recupera", "recupera_parado"):
        if e in res:
            res[e]["recuperacion"] = resumen_recupera(res[e])
    out = dict(fecha=time.strftime("%Y-%m-%d %H:%M"), politica=TM.A5.name, gobernador=dict(H=H, H_subir=H_SUBIR, margen_K=MARGEN,
               acel_m_s2=ACEL, cada_s=CADA, sprint=SPRINT, lento=LENTO), supuestos=TM.SUP,
               columnas=["t", "orden_operador", "orden_elegida", "orden_rampa", "v_real_1s", "x"] + [f"Tb_{n}" for n in TM.TOB],
               escenarios=res)
    f = RES / "sprint_termico.json"
    if f.exists():                                   # les scénarios exécutés sont ajoutés ou remplacés; les autres sont conservés
        viejo = json.loads(f.read_text())["escenarios"]
        viejo.update(res)
        res = out["escenarios"] = viejo
    f.write_text(json.dumps(out, indent=1))
    grafica(res, P1 / "renders" / "p1_sprint_termico_curvas.png")
    for e, r in res.items():
        print(e, {k: v for k, v in r.items() if k != "serie"})
    print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
