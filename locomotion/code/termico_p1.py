"""Budget thermique de la cheville du P1 (sprint et croisière, BX7 12-11 et 22-11).

Modèle thermique à deux nœuds par GIM8108-48 du losange de la cheville, avec les données de la fiche technique et, là où la fiche ne
dit rien, l'hypothèse la plus prudente (indiquée ici et dans SPRINT_TERMICO.md) :

  fiche (tableau d'aifitlab pour la variante avec GDS68, https://aifitlab.com/products/steadywin-gim8108-48-planetary-reducer-servo-motor) :
    45 N·m nominal / 132 N·m au blocage, 7 A nominal / 22 A au blocage, résistance de phase 0,67 Ω, Kt 6 N·m/A après le réducteur 48:1,
    762 g sans contrôleur (780 g avec), température de fonctionnement −20 à +80 °C. NE publie PAS la résistance thermique, la constante
    de temps ni la température limite du bobinage.

  hypothèses (les plus prudentes qui aient du sens; chacune rapproche la limite) :
    S1  pertes cuivre P = 3 · R · (τ/Kt)² · (1 + α (T − 25)), avec 0,67 Ω PAR PHASE et le courant en valeur efficace par phase : 113 W à
        45 N·m et 25 °C (l'autre lecture, amplitude dans les axes dq, donnerait la moitié); α = 0,00393 /K pour le cuivre. Sans pertes fer
        ni pertes du réducteur (non publiées; le facteur S5 les couvre).
    S2  température limite du bobinage 80 °C : le maximum de « température de fonctionnement » de la fiche (un bobinage de classe F
        supporterait 155 °C; ici, on s'en tient à ce qui est publié).
    S3  le couple continu de 45 N·m est celui qui, en régime établi, mène le bobinage à 80 °C avec 25 °C ambiant et sans ventilation. On
        en tire la résistance thermique totale : R_th = (80 − 25) / P(45 N·m, 80 °C) = 0,40 K/W.
    S4  ambiance de travail à 35 °C (usine en été, moteur dans le tibia à côté de son partenaire du losange, sans ventilation forcée).
    S5  couple moteur = 1,25 × celui mesuré en simulation : le même facteur maison que le critère « 1,25 × valeur efficace sur 30 s » de
        validar_p1 (couvre le frottement, les pertes du réducteur et ce que MuJoCo ne voit pas).
    S6  petites capacités thermiques : nœud bobinage = 60 g de cuivre (23 J/K); nœud corps = 0,5 kg à 460 J/(kg·K) pour l'acier (230 J/K),
        même si le module pèse 0,78 kg et contient de l'aluminium (900 J/(kg·K)). R_th répartie moitié bobinage→corps et moitié
        corps→ambiance (plus il y a de R entre bobinage et corps, plus le bobinage chauffe vite).
  Avec S1-S6, le bobinage suit le couple avec environ 5 s de retard et le corps avec environ 2 min : plus vite qu'un vrai moteur de cette
  taille. Tout est À CONFIRMER sur banc (protocole de COMPONENTES.md du Mk1-B : 45/36 N·m pendant 30 min avec et sans ventilateur).

Utilisation :
  python termico_p1.py barrido [--onnx …] [--ordenes 0,0.5,…] [--seg 30]   → resultados/termico_barrido_<politique>.json
  python termico_p1.py numeros [--barrido <json>]                          → les deux chiffres (s à 2 m/s à froid, croisière indéfinie)
"""
import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
P1 = AQUI.parent
RAIZ = AQUI.parents[2]
RL = RAIZ / "herramientas" / "21-rl-mjlab"
POL = RL / "politicas"
A5 = POL / "P1-Velocidad-Brazos_08-BX7-170-P1_2026-11-12f.onnx"
RES = P1 / "resultados"

# ── fiche et hypothèses ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
FICHA = dict(cont_Nm=45.0, pico_Nm=132.0, R_fase_ohm=0.67, Kt_Nm_A=6.0, masa_kg=0.762, t_trabajo_max_C=80.0)
SUP = dict(alfa=0.00393, T_lim=80.0, T_rating=25.0, T_amb=35.0, factor_par=1.25,
           C_bob=0.060 * 385.0, C_cuerpo=0.5 * 460.0, reparto_bob=0.5)


def p_cobre(tau2, T, R=FICHA["R_fase_ohm"], Kt=FICHA["Kt_Nm_A"]):
    """W de pertes cuivre pour un couple quadratique moyen tau2 (N·m², sur l'arbre de sortie) avec le bobinage à T °C (S1)."""
    return 3.0 * R * tau2 / Kt ** 2 * (1.0 + SUP["alfa"] * (T - 25.0))


R_TH = (SUP["T_lim"] - SUP["T_rating"]) / p_cobre(FICHA["cont_Nm"] ** 2, SUP["T_lim"])       # S3
R_BC = SUP["reparto_bob"] * R_TH
R_CA = R_TH - R_BC


class Gim:
    """Deux nœuds (bobinage, corps). paso(tau2, dt) avec le couple quadratique moyen de l'intervalle, déjà sur l'axe du moteur."""

    def __init__(self, T0=None, T_amb=None, factor=None):
        self.T_amb = SUP["T_amb"] if T_amb is None else T_amb
        self.f = SUP["factor_par"] if factor is None else factor
        self.Tb = self.Tc = self.T_amb if T0 is None else T0

    def paso(self, tau2, dt):
        sub = max(1, int(math.ceil(dt / 0.05)))                 # explicite stable : τ_bob ≈ 4,6 s ≫ 0,05 s
        h = dt / sub
        for _ in range(sub):
            P = p_cobre(self.f ** 2 * tau2, self.Tb)
            q_bc = (self.Tb - self.Tc) / R_BC
            q_ca = (self.Tc - self.T_amb) / R_CA
            self.Tb += h * (P - q_bc) / SUP["C_bob"]
            self.Tc += h * (q_bc - q_ca) / SUP["C_cuerpo"]
        return self.Tb

    def regimen(self, tau2):
        """Température de régime du bobinage avec un couple quadratique moyen constant (point fixe; R augmente avec T)."""
        T = self.T_amb
        for _ in range(200):
            T = self.T_amb + R_TH * p_cobre(self.f ** 2 * tau2, T)
        return T

    @staticmethod
    def rms_indefinido(T_amb=None, factor=None):
        """Valeur efficace de simulation (avant le facteur S5) qui amène le bobinage juste à T_lim en régime établi."""
        Ta = SUP["T_amb"] if T_amb is None else T_amb
        f = SUP["factor_par"] if factor is None else factor
        P = (SUP["T_lim"] - Ta) / R_TH
        tau2 = P / p_cobre(1.0, SUP["T_lim"])
        return math.sqrt(tau2) / f


# ── la marche dans notre MuJoCo (modèle maillé, enveloppe et losange), avec enregistrement à chaque pas de commande ──────────────────
TOB = ("sup_der", "inf_der", "sup_izq", "inf_izq")


def preparar():
    for p in (str(RL), str(RAIZ / "modelos" / "07-BX7-170-Mk2"), str(AQUI)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import talla_p1  # noqa: F401   envolvente + rombo
    import validar_politica as VP
    VP.PLANTA_Z = -0.05265
    return VP


def _masa_motor(nombre_casa):
    """Masse du moteur d'une articulation (pour le modèle de cuivre maison : 40 W/kg au couple continu)."""
    import talla_p1 as T
    r = T.ACT.get(T.CASA_A_P1.get(nombre_casa, nombre_casa))
    if r is None:
        return None, None
    mot = r["motor"]
    m = 2.695 if "ENCOS" in mot else 0.46 if "RS10P" in mot else 0.7804
    return m, r["cont_Nm"]


class Marcha:
    """Un P1 qui marche avec une politique; orden(t, état) → vx à chaque pas de commande. Enregistre, à chaque pas de commande (20 ms), le
    couple quadratique moyen des 4 GIM de la cheville (échantillonné toutes les 2 ms) et la puissance électrique estimée de tous les moteurs."""

    def __init__(self, onnx=A5, tarea="P1-Velocidad-Brazos", xml="p1_casa.xml", vx0=0.0, carga=False):
        VP = preparar()
        import validar_p1 as V
        self.VP = VP
        disp = V.disposicion(str(onnx), tarea)
        pol = VP.Politica(str(onnx), disp["accion"]["dim"])
        self.c = c = VP.Corredor(AQUI / xml, pol, disp, vx=vx0)
        m = c.m
        if "masa_manos" in c.terminos:                        # politique C : masse dans chaque main (kg/15) à la fin de l'observation
            c.terminos = c.terminos[:-1]
            masas = np.array([float(m.body(n).mass[0]) if n in [m.body(i).name for i in range(m.nbody)] else 0.0
                              for n in ("carga_util_izq", "carga_util_der")]) / 15.0
            _obs = c.obs
            c.obs = lambda: np.concatenate([_obs(), masas]).astype(np.float32)
        import mujoco
        import talla_p1 as T
        self.mj, self.T = mujoco, T
        self.tob = []
        for s, lado, esp in (("der", "right", 1.0), ("izq", "left", -1.0)):
            ia = {}
            for art in ("pitch", "roll"):
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"tobillo_{art}_{s}")
                a = [a for a in range(m.nu) if m.actuator_trnid[a][0] == jid][0]
                ia[art] = (a, m.jnt_qposadr[jid], m.jnt_dofadr[jid], T.NOMBRES[f"{lado}_ankle_{art}_joint"]["signo"])
            self.tob.append((ia, esp))
        self.otros = []                                        # (actionneur, dof, masse, continu) de ceux qui ne sont pas à la cheville
        for a in range(m.nu):
            n = m.joint(m.actuator_trnid[a][0]).name
            if n.startswith("tobillo"):
                continue
            ms, ct = _masa_motor(n)
            if ms is not None:
                self.otros.append((a, m.jnt_dofadr[m.actuator_trnid[a][0]], ms, ct))
        self.x0, self.y0 = float(c.d.xpos[1][0]), float(c.d.xpos[c.pelvis][1])

    def _muestra(self):
        d = self.c.d
        out = []
        for ia, esp in self.tob:
            (ap, qp_, vp, sp), (ar, qr, vr, sr) = ia["pitch"], ia["roll"]
            J = self.T.jacobiano_tobillo(sp * d.qpos[qp_], esp * sr * d.qpos[qr])
            tm = np.linalg.solve(J.T, np.array([sp * d.ctrl[ap], esp * sr * d.ctrl[ar]]))
            wm = J @ np.array([sp * d.qvel[vp], esp * sr * d.qvel[vr]])
            out.append((tm, wm))
        return out

    def paso(self, vx):
        """Un pas de commande (20 ms) à la consigne vx. Renvoie un dict avec tau2 des 4 GIM de la cheville et la puissance électrique (W)."""
        import control_rl as CR
        c, d = self.c, self.c.d
        c.orden(vx, 0.0, psi=0.0)
        if c.psi is not None:
            c.psi = float(np.clip(-math.atan2(float(d.xpos[c.pelvis][1]) - self.y0, CR.L_LINEA), -CR.PSI_LINEA_MAX, CR.PSI_LINEA_MAX))
        c.paso_control()
        n = c.substeps
        t2 = np.zeros(4)
        p_tob = 0.0
        p_otros = 0.0
        k = 0
        for i in range(n):
            c.pd()
            self.mj.mj_step(c.m, d)
            if i % 8 == 0:                                    # toutes les 2 ms
                k += 1
                for j, (tm, wm) in enumerate(self._muestra()):
                    t2[2 * j:2 * j + 2] += tm ** 2
                    p_tob += float(np.sum(np.maximum(tm * wm, 0.0))) / 0.85
                for a, dof, ms, ct in self.otros:
                    tau, w = float(d.ctrl[a]), float(d.qvel[dof])
                    p_otros += max(tau * w, 0.0) / 0.85 + 40.0 * ms * (tau / ct) ** 2
        t2 /= k
        cobre_tob = sum(p_cobre(SUP["factor_par"] ** 2 * v, 60.0) for v in t2)     # cuivre de la cheville à 60 °C (moyenne de fonctionnement)
        return dict(tau2=t2, P_motores=p_tob / k + p_otros / k + cobre_tob)

    def x(self):
        return float(self.c.d.xpos[1][0]) - self.x0

    def caido(self):
        return self.c.caido()


def _uno(args):
    onnx, tarea, xml, vx, seg = args
    mc = Marcha(onnx, tarea, xml, vx0=vx)
    n = int(seg / 0.02)
    T2, P, xs = [], [], []
    for k in range(n):
        r = mc.paso(vx)
        T2.append(r["tau2"])
        P.append(r["P_motores"])
        xs.append(mc.x())
        if mc.caido():
            break
    T2 = np.array(T2)
    xs = np.array(xs)
    t = len(xs) * 0.02
    reg = slice(int(5.0 / 0.02), None)                         # régime : à partir de 5 s (démarrage exclu)
    v_reg = float((xs[-1] - xs[int(5.0 / 0.02)]) / (t - 5.0)) if t > 6 else 0.0
    rms = np.sqrt(T2[reg].mean(axis=0)) if t > 6 else np.zeros(4)
    return dict(orden=vx, cae=bool(mc.caido()), t=round(t, 2), v_real=round(v_reg, 3),
                rms_sim=dict(zip(TOB, [round(float(v), 2) for v in rms])), rms_peor=round(float(rms.max()), 2),
                peor=TOB[int(np.argmax(rms))], P_motores_W=round(float(np.mean(P[int(5.0 / 0.02):])) if t > 6 else 0.0, 1),
                tau2_serie=[[round(float(v), 1) for v in fila] for fila in T2[reg]])


def barrido(onnx, tarea, xml, ordenes, seg):
    with Pool(min(len(ordenes), 4)) as pool:
        filas = pool.map(_uno, [(str(onnx), tarea, xml, v, seg) for v in ordenes])
    return filas


def numeros(filas, T_amb=None):
    """Les deux chiffres : (1) secondes à ~2 m/s à froid jusqu'à T_lim; (2) la plus grande vitesse avec régime ≤ T_lim sur les 4 GIM."""
    T_amb = SUP["T_amb"] if T_amb is None else T_amb
    lim = Gim.rms_indefinido(T_amb)
    ok = [f for f in filas if not f["cae"] and f["t"] > 6]
    sost = [f for f in ok if f["rms_peor"] <= lim]
    v_ind = max((f["v_real"] for f in sost), default=0.0)
    # les plages soutenables peuvent ne pas être contiguës : la croisière est la plus grande vitesse SOUTENABLE sous laquelle rien n'échoue
    rapida = max(ok, key=lambda f: f["v_real"])
    serie = np.array(rapida["tau2_serie"])
    motores = [Gim(T_amb=T_amb) for _ in range(4)]
    t = 0.0
    while t < 3600.0:
        fila = serie[int(round(t / 0.02)) % len(serie)]
        Tb = [g.paso(fila[i], 0.02) for i, g in enumerate(motores)]
        t += 0.02
        if max(Tb) >= SUP["T_lim"]:
            break
    return dict(T_amb=T_amb, rms_sim_indefinido=round(lim, 2), sprint=dict(orden=rapida["orden"], v_real=rapida["v_real"],
                rms_peor=rapida["rms_peor"], peor=rapida["peor"], s_hasta_T_lim=round(t, 1) if t < 3600 else None,
                T_regimen=round(Gim(T_amb=T_amb).regimen(rapida["rms_peor"] ** 2), 1)),
                crucero_indefinido_m_s=v_ind, sostenibles=[(f["orden"], f["v_real"], f["rms_peor"]) for f in sost],
                no_sostenibles=[(f["orden"], f["v_real"], f["rms_peor"]) for f in ok if f["rms_peor"] > lim])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("que", choices=["barrido", "numeros"])
    ap.add_argument("--onnx", default=str(A5))
    ap.add_argument("--tarea", default="P1-Velocidad-Brazos")
    ap.add_argument("--xml", default="p1_casa.xml")
    ap.add_argument("--ordenes", default="0,0.5,0.75,1.0,1.25,1.5,1.75,2.0,2.25,2.5")
    ap.add_argument("--seg", type=float, default=30.0)
    ap.add_argument("--barrido")
    a = ap.parse_args()
    nombre = Path(a.onnx).stem.replace("_08-BX7-170-P1", "") + ("" if a.xml == "p1_casa.xml" else "_" + Path(a.xml).stem)
    fb = Path(a.barrido) if a.barrido else RES / f"termico_barrido_{nombre}.json"
    if a.que == "barrido":
        t0 = time.time()
        filas = barrido(a.onnx, a.tarea, a.xml, [float(v) for v in a.ordenes.split(",")], a.seg)
        fb.write_text(json.dumps(dict(fecha=time.strftime("%Y-%m-%d %H:%M"), onnx=Path(a.onnx).name, xml=a.xml, seg=a.seg,
                                      ficha=FICHA, supuestos=SUP, R_th=R_TH, filas=filas), indent=1))
        for f in filas:
            print(f"  orden {f['orden']:4.2f}  v {f['v_real']:5.2f} m/s  cae={f['cae']}  RMS sim {f['rms_sim']}  P {f['P_motores_W']} W")
        print(f"-> {fb}  ({time.time() - t0:.0f} s)")
    filas = json.loads(fb.read_text())["filas"]
    for Ta in (25.0, SUP["T_amb"]):
        r = numeros(filas, Ta)
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
