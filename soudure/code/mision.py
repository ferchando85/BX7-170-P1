"""Mission « inspecte la soudure » : le P1 voit le cordon, marche jusqu'à la table, appuie le sabot avec le bras droit, fait les deux
passes d'ultrasons le long du cordon et rend le verdict.

Chaîne (on ne touche pas à la marche : `marcha_p1.Marcha` = politique A de terrain + contrôle de cap) :
  1. voir : la caméra de la tête (Gemini 335L simulée, profondeur avec le bruit de la fiche) regarde la table depuis le point de départ;
     les pixels du cordon + la profondeur donnent des points 3D → droite du cordon (centre, direction, extrémités);
     PERCEPTION : aujourd'hui, les pixels du cordon viennent de la segmentation du moteur de rendu (« oracle de masque », déclaré); la
     profondeur, son bruit et l'ajustement de la droite sont réels. Avec le détecteur entraîné, le masque sera remplacé par sa boîte/silhouette;
  2. s'approcher jusqu'à MIRAR_DESDE (0,55 m) avant le poste de travail (depuis le poste de travail, le cou ne baisse pas assez);
  3. regarder de nouveau de près et ajuster la droite; dernier tronçon jusqu'au bassin à D_MESA du bord, avec des rafales vers l'avant et
     des pas de côté (la politique A en fait au-dessus de ~0,3 m/s; en dessous, elle bouge à peine : mesuré) pour laisser le cordon à
     DY_CORDON à droite;
  4. appuyer : servos du bras droit et taille fermes; cinématique inverse du bras (`brazo.ik`, postures qui touchent le corps écartées)
     pour mettre le sabot sur la ligne de passe (`ultrasonido.plan_pasada`), descendre jusqu'à comprimer le ressort de COMPRESION mm et
     le faire glisser sur TRAMO (15 cm) le long du cordon avec correction de position (ce qui manque au sabot, que le robot connaît par
     ses articulations); si le bras se bloque, il lève et appuie de nouveau (tronçons); passe A depuis le côté proche et B depuis le côté
     éloigné avec le faisceau inversé;
  5. mesurer : à chaque mm de passe, force (compression du ressort × k), inclinaison du sabot par rapport à la tôle, écart latéral par
     rapport à la ligne de passe de VÉRITÉ (que le robot ne connaît pas) → couplage → `ultrasonido` avec cette trajectoire réelle;
  6. verdict du tronçon inspecté : conforme / non conforme (avec l'endroit) / non concluant (avec la raison).

L'ARBITRE utilise la vérité (éprouvette, contacts) : chutes, contacts du robot avec la table (sauf le sabot avec la tôle), erreur de la
droite du cordon, écart de la sonde, force, verdict comparé à la vérité. Le robot ne le lit jamais.

Utilisation : python mision.py --casos 10 [--procesos 2] [--video 0]   → resultados/mision.jsonl et .json
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

AQUI = Path(__file__).resolve().parent
P22 = AQUI.parent / "22-vision-piezas-yolo"
sys.path.insert(0, str(P22))
import camara_rgb as CAM  # noqa: E402

import brazo as B  # noqa: E402
import soldadura as S  # noqa: E402
import taller as TL  # noqa: E402
import ultrasonido as U  # noqa: E402

D_MESA = 0.12          # m, bassin–bord de la table à l'arrêt : cordon à 0,22 m devant le bassin (plus près, à 0,17, le bras n'appuie pas : mesuré)
DY_CORDON = 0.28       # m, cordon à droite du bassin (mesuré sur 8 missions avec 0,22, 0,25 et 0,28 : 0,28 parcourt davantage)
ALTURA_CHAPA = 0.95    # m, face supérieure de la tôle
X_CORDON = 0.10        # m, cordon par rapport au bord de la table
COMPRESION = 0.006     # m de ressort à l'appui : F = 4,5 N + 1500 × 0,006 = 13,5 N
V_PASADA = 0.02        # m/s le long du cordon
MARGEN_EXTREMOS = 0.015
MAX_TRAMOS = 6
SUBTRAMOS = 1           # arrêts par tronçon de 15 cm (avec 2, le pas de côté entre les arrêts était de 9–23 cm : mesuré)
TOL_SEGUIR = (0.012, math.radians(5.0))   # 8 mm coupait la passe avec 8–10 mm d'erreur (mesuré)
_D = np.zeros((4, 7))
_D[0, 1], _D[1, 1], _D[2, 2], _D[3, 2] = -0.08, -0.16, 0.12, -0.12      # hombro_roll vers l'extérieur; hombro_yaw de chaque côté
DESVIOS_CUERPO = list(_D)
VY_LADO = 0.45         # m/s de consigne pour les pas de côté
SALTO_MAX = 0.25       # rad : changement maximal de posture en un pas de commande avec le sabot appuyé
PLANIFICAR = True      # passe entière planifiée en articulations avant d'appuyer (False : pas à pas, la version du 02-12-2026)
PASO_PLAN = 0.005      # m entre postures planifiées le long du cordon
HOLGURA_PLAN = 0.02    # m de marge bras–corps exigée à la planification (la marche balance le corps : mesuré, frottements de < 1 mm en suivant)
T_REPLAN = 0.25       # s entre les replanifications de ce qui reste de la passe (si le corps a bougé)
DQ_PLAN = 0.12         # rad : changement maximal de posture entre deux points planifiés consécutifs (5 mm)
RIGIDEZ_BRAZO = 4.0    # × kp du bras droit (kd × racine) : voir __init__
K_CORR = 0.03          # gain de la correction cartésienne par pas de commande
T_APOYO = 1.5          # s pour descendre et asseoir le sabot
TRAMO = 0.15           # m de cordon inspectés depuis un arrêt (mapa_pasada.py : le bras ne couvre pas les 30 cm)
MIRA = 0.6             # m, distance de visée pour corriger le cap
MIRAR_DESDE = 0.55     # m avant le poste de travail pour regarder le cordon de près
VX_LENTO, FRENADA, RUMBO_MAX = 0.35, 0.04, 0.8
VX_CORRECCION, TOL_PARADA = 0.35, 0.02  # m/s pour corriger l'arrêt (sous ~0,3, la politique A n'avance presque pas : 3 cm en 2 s à 0,3,
                                        # 38 cm à 0,35, mesuré); m de déficit admis
BRAZO_OBS = B.ART      # articulations du bras cachées à la politique (comme le cou dans la mission de vision)
T_PREPARAR = 3.0       # s pour amener le bras de la posture de marche à celle de travail
T_MOVER = 1.5          # s pour chaque mouvement libre du bras


class Caida(Exception):
    pass


class Mision:
    def __init__(self, caso, log=print, video=None):
        self.caso, self.log = caso, log
        rng = np.random.default_rng(caso)
        self.rng = rng
        self.w = S.Soldadura(1000 + caso, union="tope", solo_internos=True)
        self.x_borde = 2.0
        spec, self.pr = TL.escena(self.w, x_borde=self.x_borde, altura=ALTURA_CHAPA, y_centro=float(rng.uniform(-0.25, 0.25)),
                                  x_cordon=X_CORDON)
        xml = AQUI / "cache" / f"mision_{caso}.xml"
        xml.parent.mkdir(exist_ok=True)
        xml.write_text(spec.to_xml())
        import marcha_p1 as MP
        self.M = MP.Marcha(xml)
        self.m, self.d = self.M.m, self.M.d
        m, d = self.m, self.d
        # départ : 2–2,6 m avant la table, décalé de côté et un peu tourné
        j = m.joint("root").qposadr[0]
        x0, y0, yaw0 = float(rng.uniform(-0.6, 0.0)), float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-0.35, 0.35))
        d.qpos[j:j + 2] = [x0, y0]
        d.qpos[j + 3:j + 7] = [math.cos(yaw0 / 2), 0, 0, math.sin(yaw0 / 2)]
        mujoco.mj_forward(m, d)
        self.M.c._i_rumbo = 0.0
        self.arranque = dict(x=x0, y=y0, yaw=yaw0)
        self.cam = CAM.CamaraCabeza(m, "gemini_335l", escala=1.0)
        self.iy, self.ip = m.joint("cuello_yaw").id, m.joint("cuello_pitch").id
        nombres = self.M.c.nombres
        self.ib = {n: nombres.index(n) for n in BRAZO_OBS}
        # servos du bras droit en mode position rigide pendant l'inspection : la politique ne les utilise pas (ils sont hors de sa vue) et avec
        # les gains souples de l'entraînement (kp 141 épaule et coude, 45 poignet), le bras cédait jusqu'à 5° et le sabot de 4 cm (mesuré)
        # et la taille (la politique ne la bouge pas : un PD la tient à 0 avec kp 141) : à l'appui, la réaction l'inclinait de 0,44 rad et le
        # bras perdait la portée (mesuré); ferme, comme dans la tâche de charge
        for n in list(BRAZO_OBS) + ["cintura_roll", "cintura_yaw"]:
            i = nombres.index(n)
            self.M.c.kp[i] *= RIGIDEZ_BRAZO
            self.M.c.kd[i] *= math.sqrt(RIGIDEZ_BRAZO)
        self.iy_c, self.ip_c = nombres.index("cuello_yaw"), nombres.index("cuello_pitch")
        self._ocultar()
        self.jid, self.qadr, self.dadr, self.rango = B.indices(m)
        self.q_brazo = None                      # None : le bras est bougé par la politique; sinon, cible fixe
        self.cuello = (0.0, 0.0)
        self.t = 0.0
        self.sid = m.site("contacto").id
        self.sid_nom = m.site("punta_nominal").id
        self.slide = m.joint("resorte")
        self.zap_geom = m.geom("zapata").id
        self._arbitro()

    # ------------------------------------------------------------------ politique : cou et bras droit hors de sa vue
    def _ocultar(self):
        c = self.M.c
        n = len(c.nombres)
        tam = dict(base_lin_vel=3, base_ang_vel=3, projected_gravity=3, joint_pos=n, joint_vel=n, actions=len(c.idx_accion), command=3)
        off, o = {}, 0
        for tn in c.terminos:
            off[tn] = o
            o += tam[tn]
        _obs = c.obs
        ocultos = [self.iy_c, self.ip_c]

        def obs():
            x = _obs()
            idx = ocultos + (list(self.ib.values()) if self.q_brazo is not None else [])
            for i in idx:
                x[off["joint_pos"] + i] = 0.0
                x[off["joint_vel"] + i] = 0.0
            return x
        c.obs = obs

    def _arbitro(self):
        m = self.m
        raiz = m.body("pelvis").id
        robot = set()
        for b in range(m.nbody):
            x = b
            while x not in (0, raiz):
                x = m.body_parentid[x]
            if x == raiz:
                robot.add(b)
        self.geom_robot = np.array([m.geom_bodyid[g] in robot for g in range(m.ngeom)])
        self.geom_mesa = np.array([m.geom(g).name.startswith(("mesa", "chapa", "cordon")) for g in range(m.ngeom)])
        self.choques = []
        b0 = m.body("brazo_der").id
        self.cuerpos_brazo = {b for b in range(m.nbody) if any(x == b0 for x in self._ancestros(b))}
        self.err_brazo, self.toques_brazo = [], set()

    def _ancestros(self, b):
        while b > 0:
            yield b
            b = self.m.body_parentid[b]

    def _contactos(self):
        d = self.d
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            for a, b in ((g1, g2), (g2, g1)):
                if self.geom_robot[a] and self.geom_mesa[b] and a != self.zap_geom:
                    par = (self.m.geom(a).name, self.m.geom(b).name)
                    if not self.choques or self.choques[-1][1] != par:
                        self.choques.append((round(self.t, 2), par))

    # ------------------------------------------------------------------ commande
    def paso(self, vx=0.0, psi=None, vy=0.0):
        c = self.M.c
        extra = {self.iy_c: self.cuello[0], self.ip_c: self.cuello[1]}
        if self.q_brazo is not None:
            for k, n in enumerate(BRAZO_OBS):
                extra[self.ib[n]] = float(self.q_brazo[k])
        c.objetivo_extra = extra
        self.t = self.M.paso(vx, self.M.rumbo() if psi is None else psi, vy=vy)
        self._contactos()
        if self.M.caido():
            raise Caida(self.t)

    def esperar(self, seg, psi=None):
        for _ in range(int(seg / self.M.dt)):
            self.paso(0.0, psi)

    def pelvis(self):
        return self.d.xpos[self.M.pelvis].copy()

    # ------------------------------------------------------------------ 1 et 3 : voir le cordon
    def ver_cordon(self, n_cuadros=3, objetivo="cordon"):
        """Points 3D du cordon avec la profondeur bruitée (pixels : masque du moteur de rendu, voir l'en-tête) → droite par moindres
        carrés : centre, direction et extrémités (centiles 2 et 98 en longueur)."""
        m, d = self.m, self.d
        nombres = ("cordon",) if objetivo == "cordon" else ("cordon", "chapa_cerca", "chapa_lejos")
        gids = [m.geom(n).id for n in nombres]
        P = []
        for _ in range(n_cuadros):
            self.esperar(0.2)
            seg = self.cam.segmentacion(d)
            mask = np.isin(seg[..., 0], gids) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
            if mask.sum() < 15:
                continue
            z = self.cam.profundidad(d, self.rng)
            t, R = self.cam.pose(d)
            K = np.asarray(self.cam.K)
            v, u = np.nonzero(mask & (z > 0.1) & (z < 6))
            zz = z[v, u]
            xc = (u - K[0, 2]) / K[0, 0] * zz
            yc = (v - K[1, 2]) / K[1, 1] * zz
            pc = np.stack([xc, yc, zz], 1)            # convention OpenCV : x à droite, y en bas, z devant
            P.append(pc @ R.T + t)
        if not P:
            return None
        P = np.concatenate(P)
        c = np.median(P, 0)
        Q = P - c
        _, _, vt = np.linalg.svd(Q[np.linalg.norm(Q, axis=1) < 0.4], full_matrices=False)
        dirv = vt[0] if vt[0][1] >= 0 else -vt[0]
        s = Q @ dirv
        return dict(centro=c, dir=dirv, ext=(float(np.percentile(s, 2)), float(np.percentile(s, 98))), n=int(len(P)))

    def mirar_a(self, P):
        t, _ = self.cam.pose(self.d)
        v = np.asarray(P) - t
        yaw = math.atan2(v[1], v[0]) - self.M.rumbo()
        pitch = math.atan2(-v[2], float(np.hypot(v[0], v[1])))
        self.cuello = (float(np.clip(yaw, -1.5, 1.5)), float(np.clip(pitch, -0.7, 0.7)))
        self.esperar(0.6)

    # ------------------------------------------------------------------ 2 : s'approcher
    def acercarse(self, cordon, antes=0.0, desplaz=0.0):
        """Arrêt : bassin à D_MESA du bord, avec le cordon devant l'épaule droite. Le bord est connu par le cordon (X_CORDON :
        plan de la table connu, raccourci déclaré)."""
        x_stop = float(cordon["centro"][0]) - X_CORDON - D_MESA - antes
        y_stop = float(cordon["centro"][1]) + desplaz + DY_CORDON
        t0 = self.t
        meta = x_stop - FRENADA
        intentos = 0
        while True:
            # le P1 s'arrête puis se tasse de quelques cm vers l'arrière : on mesure ce qui manque et on avance de nouveau (jusqu'à 4 fois)
            while True:
                p = self.pelvis()
                if p[0] >= meta:
                    break
                # poursuite avec une distance de visée fixe : le P1 ne fait pas de pas de côté, l'erreur latérale se corrige en tournant pendant la marche
                # (en visant le point d'arrêt, à 0,5 m il restait ~10 cm d'erreur latérale : mesuré)
                rumbo = float(np.clip(math.atan2(y_stop - p[1], MIRA), -RUMBO_MAX, RUMBO_MAX))
                self.cuello = (float(np.clip(math.atan2(cordon["centro"][1] - p[1], cordon["centro"][0] - p[0]) - self.M.rumbo(), -1.5, 1.5)), 0.5)
                self.paso(VX_LENTO if x_stop - p[0] > 0.3 else VX_CORRECCION, rumbo)
                if self.t - t0 > 60:
                    raise TimeoutError("acercarse")
            self.esperar(2.0, psi=0.0)
            falta = x_stop - self.pelvis()[0]
            intentos += 1
            if falta < TOL_PARADA or intentos >= 6:
                break
            meta = self.pelvis()[0] + falta + 0.5 * falta     # le tassement est proportionnel à l'avance
        # erreur latérale : pas de côté (la politique A en fait au-dessus de ~0,3 m/s : 0,45 m/s ≈ 20–30 cm en 2 s, mesuré; en dessous,
        # elle bouge à peine), par rafales jusqu'à être à TOL_PARADA; ensuite on revérifie la distance à la table
        lat = 0
        while lat < 6:
            fy = y_stop - self.pelvis()[1]
            if abs(fy) < TOL_PARADA:
                break
            lat += 1
            y_meta = self.pelvis()[1] + 0.9 * fy
            while (y_meta - self.pelvis()[1]) * np.sign(fy) > 0 and self.t - t0 < 90:
                self.paso(0.0, 0.0, vy=VY_LADO * float(np.sign(fy)))
            self.esperar(1.5, psi=0.0)
            fx = x_stop - self.pelvis()[0]
            if fx > TOL_PARADA:
                xm = self.pelvis()[0] + 0.6 * fx
                while self.pelvis()[0] < xm and self.t - t0 < 90:
                    self.paso(VX_CORRECCION, 0.0)
                self.esperar(1.5, psi=0.0)
        self.esperar(0.5, psi=0.0)
        p = self.pelvis()
        return dict(x=round(float(p[0]), 3), y=round(float(p[1]), 3), rumbo=round(float(self.M.rumbo()), 3),
                    borde_a=round(float(self.pr["x_borde"] - p[0]), 3), error_lateral=round(float(y_stop - p[1]), 3),
                    t=round(self.t - t0, 1), intentos=intentos, pasos_de_lado=lat)

    # ------------------------------------------------------------------ 4 : bras
    def q_actual(self):
        return self.d.qpos[self.qadr].copy()

    def mover_brazo(self, q_obj, seg=T_MOVER):
        q0 = self.q_actual() if self.q_brazo is None else np.asarray(self.q_brazo)
        n = max(1, int(seg / self.M.dt))
        for k in range(1, n + 1):
            a = 0.5 - 0.5 * math.cos(math.pi * k / n)
            self.q_brazo = q0 + a * (np.asarray(q_obj) - q0)
            self.paso(0.0, 0.0)

    def ik(self, punto, normal, haz, q0=None):
        """Cinématique inverse du bras; une posture avec le bras contre le corps (avant-bras–taille, coude–torse : mesuré dans la mission) n'est pas valide."""
        if q0 is not None:
            q, ep, ea, ok = B.ik(self.m, self.d, punto, normal, haz, q0=q0)
            if ep <= TOL_SEGUIR[0] and ea <= TOL_SEGUIR[1] and self.choca_cuerpo(q):
                # le bras a une articulation de trop (7 pour 6 conditions) : on essaie d'ouvrir le bras vers l'extérieur depuis la
                # même posture; les frottements avec la taille étaient de < 1 mm (mesuré) et il y a presque toujours une posture voisine libre
                for dq in DESVIOS_CUERPO:
                    q2, ep2, ea2, ok2 = B.ik(self.m, self.d, punto, normal, haz, q0=np.asarray(q0) + dq)
                    if ep2 <= TOL_SEGUIR[0] and ea2 <= TOL_SEGUIR[1] and np.max(np.abs(q2 - q0)) <= SALTO_MAX \
                            and not self.choca_cuerpo(q2):
                        q, ep, ea = q2, ep2, ea2
                        break
            # en suivant la passe, une cinématique inverse moins fine suffit (8 mm, 5°) : la correction de position absorbe le reste, et ce qui
            # compte vraiment (écart et appui du sabot) est mesuré par l'arbitre; avec 3 mm, elle coupait à la descente (3–6 mm d'erreur, mesuré)
            ok = ep <= TOL_SEGUIR[0] and ea <= TOL_SEGUIR[1]
            ch = ok and self.choca_cuerpo(q)
            self.ultimo_fallo = None if (ok and not ch) else (f"choque {self.ultimo_choque}" if ch else f"ik {ep * 1000:.0f} mm {math.degrees(ea):.0f}°")
            return q, ep, ea, ok and not ch
        return B.ik_robusto(self.m, self.d, punto, normal, haz, valido=lambda q: not self.choca_cuerpo(q))

    def choca_cuerpo(self, q, holgura=0.01):
        m = self.m
        if not hasattr(self, "_dk"):
            self._dk = mujoco.MjData(m)
        dk = self._dk
        dk.qpos[:] = self.d.qpos
        dk.qpos[self.qadr] = q
        mujoco.mj_forward(m, dk)
        for i in range(dk.ncon):
            c = dk.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 in self.cuerpos_brazo) != (b2 in self.cuerpos_brazo) and self.geom_robot[c.geom1] and self.geom_robot[c.geom2] \
                    and c.dist < holgura:
                self.ultimo_choque = (m.body(b1).name, m.body(b2).name, round(float(c.dist) * 1000, 1))
                return True
        # le modèle n'a pas de marge de contact (seuls apparaissent les contacts déjà établis) : la marge est mesurée avec des distances entre
        # géométries, de l'avant-bras et de l'outil contre le bassin, la taille et la cuisse droite (les frottements mesurés dans la mission),
        # et du bras contre le bassin et la cuisse
        if holgura > 0.0:
            if not hasattr(self, "_pares"):
                g_de = lambda nombres: [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name in nombres]   # noqa: E731
                ante = g_de({"codo_der", "eslabon_muneca_r_der", "eslabon_muneca_p_der", "muneca_der", "herramienta", "carro", "zapata"})
                cuerpo = g_de({"pelvis", "eslabon_cintura_r", "cintura", "pierna_der", "eslabon_cadera_roll_der", "eslabon_cadera_pitch_der"})
                brazo = g_de({"brazo_der"})
                bajo = g_de({"pelvis", "pierna_der", "eslabon_cadera_roll_der", "eslabon_cadera_pitch_der"})
                self._pares = [(a, b) for a in ante for b in cuerpo] + [(a, b) for a in brazo for b in bajo]
                self._ft = np.zeros(6)
            for a, b in self._pares:
                dist = mujoco.mj_geomDistance(m, dk, a, b, holgura, self._ft)
                if dist < holgura:
                    self.ultimo_choque = (m.body(int(m.geom_bodyid[a])).name, m.body(int(m.geom_bodyid[b])).name, round(float(dist) * 1000, 1))
                    return True
        return False

    def _seguir(self, P, nrm, haz, q, corr):
        """Un pas de commande : cinématique inverse vers P + corr, commande le bras, et met à jour corr avec ce qui manque au sabot (intégrale, ≤ 3 cm)."""
        q2, ep, ea, ok = self.ik(P + corr, nrm, haz, q0=q)
        if not ok:
            # la cinématique inverse locale se bloque ou la posture touche le corps : on en cherche une autre depuis zéro, mais elle n'est valide que si elle est proche (sans sauts)
            q3, ep, ea, ok = B.ik_robusto(self.m, self.d, P + corr, nrm, haz, semillas=[q], n_azar=4,
                                          valido=lambda qq: not self.choca_cuerpo(qq))
            if ok and np.max(np.abs(q3 - q)) > SALTO_MAX:
                self.ultimo_fallo = f"salto {np.max(np.abs(q3 - q)):.2f} rad"
            if not ok or np.max(np.abs(q3 - q)) > SALTO_MAX:
                self.paso(0.0, 0.0)
                return q, corr, False
            q2 = q3
        self.q_brazo = q2
        self.paso(0.0, 0.0)
        e = P - self.d.site_xpos[self.sid_nom]
        return q2, np.clip(corr + K_CORR * e, -0.03, 0.03), True

    def lectura(self):
        """Force (ressort), inclinaison du sabot par rapport à la tôle (degrés), point de contact, touche-t-il la tôle?"""
        m, d = self.m, self.d
        q = float(d.qpos[self.slide.qposadr[0]])
        F = TL.K_RESORTE * q + TL.PRECARGA_N if q > 1e-4 else 0.0
        R = d.xmat[m.body("zapata").id].reshape(3, 3)
        incl = math.degrees(math.acos(float(np.clip(-R[:, 0] @ np.array([0, 0, 1.0]), -1, 1))))
        toca = any((d.contact[i].geom1 == self.zap_geom or d.contact[i].geom2 == self.zap_geom) for i in range(d.ncon))
        return F if toca else 0.0, incl, d.site_xpos[self.sid].copy(), toca

    def pasada(self, cordon, lado, xp_mm, rango=None):
        """lado = +1 : sabot du côté proche (x < cordon) avec le faisceau vers +x; −1 : côté éloigné, faisceau vers −x.
        Renvoie par mm de parcours : y, écart latéral réel (mm, par rapport à la ligne de passe de vérité), force, inclinaison."""
        c, dv = np.asarray(cordon["centro"]), np.asarray(cordon["dir"])
        nrm = np.array([0.0, 0.0, 1.0])
        lat = np.cross(nrm, dv)                                     # perpendiculaire au cordon sur la tôle
        lat = lat if lat[0] > 0 else -lat                           # vers +x (loin du robot)
        haz = lado * lat
        # tronçon de travail : TRAMO centré sur le cordon vu (ce que le bras atteint depuis un arrêt; mapa_pasada.py), + 5 mm de chaque côté
        r0, r1 = rango or (-TRAMO / 2, TRAMO / 2)
        s0 = max(cordon["ext"][0] + MARGEN_EXTREMOS, r0 - 0.005)
        s1 = min(cordon["ext"][1] - MARGEN_EXTREMOS, r1 + 0.005)
        base = lambda s: c + dv * s + haz * (xp_mm / 1000.0)        # noqa: E731  xp < 0: del lado del que sale el haz hacia el cordón
        alto = np.array([0, 0, 0.03])
        bajo = -nrm * COMPRESION
        filas = []
        n = int((s1 - s0) / (V_PASADA * self.M.dt))
        ss = [s0 + (s1 - s0) * k / max(1, n) for k in range(n + 1)]
        k, tramos, q = 0, 0, None
        fallos = dict(arriba=0, bajando=0, pasada=0)
        # la passe se fait en tronçons : le bras suit la ligne en partant de la posture précédente; quand il n'y arrive plus (la cinématique
        # inverse locale se bloque, typiquement après ~15 cm), il lève le sabot, cherche une autre posture depuis zéro et appuie de nouveau
        while k < len(ss) and tramos < MAX_TRAMOS:
            q, ep, ea, ok = self.ik(base(ss[k]) + alto, nrm, haz)
            if not ok:
                fallos["arriba"] += 1
                k += int(0.01 / (V_PASADA * self.M.dt))            # pas de posture ici : on saute 1 cm (non couvert)
                continue
            tramos += 1
            self.mover_brazo(q)
            # descendre et appuyer avec correction cartésienne : le vrai bras cède (gravité, outil, la marche qui balance : jusqu'à 5° d'erreur
            # par articulation, 4 cm au sabot, mesuré); le robot connaît ses articulations et son bassin, il corrige donc la cible
            # de la cinématique inverse avec ce qui manque au sabot (punta_nominal) pour arriver
            # descendre en articulations jusqu'à la posture d'appui (cinématique inverse depuis celle du haut, ou depuis zéro si elle se bloque),
            # asseoir, et seulement alors corriger : intégrer l'erreur pendant que le bras bouge encore poussait la cible hors de portée (mesuré)
            qb, ep, ea, ok = self.ik(base(ss[k]) + bajo, nrm, haz, q0=q)
            if not ok:
                qb, ep, ea, ok = self.ik(base(ss[k]) + bajo, nrm, haz)
            if not ok:
                fallos["bajando"] += 1
                k += int(0.01 / (V_PASADA * self.M.dt))
                self.mover_brazo(q, 0.5)
                continue
            q = qb
            self.mover_brazo(q, 1.0)
            self.esperar(0.4)
            corr = np.zeros(3)
            for _ in range(int(T_APOYO / self.M.dt)):
                q, corr, ok = self._seguir(base(ss[k]) + bajo, nrm, haz, q, corr)
            while k < len(ss):
                q2, corr2, ok = self._seguir(base(ss[k]) + bajo, nrm, haz, q, corr)
                if not ok:
                    fallos["pasada"] += 1
                    fallos.setdefault("cortes", []).append(dict(s_mm=round(1000 * ss[k], 1), por=self.ultimo_fallo,
                                                               corr_mm=[round(1000 * float(v), 1) for v in corr]))
                    break
                q, corr = q2, corr2
                F, incl, pc, toca = self.lectura()
                filas.append((ss[k], F, incl, pc, 0.0, ok))
                self.err_brazo.append(float(np.linalg.norm(corr)))
                k += 1
            q, *_ = self.ik(base(ss[min(k, len(ss) - 1)]) + alto * 2, nrm, haz, q0=q)
            self.mover_brazo(q, 0.8)
        if not filas:
            return dict(ok=False, motivo=f"sin postura para apoyar en ningún punto de la pasada ({fallos})")
        # au repère de l'éprouvette (vérité, pour l'arbitre et le simulateur d'ultrasons)
        pr = self.pr
        out = []
        for s, F, incl, pc, ep, okik in filas:
            y_mm = (pc[1] - pr["y_ini"]) * 1000.0
            x_rel = (pc[0] - pr["x_cordon"]) * 1000.0 * lado            # dans le repère de la passe : le cordon en 0, la sonde en x < 0
            # le contact est le centre de la face; le point de sortie du faisceau est ce même centre (sabot symétrique, déclaré)
            out.append(dict(y=round(float(y_mm), 2), x=round(float(x_rel), 2), F=round(float(F), 2), incl=round(float(incl), 2),
                            ik_mm=round(float(ep) * 1000, 1), ik_ok=bool(okik)))
        return dict(ok=True, filas=out, tramos=tramos, fallos=fallos)

    def planificar(self, puntos, nrm, haz, q_ini=None):
        """Passe entière en articulations AVANT d'appuyer, avec le robot immobile à son arrêt : pour chaque point (tous les 5 mm), des postures
        qui atteignent la cible (3 mm, 3°) avec le bras à ≥ 2 cm du corps, enchaînées sans sauts (≤ 0,12 rad entre voisines). Chaînes
        depuis plusieurs postures de départ (la cinématique inverse est locale et le bras a une articulation de trop); on garde celles qui
        couvrent le plus. Renvoie une liste de tronçons [(i0, i1, Q)] qui couvrent les points, le plus long en premier."""
        n = len(puntos)
        if q_ini is not None:
            # avec le bras déjà au-dessus du début du tronçon, on suit d'abord depuis là (sans changer de posture avant d'appuyer)
            Q = self._cadena(puntos, nrm, haz, q_ini)
            if len(Q) == n:
                self.ultimo_plan = dict(puntos=n, cubiertos=n, tramos=1, semillas=0, desde_arriba=True)
                return [(0, n - 1, np.array(Q))]
        valido = lambda q: not self.choca_cuerpo(q, holgura=HOLGURA_PLAN)          # noqa: E731
        semillas = []
        for i in sorted({0, n // 4, n // 2, 3 * n // 4, n - 1}):
            for sem in [None] + [list(x) for x in np.random.default_rng(i).uniform(self.rango[:, 0] * 0.7, self.rango[:, 1] * 0.7, (6, 7))]:
                q, ep, ea, ok = B.ik(self.m, self.d, puntos[i], nrm, haz, q0=sem)
                if ok and valido(q):
                    if all(np.max(np.abs(q - s2)) > 0.15 for _, s2 in semillas):
                        semillas.append((i, q))
        cadenas = []
        for i, q in semillas:
            Q = {i: q}
            for paso in (1, -1):
                qa, j = q, i + paso
                while 0 <= j < n:
                    q2, ep, ea, ok = B.ik(self.m, self.d, puntos[j], nrm, haz, q0=qa)
                    if not (ok and np.max(np.abs(q2 - qa)) <= DQ_PLAN and valido(q2)):
                        hecho = False
                        for dq in DESVIOS_CUERPO:          # l'articulation de trop : ouvrir le bras depuis la même posture
                            q2, ep, ea, ok = B.ik(self.m, self.d, puntos[j], nrm, haz, q0=qa + dq)
                            if ok and np.max(np.abs(q2 - qa)) <= DQ_PLAN and valido(q2):
                                hecho = True
                                break
                        if not hecho:
                            break
                    Q[j], qa, j = q2, q2, j + paso
            i0, i1 = min(Q), max(Q)
            cadenas.append((i0, i1, np.array([Q[k] for k in range(i0, i1 + 1)])))
        cadenas.sort(key=lambda c: -(c[1] - c[0]))
        # couverture gloutonne : la chaîne la plus longue, puis celles qui bouchent ce qui manque (chacune = lever et appuyer de nouveau)
        cubierto = np.zeros(n, bool)
        elegidas = []
        while cadenas:
            mejor = max(cadenas, key=lambda c: int((~cubierto[c[0]:c[1] + 1]).sum()))
            nuevos = int((~cubierto[mejor[0]:mejor[1] + 1]).sum())
            if nuevos < 3:
                break
            # seulement la partie nouvelle de la chaîne (la première série non couverte)
            i0, i1, Q = mejor
            idx = [k for k in range(i0, i1 + 1) if not cubierto[k]]
            a = idx[0]
            b = a
            while b + 1 <= i1 and not cubierto[b + 1]:
                b += 1
            elegidas.append((a, b, Q[a - i0:b - i0 + 1]))
            cubierto[a:b + 1] = True
            cadenas = [c for c in cadenas if c is not mejor] + ([mejor] if any(not cubierto[k] for k in range(i0, i1 + 1)) else [])
        self.ultimo_plan = dict(puntos=n, cubiertos=int(cubierto.sum()), tramos=len(elegidas), semillas=len(semillas))
        return sorted(elegidas, key=lambda e: e[0])

    def _cadena(self, puntos, nrm, haz, q0):
        """Postures consécutives (sans sauts, avec marge par rapport au corps) depuis q0 pour les points, jusqu'au premier qui n'est pas atteint."""
        Q, qa = [], np.asarray(q0)
        for P in puntos:
            q2, ep, ea, ok = B.ik(self.m, self.d, P, nrm, haz, q0=qa)
            if not (ok and np.max(np.abs(q2 - qa)) <= DQ_PLAN * (3 if not Q else 1) and not self.choca_cuerpo(q2, holgura=HOLGURA_PLAN)):
                hecho = False
                for dq in DESVIOS_CUERPO:
                    q2, ep, ea, ok = B.ik(self.m, self.d, P, nrm, haz, q0=qa + dq)
                    if ok and np.max(np.abs(q2 - qa)) <= DQ_PLAN * (3 if not Q else 1) and not self.choca_cuerpo(q2, holgura=HOLGURA_PLAN):
                        hecho = True
                        break
                if not hecho:
                    break
            Q.append(q2)
            qa = q2
        return Q

    def pasada_planificada(self, cordon, lado, xp_mm, rango=None):
        """Comme `pasada`, mais le parcours du bras est planifié en entier avant d'appuyer (`planificar`) et, en suivant la passe, la
        correction de position part de la posture planifiée de ce point, pas de celle du pas précédent : sans sauts de posture."""
        c, dv = np.asarray(cordon["centro"]), np.asarray(cordon["dir"])
        nrm = np.array([0.0, 0.0, 1.0])
        lat = np.cross(nrm, dv)
        lat = lat if lat[0] > 0 else -lat
        haz = lado * lat
        r0, r1 = rango or (-TRAMO / 2, TRAMO / 2)
        s0 = max(cordon["ext"][0] + MARGEN_EXTREMOS, r0 - 0.005)
        s1 = min(cordon["ext"][1] - MARGEN_EXTREMOS, r1 + 0.005)
        base = lambda s: c + dv * s + haz * (xp_mm / 1000.0)        # noqa: E731
        alto = np.array([0, 0, 0.03])
        bajo = -nrm * COMPRESION
        sp = np.arange(s0, s1 + 1e-9, PASO_PLAN)
        self.fallos_seguir = 0
        # d'abord le bras en haut, 10 cm au-dessus du début du tronçon : en tendant le bras, le corps s'incline et se balance (mesuré : le
        # bassin bouge de 2 cm), donc le plan est fait avec le corps déjà dans la posture de travail; et le sabot arrive sur la tôle par le haut
        # (depuis la posture de marche, le chemin en articulations passait sous le bord de la tôle : mesuré)
        q_ini = None
        # depuis la posture de marche, le bras va lentement à une posture de préparation 15 cm au-dessus du centre du tronçon, et de là
        # par pas de 2 cm (chaque posture depuis la précédente) jusqu'à 10 cm au-dessus du début : une rotation du bras rapide et d'un seul
        # coup faisait faire des pas au robot et le bassin partait de 5–15 cm (mesuré)
        qh, okh = None, False
        if self.q_brazo is None:
            # d'abord en haut et devant le bord de la table, puis au-dessus d'elle : en articulations, le chemin direct vers la
            # posture de préparation passait sous le plateau, le bras heurtait le bord et poussait le robot de 20 cm (mesuré)
            pm = base(0.5 * (sp[0] + sp[-1]))
            seguro = np.array([self.pelvis()[0] - 0.02, pm[1], ALTURA_CHAPA + 0.20])
            qs, ep, ea, oks = self.ik(seguro, nrm, haz)
            okp = False
            if oks:
                self.mover_brazo(qs, T_PREPARAR)
                self.esperar(0.5)
                cam = [seguro * (1 - a) + (pm + 0.15 * nrm) * a for a in np.linspace(0.2, 1, 5)]
                ida = self._cadena(cam, nrm, haz, qs)
                if len(ida) == len(cam):
                    qp, okp = ida[-1], True
                    self.mover_brazo(qp, T_MOVER)
            if okp:
                self.esperar(1.0)
                cam = [base(0.5 * (sp[0] + sp[-1])) * (1 - a) + base(sp[0]) * a + (0.15 - 0.05 * a) * nrm for a in np.linspace(0.1, 1, 8)]
                ida = self._cadena(cam, nrm, haz, qp)
                if len(ida) == len(cam):
                    self.mover_brazo(ida[-1], T_MOVER)
                    self.esperar(0.5)
                    qh, okh = ida[-1], True
        if not okh:
            qh, ep, ea, okh = self.ik(base(sp[0]) + 0.10 * nrm, nrm, haz)
            if okh:
                self.mover_brazo(qh, T_PREPARAR)
                self.esperar(0.5)
        if okh:
            # descendre à 3 cm par pas de 1 cm, chaque posture depuis la précédente (sans changer de branche de la cinématique inverse en chemin)
            bajada = self._cadena([base(sp[0]) + h * nrm for h in np.arange(0.09, 0.0299, -0.01)], nrm, haz, qh)
            if len(bajada) == 7:
                self.mover_brazo(bajada[-1], 0.8)
                self.esperar(0.5)
                q_ini = bajada[-1]
        pel_plan = self.pelvis().copy()
        planes = self.planificar([base(s) + bajo for s in sp], nrm, haz, q_ini=q_ini)
        fallos = dict(plan=self.ultimo_plan, pasada=0, cortes=[], diag=[])
        self.motivos_seguir = {}
        if not planes:
            return dict(ok=False, motivo=f"sin plan de pasada ({fallos})", fallos=fallos)
        filas = []
        for i0, i1, Q in planes:
            sq = sp[i0:i1 + 1]
            qplan = lambda s: np.array([np.interp(s, sq, Q[:, j]) for j in range(7)])       # noqa: E731
            for h in (() if (i0 == 0 and self.ultimo_plan.get("desde_arriba")) else (0.10, 0.03)):
                # seulement des postures voisines de la planifiée (une cinématique inverse avec des germes au hasard donnait des rotations du bras qui
                # faisaient faire des pas au robot : le bassin partait de 20 cm, mesuré)
                qa, ep, ea, ok = B.ik(self.m, self.d, base(sq[0]) + h * nrm, nrm, haz, q0=Q[0])
                if ok and not self.choca_cuerpo(qa):
                    self.mover_brazo(qa, T_PREPARAR if h > 0.05 else 0.8)
            if self.d.site_xpos[self.sid][2] < self.pr["altura"] - 0.002:
                fallos["cortes"].append(dict(s_mm=round(1000 * sq[0], 1), por="zapata por debajo de la chapa al acercarse"))
                continue
            self.mover_brazo(Q[0], 1.0)
            self.esperar(0.4)
            e0 = base(sq[0]) + bajo - self.d.site_xpos[self.sid_nom]
            fallos["diag"].append(dict(pelvis_mov_mm=[round(1000 * float(v), 1) for v in self.pelvis() - pel_plan],
                                       err_apoyo_mm=[round(1000 * float(v), 1) for v in e0],
                                       q_err_max=round(float(np.max(np.abs(self.q_actual() - Q[0]))), 3),
                                       nominal=[round(float(v), 4) for v in self.d.site_xpos[self.sid_nom]],
                                       objetivo=[round(float(v), 4) for v in base(sq[0]) + bajo],
                                       contacto=[round(float(v), 4) for v in self.d.site_xpos[self.sid]],
                                       resorte_mm=round(1000 * float(self.d.qpos[self.slide.qposadr[0]]), 1),
                                       lectura=[round(float(x), 2) for x in self.lectura()[:2]] + [bool(self.lectura()[3])]))
            corr = np.zeros(3)
            q = Q[0]
            for _ in range(int(T_APOYO / self.M.dt)):
                q, corr = self._seguir_plan(base(sq[0]) + bajo, nrm, haz, Q[0], q, corr)
            n = max(1, int((sq[-1] - sq[0]) / (V_PASADA * self.M.dt)))
            cada = max(1, int(T_REPLAN / self.M.dt))
            pel_ref = self.pelvis()
            for k in range(n + 1):
                s = sq[0] + (sq[-1] - sq[0]) * k / n
                if k % cada == 0 and k > 0 and np.linalg.norm(self.pelvis() - pel_ref) > 0.003:
                    # le corps a bougé (la marche balance et la réaction du sabot le pousse : jusqu'à 6 cm sur une passe, mesuré) :
                    # on replanifie ce qui reste de la passe depuis la posture actuelle, avec le corps là où il est maintenant
                    s2 = np.arange(s, sq[-1] + 1e-9, PASO_PLAN)
                    Q2 = self._cadena([base(x) + bajo for x in s2], nrm, haz, q)
                    fallos["replan"] = fallos.get("replan", 0) + 1
                    if len(Q2) >= 2:
                        sq_p, Q_p = s2[:len(Q2)], np.array(Q2)
                        qplan = lambda x, a=sq_p, b=Q_p: np.array([np.interp(x, a, b[:, j]) for j in range(7)])   # noqa: E731
                    else:
                        fallos["replan_sin"] = fallos.get("replan_sin", 0) + 1
                    pel_ref = self.pelvis()
                q, corr = self._seguir_plan(base(s) + bajo, nrm, haz, qplan(s), q, corr)
                F, incl, pc, toca = self.lectura()
                filas.append((s, F, incl, pc, 0.0, True))
                self.err_brazo.append(float(np.linalg.norm(corr)))
            qa, *_ = B.ik(self.m, self.d, base(sq[-1]) + alto * 2, nrm, haz, q0=q)
            self.mover_brazo(qa, 0.8)
        fallos["pasada"] = self.fallos_seguir
        fallos["motivos"] = self.motivos_seguir
        pr = self.pr
        out = []
        for s, F, incl, pc, ep, okik in filas:
            out.append(dict(y=round(float((pc[1] - pr["y_ini"]) * 1000.0), 2), x=round(float((pc[0] - pr["x_cordon"]) * 1000.0 * lado), 2),
                            F=round(float(F), 2), incl=round(float(incl), 2), ik_mm=0.0, ik_ok=True))
        return dict(ok=True, filas=out, tramos=len(planes), fallos=fallos)

    def _seguir_plan(self, P, nrm, haz, qp, q, corr):
        """Un pas de commande qui suit le plan : cinématique inverse vers P + corr depuis la posture planifiée qp; si elle n'arrive pas ou
        touche le corps, on commande la posture planifiée déplacée d'autant que la dernière bonne (sans sauts)."""
        q2, ep, ea, ok = B.ik(self.m, self.d, P + corr, nrm, haz, q0=q, iters=60)
        llega = ep <= TOL_SEGUIR[0] and ea <= TOL_SEGUIR[1]
        if llega and self.choca_cuerpo(q2, holgura=0.003):
            # à < 3 mm du corps : ouvrir le bras avec son articulation de trop; si c'est impossible et qu'il ne touche pas, on accepte (revenir à la
            # posture planifiée, qui n'est plus la bonne puisque le corps a bougé, écartait le sabot de 3–5 mm du cordon : mesuré)
            for dq in DESVIOS_CUERPO:
                q3, ep3, ea3, ok3 = B.ik(self.m, self.d, P + corr, nrm, haz, q0=q + dq, iters=60)
                if ep3 <= TOL_SEGUIR[0] and ea3 <= TOL_SEGUIR[1] and np.max(np.abs(q3 - q)) <= 0.05 and not self.choca_cuerpo(q3, holgura=0.003):
                    q2 = q3
                    break
            else:
                self.motivos_seguir["cerca_cuerpo"] = self.motivos_seguir.get("cerca_cuerpo", 0) + 1
        mot = ("ik" if not llega else "lejos_plan" if np.max(np.abs(q2 - qp)) > 0.35
               else "choque" if self.choca_cuerpo(q2, holgura=0.0) else None)
        if mot:
            self.motivos_seguir[mot] = self.motivos_seguir.get(mot, 0) + 1
            self.fallos_seguir += 1
            q2 = q + np.clip(qp - q, -0.01, 0.01)
        self.q_brazo = q2
        self.paso(0.0, 0.0)
        e = P - self.d.site_xpos[self.sid_nom]
        return q2, np.clip(corr + K_CORR * e, -0.03, 0.03)

    # ------------------------------------------------------------------ mission
    def correr(self):
        t0 = time.time()
        res = dict(caso=self.caso, semilla_probeta=self.w.semilla, T=self.w.T, arranque=self.arranque)
        try:
            # 1. voir depuis le départ
            self.mirar_a([self.pr["x_cordon"] * 0 + self.pelvis()[0] + 2.0, self.pelvis()[1], ALTURA_CHAPA])
            cord = None
            for yaw in (0.0, 0.5, -0.5, 1.0, -1.0):
                self.cuello = (yaw, 0.45)
                self.esperar(0.6)
                cord = self.ver_cordon(objetivo="pieza")     # de loin, le cordon fait ~25 px : on cherche la pièce soudée entière
                if cord is not None:
                    break
            if cord is None:
                return dict(res, final="no se pudo ver: ningún cordón a la vista")
            res["ver_lejos"] = self._err_recta(cord, solo_centro=True)
            # 2. s'approcher jusqu'à MIRAR_DESDE avant le poste de travail : de là, le cou (±0,7 rad de tangage) voit encore le cordon entier;
            #    depuis le poste de travail, il faudrait baisser le regard de 67° et la caméra ne voit qu'un morceau (mesuré : 7 cm sur 30)
            res["parada_mirar"] = self.acercarse(cord, antes=MIRAR_DESDE)
            # 3. regarder de nouveau de près
            self.mirar_a(cord["centro"])
            c2 = self.ver_cordon(4)
            if c2 is not None:
                cord = c2
            res["ver_cerca"] = self._err_recta(cord)
            # 3b. dernier tronçon avec le cordon vu de près (de loin, son centre sort avec ~3 cm d'erreur)
            res["parada"] = self.acercarse(cord, desplaz=-TRAMO / 2 + TRAMO / (2 * SUBTRAMOS))
            # 4–5. deux passes
            plan = U.plan_pasada(self.w)
            res["plan"] = plan
            # le tronçon de 15 cm se fait en SUBTRAMOS arrêts, avec des pas de côté entre eux : depuis un arrêt, le bras atteint ~13 cm
            # (à l'intérieur il frôle la taille, à l'extérieur il n'arrive pas : mesuré), et la moitié de cela s'atteint avec de la marge
            pas = {"A": dict(ok=False, filas=[], tramos=0, fallos={}), "B": dict(ok=False, filas=[], tramos=0, fallos={})}
            res["paradas_extra"] = []
            n_sub = SUBTRAMOS
            for j in range(n_sub):
                a = -TRAMO / 2 + TRAMO * j / n_sub
                b = a + TRAMO / n_sub
                if j > 0:
                    self.q_brazo = None                      # bras dans la posture de marche avant de faire les pas de côté
                    self.esperar(1.0)
                    res["paradas_extra"].append(self.acercarse(cord, desplaz=(a + b) / 2))
                for nom, lado in (("A", 1), ("B", -1)):
                    p = (self.pasada_planificada if PLANIFICAR else self.pasada)(cord, lado, plan["xp"], rango=(a, b))
                    P = pas[nom]
                    P["ok"] = P["ok"] or p["ok"]
                    P["filas"] += p.get("filas", [])
                    P["tramos"] += p.get("tramos", 0) or 0
                    P["fallos"][f"sub{j}"] = p.get("fallos") or p.get("motivo")
            for P in pas.values():
                if not P["filas"]:
                    P["ok"], P["motivo"] = False, "sin postura para apoyar en ningún subtramo"
            res["trayectorias"] = {k: [[f["y"], f["x"], f["F"], f["incl"]] for f in v["filas"][::4]] for k, v in pas.items()}
            res["pasadas"] = {k: dict(ok=v["ok"], motivo=v.get("motivo"), fallos=v.get("fallos"), resumen=self._resumen(v, plan))
                              for k, v in pas.items()}
            res["choques"] = self.choques[:20]
            if not all(v["ok"] for v in pas.values()) or len(pas) < 2:
                res["final"] = "no concluyente: " + "; ".join(v.get("motivo", "") for v in pas.values() if not v["ok"])
            else:
                res.update(self._ultrasonido(pas, plan))
        except Caida as e:
            res["final"] = f"caída a los {e.args[0]:.1f} s"
            res["choques"] = self.choques[:20]
        res["verdad"] = self.w.juzgar()["veredicto"]
        res["t_sim"] = round(self.t, 1)
        res["t_real"] = round(time.time() - t0, 1)
        return res

    def _err_recta(self, cord, solo_centro=False):
        pr = self.pr
        c = np.asarray(cord["centro"])
        if solo_centro:
            return dict(centro_pieza_mm=[round(float((c[0] - pr["x_cordon"]) * 1000), 1), round(float((c[1] - pr["y_centro"]) * 1000), 1)],
                        puntos=cord["n"])
        e_lat = (c[0] - pr["x_cordon"]) * 1000.0
        e_alt = (c[2] - pr["altura"]) * 1000.0
        ang = math.degrees(math.atan2(abs(cord["dir"][0]), abs(cord["dir"][1])))
        return dict(lateral_mm=round(float(e_lat), 1), altura_mm=round(float(e_alt), 1), giro_grados=round(float(ang), 2), puntos=cord["n"])

    def _resumen(self, p, plan):
        if not p["ok"]:
            return None
        F = np.array([f["F"] for f in p["filas"]])
        I = np.array([f["incl"] for f in p["filas"]])
        X = np.array([f["x"] for f in p["filas"]]) - plan["xp"]
        Y = np.array([f["y"] for f in p["filas"]])
        return dict(n=len(F), fuerza_media=round(float(F.mean()), 2), fuerza_p5=round(float(np.percentile(F, 5)), 2),
                    sin_contacto=round(float((F <= 0).mean()), 3), incl_p95=round(float(np.percentile(I, 95)), 2),
                    desvio_med_mm=round(float(np.median(X)), 2), desvio_p95_mm=round(float(np.percentile(np.abs(X), 95)), 2),
                    y_cubierto_mm=[round(float(Y.min()), 1), round(float(Y.max()), 1)],
                    tramos=p.get("tramos"), corr_p95_mm=round(1000 * float(np.percentile(self.err_brazo, 95)), 1) if self.err_brazo else None,
                    pelvis=[round(float(v), 3) for v in self.pelvis()])

    def _ultrasonido(self, pas, plan):
        """La trajectoire RÉELLE du sabot (écart et couplage par mm) entre dans le simulateur d'ultrasons."""
        ven = (self.w.L / 2 - TRAMO * 500, self.w.L / 2 + TRAMO * 500)
        ys = np.arange(ven[0], ven[1] + 1e-6, 1.0)
        tray = {}
        for nom, p in pas.items():
            Y = np.array([f["y"] for f in p["filas"]])
            o = np.argsort(Y)
            Y = Y[o]
            X = np.array([f["x"] for f in p["filas"]])[o]
            C = np.array([U.acoplamiento(f["F"], f["incl"]) for f in p["filas"]])[o]
            err = np.interp(ys, Y, X - plan["xp"])
            c = np.interp(ys, Y, C)
            c[(ys < Y.min()) | (ys > Y.max())] = 0.0                   # ce que le sabot n'a pas parcouru : sans couplage
            tray[nom] = (err, c)
        r = U.inspeccionar(self.w, self.rng, error_xp=tray["A"][0], c=tray["A"][1], plan=plan, error_xp_b=tray["B"][0], c_b=tray["B"][1],
                           ventana=ven)
        return dict(final=r["veredicto"], verdad_tramo=self.w.juzgar(ventana=ven)["veredicto"], ventana_mm=ven, ut=dict(rechazos=r["rechazos"], sin_acoplar=r["sin_acoplar"], hueco_mm=r["hueco_mm"],
                                                 indicaciones=r["indicaciones"][:10]))


def caso(k):
    try:
        return Mision(k, log=lambda *a: None).correr()
    except Exception as e:  # noqa: BLE001
        import traceback
        return dict(caso=k, final=f"error: {e!r}", traza=traceback.format_exc()[-1500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--casos", type=int, default=10)
    ap.add_argument("--primero", type=int, default=0)
    ap.add_argument("--procesos", type=int, default=1)
    ap.add_argument("--salida", default="mision")
    a = ap.parse_args()
    ks = list(range(a.primero, a.primero + a.casos))
    if a.procesos > 1:
        with Pool(a.procesos) as p:
            filas = p.map(caso, ks)
    else:
        filas = [caso(k) for k in ks]
    out = AQUI / "resultados" / f"{a.salida}.jsonl"
    with open(out, "w") as f:
        for r in filas:
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
    for r in filas:
        print(r["caso"], r.get("final"), r.get("verdad"), json.dumps({k: r.get(k) for k in ("ver_lejos", "ver_cerca", "parada")}, default=float))


if __name__ == "__main__":
    main()
