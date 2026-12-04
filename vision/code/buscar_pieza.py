"""Mission « trouve la pièce X » avec le P1 qui marche pour vrai dans l'entrepôt (H4, H5).

Chaîne (on ne touche pas à la marche : `marcha_p1.Marcha` = politique A de terrain + contrôle de cap de `control_rl`) :
  1. parcours de recherche : au centre de l'allée, une station devant chaque module d'étagère; à chacune, le robot s'arrête et balaie
     les deux côtés avec le COU (lacet ±1,15 et ±1,5, tangage 0,2 / 0,45 / 0,7 : 12 images);
  2. perception par image : caméra de la tête (Gemini 335L simulée, avec les effets du capteur) → détecteur → `localizar_3d` avec la
     profondeur bruitée et la pose de la tête → `seguimiento.Seguidor` (confirmée = 3 images, ≥ 0,5 de confiance, ≤ 8 cm);
  3. si la pièce demandée est confirmée : il s'approche jusqu'à 0,5 m (horizontal, bassin–pièce) face à l'étagère, et s'arrête;
     si le parcours se termine sans la confirmer : il répond « absente » (H5).
L'ARBITRE utilise la vérité (manifeste de l'entrepôt, contacts) : la pièce vers laquelle il est allé est-elle de la classe demandée et
à ≤ 10 cm d'une vraie?, distance finale à cette pièce, contacts robot–étagère/bac, chutes. Le robot ne le lit jamais.

Raccourcis déclarés (en plus de ceux du README) : pose de la tête = celle du simulateur; plan de l'entrepôt connu (stations devant
chaque module); l'allée est libre (les obstacles et le planificateur ne font pas partie de cette mission); la politique de marche ne
voit pas le cou (son observation porte le cou au repos : avec le cou tourné dans l'observation, le P1 tombe en 2 s; la tête pèse
0,09 kg); « désigner » = s'arrêter devant en la regardant (le geste du bras est À FAIRE avec la phase 2).

Détecteurs : --pesos <.pt|.onnx> (le vrai) · --oraculo (boîtes de la segmentation avec confiance 1 : DIAGNOSTIC de la chaîne de
navigation, jamais un résultat de H4).
Utilisation : python buscar_pieza.py --pesos cache/modelos/x.pt --almacenes 10 --semillas 3 [--ausente] [--procesos 4] [--video 0]
     → resultados/h4_mision[_oraculo].jsonl et .json (H5 avec --ausente : h5_…)
"""
import argparse
import json
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import almacen as A  # noqa: E402   (antes que marcha_p1: guarda el mj_step original)
import calidad as Q  # noqa: E402
import camara_rgb as CAM  # noqa: E402
import detector as DET  # noqa: E402
import localizar_3d as L3  # noqa: E402
import seguimiento as SG  # noqa: E402

AQUI = Path(__file__).resolve().parent
D_OBJ, TOL = 0.5, 0.1
YAWS, PITCHES = (0.95, 1.25, 1.55), (0.15, 0.4, 0.65)   # cou : lacet ±1,57, tangage ±0,7
T_CUELLO = 0.6          # s pour que le cou arrive avant chaque image
L_LINEA, PSI_LINEA_MAX = 0.8, 0.35   # avec 1,5 / 0,3, la marche dérivait de 0,36 m de côté sur 2,5 m d'allée
N_CERCA, MARGEN_MM = 3, 3.0   # inspection rapprochée : images et marge sur la bande de taille mesurée (e13_tamano.json)
try:
    BANDA_MM = {k: (round(v["p10_mm"] - MARGEN_MM, 1), round(v["p90_mm"] + MARGEN_MM, 1))
                for k, v in json.loads((Path(__file__).resolve().parent / "resultados" / "e13_tamano.json").read_text())["por_clase"].items()}
except FileNotFoundError:
    BANDA_MM = {}
RUMBO_DIAG = 1.0     # rad par rapport à l'allée pendant l'approche (0,35 m/s : 1 m de côté pour ~1,2 m d'avance, mesuré)
VX_ATRAS = -0.5
HOLGURA_CARA = 0.35   # m : bassin–face de l'étagère (plan connu). Mesuré (30 missions) : 0,5 m de la pièce tout court mettait la hanche dans le montant; 0,28-0,33 met le poignet (balancement) dans la tablette et le montant; 0,35 : 0 contact
VX_CRUCERO, VX_LENTO = 0.5, 0.35   # resultados/curva_orden_p1.json : sous 0,25, la politique ne marche pas; 0,35 → 0,26 m/s et freine en 4 cm
FRENADA = 0.04


class Oraculo:
    """Boîtes de la segmentation (vérité) de la classe demandée. SEULEMENT pour le diagnostic."""
    version = "oraculo"

    def __init__(self):
        self.ctx = None

    def detectar(self, rgb):
        a, cam, d = self.ctx
        import generar_dataset as G
        return [DET.Deteccion(e["clase"], DET.SKUS[e["clase"]], 1.0, tuple(e["caja"]))
                for e in G.etiquetas(a, cam, d, cam.segmentacion(d))]


class Mision:
    def __init__(self, semilla, sku, ausente, det, rng, video=None, log=print, apagar=None, cerca=False):
        import marcha_p1 as MP
        self.sku, self.clase, self.ausente = sku, DET.SKUS.index(sku), ausente
        self.a = A.Almacen(semilla, omitir=(sku,) if ausente else (), log=lambda *x: None)
        xml = self.a.guardar(A.CACHE / f"mision_{semilla}_{sku}_{int(ausente)}_{os.getpid()}.xml")
        self.M = MP.Marcha(xml)
        xml.unlink()
        xml.with_suffix(".json").unlink()
        self.m, self.d = self.M.m, self.M.d
        c = self.M.c
        self.iy, self.ip = c.nombres.index("cuello_yaw"), c.nombres.index("cuello_pitch")
        self._ocultar_cuello()
        self.cam = CAM.CamaraCabeza(self.m)
        self.det, self.rng, self.log = det, rng, log
        if isinstance(det, Oraculo):
            det.ctx = (self.a, self.cam, self.d)
        self.seg = SG.Seguidor()
        self.cuadros = 0
        self.zona, self.aptos, self.no_aptos, self.apagar = None, {}, {}, apagar   # éteindre : zone dont les images sont assombries (essai)
        self.t = 0.0
        self.cerca = cerca
        self._arbitro()
        self.rec = None
        if video:
            import subprocess
            self.rv = mujoco.Renderer(self.m, 480, 640)
            self.rec = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x480",
                                         "-r", "25", "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "26", str(video)],
                                        stdin=subprocess.PIPE)
            self.ultimo_cuadro = np.zeros((480, 640, 3), np.uint8)

    def _ocultar_cuello(self):
        c = self.M.c
        n = len(c.nombres)
        tam = dict(base_lin_vel=3, base_ang_vel=3, projected_gravity=3, joint_pos=n, joint_vel=n, actions=len(c.idx_accion), command=3)
        off, o = {}, 0
        for tn in c.terminos:
            off[tn] = o
            o += tam[tn]
        _obs = c.obs

        def obs():
            x = _obs()
            for i in (self.iy, self.ip):
                x[off["joint_pos"] + i] = 0.0
                x[off["joint_vel"] + i] = 0.0
            return x
        c.obs = obs

    # ---------------- arbitre (vérité)
    def _arbitro(self):
        m = self.m
        robot = set()
        raiz = m.body("pelvis").id
        for b in range(m.nbody):
            x = b
            while x not in (0, raiz):
                x = m.body_parentid[x]
            if x == raiz:
                robot.add(b)
        self.geom_robot = np.array([m.geom_bodyid[g] in robot for g in range(m.ngeom)])
        self.geom_estante = np.array([m.geom(g).name.startswith(("est", "caja")) for g in range(m.ngeom)])
        self.choques = []
        self.verdad = [p for p in self.a.piezas if p["clase"] == self.clase]      # aussi celles qui sont sorties de leur bac : elles existent

    def _contactos(self):
        d = self.d
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            if (self.geom_robot[g1] and self.geom_estante[g2]) or (self.geom_robot[g2] and self.geom_estante[g1]):
                par = (self.m.geom(g1).name, self.m.geom(g2).name)
                if not self.choques or self.choques[-1][1] != par:
                    self.choques.append((round(self.t, 2), par))

    # ---------------- commande
    def paso(self, vx, psi, cuello=(0.0, 0.0), vy=0.0, wz=None):
        self.M.c.objetivo_extra = {self.iy: cuello[0], self.ip: cuello[1]}
        self.t = self.M.paso(vx, psi, vy, wz)
        self._contactos()
        if self.rec is not None and int(round(self.t / self.M.dt)) % 2 == 0:
            cam = mujoco.MjvCamera()
            p = self.d.xpos[self.M.pelvis]
            cam.lookat[:] = [p[0], p[1], 0.9]
            cam.distance, cam.azimuth, cam.elevation = 3.5, 225, -20
            self.rv.update_scene(self.d, cam)
            self.rec.stdin.write(np.concatenate([self.rv.render(), self.ultimo_cuadro], 1).tobytes())
        if self.M.caido():
            raise Caida(self.t)

    def pelvis(self):
        return self.d.xpos[self.M.pelvis].copy()

    def seguir_linea(self, y_linea, rumbo_linea=0.0):
        e = float(self.pelvis()[1] - y_linea) * (1 if abs(rumbo_linea) < 1 else 0)
        return rumbo_linea + float(np.clip(-math.atan2(e, L_LINEA), -PSI_LINEA_MAX, PSI_LINEA_MAX))

    def ir_x(self, x_obj, vx=VX_CRUCERO):
        while self.pelvis()[0] < x_obj - FRENADA:
            v = vx if x_obj - self.pelvis()[0] > 0.4 else VX_LENTO
            self.paso(v, self.seguir_linea(0.0))
            if self.t > 400:
                raise TiempoAgotado(self.t)
        for _ in range(int(1.0 / self.M.dt)):                       # arrêter
            self.paso(0.0, self.seguir_linea(0.0))

    def mirar(self, yaw, pitch, rumbo):
        n = int(T_CUELLO / self.M.dt)
        for _ in range(n):
            self.paso(0.0, rumbo, (yaw, pitch))
        rgb = self.cam.rgb(self.d)
        img = CAM.efectos_sensor(rgb, self.rng, fuerte=0.5)
        if self.apagar is not None and self.zona == self.apagar:
            img = (img * 0.08).astype(np.uint8)                       # essai « impossible de voir » : lumière éteinte dans cette zone
        z = self.cam.profundidad(self.d, self.rng)
        t, R = self.cam.pose(self.d)
        self.cuadros += 1
        mot = Q.motivo(Q.medir(img))
        if mot is None:
            self.aptos[self.zona] = self.aptos.get(self.zona, 0) + 1
            dets = self.det.detectar(img)
        else:                                                         # une image inutilisable ne compte pas comme regardée
            self.no_aptos[mot] = self.no_aptos.get(mot, 0) + 1
            dets = []
        for dd in dets:
            if dd.clase != self.clase:
                continue
            p, _ = L3.localizar(dd.caja, z, self.cam.K, t, R, L3.medio_espesor(dd.sku))
            self.seg.anadir(self.cuadros, dd.clase, p, dd.conf)
        if self.rec is not None:
            from PIL import Image, ImageDraw
            im = Image.fromarray(img).resize((640, 400))
            dr = ImageDraw.Draw(im)
            for dd in dets:
                b = [v * 0.5 for v in dd.caja]
                dr.rectangle(b, outline=(255, 0, 0) if dd.clase == self.clase else (255, 255, 0), width=2)
            lienzo = np.zeros((480, 640, 3), np.uint8)
            lienzo[40:440] = np.asarray(im)
            self.ultimo_cuadro = lienzo

    def buscar(self):
        a = self.a
        xs = sorted({round((e["x"][0] + e["x"][1]) / 2, 3) for e in a.estanterias})
        for i, x in enumerate(xs):
            self.ir_x(x)
            self.log(f"  t={self.t:.1f} s estación x={x:.2f} pelvis={self.pelvis().round(2).tolist()} cuadros={self.cuadros}")
            for lado in (1, -1):
                self.zona = f"e{i}{'izq' if lado > 0 else 'der'}"
                self.aptos.setdefault(self.zona, 0)
                for yaw in YAWS:
                    for pitch in PITCHES:
                        self.mirar(lado * yaw, pitch, self.seguir_linea(0.0))
            p = self.seg.mejor(self.clase) or self.verificar()
            if p is not None:
                return p
        return None

    def verificar(self):
        """Regard actif : une candidate de la classe vue dans moins de N_CONFIRMAR images (p. ex. des engrenages au bord du champ) est
        regardée de nouveau en pointant la tête vers elle, jusqu'à N_CONFIRMAR fois. Si elle n'est pas confirmée, la recherche continue."""
        cand = sorted((q for q in self.seg.pistas if q.clase == self.clase), key=lambda q: -len(self.seg.cuadros_grupo(q)))
        for q in cand[:2]:
            for k in range(SG.N_CONFIRMAR):
                t, _ = self.cam.pose(self.d)
                v = q.punto - t
                yaw = math.atan2(v[1], v[0]) - self.M.rumbo() + (k - 1) * 0.08
                pitch = math.atan2(-v[2], float(np.hypot(v[0], v[1])))
                self.mirar(float(np.clip(yaw, -1.55, 1.55)), float(np.clip(pitch, -0.7, 0.7)), self.seguir_linea(0.0))
                p = self.seg.mejor(self.clase)
                if p is not None:
                    return p
        return None

    def acercarse(self, P):
        """De la station à la pièce, sans tourner sur place : la politique A ne tourne presque pas à l'arrêt (0,05 rad/s avec wz = 0,5,
        mesuré) et en tournant en marchant elle avance de ~0,5 m. 1) Point d'arrêt S : bassin à HOLGURA_CARA de la face de l'étagère (plan
        connu) et à D_OBJ de la pièce, derrière en x; 2) s'il n'y a pas assez de parcours pour arriver en diagonale (cap ≤ RUMBO_DIAG), il
        recule le long de l'axe de l'allée (vx = −0,5 marche : 0,5 m/s mesuré; −0,3 non); 3) poursuite de S à VX_LENTO avec le cap vers S;
        4) s'arrête en arrivant à D_OBJ de la pièce, à la marge de la face ou en dépassant S, et reste 3 s à regarder la pièce."""
        lado = 1 if P[1] > 0 else -1
        y_cara = lado * self.a.ancho_pasillo / 2
        y_s = y_cara - lado * HOLGURA_CARA
        x_s = P[0] - math.sqrt(max(0.0, D_OBJ ** 2 - (P[1] - y_s) ** 2))
        p = self.pelvis()[:2]
        carrera = abs(y_s - p[1]) / math.tan(RUMBO_DIAG) + 0.6
        t0 = self.t
        if x_s - p[0] < carrera:
            x_atras = x_s - carrera
            while self.pelvis()[0] > x_atras + FRENADA:
                self.paso(VX_ATRAS, -self.seguir_linea(0.0))      # marche arrière : la correction latérale change de signe
                if self.t - t0 > 40:
                    raise TiempoAgotado(self.t)
            for _ in range(int(1.0 / self.M.dt)):
                self.paso(0.0, self.seguir_linea(0.0))
        self.giro_s = round(self.t - t0, 1)        # temps de manœuvre préalable (recul)
        t0 = self.t
        while True:
            p = self.pelvis()[:2]
            if (float(np.hypot(*(P[:2] - p))) <= D_OBJ + FRENADA or abs(y_cara - p[1]) <= HOLGURA_CARA + FRENADA
                    or p[0] >= x_s + FRENADA):
                break
            rumbo = float(np.clip(math.atan2(y_s - p[1], max(x_s - p[0], 0.05)), -RUMBO_DIAG, RUMBO_DIAG))
            ang = math.atan2(P[1] - p[1], P[0] - p[0]) - self.M.rumbo()
            self.paso(VX_LENTO, rumbo, (float(np.clip(ang, -1.5, 1.5)), 0.5))
            if self.t - t0 > 40:
                raise TiempoAgotado(self.t)
        rumbo = self.M.rumbo()
        for _ in range(int(3.0 / self.M.dt)):                       # arrêté, en regardant la pièce
            p = self.pelvis()[:2]
            ang = math.atan2(P[1] - p[1], P[0] - p[0]) - self.M.rumbo()
            self.paso(0.0, rumbo, (float(np.clip(ang, -1.5, 1.5)), 0.6))

    def inspeccion_cercana(self, P, n=N_CERCA):
        """Deuxième passe (après s'être approché à D_OBJ) : la tête pointe vers le point donné par le détecteur de loin et prend n images.
        Dans chacune, la détection (de N'IMPORTE QUELLE classe) dont le point 3D tombe à ≤ SG.RADIO de P donne (a) la classe vue de près,
        avec deux fois plus de pixels que depuis la station, et (b) la taille = plus grand côté de la boîte × 20e centile de la
        profondeur / focale (tamano_profundidad.py). La pièce est CONFIRMÉE si la majorité des vues rapprochées donne la classe cherchée
        et si la médiane de la taille tombe dans la bande mesurée de cette classe (e13_tamano.json : p10 − MARGEN_MM … p90 + MARGEN_MM).
        Sans aucune détection près de P : « sans mesure » (pas de rejet : la pièce peut être cachée par le bord du bac de si près)."""
        clases, tams = [], []
        for k in range(n):
            t, _ = self.cam.pose(self.d)
            v = np.asarray(P) - t
            yaw = math.atan2(v[1], v[0]) - self.M.rumbo() + (k - (n - 1) / 2) * 0.05
            pitch = math.atan2(-v[2], float(np.hypot(v[0], v[1])))
            self.mirar_cerca(float(np.clip(yaw, -1.55, 1.55)), float(np.clip(pitch, -0.7, 0.7)), P, clases, tams)
        lo, hi = BANDA_MM.get(self.sku, (0, 1e9))
        mm = float(np.median(tams)) if tams else None
        if not clases:
            return dict(veredicto="sin medida", vistas=0)
        mayoria = sum(c == self.clase for c in clases) * 2 > len(clases)
        en_banda = mm is not None and lo <= mm <= hi
        return dict(veredicto="confirmada" if mayoria and en_banda else "rechazada", vistas=len(clases),
                    clases=[DET.SKUS[c] for c in clases], tam_mm=None if mm is None else round(mm, 1), banda_mm=[lo, hi],
                    clase_ok=mayoria, tam_ok=en_banda)

    def mirar_cerca(self, yaw, pitch, P, clases, tams):
        rumbo = self.M.rumbo()
        for _ in range(int(T_CUELLO / self.M.dt)):
            self.paso(0.0, rumbo, (yaw, pitch))
        img = CAM.efectos_sensor(self.cam.rgb(self.d), self.rng, fuerte=0.5)
        z = self.cam.profundidad(self.d, self.rng)
        t, R = self.cam.pose(self.d)
        if Q.motivo(Q.medir(img)) is not None:
            return
        f = self.cam.K[0][0]
        mejor, dmin = None, SG.RADIO
        for dd in self.det.detectar(img):
            p, _ = L3.localizar(dd.caja, z, self.cam.K, t, R, L3.medio_espesor(dd.sku))
            if p is not None and float(np.linalg.norm(p - np.asarray(P))) <= dmin:
                mejor, dmin = dd, float(np.linalg.norm(p - np.asarray(P)))
        if mejor is None:
            return
        clases.append(mejor.clase)
        x0, y0, x1, y1 = [int(round(v)) for v in mejor.caja]
        zz = z[max(y0, 0):y1, max(x0, 0):x1]
        zz = zz[(zz > 0.1) & (zz < 5)]
        if zz.size >= 4:
            tams.append(max(x1 - x0, y1 - y0) * float(np.percentile(zz, 20)) / f * 1000)

    def correr(self):
        out = dict(sku=self.sku, ausente=self.ausente, semilla=self.a.semilla)
        try:
            P = self.buscar()
            resp, _, motivo = SG.decidir(self.seg, self.clase, self.aptos)
            if P is None:
                out.update(respuesta=resp, motivo=motivo)
            else:
                out.update(respuesta="encontrada", punto=P.punto.round(4).tolist(), confianza=round(P.confianza, 3), cuadros_pista=len(P.cuadros))
                self.acercarse(P.punto)
                if self.cerca:
                    ins = self.inspeccion_cercana(P.punto)
                    out["cerca"] = ins
                    if ins["veredicto"] == "rechazada":             # de près, ce n'est pas elle : on écarte cette piste (et son groupe) et on décide de nouveau
                        self.seg.pistas = [q for q in self.seg.pistas if not (q.clase == self.clase and
                                                                                float(np.linalg.norm(q.punto - P.punto)) <= SG.RADIO_GRUPO)]
                        resp, _, motivo = SG.decidir(self.seg, self.clase, self.aptos)
                        out.update(respuesta=resp, motivo=f"de cerca no se confirmó ({ins.get('tam_mm')} mm, {ins.get('clases')})"
                                   + (f"; {motivo}" if motivo else ""), punto_rechazado=out.pop("punto"))
            out["cae"] = False
        except Caida as e:
            out.update(cae=True, t_caida=round(e.args[0], 2))
        except TiempoAgotado as e:
            out.update(cae=False, tiempo_agotado=round(e.args[0], 1))
        out.update(aptos_por_zona=self.aptos, no_aptos=self.no_aptos)
        out.update(t=round(self.t, 1), giro_s=getattr(self, "giro_s", None), cuadros=self.cuadros, choques=len(self.choques), primeros_choques=self.choques[:3],
                   pistas=[dict(sku=DET.SKUS[p.clase], n=len(p.cuadros), punto=p.punto.round(3).tolist()) for p in self.seg.pistas][:10])
        # vérité
        pel = self.pelvis()
        out["rumbo_final"] = round(self.M.rumbo(), 3)
        if out.get("punto") is not None and self.verdad:
            dv = [float(np.linalg.norm(np.array(p["pos"]) - np.array(out["punto"]))) for p in self.verdad]
            j = int(np.argmin(dv))
            out["error_pieza_m"] = round(dv[j], 3)
            pv = np.array(self.verdad[j]["pos"])
            out["dist_final_m"] = round(float(np.hypot(*(pv[:2] - pel[:2]))), 3)
        if self.ausente:
            out["ok"] = out.get("respuesta") == "no está" and not out["cae"]
        else:
            out["ok"] = bool(out.get("respuesta") == "encontrada" and out.get("error_pieza_m", 9) <= 0.10 and
                             abs(out.get("dist_final_m", 9) - D_OBJ) <= TOL and out["choques"] == 0 and not out["cae"] and
                             "tiempo_agotado" not in out)
        if self.rec is not None:
            self.rec.stdin.close()
            self.rec.wait()
        self.cam.cerrar()
        return out


class Caida(Exception):
    pass


class TiempoAgotado(Exception):
    pass


def caso(args):
    semilla, k, ausente, pesos, oraculo, video, apagar, cerca = args
    rng = np.random.default_rng(1000 * semilla + k)
    sku = DET.SKUS[int(rng.integers(len(DET.SKUS)))]
    det = Oraculo() if oraculo else DET.DetectorYOLO(pesos)
    t0 = time.time()
    r = Mision(semilla, sku, ausente, det, rng, video=video, log=(lambda *x: print(*x, flush=True)) if video else (lambda *x: None), apagar=apagar, cerca=cerca).correr()
    r.update(k=k, s_reales=round(time.time() - t0, 1), detector=det.version)
    print(json.dumps({kk: r[kk] for kk in ("semilla", "k", "sku", "respuesta", "ok", "cae", "choques", "t") if kk in r}
                     | {kk: r[kk] for kk in ("error_pieza_m", "dist_final_m") if kk in r}), flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos")
    ap.add_argument("--oraculo", action="store_true")
    ap.add_argument("--almacenes", type=int, default=10)
    ap.add_argument("--semillas", type=int, default=3)
    ap.add_argument("--ausente", action="store_true")
    ap.add_argument("--procesos", type=int, default=4)
    ap.add_argument("--video", type=int, default=None, help="index du cas enregistré (renders/)")
    ap.add_argument("--semilla0", type=int, default=7000)
    ap.add_argument("--apagar", help="zone (p. ex. e1izq) dont les images sont assombries : essai « impossible de voir »")
    ap.add_argument("--sufijo", default="")
    ap.add_argument("--cerca", action="store_true", help="deuxième passe : inspection rapprochée (classe et taille) avant d'accepter la pièce")
    a = ap.parse_args()
    assert a.pesos or a.oraculo, "falta --pesos (o --oraculo para el diagnóstico)"
    casos = []
    for i in range(a.almacenes):
        for k in range(a.semillas):
            v = None
            if a.video is not None and len(casos) == a.video:
                (AQUI / "renders").mkdir(exist_ok=True)
                v = str(AQUI / "renders" / f"mision_{'h5' if a.ausente else 'h4'}_{'oraculo' if a.oraculo else 'yolo'}.mp4")
            casos.append((a.semilla0 + i, k, a.ausente, a.pesos, a.oraculo, v, a.apagar, a.cerca))
    t0 = time.time()
    hito = "h5" if a.ausente else "h4"
    base = AQUI / "resultados" / f"{hito}_mision{'_oraculo' if a.oraculo else ''}{a.sufijo}"
    parcial = base.with_suffix(".parcial.jsonl")             # chaque cas est écrit à la fin : un redémarrage de la machine ne le perd pas
    hechos = {}
    if parcial.exists():
        for l in parcial.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                hechos[(r["semilla"], r["k"])] = r
    pendientes = [c for c in casos if (c[0], c[1]) not in hechos]
    with Pool(a.procesos, maxtasksperchild=1) as pool, open(parcial, "a") as fp:
        for r in pool.imap_unordered(caso, pendientes):
            fp.write(json.dumps(r) + "\n")
            fp.flush()
            hechos[(r["semilla"], r["k"])] = r
    res = [hechos[(c[0], c[1])] for c in casos]
    with open(base.with_suffix(".jsonl"), "w") as fh:
        for r in res:
            fh.write(json.dumps(r) + "\n")
    n_ok = sum(r["ok"] for r in res)
    umbral = (9, 10) if a.ausente else (27, 30)
    out = dict(hito=hito.upper(), fecha=time.strftime("%Y-%m-%d %H:%M"), detector="oráculo (DIAGNÓSTICO)" if a.oraculo else a.pesos,
               casos=len(res), ok=n_ok, caidas=sum(r["cae"] for r in res), choques=sum(r["choques"] > 0 for r in res),
               umbral=f"≥ {umbral[0]}/{umbral[1]}", cumple=bool(n_ok >= math.ceil(umbral[0] / umbral[1] * len(res)) and not a.oraculo),
               dist_final_m=[r.get("dist_final_m") for r in res], respuestas={x: sum(r.get("respuesta") == x for r in res) for x in ("encontrada", "no está", "no se pudo ver")}, cerca={x: sum((r.get("cerca") or {}).get("veredicto") == x for r in res) for x in ("confirmada", "rechazada", "sin medida")}, segundos=round(time.time() - t0, 1))
    base.with_suffix(".json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
