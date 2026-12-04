"""Scène d'entrepôt pour le P1 : germe → allée avec étagères, bacs ouverts avec des pièces de rechange mélangées et des distracteurs.

Étapes :
  1. tracé (germe) : allée le long de +x, modules d'étagère de 1,0 m des deux côtés, 4 tablettes, bacs ouverts sur les 3 du
     haut (0,55–1,55 m, portée du bras);
  2. répartition : chaque pièce du catalogue dans 1 ou 2 bacs (parfois partagés avec une autre), et des distracteurs (pièces semblables
     hors catalogue et primitives de couleur) dans certains bacs; `omitir` laisse de côté les pièces demandées (missions H5);
  3. dépôt : les pièces tombent dans leurs bacs avec la physique (corps libres, 1,2 s à 2 ms); on enregistre où elles sont restées;
  4. scène finale : étagères, bacs et pièces FIXES dans leur pose déposée + le P1 (`p1_casa.xml`) avec la caméra
     de la tête (`camara_rgb.anadir_camara`) + éclairage du plafond.

Le manifeste (`Almacen.manifiesto`) garde la vérité : où se trouve chaque pièce. L'étiquetage (`generar_dataset.py`) et l'arbitre
l'utilisent; la perception ne le lit jamais.

Raccourcis déclarés : la collision des pièces au dépôt est l'enveloppe convexe de leur maillage; les pièces n'entrent pas en collision
avec le robot pendant les missions (elles sont dans des bacs ouverts et la phase 1 n'y touche pas); la position des étagères est connue
(plan de l'entrepôt).

Utilisation : python almacen.py <germe> [--sin-robot] [--xml sortie.xml]   → écrit le MJCF et le manifeste dans cache/almacenes/
"""
import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np

import camara_rgb as CAM
import piezas as PZ

# le mj_step d'origine : en important la marche du P1 (marcha_p1 → validar_p1 → talla_p1), talla_p1 remplace mujoco.mj_step par un pas avec
# l'enveloppe couple-vitesse du P1, qui échoue sur le modèle de dépôt des pièces (il n'a pas le robot)
_MJ_STEP = mujoco.mj_step

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
P1_SIM = RAIZ / "modelos" / "08-BX7-170-P1" / "sim"
CACHE = AQUI / "cache" / "almacenes"
CAT = json.loads((AQUI / "catalogo.json").read_text())["piezas"]
SKUS = [p["sku"] for p in CAT]

MATERIAL_PIEZA = {"acero": ([0.60, 0.61, 0.63, 1], 0.9, 0.85, 0.25), "inox": ([0.70, 0.70, 0.72, 1], 0.9, 0.8, 0.2),
                  "alu": ([0.78, 0.79, 0.81, 1], 0.6, 0.5, 0.15), "caucho": ([0.07, 0.07, 0.07, 1], 0.15, 0.2, 0.0)}
MAT_SKU = {"rodamiento_608": "acero", "rodamiento_6204": "acero", "tornillo_m5x16": "inox", "tornillo_m8x30": "inox", "tuerca_m8": "inox",
           "arandela_m8": "inox", "polea_gt2_20t": "alu", "acoplamiento_5_8": "alu", "correa_gt2_200": "caucho", "engranaje_m1_z20": "acero"}
DENSIDAD = {"acero": 7850, "inox": 7900, "alu": 2700, "caucho": 1200}
UNIDADES = {"correa_gt2_200": (1, 3), "rodamiento_6204": (2, 6), "acoplamiento_5_8": (2, 6), "polea_gt2_20t": (2, 7),
            "engranaje_m1_z20": (2, 6), "arandela_m8": (10, 24), "tuerca_m8": (8, 18)}   # le reste : 4–14
# rondelles et écrous avec plus d'unités : plats et petits, ils se cachent entre eux et la première série de 645 images comptait
# 19 rondelles étiquetées contre 1 101 vis M8
ALTURA_BALDAS = (0.12, 0.62, 1.02, 1.42)          # ± 0,04 par module; bacs sur les 3 du haut
MOD_ANCHO, MOD_FONDO = 1.0, 0.45
COL_ESTANTE = [(0.95, 0.45, 0.08), (0.10, 0.25, 0.65), (0.55, 0.57, 0.60), (0.15, 0.15, 0.17), (0.85, 0.75, 0.15)]
COL_CAJA = [(0.10, 0.30, 0.75), (0.75, 0.15, 0.12), (0.45, 0.46, 0.48), (0.95, 0.75, 0.10), (0.12, 0.12, 0.13), (0.15, 0.55, 0.25),
            (0.85, 0.85, 0.85)]


class Almacen:
    def __init__(self, semilla, omitir=(), n_modulos=None, robot=True, perfil="gemini_335l", asentar=True, log=print):
        self.semilla, self.omitir, self.robot, self.perfil = int(semilla), tuple(omitir), robot, perfil
        self.rng = np.random.default_rng(self.semilla)
        self.indice = PZ.asegurar()
        t0 = time.time()
        self._trazar(n_modulos)
        self._repartir()
        if asentar:
            self._asentar()
        self.spec = self._escena()
        self.m = self.spec.compile()
        self._ids()
        log(f"almacén {self.semilla}: {len(self.estanterias)} módulos, {len(self.cajas)} cajas, "
            f"{sum(1 for p in self.piezas if p['clase'] >= 0)} refacciones + {sum(1 for p in self.piezas if p['clase'] < 0)} distractores "
            f"({time.time() - t0:.1f} s)")

    # ---------- 1. tracé
    def _trazar(self, n_modulos):
        r = self.rng
        self.ancho_pasillo = float(r.uniform(1.4, 2.0))
        n = int(n_modulos or r.integers(2, 5))
        self.x0 = float(r.uniform(1.2, 2.0))       # le robot part de x = 0, tourné vers +x
        self.estanterias, self.cajas = [], []
        for lado in (-1, 1):
            y_cara = lado * self.ancho_pasillo / 2
            for i in range(n):
                xa = self.x0 + i * (MOD_ANCHO + 0.04)
                baldas = [z + float(r.uniform(-0.04, 0.04)) if k else z for k, z in enumerate(ALTURA_BALDAS)]
                e = dict(id=len(self.estanterias), lado=lado, x=[xa, xa + MOD_ANCHO], y_cara=y_cara,
                         y_fondo=y_cara + lado * MOD_FONDO, baldas=baldas, color=int(r.integers(len(COL_ESTANTE))))
                self.estanterias.append(e)
                for nb, zb in enumerate(baldas[1:], start=1):
                    x = xa + 0.03
                    while True:
                        w = float(r.uniform(0.18, 0.40))
                        if x + w > xa + MOD_ANCHO - 0.03:
                            break
                        if r.random() < 0.06:            # emplacement sans bac
                            x += w + 0.02
                            continue
                        f = float(r.uniform(0.22, 0.34))
                        h = float(r.uniform(0.06, 0.12))
                        off = float(r.uniform(0.01, 0.05))
                        yc = y_cara + lado * (off + f / 2)
                        self.cajas.append(dict(id=len(self.cajas), estanteria=e["id"], balda=nb, centro=[x + w / 2, yc, zb + 0.012],
                                               tam=[w, f, h], color=int(r.integers(len(COL_CAJA))), contenido=[]))
                        x += w + float(r.uniform(0.01, 0.04))
        self.fin_pasillo = self.x0 + n * (MOD_ANCHO + 0.04) + 1.0

    # ---------- 2. répartition
    def _repartir(self):
        """Comme un vrai entrepôt : presque tous les bacs n'ont qu'une seule référence (beaucoup d'unités); ~30 % en mélangent 2–3. Les
        pièces du catalogue occupent 1–2 bacs chacune; les autres bacs contiennent des distracteurs (pièces semblables hors catalogue et
        primitives), pour que le réseau apprenne à ne pas étiqueter ce qui n'en est pas."""
        r = self.rng
        orden = list(range(len(self.cajas)))
        r.shuffle(orden)
        self.piezas = []
        tipos = []                                   # (type, nom, classe) par référence à placer
        for clase, sku in enumerate(SKUS):
            if sku in self.omitir:
                continue
            for _ in range(int(r.integers(1, 4))):
                tipos.append(("pieza", sku, clase))
        dis = list(PZ.DISTRACTORES)
        i = 0
        for cid in orden:
            c = self.cajas[cid]
            if r.random() < 0.08:                    # bac vide
                continue
            refs = [tipos[i]] if i < len(tipos) else [("distractor", str(r.choice(dis)), -1)]
            i += 1
            if r.random() < 0.3:                     # bac mélangé
                for _ in range(int(r.integers(1, 3))):
                    refs.append(("distractor", str(r.choice(dis)), -1) if r.random() < 0.6 else
                                ("primitiva", str(r.choice(["box", "cylinder", "capsule", "ellipsoid", "sphere"])), -2))
            for ref in refs:
                lo, hi = UNIDADES.get(ref[1], (4, 14)) if ref[0] == "pieza" else (1, 6)
                if ref[1] == "correa_gt2_200" and min(c["tam"][:2]) < 0.1:
                    continue
                for _ in range(int(r.integers(lo, hi + 1))):
                    c["contenido"].append(ref)
        self.sin_caja = [t[1] for t in tipos[i:]]   # pièces qui n'ont pas trouvé de place (signalé)
        for c in self.cajas:
            w, f, h = c["tam"]
            for j, (tipo, nombre, clase) in enumerate(c["contenido"]):
                ang = r.uniform(0, 2 * math.pi)
                eje = r.normal(size=3)
                eje /= np.linalg.norm(eje)
                q = np.r_[math.cos(ang / 2), math.sin(ang / 2) * eje]
                p = [c["centro"][0] + r.uniform(-0.38, 0.38) * w, c["centro"][1] + r.uniform(-0.38, 0.38) * f,
                     c["centro"][2] + 0.03 + 0.012 * j]
                d = dict(id=len(self.piezas), tipo=tipo, nombre=nombre, clase=clase, caja=c["id"], pos=p, quat=q.tolist())
                if tipo == "primitiva":
                    d["tam"] = (r.uniform(0.006, 0.03, 3)).tolist()
                    d["rgba"] = r.uniform(0.05, 0.95, 3).tolist() + [1.0]
                if tipo == "pieza" and nombre == "correa_gt2_200":
                    d["variante"] = str(r.choice(["aro", "ovalo", "ocho"]))
                self.piezas.append(d)

    def _malla(self, p):
        if p["tipo"] == "pieza":
            suf = f"_{p['variante']}" if "variante" in p else ""
            return f"{p['nombre']}{suf}"
        return p["nombre"]

    def _anadir_piezas(self, spec, libres):
        mallas = set()
        for p in self.piezas:
            nombre = f"pz{p['id']}_{p['nombre']}"
            b = spec.worldbody.add_body(name=nombre, pos=p["pos"], quat=p["quat"])
            if libres:
                b.add_freejoint()
            if p["tipo"] == "primitiva":
                tipo = getattr(mujoco.mjtGeom, f"mjGEOM_{p['nombre'].upper()}")
                b.add_geom(name=nombre, type=tipo, size=p["tam"], rgba=p["rgba"], density=900, contype=4 if libres else 0,
                           conaffinity=5 if libres else 0)
                continue
            mn = self._malla(p)
            if mn not in mallas:
                spec.add_mesh(name=mn, file=str(PZ.SALIDA / f"{mn}.stl"))
                mallas.add(mn)
            mat = MAT_SKU.get(p["nombre"], "acero")
            b.add_geom(name=nombre, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mn, material=f"mat_{mat}", rgba=MATERIAL_PIEZA[mat][0], density=DENSIDAD[mat],
                       contype=4 if libres else 0, conaffinity=5 if libres else 0)

    def _anadir_estanterias(self, spec, contype=1, conaffinity=3):
        wb = spec.worldbody
        for e in self.estanterias:
            x0, x1 = e["x"]
            yc, yf = e["y_cara"], e["y_fondo"]
            ym, zt = (yc + yf) / 2, e["baldas"][-1] + 0.45
            mat = f"mat_estante{e['id']}"
            self._material(spec, mat, list(COL_ESTANTE[e["color"]]) + [1], specular=0.4, shininess=0.4)
            self._material(spec, f"mat_tablero{e['id']}", [0.62, 0.48, 0.32, 1], specular=0.1, shininess=0.1)
            for xx in (x0 + 0.02, x1 - 0.02):
                for yy in (yc + 0.02 * np.sign(yf - yc), yf - 0.02 * np.sign(yf - yc)):
                    wb.add_geom(name=f"est{e['id']}_poste_{xx:.2f}_{yy:.2f}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, zt / 2],
                                pos=[xx, yy, zt / 2], material=mat, rgba=self._rgba(mat), contype=contype, conaffinity=conaffinity)
            for k, zb in enumerate(e["baldas"]):
                wb.add_geom(name=f"est{e['id']}_balda{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[(x1 - x0) / 2, MOD_FONDO / 2, 0.012],
                            pos=[(x0 + x1) / 2, ym, zb], material=f"mat_tablero{e['id']}" if k else mat,
                            rgba=self._rgba(f"mat_tablero{e['id']}" if k else mat), contype=contype,
                            conaffinity=conaffinity)
                if k:
                    wb.add_geom(name=f"est{e['id']}_larguero{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[(x1 - x0) / 2, 0.008, 0.03],
                                pos=[(x0 + x1) / 2, yc + 0.008 * np.sign(yf - yc), zb - 0.03], material=mat, rgba=self._rgba(mat), contype=contype,
                                conaffinity=conaffinity)
            wb.add_geom(name=f"est{e['id']}_fondo", type=mujoco.mjtGeom.mjGEOM_BOX, size=[(x1 - x0) / 2, 0.005, zt / 2],
                        pos=[(x0 + x1) / 2, yf, zt / 2], material="mat_pared", rgba=self._rgba("mat_pared"), contype=contype, conaffinity=conaffinity)
        for c in self.cajas:
            w, f, h = c["tam"]
            cx, cy, cz = c["centro"]
            t = 0.004
            mat = f"mat_caja{c['id']}"
            self._material(spec, mat, list(COL_CAJA[c["color"]]) + [1], specular=0.3, shininess=0.3)
            for nom, size, pos in (("suelo", [w / 2, f / 2, t / 2], [cx, cy, cz + t / 2]),
                                   ("px", [t / 2, f / 2, h / 2], [cx + w / 2 - t / 2, cy, cz + h / 2]),
                                   ("nx", [t / 2, f / 2, h / 2], [cx - w / 2 + t / 2, cy, cz + h / 2]),
                                   ("py", [w / 2, t / 2, h / 2], [cx, cy + f / 2 - t / 2, cz + h / 2]),
                                   ("ny", [w / 2, t / 2, h / 2], [cx, cy - f / 2 + t / 2, cz + h / 2])):
                wb.add_geom(name=f"caja{c['id']}_{nom}", type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, material=mat, rgba=self._rgba(mat),
                            contype=contype | 4, conaffinity=conaffinity | 4)

    def _rgba(self, mat):
        return self._colores[mat]

    def _material(self, spec, name, rgba, **kw):
        if not hasattr(self, "_colores"):
            self._colores = {}
        self._colores[name] = list(rgba)
        if spec.material(name) is None:
            spec.add_material(name=name, rgba=list(rgba), **kw)

    def _materiales_piezas(self, spec):
        for k, (rgba, spc, shi, refl) in MATERIAL_PIEZA.items():
            self._material(spec, f"mat_{k}", rgba, specular=spc, shininess=shi, reflectance=refl)
        self._material(spec, "mat_pared", [0.80, 0.80, 0.78, 1], specular=0.05)

    # ---------- 3. dépôt
    def _asentar(self, seg=2.0):
        spec = mujoco.MjSpec()
        spec.option.timestep = 0.002
        spec.option.noslip_iterations = 2
        self._materiales_piezas(spec)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
        self._anadir_estanterias(spec)
        self._anadir_piezas(spec, libres=True)
        m = spec.compile()
        d = mujoco.MjData(m)
        for _ in range(int(seg / m.opt.timestep)):
            _MJ_STEP(m, d)
        for p in self.piezas:
            b = m.body(f"pz{p['id']}_{p['nombre']}")
            p["pos"] = d.xpos[b.id].round(5).tolist()
            p["quat"] = d.xquat[b.id].round(6).tolist()
            c = self.cajas[p["caja"]]
            w, f, h = c["tam"]
            dentro = abs(p["pos"][0] - c["centro"][0]) < w / 2 and abs(p["pos"][1] - c["centro"][1]) < f / 2 and \
                c["centro"][2] - 0.01 < p["pos"][2] < c["centro"][2] + h + 0.05
            p["en_caja"] = bool(dentro)
            p["v_final"] = round(float(np.linalg.norm(d.cvel[b.id][3:])), 4)
        self.asentado = dict(segundos=seg, fuera_de_caja=sum(not p["en_caja"] for p in self.piezas),
                             v_max_final=max([p["v_final"] for p in self.piezas] or [0.0]))
        # ce qui est sorti de son bac (tombé au sol ou sur la tablette) reste où il est mais ne compte pas comme « dans son bac »

    # ---------- 4. scène finale
    def _escena(self):
        if self.robot:
            spec = mujoco.MjSpec.from_file(str(P1_SIM / "p1_casa.xml"))
            spec.meshdir = str(P1_SIM / "meshes")
            CAM.anadir_camara(spec, self.perfil)
        else:
            spec = mujoco.MjSpec()
            spec.worldbody.add_geom(name="suelo", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.4, 0.4, 0.42, 1])
        spec.visual.global_.offwidth = 1920
        spec.visual.global_.offheight = 1200
        spec.visual.quality.shadowsize = 2048
        self._materiales_piezas(spec)
        self._anadir_estanterias(spec)
        self._anadir_piezas(spec, libres=False)
        wb = spec.worldbody
        # murs de l'entrepôt (pour que le fond ne soit pas le ciel vide)
        L = self.fin_pasillo + 2.0
        for nom, size, pos in (("pared_fin", [0.05, 4.0, 2.5], [L, 0, 2.5]), ("pared_ini", [0.05, 4.0, 2.5], [-2.0, 0, 2.5]),
                               ("pared_izq", [L / 2 + 1, 0.05, 2.5], [L / 2 - 1, 4.0, 2.5]),
                               ("pared_der", [L / 2 + 1, 0.05, 2.5], [L / 2 - 1, -4.0, 2.5]),
                               ("techo", [L / 2 + 1, 4.0, 0.05], [L / 2 - 1, 0, 5.0])):
            wb.add_geom(name=nom, type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, material="mat_pared", rgba=self._rgba("mat_pared"), contype=0,
                        conaffinity=0)
        # éclairage du plafond le long de l'allée (generar_dataset le change à chaque image)
        for i, x in enumerate(np.linspace(self.x0 - 0.5, self.fin_pasillo - 0.5, 4)):
            wb.add_light(name=f"luz{i}", pos=[float(x), 0, 3.6], dir=[0, 0, -1], diffuse=[0.55, 0.55, 0.55], specular=[0.2, 0.2, 0.2],
                         cutoff=70, exponent=2, castshadow=(i % 2 == 0))
        return spec

    def _ids(self):
        m = self.m
        self.geom_pieza = {}
        for p in self.piezas:
            p["geom"] = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"pz{p['id']}_{p['nombre']}"))
            self.geom_pieza[p["geom"]] = p

    @property
    def manifiesto(self):
        return dict(semilla=self.semilla, omitir=list(self.omitir), perfil=self.perfil, ancho_pasillo=self.ancho_pasillo, x0=self.x0,
                    fin_pasillo=self.fin_pasillo, estanterias=self.estanterias, cajas=self.cajas,
                    piezas=[{k: v for k, v in p.items() if k != "geom"} for p in self.piezas], asentado=getattr(self, "asentado", None))

    def guardar(self, xml=None):
        CACHE.mkdir(parents=True, exist_ok=True)
        xml = Path(xml or CACHE / f"almacen_{self.semilla}.xml")
        xml.write_text(self.spec.to_xml())
        (xml.with_suffix(".json")).write_text(json.dumps(self.manifiesto, indent=1, default=float))
        return xml


def poner_robot(m, d, x, y, yaw, cuello_yaw=0.0, cuello_pitch=0.0, postura=None):
    """Place le P1 en (x, y, lacet) avec le cou tourné; sans physique (pour les rendus du jeu de données).
    postura : un qpos de `marcha_p1.grabar` (vraies postures de marche, bassin relatif); sans elle, qpos0 (debout)."""
    j = m.joint("root").qposadr[0]
    if postura is None:
        d.qpos[:] = m.qpos0
        q_rel = np.array([1.0, 0, 0, 0])
    else:
        d.qpos[:len(postura)] = postura
        q_rel = np.asarray(postura[j + 3:j + 7], float)
    d.qpos[j:j + 2] = [x, y]
    qy = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, qy, q_rel)
    d.qpos[j + 3:j + 7] = q
    d.qpos[m.joint("cuello_yaw").qposadr[0]] = cuello_yaw
    d.qpos[m.joint("cuello_pitch").qposadr[0]] = cuello_pitch
    mujoco.mj_forward(m, d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("semilla", type=int)
    ap.add_argument("--sin-robot", action="store_true")
    ap.add_argument("--xml")
    a = ap.parse_args()
    A = Almacen(a.semilla, robot=not a.sin_robot)
    print(A.asentado)
    print("->", A.guardar(a.xml))
