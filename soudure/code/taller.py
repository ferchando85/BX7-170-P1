"""Atelier d'inspection : le P1 avec l'outil d'inspection dans la main droite et une table avec une éprouvette soudée (projet 23).

Outil (corps `herramienta` sur `muneca_der`, proposition de BX7; masses ESTIMÉES en attendant les pièces) :
  - support sur la bride du poignet (adaptateur imprimé + boîtier) : 0,12 kg;
  - guide linéaire à ressort le long de l'avant-bras (`resorte`) : 1500 N/m, précharge de 4,5 N, course de 15 mm. La compression, mesurée
    par un capteur de position sur le guide, EST la mesure de la force d'appui (F = k · compression) : pas besoin d'un capteur de force;
  - rotule passive avec ressort de centrage (`rotula`, jusqu'à 12°) : le sabot s'appuie à plat même si le bras arrive un peu incliné;
  - sabot avec la sonde (`zapata`, 20 × 32 × 25 mm, 0,08 kg) : la face de contact regarde vers +x de l'outil (le long de l'avant-bras) et
    le faisceau sort vers +y de l'outil (sur le côté : ainsi, la rotation du poignet inverse le faisceau pour la deuxième passe; avec le
    faisceau vers +z, la passe vers l'arrière n'avait pas de posture possible : voir `brazo.py`);
  - caméra rapprochée (`cam_mano`, champ vertical de 70°, 1280 × 800) sur le support, orientée dans la même direction que le sabot.

L'éprouvette : deux tôles d'acier sur la table, soudées bout à bout par un cordon qui court le long de y (de côté pour le robot, qui la
regarde de face). La table et la tôle sont de la géométrie de collision; le cordon est une baguette avec sa surépaisseur.

Utilisation : python taller.py [--semilla 3] [--png renders/taller.png]
"""
import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
P1_SIM = RAIZ / "modelos" / "08-BX7-170-P1" / "sim"
P22 = RAIZ / "herramientas" / "22-vision-piezas-yolo"
for p in (str(P22),):
    if p not in sys.path:
        sys.path.insert(0, p)
import camara_rgb as CAM  # noqa: E402

import soldadura as S  # noqa: E402
import ultrasonido as U  # noqa: E402

K_RESORTE, PRECARGA_N, CARRERA = 1500.0, 4.5, 0.015
ROTULA_MAX, K_ROTULA = math.radians(12), 0.15          # N·m/rad : centre le sabot en l'air, cède à l'appui
ZAPATA = (0.010, 0.016, 0.0125)                        # demi-axes (x le long de l'avant-bras, y = direction du faisceau, z)
BRIDA = 0.07                                           # m, face de la bride sur `muneca_der` (maillage de right_wrist_yaw_link : x ≤ 0,066)
PUNTA = BRIDA + 0.07                                   # m, face de contact du sabot avec le guide non comprimé
MASAS = dict(soporte=0.12, carro=0.03, zapata=0.08, camara=0.03)
CAM_MANO = dict(nombre="cam_mano", fovy=70.0, ancho=1280, alto=800)


def anadir_herramienta(spec, lado="der"):
    mano = spec.body(f"muneca_{lado}")
    sop = mano.add_body(name="herramienta", pos=[BRIDA, 0, 0])
    sop.add_geom(name="herr_soporte", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.03, 0.025], pos=[0.02, 0, 0],
                 rgba=[0.15, 0.15, 0.17, 1], mass=MASAS["soporte"], contype=0, conaffinity=0)
    sop.add_geom(name="herr_camara", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.012, 0.012, 0.012], pos=[0.035, 0.0, 0.045],
                 rgba=[0.1, 0.1, 0.1, 1], mass=MASAS["camara"], contype=0, conaffinity=0)
    cam = sop.add_camera(name=CAM_MANO["nombre"], pos=[0.048, 0.0, 0.045], fovy=CAM_MANO["fovy"])
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = [0, 1, 0, 0, 0, 1]                # −z de la caméra = +x de l'outil
    sop.add_site(name="punta_nominal", pos=[PUNTA - BRIDA, 0, 0], size=[0.003] * 3, rgba=[1, 0, 0, 1])
    carro = sop.add_body(name="carro", pos=[0.04, 0, 0])
    carro.add_joint(name="resorte", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[-1, 0, 0], range=[0, CARRERA],
                    stiffness=K_RESORTE, springref=-PRECARGA_N / K_RESORTE, damping=15.0, armature=0.01)
    carro.add_geom(name="herr_carro", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.008, 0.015, 0.015], rgba=[0.6, 0.6, 0.62, 1],
                   mass=MASAS["carro"], contype=0, conaffinity=0)
    rot = carro.add_body(name="rotula", pos=[0.012, 0, 0])
    # rotule = articulation sphérique (pas de charnières : la marche prend TOUTES les charnières du modèle comme articulations du robot)
    rot.add_joint(name="rotula", type=mujoco.mjtJoint.mjJNT_BALL, range=[0, ROTULA_MAX], stiffness=K_ROTULA, damping=0.02,
                  armature=0.0005)
    zap = rot.add_body(name="zapata", pos=[PUNTA - BRIDA - 0.04 - 0.012 - ZAPATA[0], 0, 0])
    # le point de sortie du faisceau (`contacto`) est à FRENTE_ZAPATA (12 mm) de l'avant du sabot, comme dans le plan de passage de
    # `ultrasonido.py`; avec le sabot centré dessus (16 mm), l'avant marchait sur le cordon sur des tôles de ≤ 12 mm et le sabot penchait
    # de 15° (mesuré, 03-12-2026)
    zap.add_geom(name="zapata", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(ZAPATA), pos=[0, U.FRENTE_ZAPATA / 1000.0 - ZAPATA[1], 0], rgba=[0.95, 0.55, 0.1, 1], mass=MASAS["zapata"],
                 friction=[0.2, 0.005, 0.0001], contype=8, conaffinity=8, condim=3, solref=[0.004, 1.0])
    zap.add_site(name="contacto", pos=[ZAPATA[0], 0, 0], size=[0.002] * 3, rgba=[0, 1, 0, 1])
    return sop


def anadir_mesa(spec, w, x_borde=0.45, altura=1.0, y_centro=-0.15, x_cordon=0.12):
    """Table avec le bord proche à x = x_borde (face au robot) et l'éprouvette avec le cordon à x = x_borde + x_cordon, orienté selon y.
    `altura` = face supérieure de la tôle. Renvoie le dict de l'éprouvette dans le monde."""
    T = w.T / 1000.0
    L = w.L / 1000.0
    wb = spec.worldbody
    tablero = altura - T
    spec.add_material(name="mat_mesa", rgba=[0.45, 0.33, 0.22, 1], specular=0.1)
    spec.add_material(name="mat_chapa", rgba=[0.42, 0.42, 0.44, 1], specular=0.5, shininess=0.4)
    spec.add_material(name="mat_cordon", rgba=[0.62, 0.62, 0.66, 1], specular=0.9, shininess=0.8)
    prof = 0.6
    wb.add_geom(name="mesa_tablero", type=mujoco.mjtGeom.mjGEOM_BOX, size=[prof / 2, 0.6, 0.02], pos=[x_borde + prof / 2, y_centro, tablero - 0.02],
                material="mat_mesa", contype=1, conaffinity=1)
    # établi de 1,2 m avec les pattes en retrait de 10 cm sous le plateau (comme un établi d'atelier avec jupe) : avec les pattes au bord et à
    # ±0,45 m, le pied gauche du P1 en frôlait une dans 7 missions sur 8 (mesuré)
    for sx in (0.10, prof - 0.05):
        for sy in (-0.55, 0.55):
            wb.add_geom(name=f"mesa_pata_{sx:.2f}_{sy:.2f}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.025, 0.025, (tablero - 0.04) / 2],
                        pos=[x_borde + sx, y_centro + sy, (tablero - 0.04) / 2], material="mat_mesa", contype=1, conaffinity=1)
    xc = x_borde + x_cordon
    ancho = 0.12
    semi = w.semi_cap / 1000.0
    for lado in (-1, 1):
        xa = xc + lado * (semi + ancho / 2)
        wb.add_geom(name=f"chapa_{'lejos' if lado > 0 else 'cerca'}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[ancho / 2 + 0.0, L / 2, T / 2],
                    pos=[xa, y_centro, altura - T / 2], material="mat_chapa", contype=8 | 1, conaffinity=8 | 1)
    wb.add_geom(name="cordon_raiz", type=mujoco.mjtGeom.mjGEOM_BOX, size=[semi, L / 2, T / 2], pos=[xc, y_centro, altura - T / 2],
                material="mat_cordon", contype=8 | 1, conaffinity=8 | 1)
    sob = max(w.sobre, 0.5) / 1000.0
    wb.add_geom(name="cordon", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[semi, L / 2, sob], pos=[xc, y_centro, altura],
                material="mat_cordon", contype=8 | 1, conaffinity=8 | 1)
    return dict(x_cordon=xc, y_centro=y_centro, altura=altura, y_ini=y_centro - L / 2, y_fin=y_centro + L / 2, x_borde=x_borde,
                normal=[0, 0, 1], direccion=[0, 1, 0])


def escena(w, robot=True, **kw_mesa):
    if robot:
        spec = mujoco.MjSpec.from_file(str(P1_SIM / "p1_casa.xml"))
        spec.meshdir = str(P1_SIM / "meshes")
        CAM.anadir_camara(spec, "gemini_335l")
        anadir_herramienta(spec)
    else:
        spec = mujoco.MjSpec()
        spec.worldbody.add_geom(name="suelo", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.4, 0.4, 0.42, 1])
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1200
    probeta = anadir_mesa(spec, w, **kw_mesa)
    spec.worldbody.add_light(name="luz_taller", pos=[0.3, 0, 3.0], dir=[0, 0, -1], diffuse=[0.45, 0.45, 0.45], castshadow=True)
    return spec, probeta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--semilla", type=int, default=3)
    ap.add_argument("--png", default=str(AQUI / "renders" / "taller.png"))
    a = ap.parse_args()
    w = S.Soldadura(a.semilla, union="tope", solo_internos=True)
    spec, pr = escena(w)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print("masa total", round(float(m.body_subtreemass[1]), 2), "kg; herramienta",
          round(float(m.body_subtreemass[m.body("herramienta").id]), 3), "kg")
    r = mujoco.Renderer(m, 600, 900)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.3, -0.15, 1.0]
    cam.distance, cam.azimuth, cam.elevation = 2.0, 210, -20
    r.update_scene(d, cam)
    Path(a.png).parent.mkdir(exist_ok=True)
    import cv2
    cv2.imwrite(a.png, r.render()[:, :, ::-1])
    print("->", a.png, pr)


if __name__ == "__main__":
    main()
