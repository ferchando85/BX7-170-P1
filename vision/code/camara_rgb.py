"""Caméra RGB-D de la tête du P1, simulée avec mujoco.Renderer (RGB, profondeur alignée sur la couleur et segmentation pour l'arbitre).

Emplacement : dans le corps `cabeza` du P1, au centre de la face avant du volume que la CAO réserve à la caméra (aujourd'hui la D435i de
Primo : x 0,015, y 0, z 1,7345 m dans le monde avec le robot en qpos0 → (0,0155, 0,02, 0,0995) dans le repère de `cabeza`). Regarde vers
+x du robot, +z vers le haut. Le capteur couleur n'est pas au centre de la vraie caméra (il est d'un côté de la ligne de base) : ici, oui.
Raccourci déclaré.

Profils (données de la page du fabricant, lues le 26-11-2026) :
  gemini_335l  Orbbec Gemini 335L : RGB 1280×800 à 60 i/s, 94°×68° ±3°, obturateur global; profondeur 0,17–20 m (idéal 0,25–6),
               précision spatiale ≤ 0,8 % à 2 m (RMSE, ROI 90 %); 124 × 29 × 27 mm, 133 g; 359 $ US.
               https://store.orbbec.com/products/gemini-335l · https://www.orbbec.com/products/stereo-vision-camera/gemini-335l/
  d435i        Intel RealSense D435i : RGB 1920×1080 à 30 i/s, 69°×42°, obturateur roulant; profondeur idéale 0,3–3 m, « < 2 % à 2 m »;
               90 × 25 × 25 mm. https://store.intelrealsense.com/buy-intel-realsense-depth-camera-d435i.html
Bruit de profondeur (ESTIMATION à partir de la fiche technique) : stéréo → σ(z) = k·z², avec k tel que σ(2 m) = valeur de la fiche × 2 m
(335L : k = 0,004 m⁻¹, 4 mm à 1 m; D435i : k = 0,01 m⁻¹); plus 2 % de pixels sans donnée sur les bords des objets (là où la stéréo
échoue). La profondeur simulée est celle du moteur de rendu (plane, alignée sur la couleur, comme le mode D2C de l'Orbbec).

Le réseau ne reçoit JAMAIS la segmentation : seuls `generar_dataset.py` (pour étiqueter) et l'arbitre (pour mesurer) l'utilisent.
"""
import math
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class Perfil:
    nombre: str
    ancho: int
    alto: int
    fov_h: float           # degrés
    fov_v: float
    z_min: float
    z_max: float
    k_ruido: float         # σ(z) = k z²
    obturador: str


PERFILES = {
    "gemini_335l": Perfil("gemini_335l", 1280, 800, 94.0, 68.0, 0.17, 20.0, 0.004, "global"),
    "d435i": Perfil("d435i", 1920, 1080, 69.0, 42.0, 0.28, 10.0, 0.01, "rodante"),
}
POS_EN_CABEZA = (0.0155, 0.02, 0.0995)
NOMBRE_CAM = "rgb_cabeza"


def anadir_camara(spec, perfil="gemini_335l", cuerpo="cabeza"):
    """Ajoute la caméra au corps de la tête d'un MjSpec du P1."""
    p = PERFILES[perfil]
    b = spec.body(cuerpo)
    if b is None:
        raise ValueError(f"el modelo no tiene el cuerpo {cuerpo}")
    cam = b.add_camera(name=NOMBRE_CAM, pos=list(POS_EN_CABEZA), fovy=p.fov_v)
    # MuJoCo regarde vers −z de la caméra avec +y en haut : −z = +x du robot, +y = +z  →  x de la caméra = −y du robot
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = [0, -1, 0, 0, 0, 1]
    return cam


def intrinsecos(perfil):
    """Matrice K (convention OpenCV) du moteur de rendu : le champ vertical commande, pixels carrés."""
    p = PERFILES[perfil] if isinstance(perfil, str) else perfil
    fy = p.alto / 2 / math.tan(math.radians(p.fov_v) / 2)
    return np.array([[fy, 0, p.ancho / 2], [0, fy, p.alto / 2], [0, 0, 1.0]])


class CamaraCabeza:
    def __init__(self, m, perfil="gemini_335l", escala=1.0):
        self.m = m
        self.p = PERFILES[perfil]
        self.W, self.H = int(self.p.ancho * escala), int(self.p.alto * escala)
        if m.vis.global_.offwidth < self.W or m.vis.global_.offheight < self.H:
            raise ValueError(f"offwidth/offheight del modelo < {self.W}×{self.H}")
        self.cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, NOMBRE_CAM)
        if self.cam < 0:
            raise ValueError("el modelo no tiene la cámara de la cabeza (camara_rgb.anadir_camara)")
        self.r = mujoco.Renderer(m, self.H, self.W)
        self.K = intrinsecos(self.p)
        self.K[:2] *= escala

    def rgb(self, d, opt=None):
        self.r.update_scene(d, self.cam, scene_option=opt)
        return self.r.render().copy()

    def profundidad_verdad(self, d):
        self.r.enable_depth_rendering()
        self.r.update_scene(d, self.cam)
        z = self.r.render().copy()
        self.r.disable_depth_rendering()
        return z

    def profundidad(self, d, rng, z_verdad=None):
        """Profondeur avec le bruit de la fiche : σ = k z², trous sur les bords et hors plage = 0."""
        z = self.profundidad_verdad(d) if z_verdad is None else z_verdad.copy()
        z = z + rng.normal(0.0, 1.0, z.shape) * self.p.k_ruido * z ** 2
        gy, gx = np.gradient(z)
        borde = np.hypot(gx, gy) > 0.05
        z[borde & (rng.random(z.shape) < 0.5)] = 0.0
        z[rng.random(z.shape) < 0.002] = 0.0
        z[(z < self.p.z_min) | (z > self.p.z_max)] = 0.0
        return z.astype(np.float32)

    def segmentacion(self, d):
        """(H, W, 2) : id de l'objet et type (mjOBJ_GEOM = 5). Seulement pour étiqueter et pour l'arbitre."""
        self.r.enable_segmentation_rendering()
        self.r.update_scene(d, self.cam)
        s = self.r.render().copy()
        self.r.disable_segmentation_rendering()
        return s

    def pose(self, d):
        """(t, R) de la caméra dans le monde, convention OpenCV (x à droite, y en bas, z vers l'avant)."""
        R = d.cam_xmat[self.cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        return d.cam_xpos[self.cam].copy(), R

    def cerrar(self):
        self.r.close()


def efectos_sensor(img, rng, fuerte=1.0):
    """Randomisation du domaine du capteur : exposition, balance des blancs, flou, bruit, JPEG (pour entraîner, pas pour mesurer)."""
    from PIL import Image, ImageFilter
    x = img.astype(np.float32)
    x *= rng.uniform(1 - 0.35 * fuerte, 1 + 0.25 * fuerte)                       # exposition
    x *= rng.uniform(1 - 0.08 * fuerte, 1 + 0.08 * fuerte, size=3)               # balance des blancs
    g = rng.uniform(0.85, 1.2)
    x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** g                                 # gamma
    x += rng.normal(0, rng.uniform(1, 6) * fuerte, x.shape)                       # bruit de lecture
    im = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))
    r = rng.random()
    if r < 0.35:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.4) * fuerte))   # mise au point
    elif r < 0.55:                                                                # bougé en marchant (mouvement court)
        k = int(rng.integers(2, 6))
        a = np.asarray(im).astype(np.float32)
        eje = int(rng.integers(0, 2))
        a = sum(np.roll(a, s, axis=eje) for s in range(k)) / k
        im = Image.fromarray(a.astype(np.uint8))
    import io
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(rng.integers(55, 95)))
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
