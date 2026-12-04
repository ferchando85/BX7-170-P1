"""Éprouvettes de soudure simulées : germe → géométrie de l'assemblage + défauts avec leur vérité.

Deux assemblages, ceux des images de référence de l'équipe BX7 (01-12-2026) :
  - « tope » (bout à bout) : deux tôles d'épaisseur T avec chanfrein en V de 60° (30° par côté), écartement à la racine, surépaisseur
    en haut et pénétration en bas. Les ultrasons entrent par la face du dessus, à côté du cordon.
  - « T » : âme verticale d'épaisseur T soudée sur une semelle avec deux cordons d'angle. Les ultrasons entrent par la face de l'âme
    (verticale, à hauteur de poitrine du robot), au-dessus du cordon; le modèle de tôle est le même, avec l'âme comme tôle.

Coordonnées de la section (mm) : x dans la largeur de l'assemblage (0 = axe du cordon; la sonde est en x < 0), z vers l'intérieur de la
tôle (0 = face par où entre le son, T = face opposée), y le long du cordon (0 … L). Dans le « T », x est la distance le long de l'âme
mesurée depuis son extrémité (l'extrémité, appuyée sur la semelle, est en x = 0; la sonde en x < 0) et z l'épaisseur de l'âme.

Défauts :
  internes (seuls les ultrasons les voient) : poro, escoria, falta_fusion, falta_penetracion, grieta;
  de surface (la caméra rapprochée les voit) : poro_sup, grieta_sup, socavado, perforacion, salpicadura, discontinuo, solape.

Critère d'acceptation de la VÉRITÉ (`juzgar`, règle BX7-S1, PROVISOIRE jusqu'à ce que la norme ou le niveau du client soit fixé) :
on rejette pour le défaut physique, pas pour ce que mesure un capteur. Voir CRITERIO plus bas.
"""
import math

import numpy as np

BISEL = math.radians(30.0)          # demi-angle du chanfrein en V
L_PROBETA = 300.0                   # mm de cordon
INTERNOS = ("poro", "escoria", "falta_fusion", "falta_penetracion", "grieta")
SUPERFICIE = ("poro_sup", "grieta_sup", "socavado", "perforacion", "salpicadura", "discontinuo", "solape")

# Règle BX7-S1 (provisoire; inspirée des niveaux de qualité habituels pour les assemblages en acier, sans citer de norme précise) :
CRITERIO = {
    "grieta": "cualquiera → rechazo",
    "grieta_sup": "cualquiera → rechazo",
    "falta_fusion": "cualquiera → rechazo",
    "falta_penetracion": "cualquiera → rechazo",
    "poro": "diámetro > min(0.3·T, 3 mm) → rechazo",
    "escoria": "largo > T o alto > 0.3·T → rechazo",
    "poro_sup": "diámetro ≥ 1 mm → rechazo",
    "socavado": "profundidad > 0.5 mm → rechazo",
    "perforacion": "cualquiera → rechazo",
    "discontinuo": "cualquiera → rechazo",
    "solape": "cualquiera → rechazo",
    "salpicadura": "no rechaza (limpieza)",
}


def rechazable(d, T):
    t = d["tipo"]
    if t in ("grieta", "grieta_sup", "falta_fusion", "falta_penetracion", "perforacion", "discontinuo", "solape"):
        return True
    if t == "poro":
        return d["diam"] > min(0.3 * T, 3.0)
    if t == "escoria":
        return (d["y1"] - d["y0"]) > T or d["alto"] > 0.3 * T
    if t == "poro_sup":
        return d["diam"] >= 1.0
    if t == "socavado":
        return d["prof"] > 0.5
    return False


class Soldadura:
    """Une éprouvette. `defectos` est la vérité; rien de ce que perçoit le robot ne la lit."""

    def __init__(self, semilla, union=None, p_sana=0.35, solo_internos=False):
        r = np.random.default_rng(int(semilla))
        self.semilla = int(semilla)
        self.union = union or ("tope" if r.random() < 0.5 else "T")
        self.T = float(r.choice([8.0, 10.0, 12.0, 15.0, 20.0]))
        self.L = L_PROBETA
        T = self.T
        if self.union == "tope":
            self.sep = float(r.uniform(1.0, 2.0))
            self.sobre = float(r.uniform(1.0, 3.0))                 # surépaisseur du cordon (face d'entrée)
            self.pen = float(r.uniform(0.5, 2.5))                   # pénétration à la racine (face opposée)
            self.semi_cap = self.sep / 2 + T * math.tan(BISEL) + 1.5
            self.semi_raiz = self.sep / 2 + 1.5
        else:
            self.sep = 0.0
            self.cateto = float(round(r.uniform(0.5, 0.8) * T, 1))  # côté du cordon d'angle (sur l'âme)
            self.pen_raiz = float(r.uniform(0.0, 0.4) * T)          # partie de l'extrémité de l'âme fondue, depuis chaque face
            self.sobre, self.pen = 0.0, 0.0
            self.semi_cap = self.cateto                             # le cordon occupe x ∈ [−côté, 0] sur la face de l'âme
            self.semi_raiz = 0.0
        self.defectos = []
        sana = r.random() < p_sana
        n = 0 if sana else int(r.integers(1, 4))
        tipos = INTERNOS if solo_internos else INTERNOS + SUPERFICIE
        if self.union == "T":
            # cordon d'angle : l'extrémité de l'âme appuyée sur la semelle est un joint non fondu PAR CONCEPTION (pénétration partielle), et
            # les ultrasons depuis l'âme voient toujours cette extrémité; ici, l'inspection est visuelle (voir README, « Assemblages en T »)
            tipos = SUPERFICIE
        for _ in range(n):
            self.defectos.append(self._defecto(r, str(r.choice(tipos))))
        if sana and self.union == "tope" and r.random() < 0.5:                               # défauts admissibles dans les bonnes : mesurer les fausses alertes
            for _ in range(int(r.integers(1, 3))):
                d = self._defecto(r, "poro", pequeno=True)
                self.defectos.append(d)
        for i, d in enumerate(self.defectos):
            d["id"] = i
            d["rechazable"] = rechazable(d, T)
            d["interno"] = d["tipo"] in INTERNOS

    # ------------------------------------------------------------------ zone de soudure (section)
    def en_soldadura(self, x, z, margen=0.0):
        """(x, z) dans le métal fondu (plus une marge)? Vectorisé."""
        x, z = np.asarray(x, float), np.asarray(z, float)
        T = self.T
        if self.union == "tope":
            semi = self.sep / 2 + (T - z) * math.tan(BISEL)          # V ouvert vers z = 0
            return (np.abs(x) <= semi + margen) & (z >= -margen) & (z <= T + margen)
        # T : le cordon d'angle touche l'âme en x ∈ [−côté, 0] sur les deux faces; la zone fondue dans l'âme est la racine
        # (extrémité x ∈ [−1, 0]) plus la bande de fusion avec les cordons (z ≤ 1,5 ou z ≥ T − 1,5)
        raiz = (x >= -1.0 - margen) & (x <= margen)
        franja = (x >= -self.cateto - margen) & (x <= margen) & ((z <= 1.5 + margen) | (z >= T - 1.5 - margen))
        return (raiz | franja) & (z >= -margen) & (z <= T + margen)

    def _defecto(self, r, tipo, pequeno=False):
        T, L = self.T, self.L
        lg = lambda a, b: float(math.exp(r.uniform(math.log(a), math.log(b))))   # noqa: E731  tamaños log-uniformes
        y0 = float(r.uniform(15, L - 60))
        if tipo == "poro":
            diam = lg(0.4, 1.2) if pequeno else lg(0.5, 5.0)
            x, z = self._punto_interior(r, diam / 2)
            return dict(tipo=tipo, diam=round(diam, 2), x=x, z=z, y0=y0, y1=y0 + diam)
        if tipo == "escoria":
            largo, alto = lg(2.0, 25.0), lg(0.4, 2.5)
            x, z = self._punto_interior(r, alto / 2)
            return dict(tipo=tipo, alto=round(alto, 2), x=x, z=z, y0=y0, y1=y0 + largo)
        if tipo == "falta_fusion":                                   # plan sur la face du chanfrein (ou la face de l'âme en T)
            largo, alto = lg(3.0, 40.0), lg(0.5, 4.0)
            lado = 1 if r.random() < 0.5 else -1
            if self.union == "tope":
                zc = float(r.uniform(alto, T - alto))
                xc = lado * (self.sep / 2 + (T - zc) * math.tan(BISEL))
                ang = lado * BISEL                                   # inclinaison par rapport à la verticale (z)
            else:
                zc = 0.0 if lado < 0 else T                          # fusion avec le cordon de la face d'entrée ou de la face opposée
                xc = -float(r.uniform(alto / 2, self.cateto - alto / 2))
                ang = math.pi / 2                                    # plan parallèle à la face de l'âme
            return dict(tipo=tipo, alto=round(alto, 2), x=xc, z=zc, ang=ang, y0=y0, y1=y0 + largo)
        if tipo == "falta_penetracion":                              # plan vertical à la racine
            largo, alto = lg(3.0, 50.0), lg(0.5, 3.0)
            if self.union == "tope":
                lado = 1 if r.random() < 0.5 else -1
                return dict(tipo=tipo, alto=round(alto, 2), x=lado * self.sep / 2, z=T - alto / 2, ang=0.0, y0=y0, y1=y0 + largo)
            return dict(tipo=tipo, alto=round(alto, 2), x=0.0, z=T / 2, ang=0.0, y0=y0, y1=y0 + largo)
        if tipo == "grieta":
            largo, alto = lg(2.0, 30.0), lg(0.5, 5.0)
            x, z = self._punto_interior(r, alto / 2)
            return dict(tipo=tipo, alto=round(alto, 2), x=x, z=z, ang=float(r.uniform(-0.26, 0.26)), y0=y0, y1=y0 + largo)
        # ---- surface : sur le cordon (face d'entrée); x dans la largeur du cordon
        w = self.semi_cap
        if tipo == "poro_sup":
            diam = lg(0.4, 3.0)
            return dict(tipo=tipo, diam=round(diam, 2), x=float(r.uniform(-0.7 * w, 0.7 * w)), z=0.0, y0=y0, y1=y0 + diam)
        if tipo == "grieta_sup":
            largo = lg(2.0, 20.0)
            return dict(tipo=tipo, x=float(r.uniform(-0.5 * w, 0.5 * w)), z=0.0, y0=y0, y1=y0 + largo,
                        transversal=bool(r.random() < 0.4))
        if tipo == "socavado":
            largo, prof = lg(5.0, 60.0), lg(0.15, 1.5)
            lado = 1 if r.random() < 0.5 else -1
            return dict(tipo=tipo, prof=round(prof, 2), x=lado * w, z=0.0, y0=y0, y1=y0 + largo)
        if tipo == "perforacion":
            diam = lg(3.0, 10.0)
            return dict(tipo=tipo, diam=round(diam, 2), x=0.0, z=0.0, y0=y0, y1=y0 + diam)
        if tipo == "salpicadura":
            return dict(tipo=tipo, n=int(r.integers(8, 60)), x=0.0, z=0.0, y0=0.0, y1=L)
        if tipo == "discontinuo":
            largo = lg(10.0, 60.0)
            return dict(tipo=tipo, x=0.0, z=0.0, y0=y0, y1=min(L, y0 + largo))
        if tipo == "solape":
            largo = lg(5.0, 40.0)
            lado = 1 if r.random() < 0.5 else -1
            return dict(tipo=tipo, x=lado * w, z=0.0, y0=y0, y1=y0 + largo)
        raise ValueError(tipo)

    def _punto_interior(self, r, radio):
        for _ in range(200):
            if self.union == "tope":
                z = float(r.uniform(radio + 0.3, self.T - radio - 0.3))
                semi = self.sep / 2 + (self.T - z) * math.tan(BISEL)
                x = float(r.uniform(-semi + radio, semi - radio)) if semi > radio else 0.0
            else:
                z = float(r.uniform(radio + 0.3, self.T - radio - 0.3))
                x = float(r.uniform(-1.0, -0.2))
            if self.en_soldadura(x, z):
                return x, z
        return 0.0, self.T / 2

    # ------------------------------------------------------------------ vérité
    def juzgar(self, solo_internos=False, ventana=None):
        """Verdict de vérité (BX7-S1). `ventana` = (y0, y1) mm : seulement les défauts qui touchent ce tronçon (avec leur taille entière)."""
        v0, v1 = ventana or (-1e9, 1e9)
        ds = [d for d in self.defectos if (d["interno"] or not solo_internos) and d["y1"] >= v0 and d["y0"] <= v1]
        mot = [d for d in ds if d["rechazable"]]
        return dict(veredicto="no apta" if mot else "apta", motivos=[(d["tipo"], round(d["y0"], 1)) for d in mot])

    def manifiesto(self):
        a = {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        return a
