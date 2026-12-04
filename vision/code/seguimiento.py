"""Suivi et règle de décision : fusionne les détections 3D de plusieurs images.

Une pièce est CONFIRMÉE quand la même classe a été localisée dans ≥ N_CONFIRMAR images différentes à moins de RADIO de son point moyen
(moyenne des points, pondérée par la confiance; RADIO = 8 cm), avec une confiance ≥ CONF_MIN dans chacune; les images sont comptées sur le
groupe de pistes de la classe à ≤ RADIO_GRUPO (un bac). Une seule détection isolée ne suffit pas : on n'envoie pas le robot vers un reflet
ou une pièce semblable vue une seule fois (H5).
Trois réponses (decidir()) :
  · « trouvée »             = il y a une piste confirmée;
  · « impossible de voir »  = aucune piste confirmée, mais (a) une zone du parcours n'a pas eu MIN_APTOS images aptes (calidad.py : floue,
                              sombre, brûlée) ou (b) il reste une candidate de la classe vue dans ≥ N_DUDA images que le regard actif n'a
                              ni confirmée ni écartée : dire « absente » serait affirmer ce qu'on n'a pas vu;
  · « absente »             = toutes les zones ont été regardées avec des images aptes et il ne reste aucune candidate sérieuse.
"""
from dataclasses import dataclass, field

import numpy as np

CONF_MIN = 0.5
N_CONFIRMAR = 3
RADIO_GRUPO = 0.20    # m : taille d'un bac (0,18-0,40 de large)
N_DUDA = 2            # images d'une candidate non confirmée à partir desquelles c'est « impossible de voir », et non « absente »
MIN_APTOS = 2         # images aptes par zone (station × côté) pour la considérer comme regardée
RADIO = 0.08          # m (avec 5 cm, trois engrenages réunis dans un bac se répartissaient en pistes de 2 images et aucune n'était confirmée)


@dataclass
class Pista:
    clase: int
    puntos: list = field(default_factory=list)
    confs: list = field(default_factory=list)
    cuadros: set = field(default_factory=set)

    @property
    def punto(self):
        w = np.asarray(self.confs)
        return (np.asarray(self.puntos) * w[:, None]).sum(0) / w.sum()

    @property
    def confianza(self):
        return float(np.mean(self.confs))

    @property
    def confirmada(self):
        return len(self.cuadros) >= N_CONFIRMAR


class Seguidor:
    def __init__(self, conf_min=CONF_MIN, n_confirmar=N_CONFIRMAR, radio=RADIO):
        self.conf_min, self.n, self.radio = conf_min, n_confirmar, radio
        self.pistas = []

    def anadir(self, cuadro, clase, punto, conf):
        if conf < self.conf_min or punto is None:
            return None
        punto = np.asarray(punto, float)
        mejor, dmin = None, self.radio
        for p in self.pistas:
            if p.clase != clase:
                continue
            dd = float(np.linalg.norm(p.punto - punto))
            if dd <= dmin:
                mejor, dmin = p, dd
        if mejor is None:
            mejor = Pista(clase)
            self.pistas.append(mejor)
        mejor.puntos.append(punto)
        mejor.confs.append(float(conf))
        mejor.cuadros.add(cuadro)
        return mejor

    def cuadros_grupo(self, p):
        """Images des pistes de sa classe à ≤ RADIO_GRUPO : plusieurs pièces identiques réunies dans un bac (11 cm entre engrenages, mesuré)
        sont vues dans des pistes distinctes de 1-2 images chacune; le groupe compte comme une vue répétée de « cette classe à cet endroit »."""
        c = set()
        for q in self.pistas:
            if q.clase == p.clase and float(np.linalg.norm(q.punto - p.punto)) <= RADIO_GRUPO:
                c |= q.cuadros
        return c

    def confirmadas(self, clase=None):
        return [p for p in self.pistas if (clase is None or p.clase == clase) and len(self.cuadros_grupo(p)) >= self.n]

    def mejor(self, clase):
        c = self.confirmadas(clase)
        return max(c, key=lambda p: (len(self.cuadros_grupo(p)), len(p.cuadros), p.confianza)) if c else None


def decidir(seg, clase, aptos_por_zona, n_duda=N_DUDA, min_aptos=MIN_APTOS):
    """→ (réponse, piste|None, motif|None). aptos_por_zona : {zone : nombre d'images aptes}."""
    p = seg.mejor(clase)
    if p is not None:
        return "encontrada", p, None
    ciegas = sorted(str(z) for z, n in aptos_por_zona.items() if n < min_aptos)
    if ciegas:
        return "no se pudo ver", None, f"zonas sin cuadros aptos: {', '.join(ciegas)}"
    dudas = [q for q in seg.pistas if q.clase == clase and len(seg.cuadros_grupo(q)) >= n_duda]
    if dudas:
        q = max(dudas, key=lambda q: len(seg.cuadros_grupo(q)))
        return "no se pudo ver", None, f"candidata sin confirmar ({len(seg.cuadros_grupo(q))} cuadros)"
    return "no está", None, None
