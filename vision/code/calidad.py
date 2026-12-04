"""Qualité d'image par image : cette image peut-elle servir à décider qu'une pièce N'EST PAS là?

Une image floue, très sombre ou brûlée ne voit pas les petites pièces, et si elle compte comme « regardée », le robot finit par dire
« absente » alors qu'en réalité il n'a pas pu voir. Mesures peu coûteuses (< 2 ms à 640 px sur processeur) :
  · netteté   = variance du laplacien en gris (contours) : basse = bougé ou flou;
  · luminosité = moyenne du gris (0-255);
  · sombres   = fraction des pixels < 16;  brûlés = fraction > 245.
Une image est APTE si netteté ≥ NITIDEZ_MIN, BRILLO_MIN ≤ luminosité ≤ BRILLO_MAX et sombres, brûlés ≤ FRAC_MAX.
Seuils mesurés sur les 3596 images des vidéos de l'allée (resultados/calidad_umbrales.json) : les 3596 sont aptes (netteté minimale 94,
luminosité 76-171) et, sur 120 images dégradées, toutes sont rejetées avec un flou σ = 4 px, une coupure de lumière (×0,08) ou une
surexposition (×4), 94 avec σ = 2 px et aucune avec σ = 1 px (ce n'est pas le but : avec σ = 1, le détecteur voit encore).
Sert aussi à surveiller en service : la moyenne mobile de ces mesures, comparée à celle de l'entraînement, signale une dérive (caméra
sale, éclairage différent) avant que la détection ne baisse.
"""
import cv2
import numpy as np

NITIDEZ_MIN = 60.0
BRILLO_MIN, BRILLO_MAX = 25.0, 230.0
FRAC_MAX = 0.5
LADO = 640


def medir(img):
    """image RGB ou BGR uint8 → dict avec netteté, luminosité, sombres, brûlés."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    e = LADO / max(g.shape)
    if e < 1:
        g = cv2.resize(g, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
    return dict(nitidez=float(cv2.Laplacian(g, cv2.CV_64F).var()), brillo=float(g.mean()),
                oscuros=float((g < 16).mean()), quemados=float((g > 245).mean()))


def motivo(m):
    """None si l'image est apte; sinon, la raison (« floue », « sombre », « brûlée »)."""
    if m["brillo"] < BRILLO_MIN or m["oscuros"] > FRAC_MAX:
        return "oscura"
    if m["brillo"] > BRILLO_MAX or m["quemados"] > FRAC_MAX:
        return "quemada"
    if m["nitidez"] < NITIDEZ_MIN:
        return "movida"
    return None


def apto(img):
    return motivo(medir(img)) is None


class Vigia:
    """Dérive en service : compare la moyenne des n dernières mesures à la référence (moyenne et écart type de l'entraînement)."""

    def __init__(self, ref, n=200, z=3.0):
        self.ref, self.n, self.z, self.hist = ref, n, z, []

    def anadir(self, m):
        self.hist = (self.hist + [m])[-self.n:]

    def alertas(self):
        if len(self.hist) < self.n:
            return []
        out = []
        for k, (mu, sd) in self.ref.items():
            v = float(np.mean([h[k] for h in self.hist]))
            if abs(v - mu) > self.z * sd / np.sqrt(self.n) and abs(v - mu) > 0.1 * abs(mu):
                out.append(dict(medida=k, actual=round(v, 3), referencia=round(mu, 3)))
        return out


def referencia(carpetas, salida):
    """Moyenne et écart type de chaque mesure sur les images de référence (les vidéos de l'allée) → JSON pour Vigia."""
    import json
    from pathlib import Path
    ms = [medir(cv2.imread(str(p))) for c in carpetas for p in sorted(Path(c).glob("[0-9][0-9][0-9][0-9].jpg"))]
    ref = {k: (round(float(np.mean([m[k] for m in ms])), 5), round(float(np.std([m[k] for m in ms])), 5)) for k in ms[0]}
    Path(salida).write_text(json.dumps(dict(cuadros=len(ms), referencia=ref), indent=1))
    return ref


def cargar_referencia(fichero):
    import json
    from pathlib import Path
    return {k: tuple(v) for k, v in json.loads(Path(fichero).read_text())["referencia"].items()}


if __name__ == "__main__":
    from pathlib import Path
    aqui = Path(__file__).resolve().parent
    print(referencia(sorted((aqui / "cache" / "videos").glob("s*")), aqui / "resultados" / "calidad_referencia.json"))
