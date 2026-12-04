"""Ultrasons de contact avec faisceau angulaire sectoriel sur un assemblage bout à bout (modèle de rayons à faisceau gaussien).

Ce qui est simulé : une sonde multiéléments (16 × 0,6 mm, 5 MHz) sur un sabot, appuyée sur la tôle À CÔTÉ du cordon (pas dessus : le
cordon est rugueux et convexe et le faisceau doit entrer incliné pour atteindre la racine). L'électronique balaie l'angle du faisceau de
40° à 70° (ondes transversales dans l'acier) et, à chaque position le long du cordon, enregistre un écho par angle et par profondeur (un
« balayage sectoriel »). Le robot fait glisser la sonde le long du cordon avec le bras, à une distance fixe de l'axe (« ligne de passe »).

Physique, simplifiée et déclarée :
  - acier : ondes transversales à 3,24 mm/µs → longueur d'onde λ = 0,648 mm à 5 MHz;
  - faisceau : axe droit qui rebondit sur la face opposée (premier et second parcours : « jambe » 1 et 2); profil gaussien à −6 dB de
    demi-largeur w(s) = max(W0, s·tan φ), φ = asin(0,51 λ / D) avec D = 9,6 mm d'ouverture (dans le plan) et 10 mm de hauteur (le long
    du cordon);
  - amplitude relative à celle de référence (un réflecteur en disque de 3 mm de diamètre centré dans le faisceau, à la même distance : la
    correction de gain avec la distance est supposée faite) = aire efficace du réflecteur / 7,07 mm² :
      · plan (fissure, manque de fusion, manque de pénétration) : ∫ profil × directivité, avec directivité sinc(2 h sin δ / λ)
        (δ = angle entre le faisceau et la normale au plan) et un minimum de 3 % par diffraction aux extrémités; si le plan touche une
        face de la tôle, il forme un dièdre qui renvoie l'écho presque sans dépendre de l'angle (efficacité 1 jusqu'à 55°, 0,25 à 70°);
      · pore (sphère de rayon a) : aire efficace a·λ/2 (une sphère renvoie beaucoup moins qu'un disque de même taille);
      · laitier (cylindre de rayon a le long du cordon) : aire efficace √(a·λ/2)·(longueur dans le faisceau) (mm²; approximation);
  - échos de forme de l'assemblage (ce ne sont pas des défauts) : le pied de la pénétration à la racine (côté éloigné) et le pied de la
    surépaisseur, comme des dièdres de la hauteur de la pénétration et de la surépaisseur;
  - bruit de grain (Rayleigh, −26 dB par rapport à la référence, corrélé sur 1,5 mm le long du cordon et 1 mm dans le parcours) et bruit
    électronique (−40 dB, +0,08 dB par mm de parcours à cause du gain);
  - couplage : facteur c ∈ [0, 1] qui multiplie le son dans l'acier (signal et grain, pas le bruit électronique); il vient du contact
    du robot (`acoplamiento(fuerza, inclinación)`), et un moniteur le mesure avec erreur pour marquer les tronçons « sans couplage ».

Rien de tout cela n'est une mesure d'une vraie sonde : ce sont des chiffres du MODÈLE. Quand il y aura une sonde et un bloc
d'étalonnage, on mesurera et on ajustera.
"""
import math

import numpy as np
from scipy.ndimage import gaussian_filter, label

CS = 3.24                       # mm/µs, ondes transversales dans l'acier
F_MHZ = 5.0
LAMBDA = CS / F_MHZ             # 0.648 mm
D_PLANO, D_ALTO = 9.6, 10.0     # mm, ouverture active (16 × 0,6) et hauteur de l'élément
W0, W0Y = 1.0, 2.0              # mm, demi-largeur minimale du faisceau à −6 dB (champ proche)
A_REF = math.pi * 1.5 ** 2      # mm², disque de 3 mm
ANGULOS = np.arange(40.0, 70.5, 1.0)
DS = 0.2                        # mm par échantillon de parcours
SIGMA_PULSO = 0.7               # mm, enveloppe de l'impulsion dans le parcours
RUIDO_GRANO_DB, RUIDO_ELEC_DB, GANANCIA_DB_MM = -26.0, -40.0, 0.08
HOLGURA_PIE = 3.0               # mm de l'avant du sabot au pied du cordon
FRENTE_ZAPATA = 12.0            # mm du point de sortie du faisceau à l'avant du sabot
LN2 = math.log(2.0)
PISO_LISO, PISO_RUGOSO = 0.03, 0.15   # écho hors de l'angle spéculaire : diffraction aux extrémités (lisse) ou faces rugueuses (fissure)


def db(a):
    return 20 * np.log10(np.maximum(a, 1e-6))


def semiancho(s, D, w0):
    phi = math.asin(min(0.99, 0.51 * LAMBDA / D))
    return np.maximum(w0, s * math.tan(phi))


def _int_gauss(a, b, w):
    """∫_a^b exp(−ln2 (u/w)²) du (profil à −6 dB de demi-largeur w)."""
    from scipy.special import erf
    k = math.sqrt(LN2) / w
    return (math.sqrt(math.pi) / (2 * k)) * (erf(k * b) - erf(k * a))


def acoplamiento(fuerza_n, inclinacion_grados, acoplante=True):
    """Facteur de couplage c (amplitude). PROVISOIRE : le banc avec la vraie sonde le fixera.
    Moins de 2 N : le sabot ne s'assoit pas (0); de 2 à 8 N, il monte à 1; incliné, il s'appuie sur une arête et l'air entre (gaussienne de 3°)."""
    if not acoplante:
        return 0.0
    cf = float(np.clip((fuerza_n - 2.0) / 6.0, 0.0, 1.0))
    return cf * math.exp(-(inclinacion_grados / 3.0) ** 2)


class Reflector:
    """Un réflecteur dans la section (x, z) avec son étendue le long du cordon [y0, y1]."""

    def __init__(self, tipo, x, z, y0, y1, alto=0.0, ang=0.0, radio=0.0, forma=False, defecto=None, rugoso=False):
        self.tipo, self.x, self.z, self.y0, self.y1, self.rugoso = tipo, x, z, y0, y1, rugoso
        self.alto, self.ang, self.radio, self.forma, self.defecto = alto, ang, radio, forma, defecto


def reflectores(w):
    """Défauts internes de la soudure + échos de forme de l'assemblage."""
    T, L = w.T, w.L
    R = []
    for d in w.defectos:
        if not d["interno"]:
            continue
        t = d["tipo"]
        if t == "poro":
            R.append(Reflector("esfera", d["x"], d["z"], d["y0"], d["y1"], radio=d["diam"] / 2, defecto=d["id"]))
        elif t == "escoria":
            R.append(Reflector("cilindro", d["x"], d["z"], d["y0"], d["y1"], radio=d["alto"] / 2, defecto=d["id"]))
        else:
            R.append(Reflector("plano", d["x"], d["z"], d["y0"], d["y1"], alto=d["alto"], ang=d.get("ang", 0.0), defecto=d["id"],
                               rugoso=(t == "grieta")))
    # échos de forme : pied de la pénétration (côté éloigné, x = +semi_raiz, z = T) et pied de la surépaisseur (x = +semi_cap, z = 0)
    R.append(Reflector("diedro", w.semi_raiz, T, 0.0, L, alto=w.pen, forma=True))
    R.append(Reflector("diedro", w.semi_cap, 0.0, 0.0, L, alto=w.sobre * 0.5, forma=True))
    return R


def _segmento(r):
    """Extrémités du plan dans la section; ang = inclinaison par rapport à l'axe z."""
    h = r.alto / 2
    dx, dz = math.sin(r.ang) * h, math.cos(r.ang) * h
    return np.array([r.x - dx, r.z - dz]), np.array([r.x + dx, r.z + dz])


def _eficacia_diedro(theta):
    return float(np.interp(theta, [0, 55, 70, 90], [1.0, 1.0, 0.25, 0.1]))


def ecos(R, T, xp, yp, angulos=ANGULOS):
    """Liste des échos (i_angle, parcours_mm, amplitude_relative, réflecteur) pour la sonde avec le point de sortie en (xp, 0), à la
    position yp le long du cordon. Jambes 1 et 2 (la 2 = image miroir en z = T)."""
    out = []
    for ia, th in enumerate(np.radians(angulos)):
        u = np.array([math.sin(th), math.cos(th)])
        nperp = np.array([math.cos(th), -math.sin(th)])
        for pierna in (1, 2):
            for r in R:
                if r.tipo == "plano" or r.tipo == "diedro":
                    if r.tipo == "diedro":
                        # dièdre de hauteur h qui sort de la face (z = 0 ou z = T) vers l'extérieur de la tôle : le faisceau le voit comme un plan
                        # vertical qui touche la face
                        zc = r.z - r.alto / 2 if r.z >= T - 1e-6 else r.z + r.alto / 2
                        p1, p2 = np.array([r.x, zc - r.alto / 2]), np.array([r.x, zc + r.alto / 2])
                        toca = True
                    else:
                        p1, p2 = _segmento(r)
                        toca = min(p1[1], p2[1]) <= 0.3 or max(p1[1], p2[1]) >= T - 0.3
                    if pierna == 2:
                        p1, p2 = np.array([p1[0], 2 * T - p1[1]]), np.array([p2[0], 2 * T - p2[1]])
                    c = (p1 + p2) / 2
                    s = float((c - np.array([xp, 0.0])) @ u)
                    if not _en_pierna(s, th, T, pierna):
                        continue
                    w = float(semiancho(s, D_PLANO, W0))
                    wy = float(semiancho(s, D_ALTO, W0Y))
                    a = float((p1 - np.array([xp, 0.0])) @ nperp)
                    b = float((p2 - np.array([xp, 0.0])) @ nperp)
                    a, b = min(a, b), max(a, b)
                    if b - a < 0.05:                                   # plan presque parallèle au faisceau : ce qui le coupe, c'est l'extrémité
                        mid = (a + b) / 2
                        a, b = mid - 0.05, mid + 0.05
                    i_plano = _int_gauss(a, b, w)
                    t = p2 - p1
                    t = t / (np.linalg.norm(t) + 1e-9)
                    n = np.array([-t[1], t[0]])
                    sd = abs(float(n @ u))                             # cos δ
                    sen_d = math.sqrt(max(0.0, 1 - sd * sd))
                    h = float(np.linalg.norm(p2 - p1))
                    x_d = 2 * h * sen_d / LAMBDA                      # enveloppe du sinc (impulsion à large bande : sans zéros)
                    dirc = max(min(1.0, 1.0 / (math.pi * x_d + 1e-9)), PISO_RUGOSO if r.rugoso else PISO_LISO)
                    if toca:
                        dirc = max(dirc, _eficacia_diedro(math.degrees(th)) * (1.0 if r.tipo == "diedro" else 0.8))
                    fy = _int_gauss(r.y0 - yp, r.y1 - yp, wy)
                    amp = i_plano * fy * dirc / A_REF
                else:
                    P = np.array([r.x, r.z if pierna == 1 else 2 * T - r.z])
                    s = float((P - np.array([xp, 0.0])) @ u)
                    if not _en_pierna(s, th, T, pierna):
                        continue
                    w = float(semiancho(s, D_PLANO, W0))
                    wy = float(semiancho(s, D_ALTO, W0Y))
                    dperp = float((P - np.array([xp, 0.0])) @ nperp)
                    g = math.exp(-LN2 * (dperp / w) ** 2)
                    if r.tipo == "esfera":
                        gy = math.exp(-LN2 * ((0.5 * (r.y0 + r.y1) - yp) / wy) ** 2)
                        amp = r.radio * LAMBDA / 2 * g * gy / A_REF
                    else:
                        fy = _int_gauss(r.y0 - yp, r.y1 - yp, wy)
                        amp = math.sqrt(r.radio * LAMBDA / 2) * fy * g / A_REF
                if amp > 1e-3:
                    out.append((ia, s, amp, r))
    return out


def _en_pierna(s, th, T, pierna):
    zz = s * math.cos(th)
    return (0 < zz <= T) if pierna == 1 else (T < zz <= 2 * T)


def s_max(T):
    return 2 * T / math.cos(math.radians(ANGULOS[-1])) + 3.0


def a_xz(xp, th_deg, s, T):
    """Parcours → point (x, z) dans la section, en dépliant la jambe 2."""
    th = np.radians(th_deg)
    x = xp + s * np.sin(th)
    zz = s * np.cos(th)
    z = np.where(zz <= T, zz, 2 * T - zz)
    return x, z


# ---------------------------------------------------------------------------------------------- plan de la passe
def cobertura(w, xp, angulos=ANGULOS, paso=0.25):
    """Fraction de la section soudée qui tombe dans le faisceau à −6 dB d'un des angles (jambe 1 ou 2)."""
    T = w.T
    xs = np.arange(-w.semi_cap, w.semi_cap + paso, paso)
    zs = np.arange(0.25, T, paso)
    X, Z = np.meshgrid(xs, zs)
    dentro = w.en_soldadura(X, Z)
    cub = np.zeros_like(dentro)
    for th in np.radians(angulos):
        u = np.array([math.sin(th), math.cos(th)])
        nperp = np.array([math.cos(th), -math.sin(th)])
        for pierna in (1, 2):
            Zp = Z if pierna == 1 else 2 * T - Z
            s = (X - xp) * u[0] + Zp * u[1]
            dp = (X - xp) * nperp[0] + Zp * nperp[1]
            ok = (s > 0) & (np.abs(dp) <= semiancho(s, D_PLANO, W0))
            zz = s * math.cos(th)
            ok &= (zz > 0) & (zz <= T) if pierna == 1 else (zz > T) & (zz <= 2 * T)
            cub |= ok
    return float((cub & dentro).sum() / max(1, dentro.sum()))


def plan_pasada(w):
    """Ligne de passe : le xp (point de sortie du faisceau) qui couvre le plus, avec le sabot hors du cordon (avant à ≥ 3 mm du pied : le
    bras pose le sabot avec ~2 mm d'erreur latérale, mesuré dans la mission)."""
    xmax = -w.semi_cap - HOLGURA_PIE - FRENTE_ZAPATA
    mejor = None
    for xp in np.arange(xmax, xmax - 3.0 * w.T, -0.5):
        c = cobertura(w, xp)
        if mejor is None or c > mejor[1] + 1e-3:
            mejor = (float(xp), c)
    return dict(xp=round(mejor[0], 2), cobertura=round(mejor[1], 4))


# ---------------------------------------------------------------------------------------------- acquisition
def adquirir(w, xp_real, ys, c_real, rng, angulos=ANGULOS):
    """Balayage sectoriel à chaque position ys (mm) avec la sonde en xp_real (ce que le bras a vraiment fait, peut varier avec y) et
    couplage c_real par position. Renvoie le volume A[y, angle, parcours] en amplitude relative à la référence."""
    T = w.T
    R = reflectores(w)
    ns = int(s_max(T) / DS)
    s = np.arange(ns) * DS
    ny, na = len(ys), len(angulos)
    A = np.zeros((ny, na, ns))
    xp_real = np.broadcast_to(np.asarray(xp_real, float), (ny,))
    c_real = np.broadcast_to(np.asarray(c_real, float), (ny,))
    for iy, y in enumerate(ys):
        for ia, se, amp, r in ecos(R, T, xp_real[iy], y, angulos):
            i0 = int(se / DS)
            k = int(4 * SIGMA_PULSO / DS)
            lo, hi = max(0, i0 - k), min(ns, i0 + k)
            A[iy, ia, lo:hi] += amp * np.exp(-0.5 * ((s[lo:hi] - se) / SIGMA_PULSO) ** 2)
    # bruit de grain : complexe gaussien corrélé en y (1,5 mm) et dans le parcours (1 mm); son module suit une loi de Rayleigh
    dy = float(ys[1] - ys[0]) if len(ys) > 1 else 1.0
    g = (gaussian_filter(rng.standard_normal(A.shape), (1.5 / dy, 0.6, 1.0 / DS)) +
         1j * gaussian_filter(rng.standard_normal(A.shape), (1.5 / dy, 0.6, 1.0 / DS)))
    g = np.abs(g)
    g *= 10 ** (RUIDO_GRANO_DB / 20) / g.mean()
    sen = np.abs(A + g * np.exp(1j * rng.uniform(0, 2 * np.pi, A.shape)))   # signal et grain avec phase relative aléatoire
    sen *= c_real[:, None, None]
    elec = np.abs(rng.standard_normal(A.shape) + 1j * rng.standard_normal(A.shape)) / math.sqrt(math.pi / 2) \
        * 10 ** ((RUIDO_ELEC_DB + GANANCIA_DB_MM * s) / 20)[None, None, :]
    return sen + elec


# ---------------------------------------------------------------------------------------------- évaluation
NIVEL_REGISTRO_DB = -12.0      # en dessous, on ne regarde pas
MIN_ANGULOS, MIN_Y = 2, 2      # une indication doit être vue sous ≥ 2 angles et à ≥ 2 positions (le grain ne persiste pas)
MARGEN_ZONA = 2.0              # mm autour du métal fondu (zone affectée)
EXCLUSION_FORMA = 1.0          # mm autour des échos de forme connus
C_MIN = 0.5                    # couplage en dessous : tronçon sans couplage
LARGO_MIN = 3.0
# règle BX7-UT-1 (PROVISOIRE, fixée avant de mesurer) : rejet si
#   (a) l'indication est à la racine ou sur la ligne de fusion (≤ 1,5 mm du chanfrein) et mesure ≥ 3 mm : manque de fusion ou de
#       pénétration possible, non admis même s'il renvoie peu d'écho;
#   (b) ou son maximum est ≥ −6 dB et elle mesure ≥ 3 mm;
#   (c) ou son maximum est ≥ 0 dB, quelle que soit sa longueur;
#   (d) ou elle mesure ≥ max(10 mm, T) à n'importe quelle amplitude enregistrée (indication longue : une fissure verticale renvoie peu
#       d'écho au faisceau angulaire, voir README).
# Avant la règle, les morceaux d'une même indication (écarts ≤ 3 mm en longueur, ≤ 2 mm dans la section) sont réunis.
# Ajustée à la main avec les germes 0–99 (ajustement); les chiffres sont mesurés avec les germes 1000+ (évaluation).
def en_fusion(w, x, z, tol=1.5):
    linea = w.sep / 2 + (w.T - z) * math.tan(math.radians(30.0))
    return abs(abs(x) - linea) <= tol or (z >= w.T - tol and abs(x) <= w.sep / 2 + tol)


def regla_ut(i, w):
    if i["largo"] >= LARGO_MIN and en_fusion(w, i["x"], i["z"]):
        return "fusion"
    if i["amp_db"] >= -6.0 and i["largo"] >= LARGO_MIN:
        return "amplitud_largo"
    if i["amp_db"] >= 0.0:
        return "amplitud"
    if i["largo"] >= max(10.0, w.T):
        return "larga"
    return None


def juntar(ind, hueco=3.0, tol=2.0):
    ind = sorted(ind, key=lambda i: i["y0"])
    out = []
    for i in ind:
        for o in out:
            if i["y0"] - o["y1"] <= hueco and abs(i["x"] - o["x"]) <= tol and abs(i["z"] - o["z"]) <= tol:
                if i["amp_db"] > o["amp_db"]:
                    o.update(amp_db=i["amp_db"], x=i["x"], z=i["z"], angulo=i["angulo"])
                o["y1"] = max(o["y1"], i["y1"])
                o["largo"] = round(o["y1"] - o["y0"] + 1.0, 1)
                break
        else:
            out.append(dict(i))
    return out


def evaluar(w, A, ys, xp_est, c_medido, angulos=ANGULOS):
    """Du volume acquis aux indications et au verdict. Ce que le robot SAIT : la géométrie nominale de l'assemblage (épaisseur, écartement,
    surépaisseur et pénétration mesurées ou tirées du plan), où il croit qu'est la sonde (xp_est) et le couplage mesuré. Il ne lit pas
    les défauts."""
    T = w.T
    ns = A.shape[2]
    s = np.arange(ns) * DS
    TH, S = np.meshgrid(angulos, s, indexing="ij")
    X, Z = a_xz(xp_est, TH, S, T)
    zona = w.en_soldadura(X, Z, MARGEN_ZONA) & (Z > 0.3) & (Z < T - 0.3)
    # échos de forme du CÔTÉ ÉLOIGNÉ (racine et pied de la surépaisseur) : la largeur du faisceau les étale jusqu'à ~2 mm, donc on exclut
    # tout le côté éloigné de la racine et du pied; ce qui s'y trouve est vu par la passe de l'autre côté (`inspeccionar` fait les deux)
    excl = ((X >= -0.2) & (Z >= T - w.pen - EXCLUSION_FORMA - 0.5)) | \
        ((X >= w.semi_cap - 2.5) & (Z <= w.sobre * 0.5 + EXCLUSION_FORMA + 0.5))
    mascara = zona & ~excl
    acoplado = np.asarray(c_medido) >= C_MIN
    umbral = 10 ** (NIVEL_REGISTRO_DB / 20)
    B = (A >= umbral) & mascara[None] & acoplado[:, None, None]
    lab, n = label(B, structure=np.ones((3, 3, 3)))
    ind = []
    dy = float(ys[1] - ys[0])
    for k in range(1, n + 1):
        idx = np.nonzero(lab == k)
        iy, ia = np.unique(idx[0]), np.unique(idx[1])
        if len(iy) < MIN_Y or len(ia) < MIN_ANGULOS:
            continue
        vals = A[idx]
        j = int(np.argmax(vals))
        amp = float(vals[j])
        ind.append(dict(y0=float(ys[iy.min()]), y1=float(ys[iy.max()]), largo=round(float((iy.max() - iy.min() + 1) * dy), 1),
                        amp_db=round(float(db(amp)), 1), x=round(float(X[idx[1][j], idx[2][j]]), 2),
                        z=round(float(Z[idx[1][j], idx[2][j]]), 2), angulo=float(angulos[idx[1][j]])))
    # tronçons sans couplage
    sin = ~acoplado
    frac = float(sin.mean())
    hueco = 0.0
    run = 0
    for v in sin:
        run = run + 1 if v else 0
        hueco = max(hueco, run * dy)
    ind = juntar(ind)
    for i in ind:
        i["regla"] = regla_ut(i, w)
    rech = [i for i in ind if i["regla"]]
    if frac > 0.05 or hueco > 10.0:
        ver = "no concluyente"
    else:
        ver = "no apta" if rech else "apta"
    return dict(veredicto=ver, indicaciones=ind, rechazos=len(rech), sin_acoplar=round(frac, 3), hueco_mm=round(hueco, 1))


class Espejo:
    """La même soudure vue de l'autre côté (x → −x) : la deuxième passe."""

    def __init__(self, w):
        self.__dict__.update({k: v for k, v in w.__dict__.items()})
        self.defectos = [dict(d, x=-d["x"], ang=-d.get("ang", 0.0)) for d in w.defectos]
        self._w = w

    def en_soldadura(self, x, z, margen=0.0):
        return self._w.en_soldadura(-np.asarray(x, float), z, margen)


def _una_pasada(w, rng, error_xp, c, ys, plan):
    err = np.broadcast_to(np.asarray(error_xp, float), ys.shape)
    cc = np.broadcast_to(np.asarray(c, float), ys.shape)
    A = adquirir(w, plan["xp"] + err, ys, cc, rng)
    c_med = np.clip(cc + rng.normal(0, 0.05, ys.shape), 0, 1)
    return evaluar(w, A, ys, plan["xp"], c_med)


def inspeccionar(w, rng, error_xp=0.0, c=1.0, paso_y=1.0, plan=None, error_xp_b=None, c_b=None, ventana=None):
    """Les deux passes (sonde d'un côté du cordon puis de l'autre), idéalisées pour les campagnes : sonde sur la ligne de passe + erreur
    latérale (mm, scalaire ou par position) et couplage c (scalaire ou par position). Verdict : « non concluant » si l'une des passes
    l'est; sinon, « non conforme » si l'une rejette. `ventana` = (y0, y1) mm : on n'inspecte que ce tronçon du cordon (celui que le bras
    atteint depuis un arrêt); error_xp et c, s'ils sont par position, portent sur ce même tronçon."""
    plan = plan or plan_pasada(w)
    v0, v1 = ventana or (0.0, w.L)
    ys = np.arange(v0, v1 + 1e-6, paso_y)
    a = _una_pasada(w, rng, error_xp, c, ys, plan)
    b = _una_pasada(Espejo(w), rng, error_xp if error_xp_b is None else error_xp_b, c if c_b is None else c_b, ys, plan)
    for i in b["indicaciones"]:
        i["x"] = -i["x"]
    ind = [dict(i, pasada="A") for i in a["indicaciones"]] + [dict(i, pasada="B") for i in b["indicaciones"]]
    if "no concluyente" in (a["veredicto"], b["veredicto"]):
        ver = "no concluyente"
    else:
        ver = "no apta" if a["rechazos"] + b["rechazos"] else "apta"
    return dict(veredicto=ver, indicaciones=ind, rechazos=a["rechazos"] + b["rechazos"],
                sin_acoplar=max(a["sin_acoplar"], b["sin_acoplar"]), hueco_mm=max(a["hueco_mm"], b["hueco_mm"]), plan=plan)
