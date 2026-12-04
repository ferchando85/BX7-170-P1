"""Carte de la cheville en losange du P1 (méthode de sim/ankle_map.py de Primo avec la géométrie de la CAO du P1).

Mécanisme (mm, repère de la CAO, côté droit; repères de cad/p1_tobillo.py et cad/p1_tibia.py) :
- deux GIM dans le tibia, d'axe y : le supérieur à z = −741,60, l'inférieur à z = −880,32 (x = 0);
- sur chacun, une manivelle de 47,75 mm orientée vers +x en posture zéro;
- des bielles verticales de 277,8 mm (supérieure) et 139,1 mm (inférieure) jusqu'aux pivots du pied, à x = 47,75, y = −243,85 (extérieur)
  et −106,15 (intérieur), z = −1019,45;
- le pied tourne d'abord en tangage (axe y passant par z = −1005,456), puis en roulis (axe x passant par y = −175,75, z = −1019,45).
Contrainte : |bout de manivelle − pivot du pied| = longueur de bielle. Pour un (tangage p, roulis r), on résout l'angle de chaque
manivelle (branche proche de 0) et le jacobien J = ∂θ/∂(p, r) par différences. Par travail virtuel, τ_cheville = Jᵀ τ_moteur, donc
τ_moteur = J⁻ᵀ τ_cheville. Capacité : le plus grand τ_cheville avec |τ_moteur| ≤ couple du GIM sur les deux manivelles.

Utilisation : python tobillo_p1.py → tobillo_p1.json (jacobien et capacité au neutre et aux coins de la course)
"""
import json
import math
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
R_MAN = 47.75
MOT = {"sup": np.array([0.0, -242.0, -741.60]), "inf": np.array([0.0, -109.0, -880.32])}   # axe du moteur; y = plan de sa manivelle (goupille)
PIV0 = {"sup": np.array([R_MAN, -243.85, -1019.45]), "inf": np.array([R_MAN, -106.15, -1019.45])}
L = {k: float(np.linalg.norm(MOT[k] + [R_MAN, 0, 0] - PIV0[k])) for k in MOT}          # longueur de bielle qui ferme la posture zéro
E_PITCH = np.array([0.0, -175.75, -1005.456])        # un point de l'axe de tangage (axe y)
E_ROLL = np.array([0.0, -175.75, -1019.45])          # un point de l'axe de roulis (axe x)
PICO_B, CONT_B = 132.0, 45.0


def rot(eje, a):
    c, s = math.cos(a), math.sin(a)
    if eje == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def pivote(k, p, r):
    """Pivot k du pied après tangage p (autour de +y) et roulis r (autour de +x, dans le repère déjà incliné en tangage)."""
    v = PIV0[k] - E_ROLL
    v = rot("x", r) @ v + E_ROLL                        # roulis dans le repère du pied
    v = rot("y", p) @ (v - E_PITCH) + E_PITCH          # tangage de l'ensemble
    return v


def manivela(k, p, r):
    """Angle θ (autour de +y) de la manivelle k qui respecte la longueur de la bielle (branche proche de 0)."""
    q = pivote(k, p, r) - MOT[k]
    # bout = MOT + R·(cos θ, ·, −sin θ) avec rotation +y : (x, z) = (R cos θ, −R sin θ); y du bout = y du moteur (plan de la manivelle)
    dy = q[1]
    rho2 = L[k] ** 2 - dy ** 2                        # projection de la bielle dans le plan xz
    # |(R cos θ − qx, −R sin θ − qz)|² = rho2  →  R² + qx² + qz² − 2R(qx cos θ − qz sin θ) = rho2
    A, B = q[0], -q[2]
    C = (R_MAN ** 2 + q[0] ** 2 + q[2] ** 2 - rho2) / (2 * R_MAN)
    # A cos θ + B sin θ = C
    Rab = math.hypot(A, B)
    phi = math.atan2(B, A)
    d = math.acos(max(-1.0, min(1.0, C / Rab)))
    sols = [phi + d, phi - d]
    sols = [((s + math.pi) % (2 * math.pi)) - math.pi for s in sols]
    return min(sols, key=abs)


def jacobiano(p, r, h=1e-5):
    J = np.zeros((2, 2))
    for j, (dp, dr) in enumerate(((h, 0), (0, h))):
        for i, k in enumerate(("sup", "inf")):
            J[i, j] = (manivela(k, p + dp, r + dr) - manivela(k, p - dp, r - dr)) / (2 * h)
    return J


def par_motores(p, r, tau_p, tau_r):
    J = jacobiano(p, r)
    return np.linalg.solve(J.T, np.array([tau_p, tau_r]))


def capacidad(p, r, tau=PICO_B):
    """Couple de cheville maximal en tangage pur et en roulis pur avec |τ_moteur| ≤ tau."""
    J = jacobiano(p, r)
    Jt = J.T
    out = {}
    for nombre, u in (("cabeceo", np.array([1.0, 0.0])), ("balanceo", np.array([0.0, 1.0]))):
        tm = np.linalg.solve(Jt, u)                    # couples moteur pour 1 N·m à la cheville
        out[nombre] = float(tau / np.max(np.abs(tm)))
    return out


def main():
    res = dict(geometria=dict(manivela_mm=R_MAN, bielas_mm=L, nota="cotas del CAD del P1 (cad/p1_tobillo.py, cad/p1_tibia.py)"))
    J0 = jacobiano(0.0, 0.0)
    res["jacobiano_neutro"] = np.round(J0, 4).tolist()
    res["capacidad_neutro_pico"] = {k: round(v, 1) for k, v in capacidad(0, 0).items()}
    res["capacidad_neutro_continuo"] = {k: round(v, 1) for k, v in capacidad(0, 0, CONT_B).items()}
    esquinas = {}
    for p in (-0.52, 0.0, 0.87):            # course de Primo
        for r in (-0.26, 0.0, 0.26):
            try:
                c = capacidad(p, r)
                esquinas[f"p={p:+.2f} r={r:+.2f}"] = {k: round(v, 1) for k, v in c.items()}
            except (ValueError, np.linalg.LinAlgError):
                esquinas[f"p={p:+.2f} r={r:+.2f}"] = "fuera de alcance"
    res["capacidad_pico_en_el_recorrido"] = esquinas
    mins = [v for v in esquinas.values() if isinstance(v, dict)]
    res["capacidad_pico_minima"] = {k: round(min(v[k] for v in mins), 1) for k in ("cabeceo", "balanceo")}
    (AQUI / "tobillo_p1.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("jacobiano_neutro", "capacidad_neutro_pico", "capacidad_neutro_continuo", "capacidad_pico_minima")}))
    for k, v in esquinas.items():
        print(" ", k, v)


if __name__ == "__main__":
    main()
