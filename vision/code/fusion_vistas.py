"""Combiner ce que disent plusieurs vues (plusieurs caméras, ou la même caméra depuis plusieurs endroits) d'UNE pièce cherchée.

Chaque vue fournit la même chose que la mission : la réponse (« trouvée », « absente », « impossible de voir ») et, si elle l'a trouvée, le
point 3D dans le repère de l'entrepôt et la confiance. Elle indique aussi QUELLES zones elle a regardées avec des images aptes (calidad.py),
pour savoir si son « absente » couvre l'endroit où une autre vue dit l'avoir vue.

Règles (de la plus forte à la plus faible) :
  1. deux vues ou plus la trouvent à ≤ RADIO du même point              → « trouvée » (point = moyenne pondérée par la confiance);
  2. une la trouve et une autre a regardé CETTE zone avec des images aptes sans la voir → « bloqué » : désaccord, on n'agit pas, on consigne
     (c'est justement le cas où une vue voit un reflet ou une pièce semblable, ou bien l'autre a la pièce masquée);
  3. une la trouve et aucune autre n'a regardé cette zone               → « trouvée », appuyée par une seule vue;
  4. deux vues la trouvent à des endroits différents (> RADIO)          → « bloqué » (deux pièces? une fausse?);
  5. aucune ne la trouve : si toutes les zones ont au moins une vue apte → « absente »; sinon → « impossible de voir ».
« bloqué » n'est pas un échec silencieux : le cas va au registre des désaccords (registrar()) avec ce qu'a dit chaque vue, pour révision
et, au besoin, étiquetage de ces images (cycle d'amélioration).
"""
import json
import time
from pathlib import Path

import numpy as np

RADIO = 0.08


def fusionar(vistas, zonas_todas=None, radio=RADIO):
    """vistas : [{"id", "respuesta", "punto"?, "conf"?, "zona"? (de la pièce trouvée), "zonas_aptas": [...]}]
    → dict(estado, punto?, motivo, vistas_a_favor)."""
    enc = [v for v in vistas if v["respuesta"] == "encontrada"]
    if enc:
        pts = np.array([v["punto"] for v in enc], float)
        ref = pts[int(np.argmax([v.get("conf", 1.0) for v in enc]))]
        juntas = [v for v, p in zip(enc, pts) if np.linalg.norm(p - ref) <= radio]
        if len(juntas) < len(enc):
            return dict(estado="bloqueado", motivo="vistas que la encuentran en sitios distintos", vistas_a_favor=[v["id"] for v in enc])
        zona = enc[0].get("zona")
        contra = [v["id"] for v in vistas if v["respuesta"] != "encontrada" and zona is not None and zona in v.get("zonas_aptas", ())]
        if contra:
            return dict(estado="bloqueado", motivo=f"miraron la zona {zona} sin verla: {', '.join(contra)}",
                        vistas_a_favor=[v["id"] for v in enc])
        w = np.array([v.get("conf", 1.0) for v in juntas])
        p = (pts[:len(juntas)] * w[:, None]).sum(0) / w.sum()
        return dict(estado="encontrada", punto=p.round(4).tolist(), vistas_a_favor=[v["id"] for v in juntas],
                    motivo=None if len(juntas) > 1 else "una sola vista de respaldo")
    vistas_zona = set().union(*[set(v.get("zonas_aptas", ())) for v in vistas]) if vistas else set()
    faltan = sorted(set(zonas_todas or ()) - vistas_zona)
    if faltan:
        return dict(estado="no se pudo ver", motivo=f"zonas sin ninguna vista apta: {', '.join(faltan)}", vistas_a_favor=[])
    return dict(estado="no está", motivo=None, vistas_a_favor=[])


def registrar(pieza, vistas, resultado, fichero):
    """Une ligne par désaccord (état « bloqué ») dans un .jsonl : quelle pièce, ce qu'a dit chaque vue, quand."""
    if resultado["estado"] != "bloqueado":
        return False
    Path(fichero).parent.mkdir(parents=True, exist_ok=True)
    with open(fichero, "a") as fh:
        fh.write(json.dumps(dict(cuando=time.strftime("%Y-%m-%d %H:%M:%S"), pieza=pieza, motivo=resultado["motivo"], vistas=vistas),
                            ensure_ascii=False) + "\n")
    return True


# ----------------------------------------------------------------------------------------------- quelle pièce, avec plusieurs vues
UMBRAL_SEGURO = 0.75


def clase_por_vistas(vistas, regla="acuerdo", umbral_seguro=UMBRAL_SEGURO):
    """Quelle pièce est une pièce vue par plusieurs caméras (ou poses). vistas : [{"clase": int|None, "conf": float}] (None = cette vue l'a
    regardée et n'a rien vu : masquée, avec reflet ou floue). → (classe|None, état), état « décidée » ou « bloqué ».
      · « accord »  (la règle de fusionar()) : toutes les vues qui regardent doivent donner la même classe; une vue qui ne voit rien ou qui
                    dit autre chose bloque;
      · « vote »    vote pondéré par la confiance : la classe avec la plus grande confiance cumulée l'emporte; les vues sans détection ne
                    votent pas;
      · « sûre »    une vue de confiance ≥ umbral_seguro décide même si l'autre ne voit rien (reflet, occlusion); deux vues sûres en
                    désaccord bloquent; sans vue sûre, « accord ».
    """
    vis = [v for v in vistas if v.get("clase") is not None]
    if not vis:
        return None, "bloqueado"
    if regla == "votacion":
        s = {}
        for v in vis:
            s[v["clase"]] = s.get(v["clase"], 0.0) + v["conf"]
        return max(s, key=s.get), "decidida"
    if regla == "segura":
        seg = {v["clase"] for v in vis if v["conf"] >= umbral_seguro}
        if len(seg) == 1:
            return seg.pop(), "decidida"
        if len(seg) > 1:
            return None, "bloqueado"
    clases = {v["clase"] for v in vis}
    if len(clases) == 1 and len(vis) == len(vistas):
        return clases.pop(), "decidida"
    return None, "bloqueado"
