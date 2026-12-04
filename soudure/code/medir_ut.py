"""Campagne du simulateur d'ultrasons : combien de mauvaises soudures rejette-t-il et combien de bonnes rejette-t-il par erreur? (projet 23)

Éprouvettes bout à bout avec défauts internes (`soldadura.Soldadura(semilla, "tope", solo_internos=True)`), deux passes par éprouvette
(`ultrasonido.inspeccionar`). Semences d'ÉVALUATION 1000+ (les 0–99 ont servi à ajuster l'évaluation à la main; elles ne comptent pas).

Scénarios :
  ideal        sonde exactement sur sa ligne de passage, couplage parfait
  lateral_1/2/4  sonde décalée de 1, 2 ou 4 mm de l'endroit que croit le robot (erreur sur la position du cordon), signe au hasard par passe
  acople_irregular  couplage entre 0,6 et 1 le long du passage, avec 3 % de positions perdues (c = 0,2)
  sin_acoplante  la moitié de la deuxième passe sans couplant : le verdict doit être « non concluant »

Utilisation : python medir_ut.py [--n 200] [--procesos 4] [--escenarios ideal,lateral_2]   → resultados/ut_campana.json
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import soldadura as S
import ultrasonido as U

AQUI = Path(__file__).resolve().parent
ESCENARIOS = ("ideal", "lateral_1", "lateral_2", "lateral_4", "acople_irregular", "sin_acoplante")


def _c_irregular(rng, n):
    c = rng.uniform(0.6, 1.0, n)
    c[rng.random(n) < 0.03] = 0.2
    return c


def caso(args):
    semilla, esc = args
    w = S.Soldadura(semilla, union="tope", solo_internos=True)
    rng = np.random.default_rng(semilla * 31 + ESCENARIOS.index(esc))
    plan = U.plan_pasada(w)
    n = int(w.L) + 1
    kw = {}
    if esc.startswith("lateral_"):
        e = float(esc.split("_")[1])
        kw = dict(error_xp=e * rng.choice([-1, 1]), error_xp_b=e * rng.choice([-1, 1]))
    elif esc == "acople_irregular":
        kw = dict(c=_c_irregular(rng, n), c_b=_c_irregular(rng, n))
    elif esc == "sin_acoplante":
        cb = np.ones(n)
        cb[n // 2:] = 0.0
        kw = dict(c_b=cb)
    r = U.inspeccionar(w, rng, plan=plan, **kw)
    verdad = w.juzgar()
    defs = []
    for d in w.defectos:
        cerca = [i for i in r["indicaciones"] if i["y0"] - 3 <= d["y1"] and i["y1"] + 3 >= d["y0"]
                 and abs(i["x"] - d["x"]) <= 3.0 and abs(i["z"] - d["z"]) <= 3.0]
        defs.append(dict(tipo=d["tipo"], tam=d.get("alto", d.get("diam")), largo=round(d["y1"] - d["y0"], 1), rechazable=d["rechazable"],
                         registrado=bool(cerca), rechazado=any(i["regla"] for i in cerca),
                         amp_db=max([i["amp_db"] for i in cerca], default=None)))
    return dict(semilla=semilla, escenario=esc, T=w.T, verdad=verdad["veredicto"], ut=r["veredicto"], rechazos=r["rechazos"],
                n_ind=len(r["indicaciones"]), cobertura=plan["cobertura"], xp=plan["xp"], defectos=defs,
                falsas=[dict(i) for i in r["indicaciones"] if i["regla"] and not any(
                    abs(i["x"] - d["x"]) <= 3 and abs(i["z"] - d["z"]) <= 3 and i["y0"] - 3 <= d["y1"] and i["y1"] + 3 >= d["y0"]
                    for d in w.defectos)])


def resumir(filas):
    out = {}
    for esc in ESCENARIOS:
        F = [f for f in filas if f["escenario"] == esc]
        if not F:
            continue
        malas = [f for f in F if f["verdad"] == "no apta"]
        buenas = [f for f in F if f["verdad"] == "apta"]
        cnt = lambda L, v: sum(f["ut"] == v for f in L)   # noqa: E731
        res = dict(probetas=len(F), malas=len(malas), buenas=len(buenas),
                   malas_rechazadas=cnt(malas, "no apta"), malas_aceptadas=cnt(malas, "apta"), malas_no_concluyente=cnt(malas, "no concluyente"),
                   buenas_aceptadas=cnt(buenas, "apta"), buenas_rechazadas=cnt(buenas, "no apta"), buenas_no_concluyente=cnt(buenas, "no concluyente"),
                   cobertura_min=min(f["cobertura"] for f in F),
                   indicaciones_rechazables_sin_defecto=sum(len(f["falsas"]) for f in F))
        # par type de défaut et taille
        por = {}
        for f in F:
            for d in f["defectos"]:
                t = d["tipo"]
                b = por.setdefault(t, {})
                tam = d["tam"]
                tramo = "<1" if tam < 1 else "1-2" if tam < 2 else "2-3" if tam < 3 else "≥3"
                x = b.setdefault(tramo, dict(n=0, registrados=0, rechazados=0, rechazables=0))
                x["n"] += 1
                x["registrados"] += d["registrado"]
                x["rechazados"] += d["rechazado"]
                x["rechazables"] += d["rechazable"]
        res["por_defecto_mm"] = por
        out[esc] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--primera", type=int, default=1000)
    ap.add_argument("--procesos", type=int, default=4)
    ap.add_argument("--escenarios", default=",".join(ESCENARIOS))
    ap.add_argument("--salida", default="ut_campana")
    a = ap.parse_args()
    esc = a.escenarios.split(",")
    tareas = [(s, e) for e in esc for s in range(a.primera, a.primera + a.n)]
    t0 = time.time()
    with Pool(a.procesos) as p:
        filas = p.map(caso, tareas, chunksize=4)
    res = dict(fecha=time.strftime("%Y-%m-%d %H:%M"), semillas=[a.primera, a.primera + a.n - 1], segundos=round(time.time() - t0),
               modelo=dict(f_mhz=U.F_MHZ, angulos=[float(U.ANGULOS[0]), float(U.ANGULOS[-1])], ruido_grano_db=U.RUIDO_GRANO_DB,
                           registro_db=U.NIVEL_REGISTRO_DB, regla="BX7-UT-1 (provisional)", criterio_verdad="BX7-S1 (provisional)"),
               resumen=resumir(filas))
    (AQUI / "resultados").mkdir(exist_ok=True)
    (AQUI / "resultados" / f"{a.salida}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    with open(AQUI / "resultados" / f"{a.salida}.jsonl", "w") as f:
        for x in filas:
            f.write(json.dumps(x, ensure_ascii=False, default=float) + "\n")
    print(json.dumps(res["resumen"], indent=1, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
