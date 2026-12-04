"""STL d'une pièce du P1 → STEP solide avec faces planes fusionnées (26-11-2026, demande de l'équipe BX7 : obtenir une soumission
d'usinage CNC de la jambe et de la hanche en 6061-T6).

Les pièces du P1 sont construites sur les maillages de Primo (`DECISIONES_P1.md` §1-§2 : plaques extrudées, exactes sur les faces
planes); il n'y a donc pas de B-rep d'origine. Ici : chaque triangle → face OCC, couture (BRepBuilderAPI_Sewing), solide, puis
ShapeUpgrade_UnifySameDomain, qui fusionne les triangles coplanaires en une seule face plane par plaque. Résultat : les faces planes,
presque toutes, sont exactes et peu nombreuses (ce dont un atelier a besoin pour coter et programmer en 2,5D); les cylindres (perçages,
anneaux) restent facettés comme dans la STL (16 à 256 côtés), et l'atelier les reconnaît ou les refait. Le dessin d'atelier (cotes des
perçages et tolérances) reste À FAIRE.

Vérifie : solide valide (BRepCheck, après ShapeFix), une seule coque, volume égal à celui de la STL (±0,5 %), nombre de faces.

Utilisation : python stl_a_step.py pièce [pièce …]  → ../step/p1_<pièce>.step
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

AQUI = Path(__file__).resolve().parent
P1 = AQUI.parent


def malla_a_solido(m):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
    from OCP.gp import gp_Pnt
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCP.TopoDS import TopoDS
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.ShapeFix import ShapeFix_Solid
    sew = BRepBuilderAPI_Sewing(1e-3)
    V = np.asarray(m.vertices, float)
    for f in np.asarray(m.faces):
        a, b, c = (gp_Pnt(*V[i]) for i in f)
        if np.linalg.norm(np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])) < 1e-9:
            continue
        pol = BRepBuilderAPI_MakePolygon(a, b, c, True)
        sew.Add(BRepBuilderAPI_MakeFace(pol.Wire(), True).Face())
    sew.Perform()
    cosido = sew.SewedShape()
    ex = TopExp_Explorer(cosido, TopAbs_SHELL)
    mk = BRepBuilderAPI_MakeSolid()
    n = 0
    while ex.More():
        mk.Add(TopoDS.Shell_s(ex.Current()))
        n += 1
        ex.Next()
    fix = ShapeFix_Solid(mk.Solid())
    fix.Perform()
    sol = fix.Solid()
    u = ShapeUpgrade_UnifySameDomain(sol, True, True, True)
    u.SetLinearTolerance(1e-3)
    u.SetAngularTolerance(1e-4)
    u.Build()
    # la fusion laisse des arêtes avec des tolérances que BRepCheck refuse (4 pièces sur 5); ShapeFix_Shape les corrige sans toucher à la géométrie
    from OCP.ShapeFix import ShapeFix_Shape
    fx = ShapeFix_Shape(u.Shape())
    fx.Perform()
    return fx.Shape(), n


def propiedades(shape):
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    nf = 0
    while ex.More():
        nf += 1
        ex.Next()
    return dict(volumen_cm3=round(abs(g.Mass()) / 1e3, 2), caras=nf, valido=bool(BRepCheck_Analyzer(shape).IsValid()))


def convertir(pieza):
    import cadquery as cq
    m = trimesh.load(P1 / "stl" / f"p1_{pieza}.stl")
    shape, nshell = malla_a_solido(m)
    pr = propiedades(shape)
    pr.update(pieza=pieza, conchas=nshell, volumen_stl_cm3=round(float(m.volume) / 1e3, 2))
    pr["dif_volumen"] = round(float(pr["volumen_cm3"] / pr["volumen_stl_cm3"] - 1), 5)
    pr["masa_kg_6061"] = round(pr["volumen_cm3"] * 2.70e-3, 3)
    assert pr["valido"] and nshell == 1 and abs(pr["dif_volumen"]) < 5e-3, pr
    d = P1 / "step"
    d.mkdir(exist_ok=True)
    cq.exporters.export(cq.Shape.cast(shape), str(d / f"p1_{pieza}.step"))
    return pr


if __name__ == "__main__":
    out = {}
    for p in sys.argv[1:]:
        out[p] = convertir(p)
        print(json.dumps(out[p], ensure_ascii=False))
    f = P1 / "step" / "step.json"
    viejo = json.loads(f.read_text()) if f.exists() else {}
    viejo.update(out)
    f.write_text(json.dumps(viejo, indent=1, ensure_ascii=False))
