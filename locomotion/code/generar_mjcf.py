"""MJCF du BX7-170-P1 généré depuis sa CAO (étape 1 du plan de simulation). Utilisation : python generar_mjcf.py

Ce que fait le programme :
- Arbre de 30 articulations avec les noms, l'ordre et le sens des axes de l'URDF de Primo (sim/urdf/primo.urdf). Le point de chaque axe
  vient de la CAO du P1 (repères des moteurs); les corps en posture zéro, avec les axes alignés sur le monde.
- Chaque pièce imprimée, moteur et pièce achetée de l'assemblage va au corps qui la porte (le moteur, à celui de son boîtier). Masse,
  centre de masse et inertie de chaque corps sont calculés à partir des vrais maillages : pièces imprimées à 1,25 g/cm³ (PA-CF, comme
  Primo); acier 7,865; moteurs avec la masse de leur fiche répartie dans leur volume; ce que la CAO n'a pas (électronique, batterie,
  pinces, câblage, encodeurs) comme masses ponctuelles aux positions de `cad/calculo_p1.py`. Le total concorde avec le calcul (52,37 kg).
- Cheville : le losange de Primo (2 × GIM, manivelles et bielles) est modélisé comme deux articulations en série (tangage sur l'axe du
  cardan et roulis sur l'axe des pivots) avec la capacité de la transmission : tangage 2 × B, roulis 2 × B × 0,918. Le couple de chaque
  moteur se retrouve avec la carte du losange (`tobillo_p1.py`, étape 2).
- Actionneurs : couple de pic de la fiche comme butée (ctrlrange et actuatorfrcrange); couple continu et vitesse à vide enregistrés dans
  `p1_actuadores.json` pour l'enveloppe couple-vitesse maison.
- Limites articulaires : celles de l'URDF de Primo (point de départ; la vérification contre les collisions du P1 est À FAIRE).
- Armature : celle supposée pour le Mk2 par classe de moteur. Non mesurée sur banc : À FAIRE, comme pour le Mk2.
- Collision : chaque pièce et chaque moteur, avec son enveloppe convexe (ce que fait MuJoCo avec un maillage). Pieds avec le sol; le reste
  entre eux. Les paires de corps qui se touchent déjà en posture zéro (pièces boulonnées ou avec jeu nominal) sont exclues et listées.
Sortie : p1.xml, meshes/*.stl (m), p1_actuadores.json, p1_cuerpos.json.
"""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

AQUI = Path(__file__).resolve().parent
CAD = AQUI.parent / "cad"
sys.path.insert(0, str(CAD))
import calculo_p1 as CP      # noqa: E402
import comun as C            # noqa: E402
import p1_brazo as PZ        # noqa: E402
import p1_pierna as P        # noqa: E402

MALLAS = AQUI / "meshes"
URDF = C.PRIMO / "sim" / "urdf" / "primo.urdf"

# catalogue maison (le même qu'utilise la fermeture de conception du P1)
MOTOR = {"A": dict(id="RS10P", pico=42.0, cont=14.0, rpm_vacio=125.0),
         "B": dict(id="GIM8108-48", pico=132.0, cont=45.0, rpm_vacio=53.0),
         "C": dict(id="ENCOS13715", pico=320.0, cont=110.0, rpm_vacio=135.0)}
K_ROLL = 66.1 / 72.0
# armature (inertie réfléchie, kg·m²) : la règle supposée maison (ARMATURE_POR_NM = 0,00012 × couple de
# pic par unité; n unités = n rotors) : ENCOS 0,0384, GIM 0,0158, 10P 0,005; cheville (2 GIM par le losange) 0,0317. À FAIRE sur banc,
# comme pour le Mk2. (Jusqu'au 12-11, on utilisait le tableau par classe, 0,03 / 0,01 / 0,005 / 0,002 : remplacé par la même hypothèse
# que celle du Mk2 pour ces moteurs.)
ARMATURE_POR_NM = 0.00012
ARMADURA = {"C": ARMATURE_POR_NM * 320.0, "B": ARMATURE_POR_NM * 132.0, "B_brazo": ARMATURE_POR_NM * 132.0, "A": ARMATURE_POR_NM * 42.0,
            "tobillo": 2 * ARMATURE_POR_NM * 132.0}


def primo_ejes():
    r = ET.parse(URDF).getroot()
    out = {}
    for j in r.findall("joint"):
        if j.get("type") != "revolute":
            continue
        a = np.array([float(v) for v in j.find("axis").get("xyz").split()])
        a = np.round(a, 6)
        lim = j.find("limit")
        out[j.get("name")] = dict(eje=a, lo=float(lim.get("lower")), hi=float(lim.get("upper")))
    return out


def frames():
    """Point de chaque axe (mm, repère de la CAO) et type de moteur, côté droit et centre. Ceux du côté gauche, en miroir."""
    _, mc = P.construir() if not hasattr(frames, "mc") else (None, frames.mc)
    frames.mc = mc
    pv, ca, gu, fe, tb = mc["pelvis"], mc["cadera"], mc["guinada"], mc["femur"], mc["tobillo"]["tobillo"]
    to = mc["torso"]
    _, mot, _ = PZ.construir()
    zt = tb["eje"][1]
    J = {
        "hip_pitch": ([0.0, pv["cadera_cabeceo_der"]["cara_carcasa"][1], pv["cadera_cabeceo_der"]["cara_carcasa"][2]], "C"),
        "hip_roll": (ca["cadera_balanceo_der"]["cara_carcasa"], "C"),
        "hip_yaw": (gu["cadera_guinada_der"]["cara_carcasa"], "B"),
        "knee": (fe["rodilla_der"]["cara_carcasa"], "C"),
        "ankle_pitch": ([0.0, tb["eje"][0], zt], "tob_p"),
        "ankle_roll": ([0.0, tb["eje"][0], tb["z_pivote"]], "tob_r"),
        "shoulder_pitch": (to["hombro_cabeceo_der"]["cara_carcasa"], "B_brazo"),
        "shoulder_roll": (mot[0][1], "B_brazo"),
        "shoulder_yaw": (mot[1][1], "A"),
        "elbow": (mot[2][1], "B_brazo"),
        "wrist_roll": (mot[3][1], "A"),
        "wrist_pitch": (mot[4][1], "A"),
        "wrist_yaw": (mot[5][1], "A"),
    }
    CENTRO = {
        "waist_roll": ([0.0, 0.0, 0.0], "B"),
        "waist_yaw": (to["cintura_guinada"]["cara_carcasa"], "B"),
        "neck_yaw": (to["cuello_guinada"]["cara_carcasa"], "A"),
        "neck_pitch": (to["cuello_cabeceo"]["cara_carcasa"], "A"),
    }
    return J, CENTRO


# arbre : (corps, articulation, parent)
PIERNA = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
BRAZO = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
CUERPO_DE = {"hip_pitch": "hip_pitch_link", "hip_roll": "hip_roll_link", "hip_yaw": "hip_yaw_link", "knee": "knee_link",
             "ankle_pitch": "ankle_pitch_link", "ankle_roll": "ankle_roll_link", "shoulder_pitch": "shoulder_pitch_link",
             "shoulder_roll": "shoulder_roll_link", "shoulder_yaw": "shoulder_yaw_link", "elbow": "elbow_link",
             "wrist_roll": "wrist_roll_link", "wrist_pitch": "wrist_pitch_link", "wrist_yaw": "wrist_yaw_link"}


def cuerpo_de_pieza(e, g, m, i_motor_brazo):
    """Corps (sans côté) et côté de chaque élément de l'assemblage."""
    lado = "left" if "(izq)" in e or (m.centroid[1] > 1.0 and not e.startswith(("pelvis", "caja", "brida de cintura", "cuello", "cabeza",
                                                                                 "cámara", "motor cintura", "motor cuello")))\
        else "right"
    b = e.replace(" (izq)", "")
    c = m.centroid * np.array([1, -1 if lado == "left" else 1, 1])        # au côté droit
    if b in ("pelvis",):
        return "pelvis", None
    if b in ("brida de cintura", "motor cintura_balanceo", "motor cintura_guinada"):
        return "waist_roll_link", None
    if b in ("caja torácica", "motor hombro_cabeceo_der", "motor hombro_cabeceo_izq", "motor cuello_guinada"):
        return "torso_link", None
    if b in ("cuello", "motor cuello_cabeceo"):
        return "neck_yaw_link", None
    if b in ("cabeza",) or b.startswith("cámara"):
        return "head_link", None
    tabla = {"cabeceo→balanceo": "hip_pitch_link", "balanceo→guiñada": "hip_roll_link", "fémur": "hip_yaw_link", "tibia": "knee_link",
             "manivela sup": "knee_link", "manivela inf": "knee_link", "biela": "knee_link", "cardán": "ankle_pitch_link", "pie": "ankle_roll_link",
             "brazo hombro_cab_bal": "shoulder_pitch_link", "brazo hombro_bal_gui": "shoulder_roll_link", "brazo codo": "shoulder_yaw_link",
             "brazo antebrazo": "elbow_link", "brazo muneca_rot_cab": "wrist_roll_link", "brazo muneca_cab_gui": "wrist_pitch_link",
             "brazo muneca": "wrist_yaw_link"}
    if b in tabla:
        return tabla[b], lado
    if b == "pasador":
        if c[2] > -950:
            return "knee_link", lado
        return ("ankle_pitch_link" if abs(c[0]) < 20 else "ankle_roll_link"), lado
    if b == "motor":           # moteurs de jambe : le corps qui porte leur boîtier
        z = c[2]
        if abs(z + 158) < 15 and abs(c[1]) < 80:
            return "pelvis", None
        if abs(z + 213) < 15:
            return "hip_pitch_link", lado
        if abs(z + 336) < 15:
            return "hip_roll_link", lado
        if abs(z + 597) < 15:
            return "hip_yaw_link", lado
        return "knee_link", lado                                           # les deux GIM de la cheville, sur le tibia
    if b == "motor brazo":     # dans l'ordre de p1_brazo : roulis, lacet, coude, rotation, tangage et lacet du poignet
        return ["shoulder_pitch_link", "shoulder_roll_link", "shoulder_yaw_link", "elbow_link", "wrist_roll_link", "wrist_pitch_link"][i_motor_brazo], lado
    raise ValueError(f"sin cuerpo: {e}")


def tipo_motor(m):
    return "C" if m.extents.max() > 160 else ("B" if m.extents.max() > 90 else "A")


def inercia_malla(m, masa):
    """Inertie (kg·m²) par rapport à son centre de masse, avec la masse répartie uniformément dans le maillage (mm → m)."""
    mm = m.copy()
    if mm.volume < 0:
        mm.invert()
    I = np.asarray(mm.moment_inertia) * (masa / mm.volume) * 1e-6   # moment_inertia avec densité 1 en mm⁵ → × masse/vol (kg/mm³) → kg·mm² → kg·m²
    return mm.center_mass * 1e-3, I


def componer(items):
    M = sum(m for m, c, I in items)
    com = sum(m * c for m, c, I in items) / M
    It = np.zeros((3, 3))
    for m, c, I in items:
        d = c - com
        It += I + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return M, com, It


TOB = json.loads((AQUI / "tobillo_p1.json").read_text()) if (AQUI / "tobillo_p1.json").exists() else None
LIM = json.loads((AQUI / "limites_p1.json").read_text()) if (AQUI / "limites_p1.json").exists() else {}


def main():
    pz, mc = P.construir()
    frames.mc = mc
    J, CENTRO = frames()
    ejes = primo_ejes()
    filas_masa = CP.masas(pz)                                          # mêmes masses que le calcul
    # ---- regrouper
    grupos = {}
    contador = {"right": 0, "left": 0}
    for (m, c, e, g), f in zip(pz, filas_masa):
        i_mb = None
        if e.replace(" (izq)", "") == "motor brazo":
            lado = "left" if "(izq)" in e else "right"
            i_mb = contador[lado]
            contador[lado] += 1
        cu, lado = cuerpo_de_pieza(e, g, m, i_mb)
        nombre = cu if lado is None else f"{lado}_{cu}"
        if g == "motor":
            masa = f["masa"]
        else:
            masa = f["masa"]
        cm, I = inercia_malla(m, masa)
        grupos.setdefault(nombre, []).append(dict(malla=m, masa=masa, com=cm, I=I, etiqueta=e, grupo=g,
                                                   tipo=(f"motor {tipo_motor(m)}" if g == "motor" else f["tipo"])))
    # extras (ponctuels), aux positions de calculo_p1
    for k, (mm, pos) in CP.EXTRA.items():
        if pos is None:            # pinces : sur la bride de chaque poignet, 30 mm devant (calculo_p1)
            for lado in ("right", "left"):
                w = [it["malla"] for it in grupos[f"{lado}_wrist_yaw_link"]][0]
                grupos[f"{lado}_wrist_yaw_link"].append(dict(malla=None, masa=mm / 2, com=(w.bounds.mean(0) + [30.0, 0, 0]) * 1e-3,
                                                             I=np.zeros((3, 3)), etiqueta=k, grupo="extra", tipo="extra"))
        else:
            dest = "torso_link" if pos[2] > 140 else "pelvis"
            grupos[dest].append(dict(malla=None, masa=mm, com=np.array(pos) * 1e-3, I=np.zeros((3, 3)), etiqueta=k, grupo="extra", tipo="extra"))

    # ---- articulations : (nom MJCF, corps, parent, point en m, axe, lo, hi, classe)
    arts = []

    def add(nombre, cuerpo, padre, punto_mm, clase):
        e = ejes[nombre]
        lo, hi = (LIM[nombre]["lo"], LIM[nombre]["hi"]) if nombre in LIM else (e["lo"], e["hi"])
        arts.append(dict(nombre=nombre, cuerpo=cuerpo, padre=padre, punto=np.asarray(punto_mm, float) * 1e-3, eje=e["eje"], lo=lo, hi=hi,
                         clase=clase, fuente_lim="barrido de colisiones del P1 (limites_p1.py)" if nombre in LIM else "URDF de Primo"))

    for lado, s in (("right", 1.0), ("left", -1.0)):
        padre = "pelvis"
        for j in PIERNA:
            p, cl = J[j]
            p = np.array(p, float) * [1, s, 1]
            add(f"{lado}_{j}_joint", f"{lado}_{CUERPO_DE[j]}", padre, p, cl)
            padre = f"{lado}_{CUERPO_DE[j]}"
    add("waist_roll_joint", "waist_roll_link", "pelvis", CENTRO["waist_roll"][0], "B")
    add("waist_yaw_joint", "torso_link", "waist_roll_link", CENTRO["waist_yaw"][0], "B")
    add("neck_yaw_joint", "neck_yaw_link", "torso_link", CENTRO["neck_yaw"][0], "A")
    add("neck_pitch_joint", "head_link", "neck_yaw_link", CENTRO["neck_pitch"][0], "A")
    for lado, s in (("right", 1.0), ("left", -1.0)):
        padre = "torso_link"
        for j in BRAZO:
            p, cl = J[j]
            p = np.array(p, float) * [1, s, 1]
            add(f"{lado}_{j}_joint", f"{lado}_{CUERPO_DE[j]}", padre, p, cl)
            padre = f"{lado}_{CUERPO_DE[j]}"
    assert len(arts) == 30, len(arts)
    por_cuerpo = {a["cuerpo"]: a for a in arts}
    assert set(grupos) == set(por_cuerpo) | {"pelvis"}, (set(grupos) ^ (set(por_cuerpo) | {"pelvis"}))

    # ---- origine de chaque corps (m, monde) : le point de son articulation; le bassin, sur l'axe de la taille
    origen = {"pelvis": np.zeros(3)}
    for a in arts:
        origen[a["cuerpo"]] = a["punto"]

    MALLAS.mkdir(exist_ok=True)
    for f in MALLAS.glob("*.stl"):
        f.unlink()
    resumen = {}
    xml_cuerpo = {}
    for cu, items in grupos.items():
        M, com, I = componer([(it["masa"], it["com"], it["I"]) for it in items])
        o = origen[cu]
        geoms = []
        for k, it in enumerate(items):
            if it["malla"] is None:
                continue
            mm = it["malla"].copy()
            if mm.volume < 0:
                mm.invert()
            mm.apply_scale(1e-3)
            mm.apply_translation(-o)
            nombre = f"{cu}_{k:02d}"
            mm.export(MALLAS / f"{nombre}.stl")
            geoms.append((nombre, it))
        ev, evec = np.linalg.eigh(I)
        resumen[cu] = dict(masa_kg=round(M, 4), com_m=np.round(com, 4).tolist(), inercia_principal_kgm2=np.round(ev, 5).tolist(),
                           contenido=[f"{it['etiqueta']} ({it['tipo']}, {it['masa']:.3f} kg)" for it in items])
        xml_cuerpo[cu] = dict(M=M, com=com - o, I=I, geoms=geoms)

    # ---- XML
    def f3(v):
        return " ".join(f"{x:.6g}" for x in v)

    mj = ET.Element("mujoco", model="BX7-170-P1")
    ET.SubElement(mj, "compiler", angle="radian", meshdir="meshes", autolimits="true")
    ET.SubElement(mj, "option", timestep="0.00025", integrator="implicitfast")   # celui de la maison : le QP tourne à 100 Hz avec frame_skip 40
    vis = ET.SubElement(mj, "visual")
    ET.SubElement(vis, "global", offwidth="1600", offheight="1200")
    dfl = ET.SubElement(mj, "default")
    ET.SubElement(dfl, "joint", damping="0.1")
    ET.SubElement(dfl, "geom", contype="2", conaffinity="2", condim="3", friction="0.9 0.005 0.0001", rgba="0.75 0.72 0.7 1")
    asset = ET.SubElement(mj, "asset")
    ET.SubElement(asset, "texture", name="cuadros", type="2d", builtin="checker", rgb1="0.3 0.3 0.32", rgb2="0.4 0.4 0.42", width="512",
                  height="512")
    ET.SubElement(asset, "material", name="suelo", texture="cuadros", texrepeat="8 8")
    for cu, d in xml_cuerpo.items():
        for nombre, it in d["geoms"]:
            ET.SubElement(asset, "mesh", name=nombre, file=f"{nombre}.stl")
    wb = ET.SubElement(mj, "worldbody")
    ET.SubElement(wb, "light", pos="0 0 4", dir="0 0 -1", directional="true")
    ET.SubElement(wb, "geom", name="suelo", type="plane", size="0 0 0.05", material="suelo", contype="1", conaffinity="1")
    z_suela = mc["tobillo"]["tobillo"]["suela_z"] * 1e-3
    nodos = {}

    def cuerpo_xml(padre_el, cu, pos):
        d = xml_cuerpo[cu]
        b = ET.SubElement(padre_el, "body", name=cu, pos=f3(pos))
        I = d["I"]
        ET.SubElement(b, "inertial", pos=f3(d["com"]), mass=f"{d['M']:.6g}",
                      fullinertia=f3([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]))
        for nombre, it in d["geoms"]:
            col = "0.85 0.35 0.1 1" if it["grupo"] == "motor" else ("0.6 0.6 0.62 1" if it["grupo"] == "compra" else "0.78 0.74 0.7 1")
            at = dict(name=nombre, type="mesh", mesh=nombre, rgba=col, mass="0")
            if cu.endswith("ankle_roll_link") and it["etiqueta"].startswith("pie"):
                at.update(contype="1", conaffinity="1")       # la semelle touche le sol (et le reste du robot)
                at["conaffinity"] = "3"
            ET.SubElement(b, "geom", **at)
        nodos[cu] = b
        return b

    pel = cuerpo_xml(wb, "pelvis", [0, 0, -z_suela + 0.002])
    ET.SubElement(pel, "freejoint", name="root")
    ET.SubElement(pel, "site", name="imu", pos="0 0 0")
    for a in arts:
        pos = a["punto"] - origen[a["padre"]]
        b = cuerpo_xml(nodos[a["padre"]], a["cuerpo"], pos)
        arm = ARMADURA["tobillo"] if a["clase"].startswith("tob") else ARMADURA[a["clase"]]
        ET.SubElement(b, "joint", name=a["nombre"], pos="0 0 0", axis=f3(a["eje"]), range=f"{a['lo']} {a['hi']}", armature=f"{arm}")
    # actionneurs
    act = ET.SubElement(mj, "actuator")
    tabla_act = {}
    for a in arts:
        cl = a["clase"]
        if cl == "tob_p":       # capacité du losange du P1 au neutre (tobillo_p1.py) : tangage 1:1 avec les manivelles
            pico, cont, rpm, n, mot = TOB["capacidad_neutro_pico"]["cabeceo"], TOB["capacidad_neutro_continuo"]["cabeceo"], \
                MOTOR["B"]["rpm_vacio"] / abs(TOB["jacobiano_neutro"][0][0]), 2, "2 × GIM8108-48 (rombo, cabeceo)"
        elif cl == "tob_r":     # roulis : levier de 1,44:1 (plus de couple, moins de vitesse)
            pico, cont, rpm, n, mot = TOB["capacidad_neutro_pico"]["balanceo"], TOB["capacidad_neutro_continuo"]["balanceo"], \
                MOTOR["B"]["rpm_vacio"] / abs(TOB["jacobiano_neutro"][0][1]), 2, "2 × GIM8108-48 (rombo, balanceo)"
        else:
            t = "B" if cl == "B_brazo" else cl
            pico, cont, rpm, n, mot = MOTOR[t]["pico"], MOTOR[t]["cont"], MOTOR[t]["rpm_vacio"], 1, MOTOR[t]["id"]
        ET.SubElement(act, "motor", name=a["nombre"].replace("_joint", ""), joint=a["nombre"], ctrlrange=f"{-pico:.4g} {pico:.4g}")
        nodos_j = [j for j in nodos[a["cuerpo"]].findall("joint") if j.get("name") == a["nombre"]][0]
        nodos_j.set("actuatorfrcrange", f"{-pico:.4g} {pico:.4g}")
        tabla_act[a["nombre"]] = dict(motor=mot, pico_Nm=round(pico, 2), cont_Nm=round(cont, 2), vel_vacio_rad_s=round(rpm * 2 * np.pi / 60, 3),
                                      armadura_kgm2=ARMADURA["tobillo"] if cl.startswith("tob") else ARMADURA[cl],
                                      limite_rad=[round(a["lo"], 3), round(a["hi"], 3)], fuente_limite=a["fuente_lim"])
    # capteurs
    sen = ET.SubElement(mj, "sensor")
    ET.SubElement(sen, "framequat", name="pelvis_quat", objtype="site", objname="imu")
    ET.SubElement(sen, "gyro", name="pelvis_gyro", site="imu")
    ET.SubElement(sen, "accelerometer", name="pelvis_acc", site="imu")
    texto = ET.tostring(mj, encoding="unicode")
    (AQUI / "p1.xml").write_text(texto)

    # ---- exclusions : paires qui se touchent déjà en posture zéro
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(AQUI / "p1.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    pares = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if 0 in (b1, b2):
            continue
        pares.add(tuple(sorted((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2)))))
    cont = ET.SubElement(mj, "contact")
    for b1, b2 in sorted(pares):
        ET.SubElement(cont, "exclude", body1=b1, body2=b2)
    ET.indent(mj)
    (AQUI / "p1.xml").write_text(ET.tostring(mj, encoding="unicode"))
    m = mujoco.MjModel.from_xml_path(str(AQUI / "p1.xml"))
    masa = float(np.sum(m.body_mass))
    (AQUI / "p1_actuadores.json").write_text(json.dumps(tabla_act, indent=1, ensure_ascii=False))
    (AQUI / "p1_cuerpos.json").write_text(json.dumps(dict(masa_total_kg=round(masa, 3), n_gdl=int(m.nu), excluidos_en_reposo=sorted(pares),
                                                          cuerpos=resumen), indent=1, ensure_ascii=False))
    casa(mj)
    print(f"p1.xml: {m.nbody - 1} cuerpos, {m.njnt - 1} articulaciones + base libre, {m.nu} actuadores, {m.ngeom} geoms, masa {masa:.2f} kg")
    print(f"pares excluidos (se tocan en reposo): {len(pares)}")


# ------------------------------------------------------------------------------------------------ variante avec la convention maison
# Le QP maison cherche les articulations par leur nom (cadera_pitch_der, rodilla_pitch_izq…),
# les pieds par les corps tobillo_der / tobillo_izq, et suppose les axes du Mk2 : tous positifs (+y tangage, +x roulis, +z lacet), avec
# la flexion de hanche négative et celle du genou positive. p1_casa.xml est le MÊME modèle avec ces noms et ces sens : là où l'axe de
# Primo est négatif, on inverse l'axe et la plage (q_casa = −q_primo). Physique identique.
CASA = {"hip_pitch": "cadera_pitch", "hip_roll": "cadera_roll", "hip_yaw": "cadera_yaw", "knee": "rodilla_pitch", "ankle_pitch": "tobillo_pitch",
        "ankle_roll": "tobillo_roll", "shoulder_pitch": "hombro_pitch", "shoulder_roll": "hombro_roll", "shoulder_yaw": "hombro_yaw",
        "elbow": "codo_pitch", "wrist_roll": "muneca_roll", "wrist_pitch": "muneca_pitch", "wrist_yaw": "muneca_yaw"}
CENTRO_CASA = {"waist_roll_joint": "cintura_roll", "waist_yaw_joint": "cintura_yaw", "neck_yaw_joint": "cuello_yaw", "neck_pitch_joint": "cuello_pitch"}


# corps avec les noms du Mk2 là où la maison les cherche (QP : pelvis, tobillo_*; randomisation du RL : cintura, pierna_*, rodilla_*,
# tobillo_*, brazo_*, codo_*, muneca_*); le reste, avec un nom du même style
CUERPO_CASA = {"torso_link": "cintura", "waist_roll_link": "eslabon_cintura_r", "neck_yaw_link": "cuello", "head_link": "cabeza",
               "hip_pitch_link": "eslabon_cadera_pitch", "hip_roll_link": "eslabon_cadera_roll", "hip_yaw_link": "pierna", "knee_link": "rodilla",
               "ankle_pitch_link": "eslabon_cruceta", "ankle_roll_link": "tobillo", "shoulder_pitch_link": "eslabon_hombro_p",
               "shoulder_roll_link": "eslabon_hombro_r", "shoulder_yaw_link": "brazo", "elbow_link": "codo", "wrist_roll_link": "eslabon_muneca_r",
               "wrist_pitch_link": "eslabon_muneca_p", "wrist_yaw_link": "muneca"}


def cuerpo_casa(n):
    if n in CUERPO_CASA:
        return CUERPO_CASA[n]
    for lado, s in (("right_", "der"), ("left_", "izq")):
        if n.startswith(lado) and n[len(lado):] in CUERPO_CASA:
            return f"{CUERPO_CASA[n[len(lado):]]}_{s}"
    return n


def nombre_casa(n):
    if n in CENTRO_CASA:
        return CENTRO_CASA[n]
    lado, resto = n.split("_", 1)
    base = resto.replace("_joint", "")
    return f"{CASA[base]}_{'der' if lado == 'right' else 'izq'}"


def casa(mj):
    import copy
    x = copy.deepcopy(mj)
    signo = {}
    for j in x.iter("joint"):
        n = j.get("name")
        if n is None:          # le <joint> de <default>
            continue
        nc = nombre_casa(n)
        eje = np.array([float(v) for v in j.get("axis").split()])
        s = 1.0 if eje.sum() > 0 else -1.0
        signo[n] = (nc, s)
        j.set("name", nc)
        j.set("axis", " ".join(f"{abs(v):.6g}" for v in eje))
        if s < 0:
            lo, hi = [float(v) for v in j.get("range").split()]
            j.set("range", f"{-hi} {lo * -1}")
    for a in x.iter("motor"):
        a.set("joint", signo[a.get("joint")][0])
        a.set("name", a.get("joint"))
    for b in x.iter("body"):
        b.set("name", cuerpo_casa(b.get("name")))
    for e in x.iter("exclude"):
        for k in ("body1", "body2"):
            e.set(k, cuerpo_casa(e.get(k)))
    ET.indent(x)
    (AQUI / "p1_casa.xml").write_text(ET.tostring(x, encoding="unicode"))
    (AQUI / "p1_casa_nombres.json").write_text(json.dumps({n: dict(casa=nc, signo=s) for n, (nc, s) in signo.items()}, indent=1))


if __name__ == "__main__":
    main()
