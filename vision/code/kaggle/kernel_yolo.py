"""Noyau Kaggle (de type script) du projet 22 : génère le jeu de données synthétique SUR Kaggle et entraîne YOLO sur la T4.

Il est téléversé et lancé par `kaggle_yolo.py` sans passer par le site web. Le code arrive sous forme du jeu de données privé
`bx7-vision-piezas-codigo` (p22_codigo.zip + config.json). Générer le jeu de données dans le noyau évite de téléverser ~1 Go d'images :
le code et la semence le reproduisent comme en local.

Étapes : GPU → installer mujoco, ultralytics → rendu sans écran (EGL de NVIDIA; sinon OSMesa) → generar_dataset.py → entrenar.py sur la
GPU → evaluar.py (H1) → export ONNX → resumen.json et entrega/ (best.pt, best.onnx, resultados/*.json). Avec « tensorrt » dans
config.json, en plus : tensorrt_bench.py (FP32, FP16, INT8 calibré) sur le nouveau modèle et ceux de « pesos_extra ».
"""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

SELLO_ESPERADO = None   # écrit par kaggle_yolo.lanzar (règle E-P1-9 : le noyau vérifie qu'il monte le paquet qui vient d'être téléversé)
T0 = time.time()
W = Path("/kaggle/working")
OUT = W / "P22"
OUT.mkdir(parents=True, exist_ok=True)
RES = {"inicio": time.strftime("%Y-%m-%d %H:%M:%S"), "estado": "arrancando"}


def resumen(**kv):
    RES.update(kv)
    RES["segundos"] = round(time.time() - T0)
    (OUT / "resumen.json").write_text(json.dumps(RES, indent=1, ensure_ascii=False))


def sh(cmd, env=None):
    print("+", cmd, flush=True)
    return subprocess.run(cmd, shell=True, text=True, env=env).returncode


try:
    q = subprocess.run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader", shell=True, capture_output=True,
                       text=True).stdout.strip()
    print("GPU:", q, flush=True)
    assert q, "sin GPU: el kernel se lanzó sin acelerador"
    resumen(gpu=q)
    # Kaggle peut DÉCOMPRESSER le zip en traitant le jeu de données et change l'endroit où il le monte (leçon du projet 21, 05-11) : on cherche le zip
    # et, s'il n'y est pas, l'arborescence déjà décompressée; config.json est cherché à part, par son « sceau »
    ENT = Path("/kaggle/input")
    cfgs = [c for c in ENT.rglob("config.json") if '"sello"' in c.read_text(errors="ignore")]
    src = next(ENT.rglob("p22_codigo.zip"), None)
    arbol = next(ENT.rglob("herramientas/22-vision-piezas-yolo/generar_dataset.py"), None)
    assert cfgs and (src or arbol), f"no está el código en /kaggle/input: {[str(p) for p in ENT.rglob('*')][:40]}"
    cfg = json.loads(cfgs[0].read_text())
    if SELLO_ESPERADO and cfg.get("sello") != SELLO_ESPERADO:
        raise SystemExit(f"el dataset montado no es el recién subido (sello {cfg.get('sello')} ≠ {SELLO_ESPERADO}): Kaggle aún no lo procesó")
    resumen(config=cfg, estado="instalando")
    R = W / "repo"
    if src:
        zipfile.ZipFile(src).extractall(R)
    else:                                             # /kaggle/input est en lecture seule et piezas.py écrit dans cache/ : on copie
        shutil.copytree(arbol.parents[2], R, dirs_exist_ok=True)
    sh(f"{sys.executable} -m pip install -q mujoco=={cfg['mujoco']} ultralytics=={cfg['ultralytics']} manifold3d trimesh shapely onnx onnxslim")
    P = R / "herramientas" / "22-vision-piezas-yolo"
    env = dict(os.environ, MUJOCO_GL="egl")
    ok = sh(f"cd {P} && {sys.executable} -c \"import mujoco; r=mujoco.Renderer(mujoco.MjModel.from_xml_string('<mujoco/>')); print('egl ok')\"",
            env=env) == 0
    if not ok:
        sh("apt-get -qq update && apt-get -qq install -y libosmesa6 > /dev/null")
        env["MUJOCO_GL"] = "osmesa"
    resumen(render=env["MUJOCO_GL"], estado="generando dataset")
    t = time.time()
    assert sh(f"cd {P} && {sys.executable} piezas.py && {sys.executable} generar_dataset.py --n {cfg['imagenes']} "
              f"--por-almacen {cfg['por_almacen']} --semilla0 {cfg['semilla0']} --procesos 4", env=env) == 0, "generar_dataset falló"
    resumen(dataset=json.loads((P / "cache" / "dataset" / "resumen.json").read_text()), s_dataset=round(time.time() - t),
            estado="entrenando")
    if cfg.get("solo_tensorrt"):                      # sans entraîner : seulement FP16 avec lot de 1 et de 4 des poids venus dans le zip
        resumen(estado="tensorrt (lotes)")
        extra = " ".join(str(P / "cache" / "modelos" / n) for n in cfg.get("pesos_extra", []))
        assert sh(f"cd {P} && {sys.executable} tensorrt_bench.py --pesos {extra} --imgsz {cfg['imgsz']} --solo-fp16 --lotes 1 4",
                  env=env) == 0, "tensorrt_bench falló"
        E = OUT / "entrega"
        E.mkdir(exist_ok=True)
        for f in (P / "resultados").glob("tensorrt_lotes_*.json"):
            shutil.copy(f, E / f.name)
        resumen(estado="terminado", tensorrt_lotes={f.stem: {kk: {c: v.get(c) for c in ("map50_95", "ms", "lote", "error")} for kk, v in
                                                            json.loads(f.read_text())["formatos"].items()}
                                                   for f in sorted((P / "resultados").glob("tensorrt_lotes_*.json"))})
        raise SystemExit(0)
    t = time.time()
    assert sh(f"cd {P} && {sys.executable} entrenar.py --dispositivo 0 --epocas {cfg['epocas']} --imgsz {cfg['imgsz']} "
              f"--lote {cfg['lote']} --modelo {cfg['modelo']} --nombre {cfg['nombre']} --trabajadores 4", env=env) == 0, "entrenar falló"
    resumen(s_entreno=round(time.time() - t), estado="evaluando")
    try:                                              # secondes par époque, tirées de results.csv d'Ultralytics (colonne « time », cumulée)
        filas = (P / "cache" / "entrenos" / cfg["nombre"] / "results.csv").read_text().strip().splitlines()
        col = [c.strip() for c in filas[0].split(",")].index("time")
        resumen(epocas_hechas=len(filas) - 1, s_por_epoca=round(float(filas[-1].split(",")[col]) / (len(filas) - 1), 1))
    except Exception as e:   # noqa: BLE001
        print("sin segundos por época:", repr(e), flush=True)
    pesos = P / "cache" / "modelos" / f"{cfg['nombre']}.pt"
    sh(f"cd {P} && {sys.executable} evaluar.py --pesos {pesos} --hito H1 --dispositivo 0 --imgsz {cfg['imgsz']}", env=env)
    sh(f"cd {P} && {sys.executable} -c \"from ultralytics import YOLO; YOLO('{pesos}').export(format='onnx', imgsz={cfg['imgsz']}, "
       f"dynamic=False, simplify=True)\"", env=env)
    if cfg.get("tensorrt"):                           # FP32 / FP16 / INT8 sur la T4 : le modèle tout juste entraîné et ceux venus dans le zip
        resumen(estado="tensorrt")
        extra = " ".join(str(P / "cache" / "modelos" / n) for n in cfg.get("pesos_extra", []))
        sh(f"cd {P} && {sys.executable} tensorrt_bench.py --pesos {pesos} {extra} --imgsz {cfg['imgsz']}", env=env)
        resumen(tensorrt={f.stem: {k: {c: v.get(c) for c in ("map50", "map50_95", "ms", "error")} for k, v in
                                   json.loads(f.read_text())["formatos"].items()} for f in sorted((P / "resultados").glob("tensorrt_*.json"))})
    E = OUT / "entrega"
    E.mkdir(exist_ok=True)
    for f in [pesos, pesos.with_suffix(".onnx")] + list((P / "resultados").glob("*.json")):
        if f.exists():
            shutil.copy(f, E / f.name)
    shutil.copytree(P / "cache" / "entrenos" / cfg["nombre"], E / "entreno", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.pt"))
    h1 = next(iter(sorted((P / "resultados").glob("h1_*.json"))), None)
    resumen(estado="terminado", h1=json.loads(h1.read_text())["metricas"] if h1 else None)
except BaseException as e:   # noqa: BLE001
    if not (isinstance(e, SystemExit) and not e.code):  # SystemExit(0) = fin normale du mode solo_tensorrt
        resumen(estado="error", error=repr(e)[-800:])
    raise
finally:                     # tout /kaggle/working reste comme sortie du noyau : le dépôt, le jeu de données et les entraînements ne sont pas téléchargés
    shutil.rmtree(W / "repo", ignore_errors=True)
