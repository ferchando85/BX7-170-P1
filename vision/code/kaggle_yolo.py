"""Entraînement de YOLO sur la T4 de Kaggle par API (comme `herramientas/21-rl-mjlab/kaggle_run.py`, dont il réutilise l'identifiant,
l'attente du jeu de données à l'état « ready » et le sceau; règle E-P1-9).

Le jeton vit seulement dans ~/.kaggle/ de la machine de l'équipe (étapes à faire une seule fois).

  python kaggle_yolo.py comprobar
  python kaggle_yolo.py todo --rapido                  # D'ABORD : session courte (200 images, 2 époques) pour tester toute la chaîne (règle 80)
  python kaggle_yolo.py todo --imagenes 5000 --epocas 80    # le vrai (H1); ~1 h de jeu de données + entraînement
  python kaggle_yolo.py todo --solo-tensorrt --imagenes 500 --pesos-extra <yolo11n>.pt --timeout-h 2
                                                       # sans entraîner : FP16 avec lot de 1 et de 4 (quatre vues en une passe)
  python kaggle_yolo.py todo --modelo yolo26n.pt --tensorrt --pesos-extra <yolo11n de 80 époques>.pt --timeout-h 11
                                                       # YOLO26 contre YOLO11, et les deux sous TensorRT FP32 / FP16 / INT8
Récupère dans resultados/kaggle/<date>/ : resumen.json, entrega/<nom>.pt et .onnx, h1_*.json. Sans accélérateurs payants.
"""
import argparse
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(RAIZ / "herramientas" / "21-rl-mjlab"))
import kaggle_run as KR  # noqa: E402

RES = AQUI / "resultados" / "kaggle"
DS, KER = "bx7-vision-piezas-codigo", "bx7-vision-piezas-yolo"


def empaquetar(a):
    u = KR.usuario(a.usuario)
    carpeta = RES / "dataset"
    shutil.rmtree(carpeta, ignore_errors=True)
    carpeta.mkdir(parents=True)
    n = 0
    with zipfile.ZipFile(carpeta / "p22_codigo.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in AQUI.rglob("*"):
            rel = f.relative_to(AQUI).parts
            if not f.is_file() or rel[0] in ("resultados", "kaggle", "servicio", "pruebas") or "__pycache__" in rel:
                continue
            if rel[0] == "cache" and f.name != "posturas_marcha.npz":
                continue
            z.write(f, f.relative_to(RAIZ))
            n += 1
        z.write(AQUI / "kaggle" / "kernel_yolo.py", (AQUI / "kaggle" / "kernel_yolo.py").relative_to(RAIZ))
        for pe in a.pesos_extra:                  # poids déjà entraînés que le noyau mesure aussi sous TensorRT
            pe = Path(pe).resolve()
            z.write(pe, (AQUI / "cache" / "modelos" / pe.name).relative_to(RAIZ))
            n += 1
        p1 = RAIZ / "modelos" / "08-BX7-170-P1" / "sim"
        for f in [p1 / "p1_casa.xml"] + sorted((p1 / "meshes").glob("*")):
            z.write(f, f.relative_to(RAIZ))
            n += 1
    import mujoco
    import ultralytics
    nombre = a.nombre or f"{Path(a.modelo).stem}_{a.imgsz}_{time.strftime('%Y%m%d_%H%M')}"
    cfg = dict(imagenes=a.imagenes, por_almacen=25, semilla0=a.semilla0, epocas=a.epocas, imgsz=a.imgsz, lote=a.lote, modelo=a.modelo,
               nombre=nombre, tensorrt=a.tensorrt, solo_tensorrt=a.solo_tensorrt, pesos_extra=[Path(p).name for p in a.pesos_extra],
               mujoco=mujoco.__version__, ultralytics=ultralytics.__version__, version_repo=KR.version_repo(),
               fecha=time.strftime("%Y-%m-%d %H:%M"), sello=f"{time.time():.3f}")
    (carpeta / "config.json").write_text(json.dumps(cfg, indent=1))
    (carpeta / "dataset-metadata.json").write_text(json.dumps(dict(title="bx7 vision piezas codigo", id=f"{u}/{DS}",
                                                                   licenses=[{"name": "other"}]), indent=1))
    print(f"zip: {n} ficheros, {(carpeta / 'p22_codigo.zip').stat().st_size / 1e6:.1f} MB")
    existe = KR.run(["datasets", "list", "--mine", "--search", DS, "--csv"], capture=True, check=False).stdout
    if DS in existe:
        KR.run(["datasets", "version", "-p", str(carpeta), "-m", f"{cfg['fecha']} repo {cfg['version_repo']}", "-r", "skip", "-d"])
    else:
        KR.run(["datasets", "create", "-p", str(carpeta), "-r", "skip"])
    KR.esperar_dataset(f"{u}/{DS}")
    return cfg


def lanzar(a):
    u = KR.usuario(a.usuario)
    carpeta = RES / "kernel"
    shutil.rmtree(carpeta, ignore_errors=True)
    carpeta.mkdir(parents=True)
    k = carpeta / "kernel_yolo.py"
    shutil.copy(AQUI / "kaggle" / "kernel_yolo.py", k)
    sello = json.loads((RES / "dataset" / "config.json").read_text())["sello"]
    k.write_text(k.read_text().replace("SELLO_ESPERADO = None", f'SELLO_ESPERADO = "{sello}"', 1))
    meta = dict(id=f"{u}/{KER}", title="bx7 vision piezas yolo", code_file="kernel_yolo.py", language="python", kernel_type="script",
                is_private="true", enable_gpu="true", enable_internet="true", machine_shape="NvidiaTeslaT4",
                dataset_sources=[f"{u}/{DS}"], competition_sources=[], kernel_sources=[], model_sources=[])
    (carpeta / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    r = KR.run(["kernels", "push", "-p", str(carpeta), "-t", str(int(a.timeout_h * 3600)), "--accelerator", "NvidiaTeslaT4"], capture=True)
    salida = (r.stdout or "") + (r.stderr or "")
    print(salida.strip()[-400:])
    if "error" in salida.lower():                      # la CLI renvoie 0 même si le push échoue (journal 80)
        raise SystemExit(f"el push del kernel falló: {salida.strip()[-300:]}")
    (RES / "ultimo_lanzamiento.txt").write_text(str(time.time()))


def estado(a):
    u = KR.usuario(a.usuario)
    t0, lanzado = time.time(), float((RES / "ultimo_lanzamiento.txt").read_text())
    en_marcha, ultimo = False, None
    while time.time() - t0 < a.espera_h * 3600:
        r = KR.run(["kernels", "status", f"{u}/{KER}"], capture=True, check=False)
        s = (r.stdout + r.stderr).strip()
        if s != ultimo:
            print(time.strftime("%H:%M:%S"), s, flush=True)
            ultimo = s
        low = s.lower()
        if any(x in low for x in ("complete", "error", "cancel", "failed")) and (en_marcha or time.time() - lanzado > 900):
            return s
        en_marcha |= any(x in low for x in ("queued", "running"))
        time.sleep(120)
    raise SystemExit("se agotó la espera y el kernel sigue corriendo")


def recoger(a):
    u = KR.usuario(a.usuario)
    dest = RES / time.strftime("%Y-%m-%d_%H%M")
    dest.mkdir(parents=True, exist_ok=True)
    KR.run(["kernels", "output", f"{u}/{KER}", "-p", str(dest), "-o"])
    r = next(dest.rglob("resumen.json"), None)
    print(json.dumps(json.loads(r.read_text()), indent=1, ensure_ascii=False) if r else f"sin resumen.json: mira el log en {dest}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("accion", choices=["comprobar", "empaquetar", "lanzar", "estado", "recoger", "todo"])
    p.add_argument("--usuario")
    p.add_argument("--imagenes", type=int, default=5000)
    p.add_argument("--epocas", type=int, default=80)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--lote", type=int, default=16)
    p.add_argument("--modelo", default="yolo11n.pt")
    p.add_argument("--semilla0", type=int, default=1000)
    p.add_argument("--nombre")
    p.add_argument("--tensorrt", action="store_true", help="à la fin, tensorrt_bench.py (FP32/FP16/INT8) sur la T4")
    p.add_argument("--pesos-extra", nargs="*", default=[], help=".pt déjà entraînés, mesurés aussi sous TensorRT")
    p.add_argument("--solo-tensorrt", action="store_true", help="sans entraîner : FP16 lot de 1 et de 4 de --pesos-extra (jeu de données de --imagenes pour val)")
    p.add_argument("--rapido", action="store_true", help="200 images et 2 époques : essai de toute la chaîne")
    p.add_argument("--timeout-h", type=float, default=6.0)
    p.add_argument("--espera-h", type=float, default=7.0)
    a = p.parse_args()
    if a.rapido:
        a.imagenes, a.epocas, a.timeout_h = 200, 2, 1.0
        a.nombre = a.nombre or "prueba_rapida"
    RES.mkdir(parents=True, exist_ok=True)
    if a.accion == "comprobar":
        KR.comprobar(a)
    elif a.accion == "empaquetar":
        empaquetar(a)
    elif a.accion == "lanzar":
        lanzar(a)
    elif a.accion == "estado":
        estado(a)
    elif a.accion == "recoger":
        recoger(a)
    else:
        KR.comprobar(a)
        empaquetar(a)
        lanzar(a)
        estado(a)
        recoger(a)


if __name__ == "__main__":
    main()
