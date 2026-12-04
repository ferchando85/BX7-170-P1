"""Détecteur sous TensorRT : FP32, FP16 et INT8 calibré, chacun mesuré en précision et en ms par image, par rapport au .pt de PyTorch.

Exige une GPU NVIDIA avec TensorRT (la T4 de Kaggle; lancé par `kaggle/kernel_yolo.py` avec `kaggle_yolo.py todo --tensorrt`). Sur le
Jetson du P1, la mesure sera refaite sur place : un moteur est lié à la GPU et à la version de TensorRT qui l'a construit; celui de la T4
NE fonctionne donc PAS sur l'Orin, et H6 reste À FAIRE jusqu'à la mesure sur le Jetson.

  · Calibration INT8 avec N_CALIB images d'ENTRAÎNEMENT (entrepôts différents de ceux de validation) : calibrer avec celles de validation
    et mesurer dessus serait mesurer avec une fuite.
  · Validation : la partition val habituelle (30 entrepôts jamais vus à l'entraînement), imgsz 1280, lot de 1 (une image de la tête à la
    fois, comme dans la mission).
  · En plus du mAP, on regarde le rappel par classe : ce qui compte en quantifiant, c'est de ne pas perdre les petites pièces (M5,
    écrou, rondelle, 608).

  · Lot (--lotes 1 4) : le moteur FP16 est aussi construit avec un lot de 4 (quatre vues en une passe : deux caméras par côté, ou quatre
    poses de la tête) et mesuré en ms PAR IMAGE; avec --solo-fp16, seul FP16 est mesuré (lot de 1 et ceux demandés), sans FP32 ni INT8.

Utilisation : python tensorrt_bench.py --pesos cache/modelos/a.pt [cache/modelos/b.pt …] [--n-calib 500] [--lotes 1 4] [--solo-fp16]
     → resultados/tensorrt_<poids>.json (avec --solo-fp16 : tensorrt_lotes_<poids>.json)
"""
import argparse
import json
import random
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
N_CALIB = 500   # NVIDIA recommande ≥ 500 images représentatives pour calibrer INT8


def yaml_calibracion(datos, n, semilla=0):
    """data.yaml dont la partition « val » contient n images de train : Ultralytics calibre INT8 avec la partition val du yaml reçu."""
    from ultralytics.utils import YAML
    cfg = YAML.load(datos)
    raiz = Path(cfg.get("path", Path(datos).parent))
    imgs = sorted((raiz / cfg["train"]).glob("*.jpg")) if (raiz / cfg["train"]).is_dir() else []
    random.Random(semilla).shuffle(imgs)
    lista = Path(datos).parent / "calib_int8.txt"
    lista.write_text("\n".join(str(p.resolve()) for p in imgs[:n]) + "\n")
    c = dict(cfg, val=str(lista.resolve()))
    f = Path(datos).parent / "data_calib_int8.yaml"
    YAML.save(f, c)
    return f, min(n, len(imgs))


def medir(modelo, datos, imgsz, lote=1):
    r = modelo.val(data=str(datos), split="val", imgsz=imgsz, batch=lote, device=0, plots=False, verbose=False)
    nombres = r.names
    rec = {nombres[int(c)]: round(float(r.box.r[i]), 4) for i, c in enumerate(r.box.ap_class_index)}
    return dict(map50=round(float(r.box.map50), 4), map50_95=round(float(r.box.map), 4), p=round(float(r.box.mp), 4),
                r=round(float(r.box.mr), 4), recall_por_clase=rec, ms=dict((k, round(v, 2)) for k, v in r.speed.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos", nargs="+", required=True)
    ap.add_argument("--datos", default=str(AQUI / "cache" / "dataset" / "data.yaml"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--n-calib", type=int, default=N_CALIB)
    ap.add_argument("--lotes", type=int, nargs="+", default=[1])
    ap.add_argument("--solo-fp16", action="store_true")
    a = ap.parse_args()
    import torch
    from ultralytics import YOLO
    gpu = torch.cuda.get_device_name(0)
    calib, n_calib = yaml_calibracion(a.datos, a.n_calib)
    for pesos in a.pesos:
        pesos = Path(pesos)
        out = dict(fecha=time.strftime("%Y-%m-%d %H:%M"), pesos=pesos.name, gpu=gpu, imgsz=a.imgsz, lote=1, n_calib_int8=n_calib,
                   calibracion="imágenes de train (almacenes ≠ val)", formatos={})
        try:
            import tensorrt
            out["tensorrt"] = tensorrt.__version__
        except ImportError:
            out["tensorrt"] = None
        out["formatos"]["pytorch_fp32"] = medir(YOLO(str(pesos)), a.datos, a.imgsz)
        trabajos = [] if a.solo_fp16 else [("tensorrt_fp32", {}, 1)]
        trabajos += [(("tensorrt_fp16" if lote == 1 else f"tensorrt_fp16_lote{lote}"), dict(half=True), lote) for lote in a.lotes]
        trabajos += [] if a.solo_fp16 else [("tensorrt_int8", dict(int8=True, data=str(calib)), 1)]
        for etiqueta, kw, lote in trabajos:
            t = time.time()
            try:
                ruta = YOLO(str(pesos)).export(format="engine", imgsz=a.imgsz, batch=lote, device=0, workspace=4, **kw)
                destino = pesos.with_name(f"{pesos.stem}_{etiqueta}.engine")
                Path(ruta).rename(destino)
                fila = medir(YOLO(str(destino), task="detect"), a.datos, a.imgsz, lote)
                fila["lote"] = lote
                fila["s_construir"] = round(time.time() - t, 1)
                fila["mb"] = round(destino.stat().st_size / 1e6, 1)
            except Exception as e:   # noqa: BLE001  (que un formato falle no tira los demás; queda escrito)
                fila = dict(error=repr(e)[-400:])
            out["formatos"][etiqueta] = fila
            print(etiqueta, json.dumps(fila, ensure_ascii=False), flush=True)
        base = out["formatos"]["pytorch_fp32"]["recall_por_clase"]
        for k, f in out["formatos"].items():
            if "recall_por_clase" in f and k != "pytorch_fp32":
                f["caida_recall_vs_pytorch"] = {c: round(f["recall_por_clase"].get(c, 0) - v, 4) for c, v in base.items()}
        dest = AQUI / "resultados" / f"tensorrt_{'lotes_' if a.solo_fp16 else ''}{pesos.stem}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)       # avec --solo-tensorrt, personne n'a créé resultados/ dans le noyau auparavant
        dest.write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print("->", dest, flush=True)


if __name__ == "__main__":
    main()
