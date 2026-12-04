"""
Entrena YOLO-seg en modo (b): todas las clases se juntan en una sola ("defecto")
con single_cls=True. Las etiquetas originales (desvio_de_mango, mal_prensado)
se conservan en los archivos para poder contar instancias por tipo en el reporte.

Uso:
  # corrida base
  python entrenar.py --data datos_split/data.yaml --nombre exp1_base
  # corrida con aumentación reforzada (sobremuestreo de defectos x3, copy_paste 0.5, mixup 0.1)
  python entrenar.py --data datos_split/data.yaml --nombre exp2_aug --sobremuestreo 3 --copy_paste 0.5 --mixup 0.1

Aumentaciones extra: si está instalado `albumentations`, Ultralytics aplica además
Blur, MedianBlur, ToGray y CLAHE con baja probabilidad (se ve en el log al arrancar).
"""
import argparse
import os

import torch
import yaml
from ultralytics import YOLO

from termico import GuardiaTermica


def sobremuestrear(data_yaml, factor):
    """Crea una lista de train donde cada foto con defecto aparece `factor` veces.
    Solo toca train: val y test quedan iguales, así que no hay fuga de datos."""
    cfg = yaml.safe_load(open(data_yaml, encoding="utf-8"))
    raiz = cfg.get("path") or os.path.dirname(os.path.abspath(data_yaml))
    dir_img = os.path.join(raiz, cfg["train"])
    dir_lbl = dir_img.replace("images", "labels")
    lista, n_def, n_ok = [], 0, 0
    for nombre in sorted(os.listdir(dir_img)):
        img = os.path.join(dir_img, nombre).replace("\\", "/")
        lbl = os.path.join(dir_lbl, os.path.splitext(nombre)[0] + ".txt")
        tiene = os.path.exists(lbl) and any(l.strip() for l in open(lbl))
        reps = factor if tiene else 1
        lista += [img] * reps
        n_def += tiene
        n_ok += not tiene
    txt = os.path.join(raiz, f"train_x{factor}.txt")
    with open(txt, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lista) + "\n")
    cfg["train"] = os.path.basename(txt)
    nuevo = os.path.join(raiz, f"data_x{factor}.yaml")
    with open(nuevo, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, allow_unicode=True, sort_keys=False)
    print(f"Sobremuestreo x{factor}: {n_def} fotos con defecto -> {n_def * factor}, "
          f"{n_ok} sin defecto. Train efectivo: {len(lista)} imágenes ({nuevo})")
    return nuevo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--modelo", default="yolo11s-seg.pt")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch", type=int, default=4, help="bajar a 2 si se acaba la memoria de la GPU")
    p.add_argument("--nombre", default="exp1")
    p.add_argument("--device", default="0", help="0 = primera GPU, 'cpu' para probar sin GPU")
    p.add_argument("--workers", type=int, default=2, help="pocos en Windows: cada worker carga fotos grandes en RAM")
    p.add_argument("--sobremuestreo", type=int, default=1, help="repetir N veces las fotos con defecto en train")
    p.add_argument("--copy_paste", type=float, default=0.3)
    p.add_argument("--mixup", type=float, default=0.0)
    p.add_argument("--copy_paste_mode", default="flip", choices=["flip", "mixup"],
                   help="flip: copia defectos volteados dentro de la MISMA foto; mixup: pega defectos de OTRA foto (también en fotos OK)")
    p.add_argument("--patience", type=int, default=50, help="0 = sin parada temprana (épocas fijas)")
    p.add_argument("--cache", default="ram", help="'ram' decodifica las fotos una sola vez: menos CPU y menos calor; 'false' para desactivar")
    p.add_argument("--sin_reanudar", action="store_true", help="empezar de cero aunque exista last.pt")
    p.add_argument("--sin_termico", action="store_true", help="desactivar la protección térmica")
    p.add_argument("--gpu_pausa", type=float, default=83, help="°C de GPU para pausar")
    p.add_argument("--gpu_reanudar", type=float, default=70, help="°C de GPU para reanudar")
    a = p.parse_args()

    # Reanudación: si ya existe last.pt de esta corrida, se continúa desde ahí.
    # Ultralytics marca epoch = -1 en last.pt cuando la corrida terminó.
    last = os.path.join("runs", "segment", "runs_imacasa", a.nombre, "weights", "last.pt")
    if os.path.exists(last) and not a.sin_reanudar:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck.get("epoch", -1) == -1 or ck.get("optimizer") is None:
            print(f"[{a.nombre}] ya estaba terminada ({last}). Se omite.")
            return
        print(f"[{a.nombre}] REANUDANDO desde la época {ck['epoch'] + 1} ({last})")
        model = YOLO(last)
        if not a.sin_termico:
            GuardiaTermica(gpu_pausa=a.gpu_pausa, gpu_reanudar=a.gpu_reanudar, etiqueta=a.nombre).instalar(model)
        model.train(resume=True, workers=a.workers)
        print("Mejor modelo:", model.trainer.best)
        return

    data = sobremuestrear(a.data, a.sobremuestreo) if a.sobremuestreo > 1 else a.data

    model = YOLO(a.modelo)
    if not a.sin_termico:
        GuardiaTermica(gpu_pausa=a.gpu_pausa, gpu_reanudar=a.gpu_reanudar, etiqueta=a.nombre).instalar(model)
    model.train(
        data=data,
        imgsz=a.imgsz,          # fotos completas reducidas a 1280: un remache (~110 px) queda en ~35 px
        epochs=a.epochs,
        batch=a.batch,
        device=a.device,
        workers=a.workers,
        cache=False if a.cache == "false" else a.cache,
        single_cls=True,         # modo (b): una sola clase "defecto"
        project="runs_imacasa",
        name=a.nombre,
        exist_ok=True,
        seed=42,
        deterministic=True,
        patience=a.patience,     # early stopping (0 = desactivado: se entrena el número fijo de épocas)
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        freeze=10,               # congela el backbone: con pocos datos evita sobreajuste
        # aumentaciones (se aplican al azar en cada época)
        copy_paste=a.copy_paste, # copia polígonos de defecto (requiere segmentación); ver copy_paste_mode
        copy_paste_mode=a.copy_paste_mode,
        mixup=a.mixup,           # mezcla dos fotos con transparencia
        mosaic=1.0,
        close_mosaic=15,
        degrees=10,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.5,
        hsv_h=0.0,               # no cambiar el tono: el color del mango importa
        hsv_s=0.3,
        hsv_v=0.3,
        plots=True,
    )
    print("Mejor modelo:", model.trainer.best)


if __name__ == "__main__":  # obligatorio en Windows (los workers re-importan este archivo)
    main()
