"""
Evalúa el modelo entrenado:
 1) Elige el umbral OK/DEFECTO en VAL (mejor F1 a nivel de foto; en empate, el más bajo,
    porque en control de calidad es peor dejar pasar un defecto).
 2) Reporta en TEST: matriz de confusión por foto, precisión, recall y mAP de cajas.
 3) Guarda las fotos de test con cajas reales (verde) y predichas (rojo), con prefijo
    TP/FP/FN/TN para encontrar los casos de falla del reporte.
 4) Escribe model/model_config.json y copia best.pt a model/.

Uso:
  python evaluar.py --pesos runs_imacasa/exp1/weights/best.pt --data datos_split/data.yaml
  # modelo final entrenado con train+val: umbral fijo elegido en validación cruzada
  python evaluar.py --pesos runs/segment/runs_imacasa/final_v1/weights/last.pt --data datos_split_mp/data.yaml       --imgsz 1600 --umbral 0.45 --origen_umbral "validación cruzada 4 folds (ronda 3)"
"""
import argparse, glob, json, os, shutil, datetime as dt
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import ultralytics
from inferencia import Detector


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pesos", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--version_modelo", default="v1")
    p.add_argument("--version_datos", default="MachetIA 2 v3 (Roboflow)")
    p.add_argument("--salida", default="evaluacion")
    p.add_argument("--umbral", type=float, default=None,
                   help="umbral fijo (p. ej. elegido en validación cruzada); si se da, no se usa val")
    p.add_argument("--origen_umbral", default="mejor F1 por foto en val")
    p.add_argument("--clases", default="mal_prensado", help="clases que el modelo detecta (solo informativo)")
    p.add_argument("--umbral_cajas", type=float, default=None,
                   help="con veredicto DEFECTO, mostrar también cajas con score >= este valor")
    p.add_argument("--dir_modelo", default="model", help="carpeta donde se escriben best.pt y model_config.json")
    p.add_argument("--notas", default="", help="texto libre que se guarda en model_config.json")
    a = p.parse_args()

    raiz = os.path.dirname(os.path.abspath(a.data))
    det = Detector(a.pesos, imgsz=a.imgsz)

    def gt(lbl, W, H):
        cajas = []
        if os.path.exists(lbl):
            for l in open(lbl):
                v = l.split()
                if len(v) > 5:
                    pts = np.array(list(map(float, v[1:]))).reshape(-1, 2) * [W, H]
                    cajas.append([*pts.min(0), *pts.max(0)])
        return cajas

    def correr(split):
        out = []
        for img in sorted(glob.glob(os.path.join(raiz, split, "images", "*"))):
            lbl = os.path.splitext(img.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep))[0] + ".txt"
            r = det.predecir(img, umbral=0.01)
            W, H = r["image_size"]
            g = gt(lbl, W, H)
            smax = max([d["score"] for d in r["detections"]], default=0.0)
            out.append(dict(img=img, gt=g, real=len(g) > 0, smax=smax, dets=r["detections"], ms=r["inference_ms"]))
        return out

    def metricas(res, u):
        tp = sum(r["real"] and r["smax"] >= u for r in res)
        fn = sum(r["real"] and r["smax"] < u for r in res)
        fp = sum((not r["real"]) and r["smax"] >= u for r in res)
        tn = sum((not r["real"]) and r["smax"] < u for r in res)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        tp, fn, fp, tn = int(tp), int(fn), int(fp), int(tn)
        return dict(TP=tp, FN=fn, FP=fp, TN=tn, precision=round(prec, 3), recall=round(rec, 3),
                    f1=round(f1, 3), accuracy=round((tp + tn) / max(len(res), 1), 3))

    umbrales = np.round(np.arange(0.05, 0.91, 0.05), 2)
    tabla = []
    if a.umbral is not None:
        umbral = a.umbral
        print(f"Umbral fijo: {umbral} ({a.origen_umbral}). Val no se usa (forma parte del entrenamiento).")
    else:
        print("Corriendo en val...")
        val = correr("val")
        tabla = [(u, metricas(val, u)) for u in umbrales]
        print(f"{'umbral':>6} {'prec':>5} {'recall':>6} {'f1':>5}")
        for u, m in tabla:
            print(f"{u:6.2f} {m['precision']:5.2f} {m['recall']:6.2f} {m['f1']:5.2f}")
    if a.umbral is not None:
        pass
    elif sum(r["real"] for r in val) >= 2:
        mejor_f1 = max(m["f1"] for _, m in tabla)
        umbral = float(min(u for u, m in tabla if m["f1"] == mejor_f1))
    else:
        umbral = 0.25
        print("Val tiene menos de 2 fotos con defecto: se usa umbral 0.25 por defecto")
    print(f"Umbral elegido: {umbral}")

    print("Corriendo en test...")
    test = correr("test")
    m_test = metricas(test, umbral)
    print("TEST (por foto):", m_test)
    print("Score máximo por foto en test:")
    for r in sorted(test, key=lambda r: -r["smax"]):
        print(f"   {'DEFECTO' if r['real'] else 'ok     '}  {r['smax']:.2f}  {os.path.basename(r['img'])[:15]}")

    # mAP de cajas en test (una sola clase)
    from ultralytics import YOLO
    v = YOLO(a.pesos).val(data=a.data, split="test", imgsz=a.imgsz, single_cls=True, batch=2, workers=0,
                          plots=False, verbose=False, project=a.salida, name="val_test", exist_ok=True)
    map50_box = round(float(v.box.map50), 3)
    map50_mask = round(float(v.seg.map50), 3)
    print(f"TEST mAP50 cajas: {map50_box} | mAP50 máscaras: {map50_mask}")

    # fotos anotadas
    dst = os.path.join(a.salida, "test_pred")
    shutil.rmtree(dst, ignore_errors=True); os.makedirs(dst)
    for r in test:
        pred = r["smax"] >= umbral
        tag = ("TP" if pred else "FN") if r["real"] else ("FP" if pred else "TN")
        im = ImageOps.exif_transpose(Image.open(r["img"])).convert("RGB")
        d = ImageDraw.Draw(im); lw = max(4, im.width // 300)
        for x1, y1, x2, y2 in r["gt"]:
            d.rectangle((x1, y1, x2, y2), outline=(0, 220, 0), width=lw)
        corte = min(a.umbral_cajas, umbral) if (a.umbral_cajas is not None and pred) else umbral
        for dd in r["dets"]:
            if dd["score"] >= corte:
                x, y, w, h = dd["bbox"]
                d.rectangle((x, y, x + w, y + h), outline=(255, 0, 0), width=lw)
                d.text((x + lw, y + lw), f"{dd['score']:.2f}", fill=(255, 0, 0))
        im.thumbnail((1600, 1600))
        im.save(os.path.join(dst, f"{tag}_{os.path.basename(r['img'])}"), quality=88)

    # config + copia del modelo
    os.makedirs(a.dir_modelo, exist_ok=True)
    shutil.copy2(a.pesos, os.path.join(a.dir_modelo, "best.pt"))
    cfg = {
        "model_version": a.version_modelo,
        "data_version": a.version_datos,
        "weights": "best.pt",
        "base_model": os.path.basename(str(det.model.ckpt.get("train_args", {}).get("model", ""))) if hasattr(det.model, "ckpt") and det.model.ckpt else "",
        "mode": "b",
        "imgsz": a.imgsz,
        "conf_threshold": umbral,
        **({"box_threshold": a.umbral_cajas} if a.umbral_cajas is not None else {}),
        "threshold_source": a.origen_umbral,
        "detects_classes": a.clases,
        "ultralytics_version": ultralytics.__version__,
        "trained_on": dt.date.today().isoformat(),
        "test_metrics_por_foto": m_test,
        "test_map50_cajas": map50_box,
        "test_map50_mascaras": map50_mask,
        **({"notes": a.notas} if a.notas else {}),
        "inference_ms_promedio": round(float(np.mean([r["ms"] for r in test])), 1) if test else None,
    }
    json.dump(cfg, open(os.path.join(a.dir_modelo, "model_config.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    json.dump({"umbral": umbral, "val": dict((str(float(u)), m) for u, m in tabla), "test": m_test},
              open(os.path.join(a.salida, "metricas.json"), "w"), indent=2)
    print(f"Listo: {a.dir_modelo}/best.pt, {a.dir_modelo}/model_config.json y", dst)


if __name__ == "__main__":  # obligatorio en Windows: los workers de Ultralytics re-importan este archivo
    main()
