"""
Resume la validación cruzada:
 1) Métricas de Ultralytics por fold (mejor época, P, R, mAP50 en su val) + media ± desv.
 2) Métrica POR FOTO con predicciones fuera del fold: cada foto de train+val la predice
    el modelo que no la vio. Score de la foto = confianza máxima de sus detecciones.
    Se calcula AUC, y precisión/recall/F1 en el umbral de mejor F1 (desempate: el más bajo).
 Guarda cv/oof_scores.csv y cv/resumen_cv.json.

Uso:  python resumen_cv.py --cv cv --prefijo cv_f --k 5
"""
import argparse
import csv
import json
import os
import statistics as st

from inferencia import Detector

p = argparse.ArgumentParser()
p.add_argument("--cv", default="cv")
p.add_argument("--runs", default="runs/segment/runs_imacasa")
p.add_argument("--prefijo", default="cv_f")
p.add_argument("--k", type=int, default=5)
p.add_argument("--imgsz", type=int, default=1280)
p.add_argument("--tile", type=int, default=0, help="tamaño de mosaico en la inferencia (0 = foto completa)")
p.add_argument("--salida", default=None, help="carpeta para oof_scores.csv y resumen_cv.json (por defecto, --cv)")
p.add_argument("--pesos", default="best", choices=["best", "last"],
               help="last = modelo de la última época (con épocas fijas); best = el que eligió Ultralytics en val")
a = p.parse_args()


def fitness(r):
    g = lambda k: float(r.get(k) or 0)
    return (0.1 * g("metrics/mAP50(M)") + 0.9 * g("metrics/mAP50-95(M)")
            + 0.1 * g("metrics/mAP50(B)") + 0.9 * g("metrics/mAP50-95(B)"))


# 1) métricas por fold
por_fold = []
for k in range(1, a.k + 1):
    run = os.path.join(a.runs, f"{a.prefijo}{k}")
    rows = [{c.strip(): v for c, v in r.items()} for r in csv.DictReader(open(os.path.join(run, "results.csv")))]
    b = rows[-1] if a.pesos == "last" else max(rows, key=fitness)
    por_fold.append(dict(fold=k, epocas=len(rows), mejor=int(float(b["epoch"])),
                         P=float(b["metrics/precision(B)"]), R=float(b["metrics/recall(B)"]),
                         mAP50_B=float(b["metrics/mAP50(B)"]), mAP50_M=float(b["metrics/mAP50(M)"])))

print("\n=== Métricas de Ultralytics por fold (val de cada fold, mejor época) ===")
print(f"{'fold':>4} {'épocas':>6} {'mejor':>5} {'P(B)':>6} {'R(B)':>6} {'mAP50(B)':>9} {'mAP50(M)':>9}")
for f in por_fold:
    print(f"{f['fold']:4d} {f['epocas']:6d} {f['mejor']:5d} {f['P']:6.3f} {f['R']:6.3f} {f['mAP50_B']:9.3f} {f['mAP50_M']:9.3f}")
for m in ("P", "R", "mAP50_B", "mAP50_M"):
    v = [f[m] for f in por_fold]
    print(f"  {m:8s} media {st.mean(v):.3f} ± {st.pstdev(v):.3f}")

# 2) predicciones fuera del fold, por foto
folds = list(csv.DictReader(open(os.path.join(a.cv, "folds.csv"), encoding="utf-8")))
oof = []
for k in range(1, a.k + 1):
    det = Detector(os.path.join(a.runs, f"{a.prefijo}{k}", "weights", f"{a.pesos}.pt"), imgsz=a.imgsz, tile=a.tile)
    rutas = [l.strip() for l in open(os.path.join(a.cv, f"fold{k}", "val.txt"), encoding="utf-8") if l.strip()]
    etiqueta = {r["archivo"]: int(r["tiene_defecto"]) for r in folds if int(r["fold"]) == k}
    for ruta in rutas:
        res = det.predecir(ruta, umbral=0.01)
        s = max([d["score"] for d in res["detections"]], default=0.0)
        oof.append(dict(archivo=os.path.basename(ruta), fold=k, y=etiqueta[os.path.basename(ruta)], score=s))
    print(f"fold{k}: {len(rutas)} fotos predichas")

out = a.salida or a.cv
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "oof_scores.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["archivo", "fold", "y", "score"])
    w.writeheader()
    w.writerows(oof)

def auc_de(ps, ns):
    return sum((p > n) + 0.5 * (p == n) for p in ps for n in ns) / (len(ps) * len(ns)) if ps and ns else float("nan")


for k in range(1, a.k + 1):
    o = [x for x in oof if x["fold"] == k]
    por_fold[k - 1]["auc_por_foto"] = round(auc_de([x["score"] for x in o if x["y"] == 1],
                                                   [x["score"] for x in o if x["y"] == 0]), 3)
    print(f"fold{k}: AUC por foto = {por_fold[k - 1]['auc_por_foto']}")

pos = [o["score"] for o in oof if o["y"] == 1]
neg = [o["score"] for o in oof if o["y"] == 0]
auc = auc_de(pos, neg)
mejor = None
for t in sorted({o["score"] for o in oof} | {0.05 * i for i in range(1, 20)}):
    tp = sum(o["y"] == 1 and o["score"] >= t for o in oof)
    fp = sum(o["y"] == 0 and o["score"] >= t for o in oof)
    fn = sum(o["y"] == 1 and o["score"] < t for o in oof)
    tn = len(oof) - tp - fp - fn
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    if mejor is None or f1 > mejor["F1"] + 1e-12:
        mejor = dict(umbral=round(t, 4), TP=tp, FP=fp, FN=fn, TN=tn, F1=round(f1, 3),
                     precision=round(tp / (tp + fp), 3) if tp + fp else 0.0,
                     recall=round(tp / (tp + fn), 3) if tp + fn else 0.0)

print("\n=== Por foto, predicciones fuera del fold (OK/DEFECTO, como la API) ===")
print(f"fotos: {len(oof)} ({len(pos)} con defecto) | AUC = {auc:.3f}  (0.5 = azar)")
print(f"mejor F1 = {mejor['F1']} en umbral {mejor['umbral']}: precisión {mejor['precision']}, "
      f"recall {mejor['recall']}  [TP {mejor['TP']} FP {mejor['FP']} FN {mejor['FN']} TN {mejor['TN']}]")

json.dump(dict(por_fold=por_fold, auc_por_foto=round(auc, 3), mejor_f1_por_foto=mejor),
          open(os.path.join(out, "resumen_cv.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"Guardado: {out}/resumen_cv.json y {out}/oof_scores.csv")
