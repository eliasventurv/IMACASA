"""
Evalúa UN fold apenas termina de entrenar: predice sus fotos de val (que el modelo no vio)
y muestra el AUC por foto y el score de cada foto con defecto, comparado con una ronda anterior.
Guarda el resultado en <cv>/fold{k}/eval.json.

Uso:
  python eval_fold.py --cv cv_mp3 --run cv3_f1 --fold 1 --imgsz 1600 --comparar cv_mp/oof_scores.csv
"""
import argparse
import csv
import json
import os

from inferencia import Detector

p = argparse.ArgumentParser()
p.add_argument("--cv", required=True)
p.add_argument("--run", required=True)
p.add_argument("--fold", type=int, required=True)
p.add_argument("--imgsz", type=int, default=1280)
p.add_argument("--pesos", default="last")
p.add_argument("--runs", default="runs/segment/runs_imacasa")
p.add_argument("--comparar", default=None, help="oof_scores.csv de una ronda anterior")
p.add_argument("--tile", type=int, default=0, help="tamaño de mosaico en la inferencia (0 = foto completa)")
p.add_argument("--salida", default=None, help="carpeta donde guardar eval.json (por defecto, la de --cv)")
a = p.parse_args()

etiqueta = {r["archivo"]: int(r["tiene_defecto"])
            for r in csv.DictReader(open(os.path.join(a.cv, "folds.csv"), encoding="utf-8"))
            if int(r["fold"]) == a.fold}
previo = {}
if a.comparar and os.path.exists(a.comparar):
    previo = {r["archivo"]: float(r["score"]) for r in csv.DictReader(open(a.comparar, encoding="utf-8"))}

det = Detector(os.path.join(a.runs, a.run, "weights", f"{a.pesos}.pt"), imgsz=a.imgsz, tile=a.tile)
rutas = [l.strip() for l in open(os.path.join(a.cv, f"fold{a.fold}", "val.txt"), encoding="utf-8") if l.strip()]
res = []
for ruta in rutas:
    r = det.predecir(ruta, umbral=0.01)
    n = os.path.basename(ruta)
    res.append(dict(archivo=n, y=etiqueta[n], score=max([d["score"] for d in r["detections"]], default=0.0)))

pos = [x["score"] for x in res if x["y"] == 1]
neg = [x["score"] for x in res if x["y"] == 0]
auc = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg)) if pos and neg else float("nan")
pos_prev = [previo[x["archivo"]] for x in res if x["y"] == 1 and x["archivo"] in previo]
neg_prev = [previo[x["archivo"]] for x in res if x["y"] == 0 and x["archivo"] in previo]
auc_prev = (sum((p > q) + 0.5 * (p == q) for p in pos_prev for q in neg_prev) / (len(pos_prev) * len(neg_prev))
            if pos_prev and neg_prev else float("nan"))

G, R, Y, N = "\033[92m", "\033[91m", "\033[93m", "\033[0m"
print(f"\n{Y}=== Desempeño fold {a.fold} ({len(res)} fotos de machetes NO vistos, {len(pos)} con defecto) ==={N}")
print(f"AUC por foto: {G if auc >= 0.8 else R}{auc:.2f}{N}   (ronda anterior: {auc_prev:.2f})")
print("Fotos CON defecto (score de la foto; >=0.5 se marcaría DEFECTO):")
for x in sorted(res, key=lambda x: -x["score"]):
    if x["y"] == 1:
        ant = previo.get(x["archivo"])
        c = G if x["score"] >= 0.5 else R
        print(f"   {x['archivo'][:15]}  {c}{x['score']:.2f}{N}" + (f"   (antes {ant:.2f})" if ant is not None else ""))
fp = [x for x in res if x["y"] == 0 and x["score"] >= 0.5]
print(f"Fotos OK con score >= 0.5 (falsas alarmas): {R if fp else G}{len(fp)} de {len(neg)}{N}"
      + (": " + ", ".join(f"{x['archivo'][:15]} {x['score']:.2f}" for x in fp) if fp else ""))
json.dump(dict(fold=a.fold, auc=round(auc, 3), auc_anterior=round(auc_prev, 3), fotos=res),
          open(os.path.join(a.salida or a.cv, f"fold{a.fold}", "eval.json"), "w", encoding="utf-8"), indent=2)
