"""Compara las corridas de entrenamiento: mejor época según mAP50-95 de máscaras en val
(el mismo criterio "fitness" que usa Ultralytics para elegir best.pt)."""
import csv
import glob
import os

filas = []
for res in sorted(glob.glob("runs*/**/results.csv", recursive=True)):
    rows = list(csv.DictReader(open(res, encoding="utf-8")))
    if not rows:
        continue
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    f = lambda r, k: float(r.get(k, "nan") or "nan")
    fit = lambda r: 0.1 * f(r, "metrics/mAP50(M)") + 0.9 * f(r, "metrics/mAP50-95(M)") \
        + 0.1 * f(r, "metrics/mAP50(B)") + 0.9 * f(r, "metrics/mAP50-95(B)")
    best = max(rows, key=fit)
    filas.append((os.path.basename(os.path.dirname(res)), len(rows), int(f(best, "epoch")),
                  f(best, "metrics/precision(B)"), f(best, "metrics/recall(B)"),
                  f(best, "metrics/mAP50(B)"), f(best, "metrics/mAP50(M)"), res))

print(f"{'corrida':12s} {'épocas':>6s} {'mejor':>5s} {'P(B)':>6s} {'R(B)':>6s} {'mAP50(B)':>9s} {'mAP50(M)':>9s}")
for n, e, b, p, r, m50b, m50m, _ in filas:
    print(f"{n:12s} {e:6d} {b:5d} {p:6.3f} {r:6.3f} {m50b:9.3f} {m50m:9.3f}")
for *_, res in filas:
    print("  ", os.path.dirname(res))
