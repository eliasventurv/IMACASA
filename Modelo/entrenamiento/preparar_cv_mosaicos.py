"""
Arma los folds de validación cruzada con MOSAICOS, usando el mismo reparto de fotos por
machete que la ronda 3 (cv_mp3/folds.csv). Test queda fuera.

train: mosaicos de las fotos de los otros folds (sin ambiguos); los que tienen defecto se repiten
       `--sobremuestreo` veces; de los vacíos se toman `--neg_por_foto` al azar por foto.
val:   mosaicos con defecto de las fotos del fold + 1 vacío por foto (solo para monitorear; la
       métrica que cuenta se mide sobre la foto completa con eval_fold.py --tile).

Uso:  python preparar_cv_mosaicos.py --mosaicos datos_mosaicos --folds cv_mp3/folds.csv --salida cv_tiles
"""
import argparse
import csv
import os
import random
from collections import defaultdict

p = argparse.ArgumentParser()
p.add_argument("--mosaicos", default="datos_mosaicos")
p.add_argument("--folds", default="cv_mp3/folds.csv")
p.add_argument("--salida", default="cv_tiles")
p.add_argument("--sobremuestreo", type=int, default=3)
p.add_argument("--neg_por_foto", type=int, default=3)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()

raiz = os.path.abspath(a.mosaicos).replace("\\", "/")
fold_de = {r["archivo"]: int(r["fold"]) for r in csv.DictReader(open(a.folds, encoding="utf-8"))}
K = max(fold_de.values())
por_foto = defaultdict(list)
for r in csv.DictReader(open(os.path.join(a.mosaicos, "mosaicos.csv"), encoding="utf-8")):
    if r["archivo"] in fold_de:  # solo train+val (test no está en folds.csv)
        por_foto[r["archivo"]].append(r)

names = next(l.split(":", 1)[1].strip() for l in open(os.path.join(os.path.dirname(a.folds), "fold1", "data.yaml"),
                                                      encoding="utf-8") if l.startswith("names:"))
rng = random.Random(a.seed)
for k in range(1, K + 1):
    tr, va = [], []
    for foto, ms in sorted(por_foto.items()):
        pos = [m for m in ms if m["positivo"] == "1"]
        neg = [m for m in ms if m["positivo"] == "0" and m["ambiguo"] == "0"]
        ruta = lambda m: f"{raiz}/images/{m['mosaico']}"
        if fold_de[foto] == k:
            va += [ruta(m) for m in pos] + [ruta(m) for m in rng.sample(neg, min(1, len(neg)))]
        else:
            tr += [ruta(m) for m in pos for _ in range(a.sobremuestreo)]
            tr += [ruta(m) for m in rng.sample(neg, min(a.neg_por_foto, len(neg)))]
    d = os.path.abspath(os.path.join(a.salida, f"fold{k}")).replace("\\", "/")
    os.makedirs(d, exist_ok=True)
    open(f"{d}/train.txt", "w", encoding="utf-8").write("\n".join(tr) + "\n")
    open(f"{d}/val.txt", "w", encoding="utf-8").write("\n".join(va) + "\n")
    open(f"{d}/data.yaml", "w", encoding="utf-8").write(f"path: {d}\ntrain: train.txt\nval: val.txt\nnc: 2\nnames: {names}\n")
    n_pos = sum(1 for t in set(tr) if any(m["mosaico"] in t and m["positivo"] == "1" for ms in por_foto.values() for m in ms))
    print(f"fold{k}: train {len(tr)} mosaicos ({n_pos} distintos con defecto) | val {len(va)} mosaicos")
print(f"Listo: {a.salida}/fold1..{K}")
