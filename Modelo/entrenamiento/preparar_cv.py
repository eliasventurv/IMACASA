"""
Validación cruzada por grupos (machetes) sobre train+val. Test queda fuera.

Lee datos_split/split.csv y reparte los GRUPOS en K folds equilibrando el número de
fotos con defecto por fold. No copia imágenes: escribe listas .txt con rutas absolutas
(Ultralytics encuentra las etiquetas cambiando /images/ por /labels/).

Salida: cv/fold{k}/train.txt, val.txt, data.yaml  y  cv/folds.csv

Uso:
  python preparar_cv.py --split datos_split --k 5 --sobremuestreo 3
"""
import argparse
import csv
import os
import random
from collections import defaultdict

p = argparse.ArgumentParser()
p.add_argument("--split", default="datos_split")
p.add_argument("--salida", default="cv")
p.add_argument("--k", type=int, default=5)
p.add_argument("--sobremuestreo", type=int, default=3, help="repeticiones de fotos con defecto en train")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--negativos_por_tamano", action="store_true",
               help="los grupos sin defecto van al fold con menos fotos (si no, al de menos defectos, como en la ronda 1)")
a = p.parse_args()

raiz = os.path.abspath(a.split).replace("\\", "/")
filas = [r for r in csv.DictReader(open(os.path.join(a.split, "split.csv"), encoding="utf-8"))
         if r["split"] in ("train", "val")]
for r in filas:
    r["ruta"] = f"{raiz}/{r['split']}/images/{r['archivo']}"
    r["def"] = int(r["tiene_defecto"])

grupos = defaultdict(list)
for r in filas:
    grupos[r["grupo"]].append(r)

# Reparto codicioso: primero los grupos con más defectos, cada uno al fold con menos
# defectos (desempate: menos fotos). El orden de grupos con igual peso se baraja con la semilla.
rng = random.Random(a.seed)
claves = list(grupos)
rng.shuffle(claves)
claves.sort(key=lambda g: (-sum(r["def"] for r in grupos[g]), -len(grupos[g])))
folds = [dict(grupos=[], fotos=0, defs=0) for _ in range(a.k)]
for g in claves:
    sin_def = sum(r["def"] for r in grupos[g]) == 0
    if a.negativos_por_tamano and sin_def:
        f = min(folds, key=lambda f: f["fotos"])
    else:
        f = min(folds, key=lambda f: (f["defs"], f["fotos"]))
    f["grupos"].append(g)
    f["fotos"] += len(grupos[g])
    f["defs"] += sum(r["def"] for r in grupos[g])

os.makedirs(a.salida, exist_ok=True)
names = None
for line in open(os.path.join(a.split, "data.yaml"), encoding="utf-8"):
    if line.startswith("names:"):
        names = line.split(":", 1)[1].strip()
out_rows = []
for k, f in enumerate(folds, 1):
    d = os.path.abspath(os.path.join(a.salida, f"fold{k}")).replace("\\", "/")
    os.makedirs(d, exist_ok=True)
    val = [r for g in f["grupos"] for r in grupos[g]]
    tr = [r for g in grupos if g not in f["grupos"] for r in grupos[g]]
    tr_lista = [r["ruta"] for r in tr for _ in range(a.sobremuestreo if r["def"] else 1)]
    open(f"{d}/train.txt", "w", encoding="utf-8").write("\n".join(tr_lista) + "\n")
    open(f"{d}/val.txt", "w", encoding="utf-8").write("\n".join(r["ruta"] for r in val) + "\n")
    open(f"{d}/data.yaml", "w", encoding="utf-8").write(
        f"path: {d}\ntrain: train.txt\nval: val.txt\nnc: 2\nnames: {names}\n")
    for r in val:
        out_rows.append([r["archivo"], r["grupo"], k, r["def"], r["n_poligonos"]])
    print(f"fold{k}: val {len(val):3d} fotos ({f['defs']} con defecto, {len(f['grupos'])} grupos) | "
          f"train {len(tr)} fotos ({sum(r['def'] for r in tr)} con defecto) -> {len(tr_lista)} con sobremuestreo")

with open(os.path.join(a.salida, "folds.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["archivo", "grupo", "fold", "tiene_defecto", "n_poligonos"])
    w.writerows(out_rows)
print(f"Listo: {a.salida}/fold1..{a.k}  (test no se usa)")
