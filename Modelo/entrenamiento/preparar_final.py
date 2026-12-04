"""
Prepara el entrenamiento del MODELO FINAL: train + val juntos (test queda fuera).
Las fotos con defecto se repiten `--sobremuestreo` veces.
Como Ultralytics exige un val, se usa el mismo val (que ya está en train): sus métricas por
época no significan nada y no se usan para decidir; el modelo final es el de la última época.

Uso:  python preparar_final.py --split datos_split_mp --salida final_mp
"""
import argparse
import csv
import os

p = argparse.ArgumentParser()
p.add_argument("--split", default="datos_split_mp")
p.add_argument("--salida", default="final_mp")
p.add_argument("--sobremuestreo", type=int, default=3)
p.add_argument("--excluir", nargs="*", default=[],
               help="prefijos de fotos a sacar por completo del entrenamiento (p. ej. defectos dudosos)")
a = p.parse_args()

raiz = os.path.abspath(a.split).replace("\\", "/")
filas = [r for r in csv.DictReader(open(os.path.join(a.split, "split.csv"), encoding="utf-8"))
         if r["split"] in ("train", "val")]
fuera = [r["archivo"] for r in filas if any(r["archivo"].startswith(x) for x in a.excluir)]
filas = [r for r in filas if r["archivo"] not in fuera]
if a.excluir:
    print(f"Excluidas {len(fuera)} fotos: {', '.join(f[:15] for f in fuera)}")
lista = []
for r in filas:
    ruta = f"{raiz}/{r['split']}/images/{r['archivo']}"
    lista += [ruta] * (a.sobremuestreo if int(r["tiene_defecto"]) else 1)

os.makedirs(a.salida, exist_ok=True)
d = os.path.abspath(a.salida).replace("\\", "/")
open(f"{d}/train.txt", "w", encoding="utf-8").write("\n".join(lista) + "\n")
names = next(l.split(":", 1)[1].strip() for l in open(os.path.join(a.split, "data.yaml"), encoding="utf-8")
             if l.startswith("names:"))
open(f"{d}/data.yaml", "w", encoding="utf-8").write(
    f"path: {d}\ntrain: train.txt\nval: {raiz}/val/images\nnc: 2\nnames: {names}\n")
n_def = sum(int(r["tiene_defecto"]) for r in filas)
print(f"Modelo final: {len(filas)} fotos de train+val ({n_def} con defecto) -> {len(lista)} con sobremuestreo x{a.sobremuestreo}")
print(f"Listo: {a.salida}/data.yaml (test no se usa)")
