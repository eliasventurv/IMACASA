"""
Crea una copia del dataset dividido conservando solo algunas clases.
Las fotos cuyo único defecto era de una clase quitada pasan a ser negativas (sin etiqueta).
Las imágenes se enlazan (hardlink) cuando se puede: no ocupan espacio extra.

Uso:
  python filtrar_clases.py --origen datos_split --destino datos_split_mp --clases mal_prensado
"""
import argparse
import csv
import os
import re
import shutil

p = argparse.ArgumentParser()
p.add_argument("--origen", default="datos_split")
p.add_argument("--destino", default="datos_split_mp")
p.add_argument("--clases", nargs="+", required=True, help="nombres de clase a conservar")
a = p.parse_args()

txt = open(os.path.join(a.origen, "data.yaml"), encoding="utf-8").read()
names = [x.strip().strip("'\"") for x in re.search(r"names:\s*\[(.*?)\]", txt).group(1).split(",")]
ids = {str(names.index(c)) for c in a.clases}

shutil.rmtree(a.destino, ignore_errors=True)
conteo = {}
filas = list(csv.DictReader(open(os.path.join(a.origen, "split.csv"), encoding="utf-8")))
for r in filas:
    s, img = r["split"], r["archivo"]
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(a.destino, s, sub), exist_ok=True)
    src = os.path.join(a.origen, s, "images", img)
    dst = os.path.join(a.destino, s, "images", img)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    lbl = os.path.splitext(img)[0] + ".txt"
    src_l = os.path.join(a.origen, s, "labels", lbl)
    lineas = [l for l in open(src_l) if l.strip()] if os.path.exists(src_l) else []
    quedan = [l for l in lineas if l.split()[0] in ids]
    open(os.path.join(a.destino, s, "labels", lbl), "w").writelines(quedan)
    r["tiene_defecto"], r["n_poligonos"] = int(bool(quedan)), len(quedan)
    c = conteo.setdefault(s, [0, 0, 0])
    c[0] += 1
    c[1] += bool(quedan)
    c[2] += len(quedan)

with open(os.path.join(a.destino, "split.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
    w.writeheader()
    w.writerows(filas)
ruta = os.path.abspath(a.destino).replace("\\", "/")
with open(os.path.join(a.destino, "data.yaml"), "w", encoding="utf-8") as fh:
    fh.write(f"path: {ruta}\ntrain: train/images\nval: val/images\ntest: test/images\n")
    fh.write(f"nc: {len(names)}\nnames: {names}\n")
print(f"Clases conservadas: {a.clases}")
for s, (n, d, i) in conteo.items():
    print(f"{s:5s}: {n} fotos | {d} con defecto | {i} instancias")
print(f"Listo: {a.destino}/data.yaml")
