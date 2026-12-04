"""
Prepara el dataset exportado de Roboflow (formato YOLOv11 segmentación) para entrenar.

- Agrupa las fotos por machete físico usando la hora de la foto (nombre 20261111_HHMMSS):
  fotos tomadas con menos de GAP segundos de diferencia quedan en el mismo grupo.
  Opcional: un CSV propio (--grupos) con columnas archivo,grupo para corregir los grupos a mano.
- Reparte GRUPOS (no fotos) en train/val/test, para que fotos del mismo machete
  nunca queden en splits distintos (evita fuga de datos).
- Intenta que val y test tengan cada uno ~15% de las fotos con defecto.
- Copia imágenes y etiquetas a --salida y escribe data.yaml y split.csv.

Uso:
  python preparar_dataset.py --export "MachetIA 2.v3-3.yolov11.zip" --salida datos_split
"""
import argparse, csv, glob, os, random, re, shutil, zipfile, datetime as dt
from collections import defaultdict

p = argparse.ArgumentParser()
p.add_argument("--export", required=True, help="zip o carpeta exportada de Roboflow (YOLOv11)")
p.add_argument("--salida", default="datos_split")
p.add_argument("--grupos", default=None, help="CSV opcional archivo,grupo para fijar grupos a mano")
p.add_argument("--gap", type=int, default=18, help="segundos entre fotos para abrir un grupo nuevo")
p.add_argument("--val", type=float, default=0.15)
p.add_argument("--test", type=float, default=0.15)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()

src = a.export
if src.endswith(".zip"):
    tmp = a.salida + "_raw"
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(src) as z:
        z.extractall(tmp)
    src = tmp

# 1) Inventario de fotos
fotos = []
for img in glob.glob(os.path.join(src, "*", "images", "*")):
    lbl = os.path.splitext(img.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep))[0] + ".txt"
    lines = [l for l in open(lbl).read().splitlines() if l.strip()] if os.path.exists(lbl) else []
    base = os.path.basename(img).split("_jpg")[0].split(".rf.")[0]
    m = re.match(r"(\d{8}_\d{6})", base)
    t = dt.datetime.strptime(m.group(1), "%Y%m%d_%H%M%S") if m else None
    fotos.append(dict(img=img, lbl=lbl, base=base, t=t, defecto=len(lines) > 0, n=len(lines)))
fotos.sort(key=lambda f: (f["t"] is None, f["t"] or dt.datetime.min, f["base"]))

# 2) Grupos por machete
manual = {}
if a.grupos:
    for r in csv.DictReader(open(a.grupos, encoding="utf-8")):
        manual[os.path.splitext(r["archivo"])[0]] = r["grupo"]
g, prev = 0, None
for f in fotos:
    if f["base"] in manual:
        f["grupo"] = manual[f["base"]]
        continue
    if f["t"] is None or prev is None or (f["t"] - prev).total_seconds() >= a.gap:
        g += 1
    f["grupo"] = f"g{g:02d}"
    prev = f["t"]

grupos = defaultdict(list)
for f in fotos:
    grupos[f["grupo"]].append(f)

# 3) Reparto por grupos: probamos varias semillas y nos quedamos con el reparto
#    cuyo % de fotos con defecto en val/test quede más cerca del objetivo.
tot_def = sum(f["defecto"] for f in fotos)
tot = len(fotos)
def costo(asig):
    c = 0
    for s, objetivo in (("val", a.val), ("test", a.test)):
        d = sum(f["defecto"] for k, s2 in asig.items() if s2 == s for f in grupos[k])
        n = sum(len(grupos[k]) for k, s2 in asig.items() if s2 == s)
        if d == 0:
            c += 100  # cada split de evaluación necesita al menos un defecto
        c += abs(d / max(tot_def, 1) - objetivo) * 10 + abs(n / tot - objetivo)
    return c
mejor = None
rng = random.Random(a.seed)
claves = sorted(grupos)
for _ in range(5000):
    rng.shuffle(claves)
    asig, nv, nt = {}, 0, 0
    for k in claves:
        if nt < a.test * tot:
            asig[k] = "test"; nt += len(grupos[k])
        elif nv < a.val * tot:
            asig[k] = "val"; nv += len(grupos[k])
        else:
            asig[k] = "train"
    c = costo(asig)
    if mejor is None or c < mejor[0]:
        mejor = (c, dict(asig))
asig = mejor[1]

# 4) Copiar archivos y escribir data.yaml + split.csv
shutil.rmtree(a.salida, ignore_errors=True)
for s in ("train", "val", "test"):
    os.makedirs(os.path.join(a.salida, s, "images"))
    os.makedirs(os.path.join(a.salida, s, "labels"))
filas = []
for f in fotos:
    s = asig[f["grupo"]]
    shutil.copy2(f["img"], os.path.join(a.salida, s, "images", os.path.basename(f["img"])))
    dst = os.path.join(a.salida, s, "labels", os.path.splitext(os.path.basename(f["img"]))[0] + ".txt")
    if os.path.exists(f["lbl"]):
        shutil.copy2(f["lbl"], dst)
    else:
        open(dst, "w").close()
    filas.append([os.path.basename(f["img"]), f["base"], f["grupo"], s, int(f["defecto"]), f["n"]])

with open(os.path.join(a.salida, "split.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["archivo", "foto", "grupo", "split", "tiene_defecto", "n_poligonos"])
    w.writerows(filas)

# nombres de clase tomados del data.yaml de Roboflow
names = ["defecto"]
dy = os.path.join(src, "data.yaml")
if os.path.exists(dy):
    m = re.search(r"names:\s*\[(.*?)\]", open(dy).read())
    if m:
        names = [x.strip().strip("'\"") for x in m.group(1).split(",")]
ruta = os.path.abspath(a.salida).replace("\\", "/")
with open(os.path.join(a.salida, "data.yaml"), "w") as fh:
    fh.write(f"path: {ruta}\ntrain: train/images\nval: val/images\ntest: test/images\n")
    fh.write(f"nc: {len(names)}\nnames: {names}\n")

print(f"{tot} fotos, {tot_def} con defecto, {len(grupos)} grupos")
for s in ("train", "val", "test"):
    fs = [r for r in filas if r[3] == s]
    gs = sorted({r[2] for r in fs})
    print(f"{s:5s}: {len(fs):3d} fotos | {sum(r[4] for r in fs):2d} con defecto | grupos {gs}")
print(f"Listo: {a.salida}/data.yaml")
