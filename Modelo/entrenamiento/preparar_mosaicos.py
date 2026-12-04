"""
Corta cada foto del dataset (todas las particiones) en mosaicos tile×tile a resolución
nativa, con solape, y recorta los polígonos de defecto a cada mosaico.

- Un defecto se conserva en un mosaico si queda >= `--min_frac` de su área dentro.
- Si un mosaico corta un defecto a medias (entre `--frac_ambigua` y `--min_frac`), el mosaico
  se marca como AMBIGUO y no se usa para entrenar (no enseñar "medio defecto = OK").
- Escribe <salida>/images, <salida>/labels y <salida>/mosaicos.csv
  (mosaico, archivo de origen, split, positivo, ambiguo).

Uso:  python preparar_mosaicos.py --split datos_split_mp --salida datos_mosaicos --tile 1280
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image, ImageOps

from inferencia import posiciones

p = argparse.ArgumentParser()
p.add_argument("--split", default="datos_split_mp")
p.add_argument("--salida", default="datos_mosaicos")
p.add_argument("--tile", type=int, default=1280)
p.add_argument("--solape", type=float, default=0.2)
p.add_argument("--min_frac", type=float, default=0.6)
p.add_argument("--frac_ambigua", type=float, default=0.1)
a = p.parse_args()


def recortar(poly, x0, y0, x1, y1):
    """Sutherland–Hodgman: recorta un polígono (N×2) a un rectángulo."""
    def clip(pts, dentro, cruce):
        out = []
        for i in range(len(pts)):
            p, q = pts[i - 1], pts[i]
            if dentro(q):
                if not dentro(p):
                    out.append(cruce(p, q))
                out.append(q)
            elif dentro(p):
                out.append(cruce(p, q))
        return out

    def cx(x):
        return lambda p, q: (x, p[1] + (q[1] - p[1]) * (x - p[0]) / ((q[0] - p[0]) or 1e-9))

    def cy(y):
        return lambda p, q: (p[0] + (q[0] - p[0]) * (y - p[1]) / ((q[1] - p[1]) or 1e-9), y)

    pts = [tuple(v) for v in poly]
    for dentro, cruce in ((lambda v: v[0] >= x0, cx(x0)), (lambda v: v[0] <= x1, cx(x1)),
                          (lambda v: v[1] >= y0, cy(y0)), (lambda v: v[1] <= y1, cy(y1))):
        if not pts:
            break
        pts = clip(pts, dentro, cruce)
    return np.array(pts)


def area(pts):
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


os.makedirs(os.path.join(a.salida, "images"), exist_ok=True)
os.makedirs(os.path.join(a.salida, "labels"), exist_ok=True)
filas = list(csv.DictReader(open(os.path.join(a.split, "split.csv"), encoding="utf-8")))
salida = []
for n, r in enumerate(filas, 1):
    img_p = os.path.join(a.split, r["split"], "images", r["archivo"])
    lbl_p = os.path.join(a.split, r["split"], "labels", os.path.splitext(r["archivo"])[0] + ".txt")
    im = ImageOps.exif_transpose(Image.open(img_p)).convert("RGB")
    W, H = im.size
    polys = []
    for l in open(lbl_p):
        v = l.split()
        if len(v) > 6:
            polys.append((v[0], np.array(list(map(float, v[1:]))).reshape(-1, 2) * [W, H]))
    base = os.path.splitext(r["archivo"])[0]
    for y in posiciones(H, a.tile, a.solape):
        for x in posiciones(W, a.tile, a.solape):
            tw, th = min(a.tile, W - x), min(a.tile, H - y)
            lineas, ambiguo = [], False
            for cls, poly in polys:
                c = recortar(poly, x, y, x + tw, y + th)
                frac = area(c) / max(area(poly), 1e-6)
                if frac >= a.min_frac:
                    c = (c - [x, y]) / [tw, th]
                    lineas.append(cls + " " + " ".join(f"{v:.6f}" for v in c.clip(0, 1).ravel()))
                elif frac > a.frac_ambigua:
                    ambiguo = True
            nombre = f"{base}__x{x}_y{y}"
            im.crop((x, y, x + tw, y + th)).save(os.path.join(a.salida, "images", nombre + ".jpg"), quality=95)
            open(os.path.join(a.salida, "labels", nombre + ".txt"), "w").write("\n".join(lineas) + ("\n" if lineas else ""))
            salida.append([nombre + ".jpg", r["archivo"], r["split"], int(bool(lineas)), int(ambiguo)])
    if n % 20 == 0:
        print(f"  {n}/{len(filas)} fotos", flush=True)

with open(os.path.join(a.salida, "mosaicos.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["mosaico", "archivo", "split", "positivo", "ambiguo"])
    w.writerows(salida)
pos = sum(s[3] for s in salida)
amb = sum(s[4] and not s[3] for s in salida)
print(f"{len(filas)} fotos -> {len(salida)} mosaicos de {a.tile}px | {pos} con defecto | {amb} ambiguos (no se entrenan)")
