"""
Experimento para el v1.1, SIN reentrenar: usa los 4 modelos de la validación cruzada de la
ronda 3 (cv3_f1..4) sobre las fotos de su fold (machetes no vistos) y compara:
  - sin TTA vs con TTA (augment=True)
  - umbral de cajas (cuando la foto ya es DEFECTO): 0.45, 0.30, 0.20, 0.10
Mide:
  - por foto: defectos detectados y falsas alarmas con el umbral de veredicto 0.45
  - por remache: cuántos remaches reales quedan marcados (IoU >= 0.3) y cuántas cajas sobran,
    contando solo remaches metálicos (sin los orificios dudosos ni la abertura plástica).
Guarda experimento_v11.json.

Uso:  python experimento_v11.py
"""
import csv
import json
import os

import numpy as np

from inferencia import Detector

CV, RUNS, IMGSZ, U = "cv_mp3", "runs/segment/runs_imacasa", 1600, 0.45
DUDOSAS = {"20261111_104903", "20261111_104913", "20261111_104919", "20261111_104923", "20261111_104930",
           "20261111_104937"}
ABERTURA = {"20261111_104133", "20261111_104139"}
CORTES = (0.45, 0.30, 0.20, 0.10)

fold_de = {r["archivo"]: int(r["fold"]) for r in csv.DictReader(open(f"{CV}/folds.csv", encoding="utf-8"))}


def gt(ruta, W, H):
    lbl = ruta.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    cajas = []
    for l in open(lbl):
        v = l.split()
        if len(v) > 6:
            p = np.array(list(map(float, v[1:]))).reshape(-1, 2) * [W, H]
            cajas.append([*p.min(0), *p.max(0)])
    return cajas


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


resultados = {}
for tta in (False, True):
    nombre = "con_TTA" if tta else "sin_TTA"
    print(f"\n=== {nombre} ===", flush=True)
    fotos = []
    for k in range(1, 5):
        det = Detector(f"{RUNS}/cv3_f{k}/weights/last.pt", imgsz=IMGSZ, tta=tta)
        rutas = [l.strip() for l in open(f"{CV}/fold{k}/val.txt", encoding="utf-8") if l.strip()]
        for ruta in rutas:
            r = det.predecir(ruta, umbral=0.01)
            W, H = r["image_size"]
            cajas = [(d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3], d["score"])
                     for d in r["detections"]]
            fotos.append(dict(archivo=os.path.basename(ruta)[:15], fold=k, gt=gt(ruta, W, H), cajas=cajas,
                              smax=max([c[4] for c in cajas], default=0.0), ms=r["inference_ms"]))
        print(f"  fold{k}: {len(rutas)} fotos", flush=True)

    def es_remache(f):
        return f["archivo"] not in DUDOSAS and f["archivo"] not in ABERTURA

    pos = [f for f in fotos if f["gt"] and es_remache(f)]
    neg = [f for f in fotos if not f["gt"]]
    det_fotos = sum(f["smax"] >= U for f in pos)
    fa = sum(f["smax"] >= U for f in neg)
    res = dict(fotos_remache=len(pos), detectadas=det_fotos, fotos_ok=len(neg), falsas_alarmas=fa,
               ms_promedio=round(float(np.mean([f["ms"] for f in fotos])), 1), cajas={})
    print(f"Por foto (umbral {U}): remache detectado en {det_fotos}/{len(pos)} | falsas alarmas {fa}/{len(neg)} "
          f"| {res['ms_promedio']} ms/foto (GPU)")
    tot = sum(len(f["gt"]) for f in pos)
    for c in CORTES:
        marcados = sobran = 0
        for f in pos:
            if f["smax"] < U:
                continue  # la foto salió OK: no se muestran cajas
            cs = [x for x in f["cajas"] if x[4] >= c]
            marcados += sum(any(iou(g, x) >= 0.3 for x in cs) for g in f["gt"])
            sobran += sum(not any(iou(g, x) >= 0.3 for g in f["gt"]) for x in cs)
        res["cajas"][str(c)] = dict(remaches_marcados=marcados, remaches_total=tot, cajas_sobrantes=sobran)
        print(f"  umbral de cajas {c:.2f}: remaches marcados {marcados}/{tot} | cajas que no son remache malo: {sobran}")
    resultados[nombre] = res

json.dump(resultados, open("experimento_v11.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("\nGuardado: experimento_v11.json")
