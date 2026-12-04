"""
Inferencia con el contrato del reto (modo b). Lo usa evaluar.py y lo puede
importar directamente la API (/predict):

    from inferencia import Detector
    det = Detector("model/best.pt", "model/model_config.json")
    respuesta = det.predecir(open("machete.jpg", "rb").read())

Devuelve:
  {"verdict": "OK"|"DEFECTO", "confidence": float, "mode": "b",
   "detections": [{"bbox": [x, y, w, h], "score": float}, ...],
   "image_size": [w, h], "inference_ms": float}

confidence: si el veredicto es DEFECTO, el score más alto entre las detecciones;
si es OK, 1 - (score más alto por debajo del umbral), o 1.0 si no hubo nada.

Umbral de cajas: si la config trae "box_threshold" (menor que "conf_threshold"), el VEREDICTO se
decide con conf_threshold, pero cuando la foto ya es DEFECTO se devuelven también las cajas con
score >= box_threshold (para marcar todos los remaches malos de la pieza). En fotos OK no cambia nada.

TTA: si la config trae "tta": true, el modelo predice también versiones volteadas/escaladas de la
foto y combina los resultados (más recall en casos dudosos, ~2-3x más lento).

Mosaicos: si la config trae "tile" > 0 (p. ej. 1280), la foto original se corta en
recortes de tile×tile px con solape "tile_overlap", se predicen todos en un lote y las
cajas se devuelven en coordenadas de la foto completa (sin duplicados del solape).
Así un remache pequeño conserva su tamaño real en vez de encogerse al reducir la foto.
"""
import io, json, time
import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO


def posiciones(largo, tile, solape):
    """Inicios de los recortes a lo largo de un eje (el último pegado al borde)."""
    if largo <= tile:
        return [0]
    paso = max(1, int(tile * (1 - solape)))
    p = list(range(0, largo - tile, paso)) + [largo - tile]
    return sorted(set(p))


def fusionar(xyxy, scores, iou=0.5, contenida=0.7):
    """Quita duplicados entre mosaicos: descarta una caja si se solapa (IoU) con otra de
    mayor score, o si está mayormente contenida en ella (caja cortada en el borde)."""
    orden = np.argsort(-scores)
    keep = []
    for i in orden:
        b = xyxy[i]
        area_b = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
        ok = True
        for j in keep:
            k = xyxy[j]
            iw = max(0.0, min(b[2], k[2]) - max(b[0], k[0]))
            ih = max(0.0, min(b[3], k[3]) - max(b[1], k[1]))
            inter = iw * ih
            area_k = max((k[2] - k[0]) * (k[3] - k[1]), 1e-6)
            if inter / (area_b + area_k - inter) >= iou or inter / area_b >= contenida:
                ok = False
                break
        if ok:
            keep.append(i)
    return xyxy[keep], scores[keep]


class Detector:
    def __init__(self, pesos, config=None, conf_threshold=0.25, imgsz=1280, tile=0, tile_overlap=0.2, tta=False):
        self.cfg = {"conf_threshold": conf_threshold, "imgsz": imgsz, "tile": tile, "tile_overlap": tile_overlap,
                    "tta": tta}
        if config:
            self.cfg.update(json.load(open(config, encoding="utf-8")))
        self.model = YOLO(pesos)
        # calentamiento: la primera inferencia siempre es lenta
        self.model.predict(np.zeros((640, 640, 3), dtype=np.uint8), imgsz=self.cfg["imgsz"], verbose=False)

    def _abrir(self, imagen):
        if isinstance(imagen, (bytes, bytearray)):
            imagen = Image.open(io.BytesIO(imagen))
        elif isinstance(imagen, str):
            imagen = Image.open(imagen)
        return ImageOps.exif_transpose(imagen).convert("RGB")

    def _cajas(self, bgr):
        """Devuelve (xyxy, scores) en coordenadas de la imagen completa."""
        T = int(self.cfg.get("tile") or 0)
        H, W = bgr.shape[:2]
        if T <= 0 or (W <= T and H <= T):
            r = self.model.predict(bgr, imgsz=self.cfg["imgsz"], conf=0.01, verbose=False,
                                   augment=bool(self.cfg.get("tta")))[0]
            if r.boxes is None or len(r.boxes) == 0:
                return np.zeros((0, 4)), np.zeros(0)
            return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
        s = float(self.cfg.get("tile_overlap", 0.2))
        offs = [(x, y) for y in posiciones(H, T, s) for x in posiciones(W, T, s)]
        recortes = [np.ascontiguousarray(bgr[y:y + T, x:x + T]) for x, y in offs]
        cajas, scores = [], []
        for (x, y), r in zip(offs, self.model.predict(recortes, imgsz=self.cfg["imgsz"], conf=0.01, verbose=False,
                                                      augment=bool(self.cfg.get("tta")))):
            if r.boxes is not None and len(r.boxes):
                cajas.append(r.boxes.xyxy.cpu().numpy() + [x, y, x, y])
                scores.append(r.boxes.conf.cpu().numpy())
        if not cajas:
            return np.zeros((0, 4)), np.zeros(0)
        return fusionar(np.concatenate(cajas), np.concatenate(scores))

    def predecir(self, imagen, umbral=None, umbral_cajas=None):
        umbral = self.cfg["conf_threshold"] if umbral is None else umbral
        if umbral_cajas is None:
            umbral_cajas = min(float(self.cfg.get("box_threshold", umbral)), umbral)
        img = self._abrir(imagen)
        t0 = time.perf_counter()
        xyxy, scores = self._cajas(np.asarray(img)[:, :, ::-1])
        ms = (time.perf_counter() - t0) * 1000
        smax = float(scores.max()) if len(scores) else 0.0
        defecto = smax >= umbral                      # el veredicto usa SIEMPRE conf_threshold
        corte = umbral_cajas if defecto else umbral   # con DEFECTO se muestran también cajas algo menores
        dets = [{"bbox": [round(float(x1), 1), round(float(y1), 1),
                          round(float(x2 - x1), 1), round(float(y2 - y1), 1)],
                 "score": round(float(s), 4)}
                for (x1, y1, x2, y2), s in zip(xyxy, scores) if s >= corte]
        dets.sort(key=lambda d: -d["score"])
        return {
            "verdict": "DEFECTO" if defecto else "OK",
            "confidence": round(smax if defecto else 1.0 - smax, 4),
            "mode": "b",
            "detections": dets,
            "image_size": [img.width, img.height],
            "inference_ms": round(ms, 1),
        }


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("imagen")
    p.add_argument("--pesos", default="model/best.pt")
    p.add_argument("--config", default="model/model_config.json")
    a = p.parse_args()
    print(json.dumps(Detector(a.pesos, a.config).predecir(a.imagen), indent=2))
