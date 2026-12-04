"""
Protección térmica para entrenar en la laptop (RTX 4050 Laptop).

Lee dos sensores en un hilo aparte (sin permisos de administrador):
  - GPU: pynvml (NVML), cada `intervalo` s.
  - Sistema: zona térmica ACPI de Windows (\\_TZ.THRM), aproxima placa/CPU.

Niveles (configurables):
  - TIBIO   (GPU >= gpu_suave):   pausa corta después de cada batch -> baja el ritmo.
  - CALIENTE (GPU >= gpu_pausa o sistema >= sis_pausa): se detiene el entrenamiento
    entre batches hasta que GPU <= gpu_reanudar y sistema <= sis_reanudar.
Todo queda en termico_log.csv.

Uso en entrenamiento: GuardiaTermica(...).instalar(model)
Uso suelto (esperar a que enfríe antes de un fold):  python termico.py --esperar
"""
import argparse
import csv
import datetime as dt
import os
import subprocess
import threading
import time

try:
    import pynvml
    pynvml.nvmlInit()
    _GPU = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:  # sin NVML: solo se usa el sensor del sistema
    _GPU = None

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "termico_log.csv")
_PS = ("(Get-CimInstance -ClassName Win32_PerfFormattedData_Counters_ThermalZoneInformation "
       "| Measure-Object -Property HighPrecisionTemperature -Maximum).Maximum")


def temp_gpu():
    if _GPU is None:
        return None
    try:
        return float(pynvml.nvmlDeviceGetTemperature(_GPU, pynvml.NVML_TEMPERATURE_GPU))
    except Exception:
        return None


def temp_gpu_fresca():
    """Lectura con nvidia-smi: despierta la GPU y da el valor real. NVML puede quedarse
    con la última temperatura cuando la GPU dedicada de la laptop se apaga por inactividad.
    Si la GPU no tiene memoria en uso (apagada/ociosa), se considera fría."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        t, mem = [float(x) for x in out.stdout.strip().splitlines()[0].split(",")]
        return t, mem
    except Exception:
        return temp_gpu(), None


def temp_sistema():
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", _PS], capture_output=True,
                             text=True, timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return round(float(out.stdout.strip().replace(",", ".")) / 10 - 273.15, 1)
    except Exception:
        return None


def _hora():
    return dt.datetime.now().strftime("%H:%M:%S")


def _fmt(v):
    return "--" if v is None else f"{v:.0f}°C"


class GuardiaTermica:
    def __init__(self, gpu_suave=78, gpu_pausa=83, gpu_reanudar=70,
                 sis_pausa=92, sis_reanudar=80, retardo_suave=1.0, intervalo=10, etiqueta=""):
        self.gpu_suave, self.gpu_pausa, self.gpu_reanudar = gpu_suave, gpu_pausa, gpu_reanudar
        self.sis_pausa, self.sis_reanudar = sis_pausa, sis_reanudar
        self.retardo_suave, self.intervalo, self.etiqueta = retardo_suave, intervalo, etiqueta
        self.gpu = temp_gpu()
        self.sis = temp_sistema()
        self.n_sis = 0
        self.pausas = 0
        self.seg_pausa = 0.0
        self._fin = threading.Event()
        threading.Thread(target=self._leer, daemon=True).start()

    # ---- lectura de sensores en segundo plano
    def _leer(self):
        while not self._fin.wait(self.intervalo):
            self.gpu = temp_gpu()
            self.n_sis += 1
            if self.n_sis % 2 == 0:  # el sensor del sistema abre PowerShell: cada 2 lecturas
                self.sis = temp_sistema()
            self._log("lectura")

    def _log(self, evento):
        nuevo = not os.path.exists(LOG)
        try:
            with open(LOG, "a", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                if nuevo:
                    w.writerow(["fecha", "corrida", "evento", "gpu_c", "sistema_c"])
                w.writerow([dt.datetime.now().isoformat(timespec="seconds"), self.etiqueta, evento, self.gpu, self.sis])
        except OSError:
            pass

    def nivel(self):
        g, s = self.gpu or 0, self.sis or 0
        if g >= self.gpu_pausa or s >= self.sis_pausa:
            return "CALIENTE"
        if g >= self.gpu_suave:
            return "TIBIO"
        return "OK"

    def enfriar(self, motivo="entrenamiento", max_espera=600):
        """Bloquea hasta que GPU y sistema bajen a los umbrales de reanudar
        (o hasta max_espera segundos si el sistema ya está bajo su umbral)."""
        t0 = time.time()
        self.pausas += 1
        self._log("pausa_inicio")
        print(f"\n\033[91m[TERMICO {_hora()}] PAUSA de {motivo}: GPU {_fmt(self.gpu)} | sistema {_fmt(self.sis)} "
              f"(límites {self.gpu_pausa}/{self.sis_pausa}). Esperando a GPU <= {self.gpu_reanudar} "
              f"y sistema <= {self.sis_reanudar}...\033[0m", flush=True)
        while True:
            (self.gpu, mem), self.sis = temp_gpu_fresca(), temp_sistema()
            g, s = self.gpu or 0, self.sis or 0
            gpu_ociosa = mem is not None and mem < 50  # sin memoria en uso: no está trabajando
            if (g <= self.gpu_reanudar or gpu_ociosa) and s <= self.sis_reanudar:
                break
            if time.time() - t0 > max_espera and s <= self.sis_reanudar:
                print(f"[93m[TERMICO {_hora()}] {max_espera} s esperando solo por la GPU: se continúa.[0m", flush=True)
                break
            print(f"\033[93m[TERMICO {_hora()}] enfriando... GPU {_fmt(self.gpu)} | sistema {_fmt(self.sis)} "
                  f"| {int(time.time() - t0)} s\033[0m", flush=True)
            time.sleep(15)
        dur = time.time() - t0
        self.seg_pausa += dur
        self._log(f"pausa_fin_{int(dur)}s")
        print(f"\033[92m[TERMICO {_hora()}] Reanudando tras {int(dur)} s: GPU {_fmt(self.gpu)} | "
              f"sistema {_fmt(self.sis)}\033[0m", flush=True)

    # ---- callbacks de Ultralytics
    def _batch(self, trainer):
        n = self.nivel()
        if n == "CALIENTE":
            self.enfriar()
        elif n == "TIBIO":
            time.sleep(self.retardo_suave)

    def _epoca(self, trainer):
        n = self.nivel()
        color = {"OK": "92", "TIBIO": "93", "CALIENTE": "91"}[n]
        print(f"\033[{color}m[TERMICO {_hora()}] fin época {trainer.epoch + 1}: GPU {_fmt(self.gpu)} | "
              f"sistema {_fmt(self.sis)} | estado {n} | pausas {self.pausas} ({int(self.seg_pausa)} s)\033[0m",
              flush=True)

    def _fin_train(self, trainer):
        self._fin.set()
        self._log("fin")

    def instalar(self, model):
        model.add_callback("on_train_batch_end", self._batch)
        model.add_callback("on_train_epoch_end", self._epoca)
        model.add_callback("on_train_end", self._fin_train)
        print(f"[TERMICO] Protección activa: GPU baja ritmo >= {self.gpu_suave}°C, pausa >= {self.gpu_pausa}°C "
              f"(reanuda <= {self.gpu_reanudar}); sistema pausa >= {self.sis_pausa}°C (reanuda <= {self.sis_reanudar}). "
              f"Ahora: GPU {_fmt(self.gpu)} | sistema {_fmt(self.sis)}", flush=True)
        return self


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Muestra temperaturas o espera a que el equipo enfríe")
    p.add_argument("--esperar", action="store_true", help="bloquear hasta bajar de los umbrales de reanudar")
    p.add_argument("--gpu_reanudar", type=float, default=65)
    p.add_argument("--sis_reanudar", type=float, default=80)
    a = p.parse_args()
    (g, mem), s = temp_gpu_fresca(), temp_sistema()
    print(f"[TERMICO {_hora()}] GPU {_fmt(g)} (memoria en uso {mem} MiB) | sistema {_fmt(s)}", flush=True)
    gpu_caliente = (g or 0) > a.gpu_reanudar and not (mem is not None and mem < 50)
    if a.esperar and (gpu_caliente or (s or 0) > a.sis_reanudar):
        gt = GuardiaTermica(gpu_reanudar=a.gpu_reanudar, sis_reanudar=a.sis_reanudar, etiqueta="entre_corridas")
        gt.enfriar("inicio de la siguiente corrida")
        gt._fin.set()
