"""
Mantener OpenWhisper abierto: si la app se cae, volver a abrirla sola.

POR QUÉ: un error en código nativo (onnxruntime dentro de sherpa-onnx,
PortAudio, Qt) no es una excepción de Python: Windows cierra el proceso entero
y ningún try lo evita. MEDIDO en openwhisper.log: "Windows fatal exception:
access violation" en decode_streams el 2026-12-05, y otros cierres así antes.
El usuario se enteraba recién al apretar Ctrl+Win y ver que no pasaba nada.

Cómo: el proceso que arranca el usuario (el .exe, o `python app.py`) es este
supervisor. No importa Qt ni modelos: solo lanza la app de verdad como hijo
(`--worker`) y espera. Si el hijo termina con código 0 fue el usuario (Salir
en la bandeja, o "ya está abierto"): el supervisor también termina. Con
cualquier otro código la vuelve a abrir, avisándole con `--restarted`. Si se
cae más de MAX_RESTARTS veces en WINDOW_S, deja de insistir y lo dice: un
error que se repite al arrancar no se arregla reabriendo.

Sin dependencias del proyecto salvo config_manager (para la carpeta del log).
"""
import os
import subprocess
import sys
import time
from collections import deque

MAX_RESTARTS = 5
WINDOW_S = 300.0
WORKER_FLAG = "--worker"
RESTARTED_FLAG = "--restarted"


def _log(msg):
    """Una línea en el mismo log que la app, con el mismo formato de hora."""
    try:
        from config_manager import CONFIG_DIR
        stamp = time.strftime("%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}"
        with open(os.path.join(CONFIG_DIR, "openwhisper.log"), "a", encoding="utf-8") as f:
            f.write(f"{stamp} [supervisor] {msg}\n")
    except Exception:  # noqa: BLE001 - sin log el supervisor sigue
        pass


def _message_box(text):
    if sys.platform != "win32":
        return
    try:
        import ctypes
        MB_ICONWARNING, MB_SETFOREGROUND = 0x30, 0x10000
        ctypes.windll.user32.MessageBoxW(None, text, "OpenWhisper",
                                         MB_ICONWARNING | MB_SETFOREGROUND)
    except Exception:  # noqa: BLE001
        pass


def worker_command(script, args):
    """La línea para lanzar la app de verdad. En el .exe de PyInstaller el
    ejecutable ya ES la app; desde el código hace falta el script."""
    if getattr(sys, "frozen", False):
        return [sys.executable, WORKER_FLAG, *args]
    return [sys.executable, os.path.abspath(script), WORKER_FLAG, *args]


def run(script, args=None, _call=subprocess.call, _sleep=time.sleep,
        _now=time.monotonic, _alert=_message_box):
    """Lanza la app y la reabre mientras se caiga. Devuelve el código final."""
    args = list(sys.argv[1:] if args is None else args)
    crashes = deque()
    restarted = False
    while True:
        cmd = worker_command(script, args + ([RESTARTED_FLAG] if restarted else []))
        started = _now()
        try:
            code = _call(cmd)
        except Exception as e:  # noqa: BLE001 - no se pudo ni lanzar
            _log(f"No pude lanzar la app: {e}")
            _alert(f"OpenWhisper no pudo arrancar:\n\n{e}")
            return 1
        if code == 0:
            return 0
        now = _now()
        _log(f"La app se cerró con código {code & 0xFFFFFFFF:#010x} "
             f"tras {now - started:.0f}s; la vuelvo a abrir.")
        crashes.append(now)
        while crashes and now - crashes[0] > WINDOW_S:
            crashes.popleft()
        if len(crashes) > MAX_RESTARTS:
            _log(f"Se cayó {len(crashes)} veces en {WINDOW_S / 60:.0f} minutos; dejo de reabrirla.")
            _alert("OpenWhisper se cerró varias veces seguidas por un error y no "
                   "lo vuelvo a abrir solo.\n\nEl detalle está en "
                   "%APPDATA%\\OpenWhisper\\openwhisper.log.")
            return code
        # Si se cayó apenas arrancó, esperar un poco más: puede ser un
        # dispositivo o un archivo que todavía no está listo.
        _sleep(2.0 if now - started > 10 else 5.0)
        restarted = True
