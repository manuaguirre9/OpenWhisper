"""
Elegir el micrófono por NOMBRE, no por número, y mantener a PortAudio al día.

POR QUÉ (medido en openwhisper.log, 2026-12-05): la app guardaba el micrófono
como índice de PortAudio ("microphone": 8). Ese número es la POSICIÓN en una
lista que Windows rearma cada vez que se conecta o se desconecta algo (un pedal
UltraRig, los auriculares Bluetooth, la EVO4 reenumerada como "2- Audient
EVO4"). Dos fallas salían de ahí:
  1. El 8 dejaba de existir → "A device ID has been used that is out of range"
     (55 tomas perdidas).
  2. El 8 pasaba a ser OTRO dispositivo, "Loop-back 1 (L)" de la EVO4 →
     silencio digital perfecto (pico 0.000) y 0 caracteres, sin ningún error.
Además PortAudio arma su lista UNA vez, al inicializarse: si Windows la cambia
después, el proceso sigue usando la vieja hasta reiniciar la app. Por eso
reiniciar, o cambiar de motor o de micrófono en Configuración, "a veces lo
arreglaba".

Acá:
  - `refresh()` compara la lista de entradas de Windows (waveIn, ~1 ms) con la
    de la última vez y, si cambió, reinicializa PortAudio (~60 ms).
  - `resolve()` busca el micrófono guardado por nombre y API; tolera el "2- "
    que agrega Windows al reenumerar y los nombres que MME corta a 31 letras.
    Si no está conectado, cae al predeterminado del sistema y lo dice.

Sin Qt: lo usan la grabadora y la ventana de Configuración.
"""
import re
import sys
import threading
from dataclasses import dataclass
from typing import List, Optional

import sounddevice as sd

# Reinicializar PortAudio mientras otro hilo consulta dispositivos o tiene un
# stream abierto es un crash nativo. Todo pasa por este lock.
PA_LOCK = threading.RLock()
_last_signature = None
_busy = False            # la grabadora tiene un stream abierto: no reinicializar

# Si el guardado no aparece en su API, se prueba en este orden.
_HOSTAPI_ORDER = ("MME", "Windows DirectSound", "Windows WASAPI", "Windows WDM-KS")
_MME_MAX_NAME = 31       # MME corta los nombres a 31 caracteres
_INSTANCE_TAG = re.compile(r"\b\d+-\s*")    # el "2- " de "(2- Audient EVO4)"


@dataclass
class InputDevice:
    index: int
    name: str
    hostapi: str
    channels: int

    @property
    def label(self) -> str:
        return f"{self.name} ({self.hostapi})"


@dataclass
class Resolved:
    index: Optional[int]     # None = predeterminado del sistema
    label: str               # para el log y los avisos
    hostapi: str = ""
    # "default" (eligió el predeterminado), "exact", "renamed" (mismo
    # micrófono con otro nombre o en otra API), "missing" (no está conectado:
    # se usa el predeterminado), "legacy" (config vieja con índice).
    status: str = "exact"
    wanted: str = ""         # lo que el usuario había elegido
    name: str = ""           # nombre crudo del que se abrió ("" = predeterminado)


# ----------------------------------------------------------- lista de Windows --

def windows_input_signature():
    """Nombres de las entradas según Windows, en orden. Cuesta ~1 ms.

    Es MME (waveIn), que es justo la lista cuyos índices se corren. None fuera
    de Windows o si la llamada falla: en ese caso `refresh` no puede detectar
    cambios y solo reinicializa cuando se lo fuerza."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        import ctypes.wintypes as w

        class WAVEINCAPSW(ctypes.Structure):
            _fields_ = [("wMid", w.WORD), ("wPid", w.WORD), ("vDriverVersion", w.UINT),
                        ("szPname", w.WCHAR * 32), ("dwFormats", w.DWORD),
                        ("wChannels", w.WORD), ("wReserved1", w.WORD)]

        winmm = ctypes.windll.winmm
        names = []
        for i in range(winmm.waveInGetNumDevs()):
            caps = WAVEINCAPSW()
            if winmm.waveInGetDevCapsW(i, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
                names.append(caps.szPname)
            else:
                names.append("?")
        return tuple(names)
    except Exception:  # noqa: BLE001
        return None


def set_busy(busy: bool):
    """La grabadora avisa cuándo tiene un stream abierto. Mientras tanto
    `refresh` no reinicializa: PortAudio cerraría ese stream por debajo."""
    global _busy
    with PA_LOCK:
        _busy = busy


def refresh(force: bool = False) -> bool:
    """Reinicializa PortAudio si Windows cambió su lista de entradas.

    True si reinicializó. La primera llamada del proceso reinicializa siempre:
    PortAudio se inicializó al importar sounddevice y no sabemos qué vio."""
    global _last_signature
    sig = windows_input_signature()
    with PA_LOCK:
        if _busy:
            return False
        first = _last_signature is None
        if not force and not first and sig is not None and sig == _last_signature:
            return False
        try:
            sd._terminate()
        except Exception as exc:  # noqa: BLE001 - puede no estar inicializado
            print(f"[Audio] PortAudio terminate: {exc}")
        sd._initialize()
        changed = not first and sig != _last_signature
        _last_signature = sig if sig is not None else ()
    if changed:
        print(f"[Audio] Windows cambió la lista de micrófonos; PortAudio al día ({len(sig or ())} entradas MME).")
    elif force:
        print("[Audio] PortAudio reinicializado.")
    return True


def list_inputs() -> List[InputDevice]:
    """Las entradas que PortAudio ve ahora mismo (llamar `refresh` antes)."""
    with PA_LOCK:
        apis = [a["name"] for a in sd.query_hostapis()]
        out = []
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                out.append(InputDevice(i, d["name"], apis[d["hostapi"]], d["max_input_channels"]))
        return out


def default_input() -> Optional[InputDevice]:
    with PA_LOCK:
        try:
            d = sd.query_devices(kind="input")
            api = sd.query_hostapis(d["hostapi"])["name"]
            return InputDevice(d["index"], d["name"], api, d["max_input_channels"])
        except Exception:  # noqa: BLE001
            return None


# ------------------------------------------------------------- preferencia --

def pref_from_config(cfg: dict):
    """Lo que el usuario eligió, en la forma que entiende `resolve`."""
    name = cfg.get("microphone_name")
    if name:
        return {"name": name, "hostapi": cfg.get("microphone_hostapi") or ""}
    mic = cfg.get("microphone", "default")
    if mic in (None, "", "default"):
        return "default"
    try:
        return int(mic)          # config vieja: solo el índice
    except (TypeError, ValueError):
        return "default"


def _key(name: str) -> str:
    return _INSTANCE_TAG.sub("", name or "").strip().casefold()


def _same_device(saved: str, candidate: str) -> int:
    """0 = no es; 3 = mismo nombre; 2 = mismo salvo el "N- " de Windows;
    1 = uno es el nombre cortado a 31 letras (MME) del otro."""
    if saved == candidate:
        return 3
    if not _key(saved) or not _key(candidate):
        return 0
    if _key(saved) == _key(candidate):
        return 2
    short_raw, long_raw = sorted((saved, candidate), key=len)
    if len(short_raw) >= _MME_MAX_NAME and _key(long_raw).startswith(_key(short_raw)):
        return 1
    return 0


def match(name: str, hostapi: str, devices: List[InputDevice]) -> Optional[InputDevice]:
    """El dispositivo que mejor corresponde a (name, hostapi), o None."""
    best, best_score = None, None
    for d in devices:
        similarity = _same_device(name, d.name)
        if not similarity:
            continue
        same_api = 1 if d.hostapi == hostapi else 0
        api_rank = _HOSTAPI_ORDER.index(d.hostapi) if d.hostapi in _HOSTAPI_ORDER else len(_HOSTAPI_ORDER)
        score = (same_api, similarity, -api_rank)
        if best_score is None or score > best_score:
            best, best_score = d, score
    return best


def resolve(pref, devices: Optional[List[InputDevice]] = None) -> Resolved:
    """Índice de PortAudio para la preferencia guardada, con la lista de ahora."""
    if devices is None:
        devices = list_inputs()

    def _default(status, wanted=""):
        d = default_input()
        label = d.label if d else "predeterminado del sistema"
        return Resolved(None, label, d.hostapi if d else "", status, wanted)

    if pref in (None, "", "default"):
        return _default("default")

    if isinstance(pref, int):
        for d in devices:
            if d.index == pref:
                return Resolved(d.index, d.label, d.hostapi, "legacy", d.label, d.name)
        return _default("missing", f"índice {pref}")

    name, hostapi = pref.get("name", ""), pref.get("hostapi", "")
    wanted = f"{name} ({hostapi})" if hostapi else name
    d = match(name, hostapi, devices)
    if d is None:
        return _default("missing", wanted)
    status = "exact" if (d.name == name and d.hostapi == hostapi) else "renamed"
    return Resolved(d.index, d.label, d.hostapi, status, wanted, d.name)
