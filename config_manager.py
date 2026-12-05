import json
import os

app_data = os.environ.get('APPDATA')
if app_data:
    CONFIG_DIR = os.path.join(app_data, "OpenWhisper")
else:
    CONFIG_DIR = os.path.join(os.path.expanduser('~'), ".openwhisper")

os.makedirs(CONFIG_DIR, exist_ok=True)
CONFIG_FILE = os.path.join(CONFIG_DIR, "config.json")

DEFAULT_CONFIG = {
    "language": "es",
    "model_size": "small",
    "microphone": "default",
    # El micrófono se identifica por NOMBRE y API de audio, no por el índice:
    # el índice cambia cada vez que Windows reenumera dispositivos. Ver
    # audio_devices.py. None = predeterminado del sistema.
    "microphone_name": None,
    "microphone_hostapi": None,
    # Minutos que el micrófono queda abierto después de dictar, guardando el
    # último instante para que la próxima toma no pierda el arranque ni espere
    # a que abra. Windows muestra el indicador de micrófono mientras tanto.
    # 0 = abrir y cerrar en cada toma. Ver AudioRecorder.PREROLL_S.
    "mic_keep_open_min": 5,
    "hotkey": "ctrl+windows",
    "ducking_percentage": 30,
    "custom_vocabulary": "",
    "cpu_threads": 0,
    "beam_size": 1,
    # "segment" = decodificar cada frase mientras hablás (la espera al soltar es
    # solo la última frase). "oneshot" = todo al final, el camino viejo.
    # Solo aplica al motor whisper.
    "dictation_mode": "segment",
    # "moonshine" = streaming nativo, texto en vivo mientras hablás (modelos en
    # español bajo licencia no comercial). "whisper" = faster-whisper (MIT).
    "engine": "moonshine",
    # "hold" = dictás mientras mantenés Ctrl+Win; el texto se ve en vivo en el
    # widget y se pega al soltar. "toggle" = una pulsación empieza, otra termina;
    # cada frase se ESCRIBE en la app destino apenas cierra. El modo hold no
    # puede escribir en vivo: con Ctrl apretado las apps descartan las letras
    # inyectadas (ver text_injector.py).
    "hotkey_mode": "hold",
    # Una vez por semana, consultar si salió un modelo o una versión de
    # sherpa-onnx nueva y avisar en la bandeja. Ver update_check.py.
    "check_updates": True,
}

def load_config():
    if not os.path.exists(CONFIG_FILE):
        save_config(DEFAULT_CONFIG)
        return DEFAULT_CONFIG.copy()
    
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            config = json.load(f)
            
            # Merge with defaults in case of missing keys
            for key, value in DEFAULT_CONFIG.items():
                if key not in config:
                    config[key] = value
            return config
    except Exception as e:
        print(f"Error loading config: {e}. Using defaults.")
        return DEFAULT_CONFIG.copy()

def save_config(config):
    try:
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=4)
    except Exception as e:
        print(f"Error saving config: {e}")
