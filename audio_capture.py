import threading
import time
from collections import deque

import sounddevice as sd
import numpy as np
import queue

import audio_devices


class MicError(RuntimeError):
    """No se pudo abrir ningún micrófono. El mensaje es para el usuario."""


class HighPass:
    """Pasa-altos Butterworth de 4º orden (dos biquads), con estado entre bloques.

    Por qué: MEDIDO en las entradas del usuario (Audient EVO4, "Mic | Line 2"
    y también la 1/2), hay un zumbido de 50 Hz con armónico en 100 Hz a
    -23 dBFS, más fuerte que la voz; y Silero lo marca como habla continua.
    Un 2º orden a 80 Hz lo bajaba solo ~8 dB; el 4º orden a 100 Hz lo baja
    ~24 dB. Por debajo de 100 Hz de la voz solo queda parte del fundamental
    grave, que a los modelos de ASR no les hace falta (la telefonía corta
    en 300 Hz).
    """

    def __init__(self, cutoff_hz=100.0, sample_rate=16000):
        import math
        w0 = 2.0 * math.pi * cutoff_hz / sample_rate
        cos_w0, sin_w0 = math.cos(w0), math.sin(w0)
        # Butterworth de 4º orden = dos secciones de 2º orden con Q 0.5412 y 1.3066.
        self._sections = []
        for q in (0.54119610, 1.30656296):
            alpha = sin_w0 / (2.0 * q)
            a0 = 1.0 + alpha
            b = np.array([(1.0 + cos_w0) / 2.0, -(1.0 + cos_w0), (1.0 + cos_w0) / 2.0]) / a0
            a = np.array([-2.0 * cos_w0, 1.0 - alpha]) / a0
            self._sections.append([b, a, np.zeros(2)])

    def reset(self):
        for sec in self._sections:
            sec[2][:] = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        """Direct Form II transpuesta, muestra a muestra. Bloques de 100ms
        (1600 muestras) tardan ~2ms en Python; no vale la pena scipy."""
        y = np.asarray(x, dtype=np.float64)
        for sec in self._sections:
            (b0, b1, b2), (a1, a2), z = sec[0], sec[1], sec[2]
            z1, z2 = z
            out = np.empty_like(y)
            for i in range(len(y)):
                xi = y[i]
                yi = b0 * xi + z1
                z1 = b1 * xi - a1 * yi + z2
                z2 = b2 * xi - a2 * yi
                out[i] = yi
            z[0], z[1] = z1, z2
            y = out
        return y.astype(np.float32)


class AudioRecorder:
    # Roughly normalizes RMS into [0, 1]. Lower divisor = more sensitive
    # bars: normal speech (RMS ~0.04-0.08) now lands in the 60-100% range
    # instead of 25-50%, so peaks really show.
    _RMS_NORM = 0.06
    _LEVEL_HISTORY = 64

    # Vigilante del stream (ver _watch). Si durante SILENT_AFTER_S el pico no
    # pasa de DEAD_PEAK, el stream está abierto contra algo que no es un
    # micrófono. MEDIDO 2026-12-05 en la EVO4: el "Loop-back 1 (L)" al que
    # apuntaba el índice viejo manda solo ±1 bit de dither (pico 3e-5, tres
    # valores distintos); el "Mic | Line 2" callado tiene pico 1e-2..5e-2 (el
    # zumbido de 50 Hz, ver HighPass) y su primera muestra llega a los 31 ms.
    # -80 dBFS deja dos órdenes de magnitud de margen a cada lado.
    SILENT_AFTER_S = 0.6
    DEAD_PEAK = 1e-4
    # Sin ningún callback durante este tiempo = el driver dejó de mandar audio
    # (se desconectó el USB en medio de la toma).
    STALL_AFTER_S = 1.2

    def __init__(self, sample_rate=16000, highpass_hz=100.0, on_problem=None):
        self.sample_rate = sample_rate
        # Ver HighPass. 0/None lo desactiva.
        self._hp = HighPass(highpass_hz, sample_rate) if highpass_hz else None
        self.q = queue.Queue()
        self.is_recording = False
        self.audio_data = []
        self.stream = None
        # Avisos para el usuario (callable(str)). Los pone el orquestador.
        self.on_problem = on_problem
        # Qué se abrió de verdad en esta toma, para el log.
        self.device_label = "?"
        self._pref = "default"

        # Abrir/cerrar el stream: lo hacen stop_recording y el vigilante, que
        # puede estar reabriéndolo justo cuando el usuario suelta.
        self._stream_lock = threading.Lock()
        self._take = 0              # cambia en cada start/stop: frena al vigilante viejo
        self._opened_at = 0.0
        self._last_cb = 0.0
        self._cb_frames = 0
        self._heard_signal = False

        # Recent RMS values for the UI waveform. Updated from the audio
        # callback (PortAudio thread), read from the Qt UI thread, so it
        # needs locking.
        self._levels_lock = threading.Lock()
        self._levels = deque(maxlen=self._LEVEL_HISTORY)

        # El dictado por segmentos consume audio MIENTRAS se graba, así que la
        # cola la vacían dos lados (ese consumidor y stop_recording). El lock
        # serializa el drenaje: sin él los bloques podrían quedar en
        # audio_data en otro orden que el que se habló.
        self._drain_lock = threading.Lock()

    def _callback(self, indata, frames, time_info, status):
        """Called by sounddevice for each audio block (PortAudio thread)."""
        if status:
            print(f"Audio status: {status}")
        if not self.is_recording:
            return

        self._last_cb = time.monotonic()
        self._cb_frames += frames
        if not self._heard_signal and float(np.max(np.abs(indata))) > self.DEAD_PEAK:
            self._heard_signal = True

        chunk = indata.copy()
        if self._hp is not None:
            flat = self._hp.process(chunk[:, 0].astype(np.float32))
            chunk = flat.reshape(-1, 1).astype(np.float32)
        self.q.put(chunk)

        # Compute RMS for the waveform overlay. Cheap (one mean+sqrt per block).
        rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
        norm = min(1.0, rms / self._RMS_NORM)
        with self._levels_lock:
            self._levels.append(norm)

    def drain_new(self) -> np.ndarray:
        """Pasa a `audio_data` lo que el callback haya encolado y lo devuelve.

        Para consumir audio mientras la grabación sigue viva. `audio_data` sigue
        acumulando TODO, así que `stop_recording()` devuelve la grabación
        completa igual: quien consuma en vivo tiene que llevar su propia cuenta
        de cuánto ya procesó.
        """
        new = []
        with self._drain_lock:
            while not self.q.empty():
                chunk = self.q.get()
                self.audio_data.append(chunk)
                new.append(chunk)
        if not new:
            return np.array([], dtype=np.float32)
        return np.concatenate(new, axis=0).flatten()

    # ------------------------------------------------------------- stream --

    def _problem(self, msg):
        print(f"[AudioRecorder] {msg}")
        if self.on_problem is not None:
            try:
                self.on_problem(msg)
            except Exception:  # noqa: BLE001 - un aviso nunca rompe la toma
                pass

    def _open(self, res):
        """Abre y arranca el stream sobre `res` (un audio_devices.Resolved)."""
        extra = None
        if "WASAPI" in (res.hostapi or ""):
            # WASAPI compartido solo acepta la frecuencia nativa del
            # dispositivo (44,1/48 kHz) salvo que se le pida convertir.
            extra = sd.WasapiSettings(auto_convert=True)
        with audio_devices.PA_LOCK:
            stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                callback=self._callback,
                dtype='float32',
                device=res.index,
                extra_settings=extra,
            )
            try:
                stream.start()
            except Exception:
                stream.close()
                raise
        self.stream = stream
        audio_devices.set_busy(True)
        self.device_label = res.label
        self._opened_at = self._last_cb = time.monotonic()
        self._cb_frames = 0
        self._heard_signal = False

    def _close(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception as e:  # noqa: BLE001
                print(f"[AudioRecorder] Error closing stream: {e}")
            finally:
                self.stream = None
        audio_devices.set_busy(False)

    def _open_best(self, force_refresh=False):
        """Abre el micrófono elegido; si falla, con la lista de Windows
        recién leída; y si tampoco, el predeterminado del sistema. Llamar con
        `_stream_lock` tomado y sin stream abierto."""
        errors = []
        res = None
        for force in ((True,) if force_refresh else (False, True)):
            try:
                audio_devices.refresh(force=force)
                res = audio_devices.resolve(self._pref)
                self._open(res)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{res.label if res else '?'}: {e}")
                continue
            if res.status == "missing":
                self._problem(f"No encuentro el micrófono «{res.wanted}». Uso {res.label}.")
            elif res.status == "renamed":
                print(f"[AudioRecorder] «{res.wanted}» ahora se llama {res.label}.")
            return res

        if res is not None and res.index is not None:
            try:
                fallback = audio_devices.resolve("default")
                self._open(fallback)
                self._problem(f"No pude abrir {res.label}. Uso {fallback.label}.")
                return fallback
            except Exception as e:  # noqa: BLE001
                errors.append(f"predeterminado: {e}")
        print(f"[AudioRecorder] No pude abrir ningún micrófono: {' | '.join(errors)}")
        raise MicError("No pude abrir el micrófono. ¿Está conectado?")

    def start_recording(self, device=None):
        """Empieza a grabar. `device` es la preferencia del usuario: lo que
        devuelve audio_devices.pref_from_config (nombre + API), un índice de una
        config vieja, o "default"/None. Levanta MicError si no hay forma."""
        print(f"[AudioRecorder] Starting recording ({device})...")
        self.audio_data = []
        if self._hp is not None:
            self._hp.reset()

        while not self.q.empty():
            self.q.get()
        with self._levels_lock:
            self._levels.clear()

        self._pref = device if device is not None else "default"
        with self._stream_lock:
            self._take += 1
            take = self._take
            self._close()                 # por si quedó uno de una toma rota
            self.is_recording = True
            try:
                self._open_best()
            except Exception:
                self.is_recording = False
                raise
        threading.Thread(target=self._watch, args=(take,), daemon=True,
                         name="mic-watchdog").start()

    def _watch(self, take):
        """Mientras dura la toma, revisa que el stream mande audio de verdad.

        Si en los primeros instantes solo llegan ceros exactos, o si dejan de
        llegar bloques, reabre el micrófono UNA vez con la lista de Windows
        recién leída. Es lo que antes había que hacer a mano reiniciando la app.
        """
        retried = False
        while True:
            time.sleep(0.1)
            if not self.is_recording or take != self._take:
                return
            now = time.monotonic()
            frames_needed = int(self.SILENT_AFTER_S * self.sample_rate)
            silent = self._cb_frames >= frames_needed and not self._heard_signal
            stalled = now - self._last_cb > self.STALL_AFTER_S
            if not (silent or stalled):
                continue
            what = "solo manda silencio" if silent else "dejó de mandar audio"
            if retried:
                self._problem(f"El micrófono {self.device_label} {what}. "
                              "Revisá que esté conectado y no esté muteado.")
                return
            retried = True
            print(f"[AudioRecorder] {self.device_label} {what}; lo reabro.")
            with self._stream_lock:
                if not self.is_recording or take != self._take:
                    return
                self._close()
                try:
                    self._open_best(force_refresh=True)
                except Exception as e:  # noqa: BLE001
                    self._problem(str(e))
                    return
            print(f"[AudioRecorder] Reabierto: {self.device_label}")

    def stop_recording(self) -> np.ndarray:
        print("[AudioRecorder] Stopping recording...")
        self.is_recording = False

        with self._stream_lock:
            self._take += 1               # el vigilante de esta toma se va
            self._close()

        with self._drain_lock:
            while not self.q.empty():
                self.audio_data.append(self.q.get())

        if len(self.audio_data) > 0:
            return np.concatenate(self.audio_data, axis=0).flatten()

        return np.array([], dtype=np.float32)

    def get_latest_level(self) -> float:
        """
        Lightly smoothed estimate of the most recent input level (0..1).
        Used by the UI to drive a VU-meter-style equalizer where all bars
        react to the *current* loudness instead of audio history.
        """
        with self._levels_lock:
            if not self._levels:
                return 0.0
            tail = list(self._levels)[-3:]
        return sum(tail) / len(tail)

    def get_levels(self, n: int) -> np.ndarray:
        """
        Snapshot of the most recent RMS values, padded/truncated to size n.
        Oldest first, newest last (so bars scroll from right to left visually).
        Returns an array of zeros if no audio has been captured yet.
        """
        with self._levels_lock:
            levels = list(self._levels)

        out = np.zeros(n, dtype=np.float32)
        if not levels:
            return out

        if len(levels) <= n:
            out[-len(levels):] = levels
        else:
            out[:] = levels[-n:]
        return out
