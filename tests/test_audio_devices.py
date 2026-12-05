"""
Elegir el micrófono por nombre (audio_devices) y el vigilante del stream
(AudioRecorder._watch). Sin hardware: listas de dispositivos copiadas del log
real del usuario, y un sounddevice falso.
"""
import time

import numpy as np
import pytest

import audio_devices as ad
from audio_devices import InputDevice


def _devs(*rows):
    return [InputDevice(i, name, api, ch) for i, name, api, ch in rows]


# Lo que veía PortAudio cuando la app guardó el índice 4…
BEFORE = _devs(
    (1, "Mic | Line 1/2 (Audient EVO4)", "MME", 2),
    (4, "Mic | Line 2 (Audient EVO4)", "MME", 1),
)
# …y después de que Windows reenumerara la EVO4 y apareciera un pedal.
AFTER = _devs(
    (1, "Line (2- UltraRig Audio)", "MME", 2),
    (2, "Loop-back 1/2 (2- Audient EVO4)", "MME", 2),
    (3, "Mic | Line 1/2 (2- Audient EVO4", "MME", 2),       # MME corta a 31
    (7, "Loop-back 1 (L) (2- Audient EVO", "MME", 1),
    (8, "Mic | Line 2 (2- Audient EVO4)", "MME", 1),
    (19, "Mic | Line 1/2 (2- Audient EVO4)", "Windows DirectSound", 2),
    (24, "Mic | Line 2 (2- Audient EVO4)", "Windows DirectSound", 1),
    (45, "Mic | Line 2 (2- Audient EVO4)", "Windows WASAPI", 1),
)


@pytest.fixture(autouse=True)
def _no_default(monkeypatch):
    monkeypatch.setattr(ad, "default_input", lambda: InputDevice(0, "Mapper", "MME", 2))


def test_exact_name_and_api():
    res = ad.resolve({"name": "Mic | Line 2 (2- Audient EVO4)", "hostapi": "MME"}, AFTER)
    assert (res.index, res.status) == (8, "exact")


def test_survives_windows_renumbering_the_device():
    """El caso del log: guardado como "(Audient EVO4)", hoy es "(2- Audient EVO4)"
    y está en otra posición. Tiene que ir al 8, nunca al loop-back."""
    res = ad.resolve({"name": "Mic | Line 2 (Audient EVO4)", "hostapi": "MME"}, AFTER)
    assert (res.index, res.status) == (8, "renamed")


def test_prefers_saved_hostapi():
    res = ad.resolve({"name": "Mic | Line 2 (2- Audient EVO4)", "hostapi": "Windows WASAPI"}, AFTER)
    assert res.index == 45


def test_mme_truncated_name_matches_full_name():
    res = ad.resolve({"name": "Mic | Line 1/2 (2- Audient EVO4)", "hostapi": "MME"}, AFTER)
    assert res.index == 3


def test_truncation_does_not_confuse_siblings():
    """"Loop-back 1 (L)" y "Loop-back 1/2" comparten prefijo pero no son el mismo."""
    res = ad.resolve({"name": "Loop-back 1/2 (2- Audient EVO4)", "hostapi": "MME"}, AFTER)
    assert res.index == 2


def test_missing_device_falls_back_to_default():
    res = ad.resolve({"name": "Headset (WH-1000XM4)", "hostapi": "MME"}, AFTER)
    assert res.index is None and res.status == "missing"
    assert "WH-1000XM4" in res.wanted


def test_legacy_index_still_works_and_reports_name():
    res = ad.resolve(8, AFTER)
    assert (res.index, res.status, res.name) == (8, "legacy", "Mic | Line 2 (2- Audient EVO4)")
    assert ad.resolve(99, AFTER).status == "missing"


def test_pref_from_config():
    assert ad.pref_from_config({"microphone": "default"}) == "default"
    assert ad.pref_from_config({"microphone": 8}) == 8
    assert ad.pref_from_config({"microphone": "name", "microphone_name": "X", "microphone_hostapi": "MME"}) \
        == {"name": "X", "hostapi": "MME"}
    assert ad.pref_from_config({"microphone": "name", "microphone_name": None}) == "default"


def test_refresh_only_reinitializes_when_windows_list_changes(monkeypatch):
    calls = []
    monkeypatch.setattr(ad.sd, "_terminate", lambda: calls.append("t"))
    monkeypatch.setattr(ad.sd, "_initialize", lambda: calls.append("i"))
    sig = {"v": ("a", "b")}
    monkeypatch.setattr(ad, "windows_input_signature", lambda: sig["v"])
    monkeypatch.setattr(ad, "_last_signature", None)
    monkeypatch.setattr(ad, "_busy", False)

    assert ad.refresh() is True          # primera vez: siempre
    assert ad.refresh() is False         # nada cambió
    sig["v"] = ("a", "b", "UltraRig")
    assert ad.refresh() is True          # se conectó algo
    ad.set_busy(True)
    sig["v"] = ("a",)
    assert ad.refresh(force=True) is False   # stream abierto: no se toca
    ad.set_busy(False)
    assert calls == ["t", "i", "t", "i"]


# ------------------------------------------------------------ vigilante --

class _FakeStream:
    """InputStream falso: un hilo que llama al callback con lo que diga `make`."""
    opened = []

    def __init__(self, samplerate, channels, callback, dtype, device, extra_settings=None):
        self.cb, self.device = callback, device
        self.running = False
        _FakeStream.opened.append(device)

    def start(self):
        import threading
        self.running = True
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        silent = self.device == 7        # el "loop-back": ±1 bit de dither, como el real
        rng = np.random.default_rng(0)
        while self.running:
            block = (rng.integers(-1, 2, (160, 1)) / 32768).astype(np.float32) if silent else \
                np.random.default_rng().normal(0, 0.01, (160, 1)).astype(np.float32)
            self.cb(block, 160, None, None)
            time.sleep(0.01)

    def stop(self):
        self.running = False
        self.t.join()

    def close(self):
        pass


def test_watchdog_reopens_a_stream_that_only_sends_zeros(monkeypatch):
    import audio_capture

    _FakeStream.opened = []
    monkeypatch.setattr(audio_capture.sd, "InputStream", _FakeStream)
    monkeypatch.setattr(ad, "refresh", lambda force=False: True)
    # La primera resolución da el índice muerto (7); la lista refrescada, el bueno (8).
    answers = iter([ad.Resolved(7, "Loop-back"), ad.Resolved(8, "Mic | Line 2")])
    monkeypatch.setattr(ad, "resolve", lambda pref, devices=None: next(answers))

    problems = []
    rec = audio_capture.AudioRecorder(highpass_hz=None, on_problem=problems.append)
    rec.SILENT_AFTER_S = 0.2
    rec.start_recording({"name": "Mic | Line 2", "hostapi": "MME"})
    deadline = time.monotonic() + 3
    while rec.device_label != "Mic | Line 2" and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.2)
    audio = rec.stop_recording()

    assert _FakeStream.opened == [7, 8]
    assert rec.device_label == "Mic | Line 2"
    assert np.any(audio)                 # llegó audio de verdad después de reabrir
    assert problems == []


def test_open_failure_falls_back_to_default(monkeypatch):
    import audio_capture

    class _Broken(_FakeStream):
        def __init__(self, *a, device=None, **k):
            if device == 8:
                raise RuntimeError("A device ID has been used that is out of range")
            super().__init__(*a, device=device, **k)

    _FakeStream.opened = []
    monkeypatch.setattr(audio_capture.sd, "InputStream", _Broken)
    monkeypatch.setattr(ad, "refresh", lambda force=False: True)
    monkeypatch.setattr(ad, "resolve", lambda pref, devices=None:
                        ad.Resolved(None, "Mapper", status="default") if pref == "default"
                        else ad.Resolved(8, "Mic | Line 2"))
    problems = []
    rec = audio_capture.AudioRecorder(highpass_hz=None, on_problem=problems.append)
    rec.start_recording({"name": "Mic | Line 2", "hostapi": "MME"})
    rec.stop_recording()
    assert _FakeStream.opened == [None]
    assert problems and "Uso Mapper" in problems[0]


def test_nothing_opens_raises_mic_error(monkeypatch):
    import audio_capture

    class _Dead(_FakeStream):
        def __init__(self, *a, **k):
            raise RuntimeError("no hay nada")

    monkeypatch.setattr(audio_capture.sd, "InputStream", _Dead)
    monkeypatch.setattr(ad, "refresh", lambda force=False: True)
    monkeypatch.setattr(ad, "resolve", lambda pref, devices=None: ad.Resolved(8, "X"))
    rec = audio_capture.AudioRecorder(highpass_hz=None)
    with pytest.raises(audio_capture.MicError):
        rec.start_recording({"name": "X", "hostapi": "MME"})
    assert rec.is_recording is False
    assert len(rec.stop_recording()) == 0    # soltar después no rompe


# ------------------------------------------------------- micrófono tibio --

def _warm_recorder(monkeypatch, keep_open_s, sig=None):
    import audio_capture

    _FakeStream.opened = []
    sig = sig if sig is not None else {"v": ("EVO4",)}
    monkeypatch.setattr(audio_capture.sd, "InputStream", _FakeStream)
    monkeypatch.setattr(ad, "refresh", lambda force=False: True)
    monkeypatch.setattr(ad, "resolve", lambda pref, devices=None: ad.Resolved(8, "Mic | Line 2"))
    monkeypatch.setattr(ad, "windows_input_signature", lambda: sig["v"])
    rec = audio_capture.AudioRecorder(highpass_hz=None, keep_open_s=keep_open_s)
    rec.JANITOR_PERIOD_S = 0.05
    return rec, sig


def _wait(cond, timeout=3.0):
    deadline = time.monotonic() + timeout
    while not cond() and time.monotonic() < deadline:
        time.sleep(0.02)
    return cond()


def test_warm_stream_is_reused_and_brings_the_preroll(monkeypatch):
    rec, _ = _warm_recorder(monkeypatch, keep_open_s=10)
    pref = {"name": "Mic | Line 2", "hostapi": "MME"}
    rec.start_recording(pref)
    time.sleep(0.1)
    rec.stop_recording()
    time.sleep(0.5)                       # tibio: junta pre-roll
    rec.start_recording(pref)
    audio = rec.stop_recording()          # casi sin grabar: lo que hay es el pre-roll

    assert _FakeStream.opened == [8]      # se abrió una sola vez
    assert len(audio) >= int(rec.PREROLL_S * 16000) - 160
    assert len(audio) < int(rec.PREROLL_S * 16000) + 16000 * 0.2
    rec.close()
    assert rec.stream is None


def test_keep_open_zero_closes_like_before(monkeypatch):
    rec, _ = _warm_recorder(monkeypatch, keep_open_s=0)
    rec.start_recording("default")
    rec.stop_recording()
    assert rec.stream is None


def test_warm_stream_closes_after_idle(monkeypatch):
    rec, _ = _warm_recorder(monkeypatch, keep_open_s=0.2)
    rec.start_recording("default")
    rec.stop_recording()
    assert rec.stream is not None
    assert _wait(lambda: rec.stream is None)


def test_warm_stream_closes_when_windows_list_changes(monkeypatch):
    rec, sig = _warm_recorder(monkeypatch, keep_open_s=60)
    rec.start_recording("default")
    rec.stop_recording()
    sig["v"] = ("EVO4", "UltraRig")       # se conectó un pedal
    assert _wait(lambda: rec.stream is None)
    rec.start_recording("default")        # la toma siguiente abre de nuevo
    rec.stop_recording()
    rec.close()
    assert _FakeStream.opened == [8, 8]


def test_warm_stream_not_reused_for_another_microphone(monkeypatch):
    rec, _ = _warm_recorder(monkeypatch, keep_open_s=60)
    rec.start_recording({"name": "A", "hostapi": "MME"})
    rec.stop_recording()
    rec.start_recording({"name": "B", "hostapi": "MME"})
    rec.stop_recording()
    rec.close()
    assert _FakeStream.opened == [8, 8]
