"""supervisor.run (reabrir la app si se cae) y app_log.rotate. Sin procesos reales."""
import os

import app_log
import supervisor


class _Clock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


def _run(codes, run_s=60.0, args=()):
    """Corre el supervisor con un hijo falso que devuelve `codes` en orden."""
    clock, calls, alerts = _Clock(), [], []
    codes = iter(codes)

    def call(cmd):
        calls.append(cmd)
        clock.t += run_s
        return next(codes)

    result = supervisor.run("app.py", list(args), _call=call, _sleep=clock.sleep,
                            _now=clock.now, _alert=alerts.append)
    return result, calls, alerts


def test_clean_exit_stops_the_supervisor():
    result, calls, alerts = _run([0])
    assert result == 0 and len(calls) == 1 and not alerts
    assert "--worker" in calls[0] and "--restarted" not in calls[0]


def test_crash_is_reopened_and_told_so():
    access_violation = 0xC0000005
    result, calls, alerts = _run([access_violation, 0], args=["--batch"])
    assert result == 0 and len(calls) == 2 and not alerts
    assert "--restarted" in calls[1]
    assert "--batch" in calls[0] and "--batch" in calls[1]   # los argumentos pasan


def test_crash_loop_gives_up_and_says_so():
    # Se cae a los 3 s de arrancar, siempre: reabrir no lo arregla.
    result, calls, alerts = _run([1] * 50, run_s=3.0)
    assert result == 1
    assert len(calls) == supervisor.MAX_RESTARTS + 1
    assert len(alerts) == 1


def test_sporadic_crashes_never_give_up():
    # Una caída por hora no es un bucle: el contador se vacía con el tiempo.
    result, calls, alerts = _run([1] * 20 + [0], run_s=3600.0)
    assert result == 0 and len(calls) == 21 and not alerts


def test_log_rotation_keeps_the_previous_log(tmp_path):
    log = tmp_path / "openwhisper.log"
    log.write_text("x" * 100)
    app_log.rotate(str(log), max_bytes=50)
    assert not log.exists()
    assert (tmp_path / "openwhisper.log.1").read_text() == "x" * 100

    log.write_text("y" * 10)                       # chico: se queda
    app_log.rotate(str(log), max_bytes=50)
    assert log.read_text() == "y" * 10
    assert os.path.exists(str(log) + ".1")
