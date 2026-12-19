"""No trainer is launched. Real Windows tests use only short sleeping processes."""
from contextlib import contextmanager
import json
import os
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import walter_night as night


@pytest.fixture
def sim(tmp_path, monkeypatch):
    t = SimpleNamespace(now=1700000000., codes=[0], commands=[], cleaned=[], stops=[])
    t.time = t.monotonic = lambda: t.now
    t.sleep = lambda sec: setattr(t, "now", t.now + sec)
    t.sample = dict(cpu_c=74., gpu_c=45, gpu_pct=10, zone="fake", ac=True, ram_gib=4.,
                    commit_gib=5., disk_gib=90., vram_gib=4.)
    monkeypatch.setattr(night, "time", t)
    monkeypatch.setattr(night.pace, "checked_meter", lambda root: object())
    monkeypatch.setattr(night, "resources", lambda *args: t.sample)

    @contextmanager
    def fake_tree(root, command, env, remaining):
        assert env["NIGHT_SECONDS"] == "120"
        assert remaining() <= 120
        assert command[:5] == [sys.executable, "-B", "-u", "walter_train.py", "--run-dir"]
        assert command[5] == str(tmp_path)
        t.commands.append(command)
        result = t.codes.pop(0)
        try:
            yield 4, result if callable(result) else lambda: result
        finally:
            t.cleaned.append(t.now)

    monkeypatch.setattr(night, "child_tree", fake_tree)
    t.session = night.session(tmp_path, 120)
    t.run = lambda: night.supervise(tmp_path, t.session, [4, 5])
    t.exit = lambda: json.loads((tmp_path / "exit.json").read_text())
    return t


def test_deadline_includes_resource_wait_and_restart(sim, tmp_path):
    sim.sample["gpu_c"] = 57
    sim.sleep(22)
    old = sim.session.copy()
    assert night.session(tmp_path, night.MAX_SECONDS) == old
    assert sim.run() == 0 and not sim.commands
    assert sim.now <= old["deadline"]
    assert sim.exit()["state"] == "deadline"
    sim.sleep(60)
    assert sim.run() == 0 and not sim.commands


@pytest.mark.parametrize("key,bad", [("deadline", float("nan")), ("seconds", 30000),
                                      ("run_dir", "other"), ("attempts", -1), ("kind", "other")])
def test_invalid_session_cannot_extend_time(sim, tmp_path, key, bad):
    (tmp_path / "session.json").write_text(json.dumps(dict(sim.session, **{key: bad})))
    with pytest.raises(ValueError):
        night.session(tmp_path, 120)


def test_cannot_adopt_arbitrary_training_directory(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    with pytest.raises(ValueError, match="without a Walter session"):
        night.session(tmp_path, 28800)
    with pytest.raises(ValueError, match="duration"):
        night.session(tmp_path, 28801)


@pytest.mark.parametrize("marker", ["STOP", "STOP.txt", "thermal.flag"])
def test_preexisting_stop_markers_are_preserved(sim, tmp_path, marker):
    (tmp_path / marker).write_text("user")
    assert sim.run() == 0 and not sim.commands
    assert (tmp_path / marker).read_text() == "user"


def test_retry_from_atomic_checkpoint_only(sim, tmp_path):
    def yielded():
        (tmp_path / "checkpoints").mkdir()
        (tmp_path / "checkpoints/latest.pt").write_bytes(b"saved")
        return 75
    sim.codes = [yielded, 0]
    assert sim.run() == 0
    first, second = sim.commands
    assert first[-1] == str(sim.session["deadline"])
    assert second == first + ["--resume"]
    assert len(sim.cleaned) == 2 and sim.exit()["latest"]
    assert night.session(tmp_path, 28800)["attempts"] == 2


@pytest.mark.parametrize("code", [1, 2, 3, 127])
def test_configuration_or_training_errors_stop_without_retry(sim, tmp_path, code):
    sim.codes = [code]
    assert sim.run() == 1
    assert sim.exit()["returncode"] == code and len(sim.cleaned) == 1
    assert (tmp_path / "STOP").exists()


def test_retry_budget_bounded(sim, tmp_path):
    sim.codes = [75, 0xC0000005, 75]
    assert sim.run() == 1
    assert len(sim.cleaned) == 3
    assert "restart limit" in sim.exit()["reason"]
    assert night.session(tmp_path, 28800)["attempts"] == 3


def test_no_checkpoint_with_progress_is_an_error(sim, tmp_path):
    (tmp_path / "progress.jsonl").write_text("{}")
    assert sim.run() == 1 and not sim.commands
    assert "missing checkpoint" in sim.exit()["reason"]


def test_graceful_stop_waits_for_child(sim, tmp_path):
    def running():
        if sim.now > sim.session["start"] + 1:
            night.request_stop(tmp_path, "user")
        return 0 if sim.now > sim.session["start"] + 4 else None
    sim.codes = [running]
    assert sim.run() == 0
    assert sim.exit()["state"] == "stopped" and sim.exit()["returncode"] == 0
    assert sim.now < sim.session["start"] + 6
    assert "user" in (tmp_path / "STOP").read_text()


def test_hung_child_reaped_before_hard_limit(sim, tmp_path):
    sim.codes = [None]
    assert sim.run() == 0
    assert sim.cleaned == [sim.session["deadline"]]
    assert sim.exit()["state"] == "deadline"
    assert sim.exit()["forced_stop"]
    assert "deadline" in (tmp_path / "STOP").read_text()


def test_trip_during_shutdown_grace(sim, tmp_path):
    def waiting():
        if sim.now >= sim.session["deadline"] - 9:
            sim.sample["ac"] = False
    sim.codes = [waiting]
    assert sim.run() == 1 and len(sim.cleaned) == 1
    assert sim.now < sim.session["deadline"]
    assert "AC power" in sim.exit()["reason"]


def test_exit_error_at_deadline_not_reported_as_success(sim, tmp_path):
    sim.codes = [lambda: 2 if (tmp_path / "STOP").exists() else None]
    assert sim.run() == 1
    assert sim.exit()["returncode"] == 2 and sim.exit()["state"] == "failed"


@pytest.mark.parametrize("field,value", [("gpu_c", 68), ("cpu_c", 95.), ("ac", False),
                                          ("ram_gib", .7), ("commit_gib", .9),
                                          ("vram_gib", .4), ("disk_gib", .8)])
def test_running_resource_trip_never_retries(sim, tmp_path, field, value):
    def running():
        sim.sample[field] = value
    sim.codes = [running]
    assert sim.run() == 1 and len(sim.cleaned) == 1
    assert (tmp_path / "STOP").exists()
    if field.endswith("_c"):
        assert (tmp_path / "thermal.flag").exists()


def test_missing_sensor_reaps_child(sim, tmp_path, monkeypatch):
    monkeypatch.setattr(night, "resources", Mock(side_effect=[
        sim.sample, night.pace.ThermalStop("lost sensor")]))
    sim.codes = [None]
    assert sim.run() == 1
    assert "lost sensor" in sim.exit()["reason"] and len(sim.cleaned) == 1
    assert (tmp_path / "STOP").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows lock")
def test_exclusive_lock_releases_on_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(night, "LOCK", tmp_path / "lock")
    with night.exclusive():
        with pytest.raises(OSError), night.exclusive():
            pytest.fail("lock was not exclusive")
    with night.exclusive():
        pass


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects")
@pytest.mark.parametrize("hard_deadline", [False, True])
def test_windows_job_includes_grandchild(tmp_path, hard_deadline):
    import psutil
    code = ("import subprocess,sys,time; "
            "p=subprocess.Popen([sys.executable,'-B','-c','import time; time.sleep(8)']); "
            "print(p.pid,flush=True); time.sleep(8)")
    command = [sys.executable, "-B", "-u", "-c", code]
    deadline = time.monotonic() + (1.6 if hard_deadline else 6.)
    with night.child_tree(tmp_path, command, dict(os.environ), lambda: deadline-time.monotonic()) as (pid, poll):
        log = tmp_path / "console.log"
        while not log.stat().st_size and time.monotonic() < deadline:
            time.sleep(.02)
        grandchild = psutil.Process(int(log.read_text().strip()))
        assert grandchild.is_running() and poll() is None
        if hard_deadline:
            while poll() is None and time.monotonic() < deadline + 1:
                time.sleep(.02)
            assert poll() is not None
    grandchild.wait(timeout=2)
    assert not grandchild.is_running()
