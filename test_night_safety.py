"""Offline checks. All hardware and clocks are faked."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import night_pace as pace
import night_train as train
import night_watchdog as watchdog


@pytest.fixture
def clock(monkeypatch):
    fake = SimpleNamespace(now=1700000000.)
    fake.time = fake.monotonic = lambda: fake.now
    fake.sleep = lambda delay: setattr(fake, "now", fake.now + delay)
    monkeypatch.setattr(pace, "time", fake)
    monkeypatch.setenv("NIGHT_SECONDS", "300")
    monkeypatch.setattr(pace, "Meter", lambda: SimpleNamespace(read=lambda: (44, 10, 22)))
    monkeypatch.setattr(pace, "read_thermal", lambda **kw: (70., "mock"))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None)))
    return fake


@pytest.mark.parametrize("sensor", ["cpu", "gpu", "hot_cpu"])
def test_unsafe_sample_latches_stop(tmp_path, monkeypatch, clock, sensor):
    p = pace.Pace(tmp_path, print)
    clock.sleep(2.)
    if sensor == "gpu":
        p.meter.read = Mock(side_effect=RuntimeError("lost GPU"))
    else:
        monkeypatch.setattr(pace, "read_thermal", lambda **kw: (None if sensor=="cpu" else 98., "mock"))
    with pytest.raises(pace.ThermalStop):
        p.sample()
    assert (tmp_path/"STOP.txt").exists()
    assert (tmp_path/"thermal.flag").exists()


def test_thermal_stop_preserves_user_stop(tmp_path):
    (tmp_path/"STOP.txt").write_text("manual stop")
    pace.thermal_stop(tmp_path, "missing CPU")
    pace.thermal_stop(tmp_path, "another reading")
    assert (tmp_path/"STOP.txt").read_text() == "manual stop"
    assert "missing CPU" in (tmp_path/"thermal.flag").read_text()
    assert len((tmp_path/"thermal_stops.log").read_text().splitlines()) == 1


@pytest.mark.parametrize("gpu,cpu", [(60,70),(44,90),(44,89)])
def test_expired_cooling_never_returns_to_work(tmp_path, monkeypatch, clock, gpu, cpu):
    monkeypatch.setattr(pace, "Meter", lambda: SimpleNamespace(read=lambda: (gpu, 10, 22)))
    monkeypatch.setattr(pace, "read_thermal", lambda **kw: (cpu, "mock"))
    p = pace.Pace(tmp_path, print)
    p.end = clock.now + 2.
    with pytest.raises(SystemExit):
        p.gap("learn")
    assert clock.now == p.end


def test_stop_during_cooling_never_returns_to_work(tmp_path, monkeypatch, clock):
    p = pace.Pace(tmp_path, print)
    p.end = clock.now + 100.
    p.meter.read = lambda: (60, 10, 22)
    clock.sleep(2.)
    tick = clock.sleep
    def stop(seconds):
        tick(seconds)
        (tmp_path/"STOP.txt").write_text("manual")
    clock.sleep = stop
    with pytest.raises(SystemExit):
        p.gap("play")
    assert clock.now == 1700000003.


def test_wait_for_resources_stops_at_deadline(tmp_path, monkeypatch, clock):
    guard = SimpleNamespace(min_ram_gb=1., min_commit_gb=1.)
    monkeypatch.setitem(sys.modules, "resguard", SimpleNamespace(ram_free_gb=lambda:0., commit_free_gb=lambda:0.))
    p = pace.Pace(tmp_path, print)
    p.duration = 46
    assert not p.ready(guard, 0)
    assert clock.now == p.end


@pytest.mark.parametrize("gpu,cpu", [(60,70),(44,90)])
def test_resume_only_after_cooling(tmp_path, monkeypatch, clock, gpu, cpu):
    p = pace.Pace(tmp_path, print)
    for temp, zone, expect in [(gpu, cpu, True),(55,83,True),(54,82,False)]:
        clock.sleep(2.)
        p.meter.read = lambda: (temp,10,None)
        monkeypatch.setattr(pace, "read_thermal", lambda **kw: (zone,"mock"))
        p.sample()
        assert p.cooling is expect


def test_supervisor_keeps_thresholds(tmp_path):
    assert train.check_supervisor_cpu(tmp_path, 94.99, "mock", 1) == 0
    assert train.check_supervisor_cpu(tmp_path, 95., "mock", 0) == 1
    with pytest.raises(pace.ThermalStop):
        train.check_supervisor_cpu(tmp_path, 95., "mock", 1)
    assert (tmp_path/"thermal.flag").exists()


@pytest.mark.parametrize("temperatures", [(None,), (72.,72.,None), (72.,72.,95.,95.)])
def test_supervisor_never_retries_thermal_stop(tmp_path, monkeypatch, clock, temperatures):
    # Mock all process launches and system calls. No actual trainer or GPU needed.
    name = "bg-night-guard"
    (tmp_path/"runs").mkdir()
    root = tmp_path/"runs"/name
    monkeypatch.setattr(train,"ENGINE",tmp_path)
    monkeypatch.setattr(train,"time",clock)
    monkeypatch.setattr(train,"prepare",lambda root:{})
    monkeypatch.setattr(train,"sha",lambda path:"fixture")
    monkeypatch.setattr(train,"os",SimpleNamespace(environ={}, getpid=lambda:1))
    monkeypatch.setattr(sys,"path",list(sys.path))
    monkeypatch.setitem(sys.modules,"psutil",SimpleNamespace())
    monkeypatch.setitem(sys.modules,"resguard",SimpleNamespace(
        ram_free_gb=lambda:3.,commit_free_gb=lambda:4.,lower_priority=lambda:None))
    monkeypatch.setattr(train.shutil,"disk_usage",lambda p:SimpleNamespace(free=2**34))
    monkeypatch.setattr(pace,"read_thermal",Mock(side_effect=[(t,"mock") for t in temperatures]))
    child = Mock(pid=1,returncode=1)
    child.poll.return_value = None
    spawn = Mock(return_value=child)
    monkeypatch.setattr(train.subprocess,"Popen",spawn)
    with pytest.raises(SystemExit):
        train.run(name,60)
    assert spawn.call_count == child.terminate.call_count == int(len(temperatures)>1)
    assert (root/"thermal.flag").exists() and (root/"STOP.txt").exists()


@pytest.mark.parametrize("marker", ["thermal.flag","STOP.txt","session.json"])
def test_watchdog_refuses_stop_or_invalid_session(tmp_path, monkeypatch, marker):
    name = "bg-night-unit"
    root = tmp_path/"runs"/name
    root.mkdir(parents=True)
    (root/marker).write_text("test marker")
    monkeypatch.setattr(watchdog, "ENGINE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["watchdog",name])
    proc = Mock(side_effect=AssertionError("unexpected spawn"))
    monkeypatch.setattr(watchdog.subprocess, "Popen", proc)
    assert watchdog.main() == 0
    proc.assert_not_called()


def test_watchdog_does_not_restart_expired_preflight(tmp_path):
    # A whole window can pass waiting for RAM before a trainer creates session.json.
    (tmp_path/"exit.json").write_text('{"deadline": 1000}')
    assert watchdog._deadline_passed(tmp_path)
