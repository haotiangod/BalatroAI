from contextlib import contextmanager
import json
import sys
from types import SimpleNamespace

import pytest
import train


@pytest.fixture
def job(tmp_path, monkeypatch):
    t = SimpleNamespace(now=1700001000., root=tmp_path/"bg-local-test", launches=[])
    t.monotonic = t.time = lambda: t.now
    t.sleep = lambda seconds: setattr(t, "now", t.now+seconds)
    t.run = lambda: train.supervise(t.root, 1700001180., [10, 11])
    t.temp = lambda: 70
    t.rc = lambda: None

    @contextmanager
    def tree(root, cmd, env, remaining):
        t.launches.append((t.now, cmd, env, remaining()))
        yield 111, t.rc

    monkeypatch.setattr(train, "time", t)
    monkeypatch.setattr(train.pace, "checked_meter", lambda root: None)
    monkeypatch.setattr(train.host, "child_tree", tree)
    monkeypatch.setattr(train.host, "resources", lambda *_: dict(cpu_c=t.temp(), gpu_c=47,
        gpu_pct=5, zone="test", ram_gib=4, vram_gib=5, commit_gib=8, disk_gib=50, ac=True))
    return t


def test_wait_counts_toward_deadline_and_spikes_reset_admission(job):
    job.temp = lambda: 83 if job.now==1700001030. else 70
    assert job.run()==0 and job.now<=1700001180
    (start, cmd, env, remaining), = job.launches
    assert start==1700001078 and remaining==102
    assert "--resume" not in cmd and "--init-model" not in cmd
    assert env["BALATRO_QUIET_START"]=="1" and "PYTHONPATH" not in env
    assert json.loads((job.root/"exit.json").read_text())["state"]=="deadline"
    with pytest.raises(FileExistsError):
        train.supervise(job.root, job.now+180, [10,11])


def test_rules_adaptive_is_opt_in_and_keeps_controls(job):
    default = train.cold_command(job.root)
    assert "--descriptors" not in default
    assert train.cold_command(job.root, descriptors=True) == default + ["--descriptors"]
    assert train.supervise(job.root, job.now+180, [10,11], descriptors=True, adaptive=True) == 0
    _, cmd, env, _ = job.launches[0]
    assert "--descriptors" in cmd and env["BALATRO_QUIET_START"] == "1"
    assert json.loads((job.root/"session.json").read_text())["adaptive"] is True
    limit = train.pace.local_limit
    assert [limit(t, True, 100) for t in (70,75,78,81)] == [.26,.06,.03,.03]
    assert limit(70, True, 0) == .12
    assert [limit(t, False, 100) for t in (70,75)] == [.05,.03]


def test_no_restart_after_heat_or_stalled_cooling(job):
    job.temp=lambda: 95.05 if job.launches else 70
    assert job.run()==1 and len(job.launches)==1
    assert (job.root/"thermal.flag").exists() and (job.root/"STOP").exists()


def test_no_launch_while_hot(job):
    job.temp=lambda: 82
    assert job.run()==0 and not job.launches


def test_invalid_deadline(job):
    with pytest.raises(ValueError):
        train.supervise(job.root, job.now+28801, [10,11])
    assert not job.root.exists()


def test_archived_supervisor_cannot_launch(tmp_path, monkeypatch):
    import walter_night
    target=tmp_path/"never-created"
    monkeypatch.setattr(sys,"argv",["walter_night.py","--run-dir",str(target)])
    with pytest.raises(SystemExit) as exc:
        walter_night.main()
    assert exc.value.code == 2 and not target.exists()

def test_full_speed_is_unpaced_and_keeps_supervisor(job):
    t0 = job.now
    assert train.supervise(job.root, t0+180, [4,5,6,7,8,9,10,11], full_speed=True) == 0
    (start, cmd, env, remaining), = job.launches
    assert start == t0 and "BALATRO_QUIET_START" not in env
    session = json.loads((job.root/"session.json").read_text())
    assert session["full_speed"] is True and session["mode"] == "full"
    plan = json.loads((job.root/"plan.json").read_text())
    assert plan["full_speed"] is True and plan["active_limit"] == 1.0
    assert plan["admission_seconds"] == 0 and plan["cpus"] == [4,5,6,7,8,9,10,11]
    code = (job.root/"code/train_v3.py").read_text(encoding="utf8")
    assert "from night_pace import FullPace as Pace" in code
    assert json.loads((job.root/"exit.json").read_text())["state"] == "deadline"
    with pytest.raises(ValueError):
        train.supervise(job.root, job.now+180, [10,11], full_speed=True, adaptive=True)


def test_full_speed_admits_busy_but_cool_and_waits_for_memory(job, monkeypatch):
    busy = dict(cpu_c=84, gpu_c=55, gpu_pct=80, zone="test",
                ram_gib=4, vram_gib=5, commit_gib=8, disk_gib=50, ac=True)
    monkeypatch.setattr(train.host, "resources", lambda *_: busy)
    assert train.enough(busy) is False and train.enough(busy, full_speed=True) is True
    t0 = job.now
    assert train.supervise(job.root, t0+180, [10,11], full_speed=True) == 0
    assert len(job.launches) == 1 and job.launches[0][0] == t0
    monkeypatch.setattr(train.host, "resources", lambda *_: dict(busy, ram_gib=1.2))
    other = job.root.with_name("bg-local-lowram")
    assert train.supervise(other, job.now+180, [10,11], full_speed=True) == 0
    assert len(job.launches) == 1
    assert json.loads((other/"exit.json").read_text())["state"] == "deadline"