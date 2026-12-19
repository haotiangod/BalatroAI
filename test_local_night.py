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
