import json
import time

import pytest

import walter_cool as cool


def test_continuation_requires_thermal_failure_and_original_clock(tmp_path):
    now=time.time()
    s=dict(kind="walter-night-v1",run_dir=str(tmp_path),start=now-300,deadline=now-300+28800,seconds=28800)
    (tmp_path/"session.json").write_text(json.dumps(s))
    (tmp_path/"exit.json").write_text(json.dumps(dict(state="failed",reason="SafetyStop: critical temperature")))
    (tmp_path/"thermal.flag").write_text("thermal")
    (tmp_path/"checkpoints").mkdir()
    (tmp_path/"checkpoints/latest.pt").touch()
    assert cool.parent(tmp_path)==s
    for bad in (dict(s,cool_from="again"),dict(s,deadline=s["deadline"]+1),
                dict(s,start=now-30000,deadline=now-1200)):
        (tmp_path/"session.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            cool.parent(tmp_path)


def test_cool_window_restarts_after_a_spike(tmp_path,monkeypatch):
    clock=[0.]
    def sample(*_):
        return dict(cpu_c=85 if clock[0]==24 else 70,gpu_c=50,gpu_pct=15,
                    ram_gib=4,commit_gib=5,vram_gib=3,ac=True)
    monkeypatch.setattr(cool.night,"resources",sample)
    monkeypatch.setattr(cool.pace,"checked_meter",lambda root:None)
    monkeypatch.setattr(cool.time,"monotonic",lambda:clock[0])
    monkeypatch.setattr(cool.time,"sleep",lambda t:clock.__setitem__(0,clock[0]+t))
    assert cool.wait_idle(tmp_path,dict(deadline=time.time()+300),[10,11])
    assert clock[0]==57
    (tmp_path/"STOP").touch()
    assert not cool.wait_idle(tmp_path,dict(deadline=time.time()+300),[10,11])
    assert cool.read(tmp_path,"exit.json")["state"]=="stopped"
