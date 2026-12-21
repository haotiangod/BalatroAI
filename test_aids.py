"""Contract for the opt-in 3-hour public calculator experiment."""
import csv
import json
import pytest
import train


def test_trial(tmp_path):
    from voucher_train import ENV, REWARD_FIELDS
    with pytest.raises(ValueError):
        train.cold_command(tmp_path, lookahead=True)
    cmd = train.cold_command(tmp_path, descriptors=True, aids=True)
    cfg = json.loads(cmd[cmd.index("--env-json")+1])
    assert cfg["public_aids"] and not cfg["draw_lookahead"]
    # --public-aids toggles public features only: the terminal-only reward contract stays.
    assert cfg["live_progress"] == cfg["reward_position_clear"] == 0
    assert set(REWARD_FIELDS) <= set(cfg)
    assert all(cfg[key] == ENV[key] for key in REWARD_FIELDS)
    assert not (cfg["auto_order"] or cfg["auto_card_order"] or cfg["money_coef"])
    assert "--no-p1-reset-on-phase-change" in cmd
    assert cmd[cmd.index("--p1-phase-lambdas")+1] == "1,1,1"
    assert "--self-branch-weight" in cmd and "--descriptors" in cmd
    assert "episode_meter.py" in train.local.prepare(tmp_path)


def test_aids_toggle_does_not_touch_rewards():
    from pathlib import Path
    from voucher_train import ENV, REWARD_FIELDS
    plain = train.cold_command(Path("."))
    aided = train.cold_command(Path("."), aids=True)
    plain_env = json.loads(plain[plain.index("--env-json")+1])
    aided_env = json.loads(aided[aided.index("--env-json")+1])
    assert aided_env["public_aids"] and not plain_env.get("public_aids")
    for key in REWARD_FIELDS:
        assert plain_env[key] == aided_env[key] == ENV[key], key
    assert plain_env["live_progress"] == aided_env["live_progress"] == 0
    assert plain_env["reward_position_clear"] == aided_env["reward_position_clear"] == 0


def test_phase_credit():
    import torch
    from p1_learning import staged_gae
    r = torch.tensor([[0.0],[0.0],[0.1],[-1.]])
    d = torch.tensor([[0.0],[0.0],[1.0],[1.]])
    v = torch.zeros_like(r)
    phase = torch.tensor([[0],[1],[0],[0]])
    for reset, value in [(True,0.), (False,.1)]:
        adv,_ = staged_gae(r,d,v,v[0],phase,1.,1.,(1.,1.,1.),reset)
        assert adv[0].item() == pytest.approx(value)
        assert adv[3].item() == -1.


def test_policy_consumes_both_modes(tmp_path):
    import torch
    import balatro_env as be
    import packed, policy, evalkit
    from episode_meter import EpisodeMeter
    if policy.AID_WIDTH == 0:
        pytest.skip("requires enhanced extension")
    torch.set_num_threads(1)
    torch.manual_seed(20)
    pol = policy.BalatroPolicy(obs_v4=True, obs_r5=True)
    for enabled in [False,True]:
        root = tmp_path / str(enabled)
        root.mkdir()
        meter = EpisodeMeter(root,4)
        cmd = train.cold_command(root,aids=True,lookahead=enabled)
        cfg = dict(json.loads(cmd[cmd.index("--env-json")+1]),deck="blue",stake=8,unlock_mode="full")
        pol.public_aids, pol.draw_lookahead = True,enabled
        assert evalkit.eval_env_extra(None,pol)["draw_lookahead"] == enabled
        vec = be.BalatroVecEnv(4,cfg,threads=1)
        host,b = packed.alloc_buffers(4,pin_memory=False)
        vec.bind_buffers(b)
        vec.reset_arrays([987001,987002,987003,987004])
        found = False
        for step in range(26):
            obs,m = packed.unpack(host)
            with torch.no_grad():
                out = pol.act(obs,m)
            assert out["valid"].all() and torch.isfinite(out["fpack"]).all()
            if not found and obs["sub_play"][:,:,12].any():
                pv = pol._pv_derive(obs)
                assert torch.equal(pv["f_d"][:,:,6:],obs["sub_play"][:,:,12:])
                assert torch.equal(pv["g4"][:,:162],obs["g_pv"])
                assert bool(obs["sub_play"][:,:,27].any()) == enabled
                assert obs["g_pv"][:,24].any()
                found = True
            actions = packed.actions_to_arrays(out)
            meter.before(packed.obs_dict(b["obs_f"],b["obs_i"]), actions[0])
            vec.step_arrays(*actions)
            assert not b["fallback"].any()
            meter.after(4*(step+1),b,(b["terminated"]>0)|(b["truncated"]>0))
        meter.flush()
        with (root/"outcomes.csv").open() as f:
            rows=list(csv.DictReader(f))
        assert found and rows and sum(int(x["draw_rows"]) for x in rows)>0
        assert all(int(x["last_blind"]) in (1,2,3) for x in rows)
        assert bool(sum(int(x["lookahead_rows"]) for x in rows)) == enabled

