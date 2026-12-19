import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from voucher_train import ENGINE, ENV

sys.path.insert(0, str(ENGINE / "python"))
import balatro_env as be
import packed
import policy as po
from self_branch import BranchFeedback, paired_delta


def fixture():
    cfg = dict(ENV, deck="blue", stake=8, unlock_mode="full", hand_move_budget=8)
    v = be.BalatroVecEnv(1, cfg, threads=1)
    b = v.buffers()
    v.reset_arrays([880])
    z = np.zeros(1, np.int64)
    v.step_arrays(z,z,z,np.full((1,3), -1, np.int64),z)
    return v, b


def test_value_only_matches_and_does_not_sample():
    from p1_learning import P1Config
    v, b = fixture()
    o,m = packed.unpack({k:torch.from_numpy(b[k].copy()) for k in ("obs_f","obs_i","mask_b","mask_i")})
    model = po.BalatroPolicy(obs_v4=True, obs_r5=True, d_model=64, n_heads=4,
        n_layers=1, d_trunk=128, d_ff=128,
        p1_config=P1Config(enabled=True, phase_value=True, distributional_value=True)).eval()
    state = torch.get_rng_state()
    value = model.value_only(o,m)
    assert torch.equal(state, torch.get_rng_state())
    torch.testing.assert_close(value, model.act(o,m,greedy=True)["value"])
    torch.testing.assert_close(value, model.value_only(o,m,k_tokens=16))
    assert model._pv is None


def test_public_rows_restore_world_order_and_respect_masks():
    from self_branch import distinct_rows, PUBLIC
    b = {k: np.zeros((8, 3), dtype=np.float32) for k in PUBLIC}
    for row, key in enumerate(PUBLIC, 1):
        b[key][row,1] = 1
    b["reward"] = np.arange(8)  # not an input, must not be merged into V
    b["mask_b"][5] = b["mask_b"][3]
    which = np.array([0,1,2,3,4,5,7])
    unique, inverse = distinct_rows(b, which)
    assert unique.tolist() == [0,1,2,3,4]
    assert inverse.tolist() == [0,1,2,3,4,3,0]
    for key in PUBLIC:
        np.testing.assert_array_equal(b[key][unique][inverse], b[key][which])


def test_feedback_is_signed_and_symmetric():
    assert paired_delta(np.ones((2,4))) == 0.
    x = np.array([[.4, .2, .9, .7], [.6, .2, .2, .8]])
    assert abs(paired_delta(x) - .1) < 1e-6
    assert paired_delta(x) == -paired_delta(x[::-1])


def test_feedback_does_not_renormalize_unrelated_ppo_rows(tmp_path):
    import train_v3 as trainer
    import graph_update as gu
    _, arrays = fixture()
    st = {k:torch.from_numpy(arrays[k]).repeat(2,2,1)
          for k in ("obs_f","obs_i","mask_b","mask_i")}
    ip = torch.zeros(2,2,po.IP_COLS,dtype=torch.int64)
    ip[:,:,po.IP_VALID] = 1
    fp = torch.zeros(2,2,3)
    runner = BranchFeedback(tmp_path,33,.25)
    runner.samples = [(1,0,.5)]
    for adv in (torch.arange(4.).reshape(2,2), torch.zeros(2,2)):
        base, _, _ = trainer.update_data(st,ip,fp,adv,adv)
        trial, _, _ = trainer.update_data(st,ip,fp,adv,adv,normalized_adjust=runner.adjust)
        expected = base.aux.clone()
        expected[2,gu.AUX_ADV] += .125
        torch.testing.assert_close(trial.aux,expected,rtol=0,atol=0)


def test_observation_mode_and_budget_expiry(tmp_path):
    runner = BranchFeedback(tmp_path, 4, 0.)
    runner.begin(128, 64, 0)
    assert len(runner.plan) == 16 and runner.budget.limit == 0
    adv = torch.ones((128, 64))
    runner.samples = [(1, 5, .3)]
    assert runner.adjust(adv) is adv
    runner.finish(8192, 4.)
    runner.begin(128, 64, 8192)
    assert runner.budget.limit == .2
    assert runner.budget.reserve(0, 2, .04)
    assert not runner.budget.finish(.3)
    assert not runner.budget.reserve(1, 2, .01)


def test_mirrored_swaps_are_not_distinct():
    from self_branch import equivalent
    a = np.array([7,-1,1,1,1,2,-1,-1,9])
    b = np.array([7,-1,2,1,1,1,-1,-1,9])
    assert equivalent(a,b)
    b[po.IP_TGT] = 0
    assert not equivalent(a,b)
    c = np.array([16,-1,-1,2,1,1,5,-1,9])
    d = np.array([16,-1,-1,2,1,5,1,-1,9])
    assert equivalent(c,d)
    c[0] = d[0] = 6
    assert not equivalent(c,d)


def test_expensive_first_comparison_does_not_disable_future_updates(tmp_path):
    runner = BranchFeedback(tmp_path, 8, 0.)
    runner.base_s = .7
    runner.estimate = .09
    for step in range(10):
        runner.begin(32,64,step)
        assert runner.budget.limit == pytest.approx(.035)
        if runner.budget.reserve(1,2,runner.estimate):
            assert runner.budget.finish(.02)
            break
        runner.finish(step, .7)
    else:
        pytest.fail("all comparisons permanently disabled after one expensive call")


def test_second_draw_uses_private_rng_and_original_row(tmp_path):
    live,b = fixture()
    runner=BranchFeedback(tmp_path, 33, 0.)
    runner.base_s=100.
    runner.begin(1,1,0)
    anchor=np.array([[16,-1,-1,2,1,0,1,-1,9]],dtype=np.int64)
    state=torch.get_rng_state()
    def replay(lane):
        assert lane==0
        torch.rand(4)
        return anchor[0].copy()
    runner.observe(0,live,b,anchor,None,torch.device("cpu"),None,.999,False,replay)
    assert runner.duplicates==1 and runner.world_steps==0
    assert torch.equal(state,torch.get_rng_state())


def test_isolated_movements_do_not_change_policy_rng_or_live_buffer(tmp_path):
    live, b = fixture()
    anchor = np.array([[16,-1,-1,2,1,0,1,-1,9]], dtype=np.int64)
    original = anchor.copy()
    class Stub(torch.nn.Module):
        def act(self, o, m, greedy):
            torch.rand(5)
            other = torch.from_numpy(anchor.copy())
            other[0,po.IP_TGT+1] = 2
            return {"ipack":other}

        def value_only(self, o, m, k_tokens=None):
            assert len(o["hand"]) == 2 and k_tokens >= 9
            return torch.tensor([.5,.25])
    runner = BranchFeedback(tmp_path, 33, .1)
    runner.base_s = 1000.
    runner.begin(1, 1, 10)
    state = torch.get_rng_state()
    saved = {k:x.copy() for k,x in b.items()}
    runner.observe(0, live, b, anchor, Stub(), torch.device("cpu"), None, .999, True)
    assert runner.world_steps == runner.value_rows == 8
    assert runner.unique_value_rows == 2
    adv = torch.zeros((1,1))
    altered = runner.adjust(adv)
    assert altered.item() > 0 and adv.item() == 0
    np.testing.assert_array_equal(anchor, original)
    assert torch.equal(state, torch.get_rng_state())
    for k, x in saved.items():
        np.testing.assert_array_equal(b[k], x)
    runner.finish(8192, 2.)
    assert (tmp_path/"branch_feedback.csv").exists()
    runner.begin(1, 1, 11)
    runner.budget.limit = 0
    runner.observe(0, live, b, anchor, Stub(), torch.device("cpu"), None, .999, True)
    assert runner.adjust(adv) is adv
