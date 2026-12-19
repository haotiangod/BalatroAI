"""CPU contract checks only. Never step an environment or apply gradients."""
import numpy as np
import pytest
import torch

import walter_public as wp


def test_first_blind_mapping_and_no_supplementary_inputs():
    g, mask = wp.openings()
    x, allowed = wp.project(g, mask)
    assert x["extra_global"] is None and x["prev_ctx"] is None
    assert x["entity_counts"].count_nonzero() == 0
    assert x["global_feat"].shape == (len(g),235)
    assert x["global_feat"][0,0] == x["global_feat"][0,7] == 1
    assert x["global_feat"][0,10] == .125
    assert x["global_feat"][0,12].item() == pytest.approx(np.log2(5))
    assert x["global_feat"][0,23] == .25
    assert x["global_feat"][0,130] == 1
    assert x["global_feat"][0,229] == 0
    assert x["global_feat"][0,233].item() == pytest.approx(np.log2(5))
    assert allowed.shape == (len(g),23)
    assert allowed[:,2:4].all() and int(allowed.sum()) == 2*len(g)
    assert wp.to_local(torch.tensor([3,2])).tolist() == [1,0]
    with pytest.raises(ValueError):
        wp.to_local(torch.tensor([0]))


def test_excluded_fields_do_not_affect_input():
    g, mask = wp.openings()
    first, _ = wp.project(g, mask)
    # Poison omitted tag, boss and other unconsumed columns, without touching
    # the fields that identify this very limited kind of fixture.
    g[:,185:233] = np.nan
    g[:,275:285] = np.nan
    second, _ = wp.project(g, mask)
    torch.testing.assert_close(first, second, atol=0, rtol=0)


def test_unsupported_decisions_are_rejected_instead_of_pruned():
    g, mask = wp.openings()
    for i in (0,1,2,7,18):
        invalid = mask.copy()
        invalid[0,i] = not invalid[0,i]
        with pytest.raises(ValueError):
            wp.project(g,invalid)
    for i in (0,6,17,19,21,29,31,34,274,345):
        invalid = g.copy()
        invalid[0,i] = np.nan
        with pytest.raises(ValueError):
            wp.project(invalid,mask)


def test_sample_recompute_backprop_and_private_world_invariance():
    report = wp.probe()
    assert report["public_inputs_invariant"] and report["logits_invariant"]
    assert report["logp_abs_error"] < 1e-6
    assert report["optimizer_steps"] == report["game_actions_executed"] == 0
    assert all(v>0 for v in report["gradient_l2"].values())
    assert report["weights_unchanged"]


def test_shops_preserve_targets_and_all_legal_alternatives():
    rows,total = wp.shop_rows()
    x,econ,maps = wp.project_shops(rows)
    assert total == 404 and len(maps) == 20
    assert x["extra_global"] is x["prev_ctx"] is None
    assert x["entity_counts"].tolist() == [[0,1,0,5,0]]*20
    assert maps[2] == {(4,0):(9,1), (8,0):(8,3), (8,1):(8,4), (8,6):(12,5),
                       (10,-1):(5,-1), (11,0):(13,6), (11,1):(13,7), (15,-1):(6,-1)}
    assert maps[1][9,0] == (22,3)
    assert x["shop_item"][0,2,1].item() == pytest.approx(6/9)
    assert econ[0,5,3].item() == 0 and (8,6) not in maps[0]
    assert econ[0,3,0].item() == pytest.approx(np.log1p(3)/5)
    for r,actions in enumerate(maps):
        assert (15,-1) in actions and {t for t,_ in actions} == set(np.flatnonzero(rows["action_type_mask"][r]))
        for t,key in ((4,"joker_mask"),(8,"shop_mask"),(9,"shop_buy_and_use_mask"),(11,"pack_open_mask")):
            assert {p for k,p in actions if k == t} == set(np.flatnonzero(rows[key][r]))


@pytest.mark.parametrize("key,index,value", [
    ("action_type_mask",(0,7),1), ("shop_mask",(0,3),1),
    ("mask_x5",(0,0),1), ("jokers_id",(0,0),0), ("shop_id",(0,0),-1),
    ("global",(0,31),.2), ("global",(0,34),.25)])
def test_shop_rejects_unmapped_state_in_full(key,index,value):
    rows,_ = wp.shop_rows()
    rows[key][index] = value
    with pytest.raises(ValueError):
        wp.project_shops(rows)


def test_shop_joint_log_probability_and_omitted_columns():
    report = wp.shop_probe()
    assert report["joint_actions"] == 138
    assert report["counts_by_walter_type"]["NextRound"] == 20
    assert report["ignored_columns_invariant"]
    assert report["probability_mass_abs_error"] < 2e-6
    assert report["logp_abs_error"] < 2e-5
    assert report["optimizer_steps"] == report["game_actions_executed"] == 0
