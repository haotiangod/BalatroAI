"""Public v5 score features after a real hand drag. No training data is written."""
import itertools
import math
import sys

import numpy as np

from night_train import ENGINE, ENV


def test_three_queens_and_jack_reach_the_policy_features():
    sys.path.insert(0, str(ENGINE/"python"))
    try:
        import balatro_env as be
        import policy as po
        import torch
    finally:
        sys.path.pop(0)
    assert be.POLICY_ONLY_ABI == 1
    cfg = dict(ENV, deck="blue", stake=8, unlock_mode="full", observe_last_tarot_planet=True)
    rows = []
    labels = []
    for steel in itertools.product((False, True), repeat=4):
        env = be.BalatroEnv(cfg)
        env.reset(seed=7)
        env.step({"type": 0})
        cards = [(14, "none", "spades")]
        for rank, suit, flag in zip((12,12,12,11), ("diamonds","clubs","hearts","spades"), steel, strict=True):
            cards.append((rank, "steel" if flag else "none", suit))
        env.debug_build(["j_shoot_the_moon", "j_mime", "j_raised_fist"], cards)
        for slot in (4, 3, 2, 1):
            if slot != 4:
                before = np.array(env.obs()["hand"], copy=True)
                env.step({"type": be.env_spec()["A_REARRANGE_HAND"], "cards": [slot+1, slot]})
                before[[slot,slot+1]] = before[[slot+1,slot]]
                np.testing.assert_array_equal(env.obs()["hand"], before)
            order = list(zip(steel[:3], [13]*3))
            order.insert(slot-1, (steel[3],20))
            m = 1.
            for is_steel, bonus in order:
                for _ in range(2):
                    m = m*(1.5 if is_steel else 1.) + bonus
            expected = math.floor(16*m)
            obs = env.obs()
            rows.append({k:np.array(obs[k], copy=True) for k in ("hand","sub_play","g_pv","g_x")})
            labels.append((expected,16.,m))
            # Score on a separate copy so all drags follow one continuous hand.
            other = be.BalatroEnv(cfg)
            other.restore_state(env.clone_state())
            actual = other.step({"type":2,"cards":[0]})[-1]["last_play"]
            assert (actual["score"],actual["chips"],actual["mult"]) == labels[-1]
    assert len(rows)==64
    # Three Queens only. The rightmost Queen now receives both +13 and +20.
    for steel in itertools.product((False, True), repeat=3):
        env = be.BalatroEnv(cfg)
        env.reset(seed=7)
        env.step({"type":0})
        cards = [(14, "none", "spades")]
        for suit,flag in zip(("diamonds","clubs","hearts"),steel,strict=True):
            cards.append((12,"steel" if flag else "none",suit))
        env.debug_build(["j_shoot_the_moon","j_mime","j_raised_fist"],cards)
        m = 1.
        for flag,bonus in zip(steel,(13,13,33),strict=True):
            for _ in range(2):
                m = m*(1.5 if flag else 1.)+bonus
        obs = env.obs()
        rows.append({k:np.array(obs[k],copy=True) for k in rows[0]})
        labels.append((math.floor(16*m),16.,m))
        result = env.step({"type":2,"cards":[0]})[-1]["last_play"]
        assert (result["score"],result["chips"],result["mult"])==labels[-1]
    tensors = {key:torch.from_numpy(np.stack([r[key] for r in rows])) for key in rows[0]}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model = po.BalatroPolicy(d_model=256,n_layers=4,n_heads=8,d_ff=1024,
                                 d_trunk=1024,obs_v4=True,obs_r5=True)
        play = model._pv_derive(tensors)["f_p"][:,0,:]
        assert play[:,0].all()
        start = 1+po.N_HAND_TYPES
        observed = play[:,start:start+3].numpy()
    np.testing.assert_allclose(observed, np.log2(1+np.array(labels))/16, atol=1e-6, rtol=0.)
    assert len(rows)==72
