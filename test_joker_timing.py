"""Deterministic engine fixtures only. No policy, weights or training labels."""
import math

import pytest
import balatro_env as be
import policy as po
from night_train import ENV

BUS, VAMP, MASK = "j_ride_the_bus", "j_vampire", "j_midas_mask"


def board(jokers, cards):
    env = be.BalatroEnv(dict(ENV, deck="blue", stake=8, unlock_mode="full"))
    env.reset(seed=880)
    env.step({"type": po.A_SELECT})
    env.debug_build(jokers, cards, wall=10000.)
    return env


def resolve(env, slots):
    row = env.obs()["sub_play"][po.SUBSETS.index(tuple(slots))]
    assert row[0]
    obs, _, ended, capped, _, info = env.step({"type": po.A_PLAY, "cards": slots})
    assert not ended and not capped
    score = info["last_play"]["score"]
    assert round(2. ** (16 * float(row[2])) - 1) == score
    return obs, score


def ability(obs, index, column):
    return round(math.exp2(float(obs["jokers"][index, column])) - 1, 4)


@pytest.mark.parametrize("rank", [9, 11, 12, 13])
@pytest.mark.parametrize("order", [(BUS, VAMP), (VAMP, BUS)])
def test_bus_stone(order, rank):
    env = board(list(order), [(rank, "stone", "hearts"), (4, "none", "clubs"),
                              (7, "none", "spades"), (8, "none", "diamonds")])
    # Pre-grow the Bus so a reset is distinguishable from no change.
    first, _ = resolve(env, [1])
    assert ability(first, order.index(BUS), 8) == 1
    stone, = (first["hand"][:, po.C_ENH] == 6).nonzero()[0]
    after, score = resolve(env, [int(stone)])
    bus = ability(after, order.index(BUS), 8)
    assert bus == (0 if order[0] == VAMP and rank in (11, 12, 13) else 2)
    assert ability(after, order.index(VAMP), 11) == 1.1
    print("stone", rank, order, "bus", bus, "score", score)


@pytest.mark.parametrize("order", [(MASK, VAMP), (VAMP, MASK)])
@pytest.mark.parametrize("rank,enh", [(12, "none"), (12, "stone"), (12, "gold"), (9, "none")])
def test_midas_vampire(order, rank, enh):
    env = board(list(order), [(rank, enh, "hearts"), (4, "none", "clubs")])
    obs, score = resolve(env, [0])
    vamp = ability(obs, order.index(VAMP), 11)
    assert vamp == (1.1 if enh != "none" or (rank == 12 and order[0] == MASK) else 1.)
    print("mask", rank, enh, order, "vamp", vamp, "score", score)


def test_face_kicker_does_not_stop_bus_unless_scored():
    for js, mult in [([BUS], 1), ([BUS, "j_splash"], 0)]:
        env = board(js, [(4, "none", "hearts"), (4, "none", "clubs"), (12, "none", "spades")])
        obs, _ = resolve(env, [0, 1, 2])
        assert ability(obs, 0, 8) == mult


def test_moving_scoring_jokers_can_delay_clear():
    for order, expected in [(["j_joker", "j_duo"], 168), (["j_duo", "j_joker"], 112)]:
        env = board(order, [(2, "none", "hearts"), (2, "none", "clubs"), (9, "none", "spades")])
        _, score = resolve(env, [0, 1])
        assert score == expected
