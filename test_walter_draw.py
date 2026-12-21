"""Public-information tests only. No live game, external weights or optimizer."""
import itertools

import pytest
import torch

from walter_draw import DIM, JOINT_DIM, encode, features, joint_features, query


def test_gold_blue_and_overlap_are_public_counts_only():
    # One Gold, one Blue, one card with both, and 34 ordinary cards.
    info = dict(why=None, total=37, n=[1,2,3,4,5], serpent=False, cards=[
        [2,0,7,0,0,0,1], [3,0,0,0,3,0,1], [4,0,7,0,3,0,1], [5,0,0,0,0,0,34]])
    for k in range(1, 6):
        for attr in (dict(enhancement="gold"), dict(seal="blue")):
            q = query(info, k, **attr)
            assert q["matches"] == 2
            assert q["hit"] == pytest.approx(1 - (37-k)*(36-k)/(37*36))
        both = query(info, k, enhancement="gold", seal="blue")
        assert both["matches"] == 1 and both["hit"] == pytest.approx(k/37)
    assert query({"why": "hidden"}, 5, seal="blue") == {"why": "hidden"}


def fixture():
    return dict(why=None, total=6, n=[1, 2, 3, 4, 5], serpent=False, cards=[
        [14, 0, 5, 1, 2, 7, 2],
        [14, 0, 5, 1, 2, 8, 1],
        [2, 3, 0, 0, 0, 0, 2],
        [0, 3, 6, 4, 4, 0, 1],
    ])


def test_different_legal_sizes_and_joint_distribution():
    info = fixture()
    m, j = encode([info, {"why": "hidden"}])
    assert m.shape == (2, 5, DIM) == (2, 5, 104)
    assert j.shape == (2, 4, JOINT_DIM) == (2, 4, 46)
    assert not j[1].any() and not m[1].any()
    assert m.device.type == j.device.type == "cpu"
    assert m.dtype == j.dtype == torch.float32
    assert j[0, :, 35].tolist() == [2, 1, 2, 1]
    assert j[0, :, 34].tolist() == [7, 8, 0, 0]
    assert j[0, 3, 1:14].sum() == 0
    assert j[0, 3, [17, 23, 29, 33]].sum() == 4
    assert m[0, 0, 6] == pytest.approx(1/6)
    assert m[0, 0, 7] == pytest.approx(22/6)
    for k in range(1, 6):
        combinations = list(itertools.combinations(range(6), k))
        q = query(info, k, rank=14, suit="hearts", enhancement="steel", edition="foil",
                  seal="red", perma_bonus=7.)
        assert q["matches"] == 2
        pmf = [sum(sum(i < 2 for i in group) == t for group in combinations) / len(combinations)
               for t in range(k+1)]
        assert q["pmf"] == pytest.approx(pmf)
        assert j[0, 0, 35+k] == pytest.approx(1 - pmf[0])
        assert j[0, 0, 40+k] == pytest.approx(k/3)
        for attr in (12, 13, 21, 25, 29):  # ace, hearts, steel, foil, red
            assert m[0, k-1, 8+attr] == pytest.approx(0.5)
            assert m[0, k-1, 40+attr] == pytest.approx(query(info, k, rank=14)["hit"])
            assert m[0, k-1, 72+attr] == pytest.approx(k/2)


def test_hidden_disabled_empty_and_short_draws():
    hidden = {"why": "hidden"}
    empty = dict(why=None, total=0, n=[0, 0, None, None, None], serpent=False, cards=[])
    assert query(hidden, 1) == hidden
    assert query(empty, 1)["pmf"] == [1.]
    assert query(empty, 3)["why"] == "unavailable"
    for batch in ([], [hidden], [empty], [hidden, empty]):
        assert features(batch).shape == (len(batch), 5, DIM)
        assert joint_features(batch).shape == (len(batch), 1, JOINT_DIM)
        assert not joint_features(batch).any()
    serpent = dict(fixture(), serpent=True, n=[3, 3, 3, None, None])
    m, j = encode([empty, serpent])
    assert m[0, :, 1].tolist() == [1, 1, 0, 0, 0]
    assert m[1, :, 3].tolist() == [.375, .375, .375, 0, 0]
    assert m[1, :, 5].all()
    assert not j[1, :, 39:41].any()
    torch.testing.assert_close(j[1, :, 36], j[1, :, 38])


def test_malformed_input_rejected():
    for row in (dict(fixture(), total=10), dict(fixture(), n=[7, 2, 3, 4, 5]),
                dict(fixture(), total=1, cards=[[14, 0, 6, 0, 0, 0, 1]], n=[1] * 5)):
        with pytest.raises(ValueError):
            encode([row])


def test_unknown_card_count_does_not_change_width_and_legal_zero_is_known():
    opaque = dict(fixture(), why="hidden", cards=[None] * 500)
    short = dict(fixture(), n=[0, 0, 0, 1, 2])
    m, j = encode([opaque, short])
    assert not m[0].any() and not j[0].any() and j.shape[1] == 4
    assert m[1, 0, :2].tolist() == [1., 1.]
    assert query(short, 1, rank=14)["hit"] == 0.
    assert not m[1, 0, 40:].any()
    assert not j[1, :, 36:39].any()


def test_limits_cover_all_five_discards_and_scores_are_not_used():
    info = dict(fixture(), n=[2, 3, 4, 5, 6])
    q = query(info, 5, rank=0)
    assert q["hit"] == 1. and q["expected"] == 1.
    assert q["n"] == 6  # restoring a pre-existing vacant slot
    assert query(info, 4, suit="diamonds")["pmf"][0] == 1.
    m, j = encode([info])
    torch.testing.assert_close(j[0, :, 40], torch.ones(4))
    torch.testing.assert_close(j[0, :, 45], j[0, :, 35])
    assert m[0, 4, 72:85].sum() == pytest.approx(5.)  # the Stone is unranked
    assert m[0, 4, 85:89].sum() == pytest.approx(6.)  # printed suits remain visible
