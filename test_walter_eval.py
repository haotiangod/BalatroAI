import json
import pytest
import torch

from walter_eval import check_inputs, check_previews, score, STRUCTURAL, ESTIMATE
from walter_pair import compare


def game(i, won):
    return dict(seed=f"ZZ{i:06d}", won=won, raw_won=True, phase="Shop" if won else "GameOver",
                ante=9 if won else 8, capped=False, steps=1, masked_steps=0, error=None,
                actions=[1]+[0]*22)


def test_last_boss_does_not_count_on_loss():
    panel = [game(1, True), game(0, False)]
    stats = score(panel, ["ZZ000000", "ZZ000001"])
    assert stats["rate"] == .5 and stats["last_boss_loss"] == 1
    assert stats["wilson95"] == pytest.approx([.09452865, .90547135])


@pytest.mark.parametrize("change", [dict(seed="ZZ000001"), dict(ante=8), dict(phase="GameOver"),
                                     dict(raw_won=False), dict(capped=True), dict(steps=2)])
def test_bad_win_rejected(change):
    with pytest.raises(ValueError):
        score([dict(game(0, True), **change)], ["ZZ000000"])


def test_preview_gate_includes_stop_and_discard():
    pv = torch.zeros(3, 9, 12)
    hidden = torch.tensor([False, True, False])
    kind = torch.tensor([0, 0, 1])
    pv[0, -1, 7] = 1.
    check_previews(pv, ESTIMATE, hidden, kind)
    with pytest.raises(ValueError):
        check_previews(pv, STRUCTURAL, hidden, kind)
    for lane in (1, 2):
        pv.zero_()
        pv[lane, -1, 2] = 1.
        with pytest.raises(ValueError):
            check_previews(pv, ESTIMATE, hidden, kind)


def test_unseen_piles_are_redacted():
    g, ext = torch.zeros(2, 235), torch.zeros(2, 116)
    check_inputs(g, ext)
    for block, position in [(g, 159), (g, 210), (g, 231), (ext, 4), (ext, 36), (ext, 49), (ext, 100)]:
        block[1, position] = 1
        with pytest.raises(ValueError):
            check_inputs(g, ext)
        block.zero_()


def test_same_seed_pair_and_batch(tmp_path):
    def panel(protocol, wins, batch=2, limit=None):
        out = tmp_path / protocol
        out.mkdir(exist_ok=True)
        meta = dict(protocol=protocol, deck="blue", stake=8, unlocks="full", greedy=True, filter="vanilla",
                    games=4, prefix="ZZ", batch=batch, revision="w", jackdaw_rev="j",
                    source_sha="s", adapter_sha="a", python_sha="p", exe_sha="e")
        rows = [game(i, i in wins) for i in reversed(range(4))]
        if limit is not None:
            moves = [0]*23
            moves[0], moves[15], moves[20] = 1, 2, limit - 3
            rows[0].update(raw_won=False, capped=True, phase="Shop", steps=limit, actions=moves)
        (out / "plan.json").write_text(json.dumps(meta))
        (out / "games.jsonl").write_text("\n".join(map(json.dumps, rows)))
        (out / "result.json").write_text(json.dumps(dict(score(rows, [r["seed"] for r in rows]), seconds=1)))
        return out
    left = panel(STRUCTURAL, {0})
    right = panel(ESTIMATE, {0, 1, 2})
    r = compare(left, right)
    assert (r["both"], r["estimate_only"], r["neither"], r["delta_pp"]) == (1, 2, 1, 50.)
    with pytest.raises(ValueError, match="batch"):
        compare(left, panel(ESTIMATE, {0, 1}, 4))

    capped = compare(left, panel(ESTIMATE, {0, 1}, limit=2048))["estimate"]
    assert capped["rate"] == .5 and capped["n"] == 4 and capped["capped"] == 1
    assert capped["capped_moves"] == 2047 and capped["upper_if_all_caps_win"] == .75
    with pytest.raises(ValueError, match="truncation"):
        compare(left, panel(ESTIMATE, {0, 1}, limit=2047))
