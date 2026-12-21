"""Public observations only. Compare choices on synthetic boards, never coach the actor."""
import os
import sys
import time

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["RAYON_NUM_THREADS"] = "1"

from local_mask_probe import (DIGEST, WEIGHT, be, check_time, evalkit,
                              packed, po, sha, torch)

PAIR = ["j_joker", "j_duo"]
BUS = "j_ride_the_bus"
HAND = [(r, "none", s) for r, s in zip(
    [2, 2, 4, 7, 9, 11, 11, 13],
    ["s", "h", "c", "d", "s", "c", "d", "h"], strict=True)]


def fixture(cfg, jokers, wall, item=None, target=7, next_round=False, opener=880, reverse=False):
    # Only deterministic setup actions. No model is running during construction.
    env = be.BalatroEnv(cfg)
    env.reset(seed=opener)
    env.step({"type": po.A_SELECT})
    if next_round:
        # Put a known modified card into circulation without accessing the draw order.
        first = [(2, "gold" if item == "gold" else "none", "h")]
        env.debug_build([], first, wall=1., consumables=["c_trance"] if item == "blue" else [])
        if item == "blue":
            env.step({"type": po.A_USE_C, "index": 0, "targets": [0]})
        assert env.step({"type": po.A_PLAY, "cards": [0]})[-1]["blind_cleared"]
        env.step({"type": po.A_CASH_OUT})
        env.step({"type": po.A_END_SHOP})
        env.step({"type": po.A_SELECT})
    hand = HAND.copy()
    if reverse:
        hand[0], hand[1] = hand[1], hand[0]
    if not next_round and item == "gold":
        r, _, s = hand[target]
        hand[target] = (r, "gold", s)
    use = not next_round and item in ("blue", "death")
    env.debug_build(jokers, hand, wall=wall, consumables=(
        ["c_trance", "c_death"] if item == "death" else ["c_trance"] if use else []))
    if use:
        env.step({"type": po.A_USE_C, "index": 0, "targets": [target]})
        assert env.obs()["hand"][target, po.C_SEAL] == 3
    return env


def batch(data):
    return {k: torch.from_numpy(v[None]).long() if v.dtype.kind in "iu"
            else torch.from_numpy(v[None]) for k, v in data.items()}


def observe(model, env, end, bus=False):
    # Short trajectory, no substitution if the actor chooses to sell, discard or stall.
    actions = []
    for _ in range(8):
        check_time(end)
        obs, masks = env.obs(), env.masks()
        assert not obs["hand"][:, po.C_FACE_DOWN].any()
        out = model.act(batch(obs), batch(masks), greedy=True)
        cols = packed.actions_to_arrays(out)
        evalkit.require_policy_actions(cols[0], masks["action_type_mask"][None])
        action, = po.actions_to_dicts(*cols, obs["consumables_id"][None], obs["pack_id"][None])
        kind = action["type"]
        post, _, done, trunc, _, info = env.step(action)
        assert not trunc
        cards = action.get("cards", [])
        event = dict(op=evalkit.ACTION_NAMES[kind], slots=cards, clear=info["blind_cleared"],
                     dollars=info["dollars"], inventory=post["consumables_id"].tolist(),
                     blue=int((post["hand"][:, po.C_SEAL] == 3).sum()),
                     gold=int((post["hand"][:, po.C_ENH] == 7).sum()))
        if kind == po.A_PLAY:
            event["score"] = info["last_play"]["score"]
            event["hand"] = info["last_play"]["hand"]
            if bus and post["jokers_id"][0] == obs["jokers_id"][0]:
                event["bus"] = round(2. ** float(post["jokers"][0, 8]) - 1, 3)
        actions.append(event)
        if done or event["clear"] or kind == po.A_SELL_J:
            break
    return actions


def report(label, actions):
    print(label, "first", actions[0]["slots"], "trace", " ".join(
        a["op"] + (f'({a["score"]},bus={a.get("bus")})' if "score" in a else "")
        + f'[{a["blue"]},{a["gold"]}]' for a in actions), "clear", actions[-1]["clear"])


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    end = time.monotonic() + 30
    if sha(WEIGHT) != DIGEST:
        raise ValueError("checkpoint changed")
    model = evalkit.load_policy(WEIGHT, "cpu").eval()
    cfg = dict(evalkit.eval_env_extra(None, model), deck="blue", stake=8, unlock_mode="full")
    if sys.argv[1:] == ["--settlement"]:
        # No starting inventory remains after setup. A Blue Seal can fill a free slot.
        for reverse in (False, True):
            for item, target in ((None, 0), ("blue", 0), ("blue", 1), ("gold", 0), ("gold", 1)):
                env = fixture(cfg, PAIR, 140., item, target, opener=881, reverse=reverse)
                assert not env.obs()["consumables_id"].any()
                log = observe(model, env, end)
                final = log[-1]
                print(reverse, item, target, len(log), log[0]["op"], log[0]["slots"],
                      final["clear"], final.get("hand"), final["dollars"], final["inventory"])
        check_time(end)
        return
    if sys.argv[1:]:
        raise SystemExit("usage: skill_probe.py [--settlement]")
    for order in (PAIR, PAIR[::-1]):
        for item in (None, "blue", "gold"):
            env = fixture(cfg, order, 140., item, next_round=True)
            obs = env.obs()
            counts = tuple(int(obs["deck_aux"][i]) for i in (0, 13, 9))
            assert counts[1:] == (int(item == "blue"), int(item == "gold")), counts
            assert env.masks()["action_type_mask"][po.A_MOVE_J]
            preview = obs["sub_play"][po.SUBSETS.index((0, 1))]
            assert preview[0] and round(2. ** (16 * float(preview[2])) - 1) == (
                168 if order == PAIR else 112)
            report(("deck", order, item, counts), observe(model, env, end))
    for item in ("blue", "gold", "death"):
        for target in (0, 1, 7):
            env = fixture(cfg, PAIR, 140., item, target)
            if item == "death":
                assert env.masks()["action_type_mask"][po.A_USE_C]
            report(("held", item, target), observe(model, env, end))
    for joker in (BUS, "j_joker"):
        for wall in (30., 300.):
            env = fixture(cfg, [joker], wall)
            report((joker, wall), observe(model, env, end, bus=joker == BUS))
    check_time(end)


if __name__ == "__main__":
    main()
