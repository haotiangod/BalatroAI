"""Read-only checkpoint probe on fixed first-hand test fixtures. No policy action is executed."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import balatro_env as be

from voucher_train import ENGINE, ENV
from policy_audit import audit_env, audit_run

sys.path.insert(0, str(ENGINE / "python"))
import evalkit
import packed
import policy as po

RUN = ENGINE / "runs/bg-night-1219-fixed9h"
SEEDS = (3719, 7219)
OUTPUT = Path(__file__).parent / "output/joker-inputs-1219"


def catalog():
    data, columns = be.desc_catalog()
    names = be.catalog_names()
    return [dict(id=i, key=key, name=names[i],
                 features=" ".join(f"{c[2:]}={x:.4g}" for c, x in zip(columns, data[i])
                                   if c.startswith("j:") and not c.startswith("j:proto_") and x))
            for i, key in enumerate(be.catalog_keys()) if key.startswith("j_")]


def snapshot(key):
    return make_obs([key], SEEDS)


def combo_snapshot(key, active):
    # Blueprint copies right. Brainstorm copies the leftmost joker.
    jokers = [key, "j_joker"] if (key == "j_blueprint") == active else ["j_joker", key]
    return make_obs(jokers, tuple(range(880,896)))


def make_obs(jokers, seeds):
    cfg = dict(ENV, deck="blue", stake=8, unlock_mode="full", start_kit={"jokers": jokers})
    if audit_env(cfg):
        raise ValueError(audit_env(cfg))
    n = len(seeds)
    v = be.BalatroVecEnv(n, cfg, threads=1)
    b = v.buffers()
    v.reset_arrays(list(seeds))
    z = np.zeros(n, np.int64)
    # SelectBlind only. Do not play, discard, or advance any hypothetical choice.
    v.step_arrays(z, z, z, np.full((n, packed.MAX_TGT), -1, np.int64), z)
    if b["fallback"].any():
        raise RuntimeError("unexpected fallback")
    def tensor(k):
        return torch.from_numpy(b[k].copy())
    return (packed.obs_dict(tensor("obs_f"), tensor("obs_i")),
            packed.mask_dict(tensor("mask_b"), tensor("mask_i")))


def without_scores(obs):
    # Retain the hand type, row validity, payout, luck and public blind requirements.
    sp, g = obs["sub_play"].clone(), obs["g_pv"].clone()
    sp[:, :, [po.SP_LSCORE, po.SP_LCHIPS, po.SP_LMULT, po.SP_CLEARS]] = 0
    g[:, [po.GPV_BEST, po.GPV_BEST_TYPE, 5]] = 0
    return dict(obs, sub_play=sp, g_pv=g)


@torch.inference_mode()
def probe(model, row):
    obs, mask = snapshot(row["key"])
    if not (obs["jokers_id"][:, 0] == row["id"]).all():
        raise RuntimeError("missing joker " + row["key"])
    acts = model.act(obs, mask, greedy=True)
    evalkit.require_policy_actions(acts["a_type"].numpy(), mask["action_type_mask"].numpy())
    keys = ("a_type", "a_sub", "a_ptr", "a_tgt", "a_ntgt")
    fixed = {k: acts[k] for k in keys}
    scores = obs["sub_play"][:, :, po.SP_LSCORE]
    row["valid_previews"] = int(obs["sub_play"][:, :, po.SP_OK].sum())
    row["best_scores"] = " ".join(str(round(2**(16*x)-1)) for x in scores.amax(1).tolist())
    row["decisions"] = " ".join(evalkit.ACTION_NAMES[t] for t in acts["a_type"].tolist())
    for name, variant in [("id", dict(obs, jokers_id=torch.zeros_like(obs["jokers_id"]))),
                          ("score", without_scores(obs))]:
        other = model.act(variant, mask, greedy=True)
        diff = (other["ipack"][:, :po.IP_NTOK] != acts["ipack"][:, :po.IP_NTOK]).any(1)
        row[name + "_changed"] = int(diff.sum())
        lp = model.evaluate(variant, mask, fixed)["logp"]
        if not torch.isfinite(lp).all():
            raise ValueError(row["key"])
        row[name + "_max_abs_dlogp"] = round(float((lp - acts["logp"]).abs().max()), 6)


@torch.inference_mode()
def copy_direction(model):
    result = {}
    for key in ("j_blueprint", "j_brainstorm"):
        result[key] = {}
        for active in (False, True):
            o, m = combo_snapshot(key, active)
            a = model.act(o, m, greedy=True)
            evalkit.require_policy_actions(a["a_type"].numpy(), m["action_type_mask"].numpy())
            result[key]["active" if active else "inactive"] = {
                "hands": len(a["a_type"]), "move": int((a["a_type"] == po.A_MOVE_J).sum()),
                "legal": int(m["action_type_mask"][:,po.A_MOVE_J].sum())}
    return result


def main():
    torch.set_num_threads(1)
    ck = RUN / "checkpoints/final_model.pt"
    sha = hashlib.sha256(ck.read_bytes()).hexdigest()
    if sha != json.loads((RUN / "status.json").read_text())["weights"] or audit_run(RUN):
        raise ValueError("checkpoint or configuration mismatch")
    model = evalkit.load_policy(ck, "cpu").eval()
    rows = catalog()
    if len(rows) != 150:
        raise ValueError("catalog size")
    for row in rows:
        probe(model, row)
    result = dict(sha256=sha, fixtures=len(rows)*len(SEEDS), descriptors=hasattr(model,"DESC_CAT"),
                  joker_feature_rows=sum(bool(r["features"]) for r in rows),
                  play_skip=float(model.pv_play_skip.weight[0, po.PP_DELTA_BEST].detach()),
                  discard_skip=float(model.pv_disc_skip.weight[0, po.PD_KEPT_DELTA].detach()))
    for name in ("id", "score"):
        result[name+"_changed"] = sum(r[name+"_changed"] for r in rows)
        result[name+"_sensitive_jokers"] = sum(r[name+"_max_abs_dlogp"] > 1e-4 for r in rows)
    result["copy_direction"] = copy_direction(model)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT/"jokers.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT/"summary.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
