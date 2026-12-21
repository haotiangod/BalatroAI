"""Compare root proposal rules on archived, paired shop outcomes only. No rollout or fitting."""
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from branch_budget import paired_gain, proposals, race_weights, reserve_exit
from voucher_train import ENGINE

sys.path.insert(0, str(ENGINE / "python"))
import evalkit
import packed

FOLDER = ENGINE / "runs/bg-coach-1218-main/lessons"
PARENT = ENGINE / "runs/bg-rule-1218-pair/plain/checkpoints/final.pt"


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"wrong source {path}")


@torch.inference_mode()
def policy_scores(choices, valid):
    """Compute action log-probabilities using only the archived public observations."""
    net = evalkit.load_policy(PARENT, "cpu").eval()
    with np.load(FOLDER / "public.npz", allow_pickle=False) as buf:
        data = {key: torch.from_numpy(buf[key][valid]) for key in ("obs_f","obs_i","mask_b","mask_i")}
    out = []
    for ix in torch.arange(len(choices)).split(8):
        x = torch.from_numpy(choices)[ix]
        x = torch.where((x[:,:,0] < 0).unsqueeze(-1), x[:,:1], x).reshape(-1,2)
        idx = ix.repeat_interleave(choices.shape[1])
        obs, masks = packed.unpack({k: v[idx] for k,v in data.items()})
        acts = dict(a_type=x[:,0], a_ptr=x[:,1], a_sub=torch.full_like(x[:,0],-1),
                    a_tgt=torch.full((len(x),3),-1,dtype=torch.long), a_ntgt=torch.zeros_like(x[:,0]))
        out.append(net.evaluate(obs, masks, acts)["logp"].reshape(len(ix), -1).numpy())
    lp = np.concatenate(out)
    if not np.isfinite(lp).all() or lp.min() < -100:
        raise ValueError("invalid action log probabilities")
    return lp


def compare(x, actions, lp, rng):
    n = len(actions)
    # The old sampler always kept EndShop if the original action was not EndShop.
    # For anchor=EndShop the fixed rule falls back to an ordinary uniform challenger.
    random_pairs = [(0,i) for i in range(1,n)]
    fixed = [(0,i) for i in range(1,n) if actions[i,0] == 15] or random_pairs
    top = proposals(actions, lp, rng, 2)
    mixed = [(*top, i) for i in range(1,n) if i not in top] or [top]
    groups = dict(fixed_exit=fixed, random_two=random_pairs, model_two=[top],
                  exit_third=reserve_exit(actions[:,0],top),
                  mixed_three=mixed, all=[tuple(range(n))])
    # Integrate over all possible choices of four of eight worlds. Treat each
    # shop as one observation, not 70 independent observations.
    splits = np.array(list(itertools.combinations(range(8), 4)))
    first = x[:, splits].mean(2).T
    other = 2*x.mean(1) - first
    def measure(indices):
        q, test = first[:,indices], other[:,indices]
        winners = q == q.max(1,keepdims=True)
        switch = ~winners[:,0]
        delta = (test*winners).sum(1)/winners.sum(1)-test[:,0]
        gain = (delta*switch).mean()
        # Independent scalar check on the first split.
        assert abs(paired_gain(x, indices)[0] - delta[0]*switch[0]) < 1e-9
        return [gain, switch.mean(), len(indices)*4]
    report = {k:np.mean([measure(i) for i in pool], axis=0) for k,pool in groups.items()}
    # Each four-world split has six possible two-world screens. Reserve four
    # separate worlds for scoring. Average all tie breaks and random challengers.
    screens = splits[:, list(itertools.combinations(range(4), 2))]
    preliminary = x[:, screens].mean(-1).reshape(n, -1).T
    def race(indices):
        q = first[:, indices].repeat(6, axis=0)
        weights = race_weights(preliminary[:, indices], q)
        test = other[:, indices].repeat(6, axis=0)
        gain = (weights * (test - test[:, :1])).sum(1)
        return [gain.mean(), 1 - weights[:, 0].mean(), 2*len(indices) + 4]
    report["race_two_plus_two"] = np.mean([race(i) for i in mixed], axis=0)
    return report


def main():
    torch.set_num_threads(1)
    meta = json.loads((FOLDER/"result.json").read_text())
    verify(PARENT, json.loads((FOLDER/"plan.json").read_text())["parent"])
    for name in ("public","targets"):
        verify(FOLDER/(name+".npz"), meta[name.rstrip("s")+"_sha"])
    with np.load(FOLDER/"targets.npz",allow_pickle=False) as z:
        valid = z["valid"]
        choices, scores = z["choices"][valid], z["scores"][valid]
    if len(scores) != meta["usable"] or scores.shape[2] != 8 or meta["mismatches"]:
        raise ValueError("mismatched archived panel")
    lp = policy_scores(choices, valid)
    rng = random.Random(1219)
    rows = []
    for c,x,l in zip(choices,scores,lp):
        ok = c[:,0] >= 0
        if not ok[0] or ok.sum() < 2 or not np.array_equal((x>=0).all(1),ok):
            raise ValueError("missing paired outcomes")
        rows.append(compare(x[ok],c[ok],l[ok],rng))
    samples = {name: np.stack([r[name] for r in rows]) for name in rows[0]}
    def estimate(z):
        m = z.mean()
        err = 1.96*z.std(ddof=1)/np.sqrt(len(z))
        return [round(a,6) for a in (m,m-err,m+err)]
    report = dict(shops=len(rows), max_selection_worlds=4, held_out_worlds=4,
                  anchor_exit=int((choices[:,0,0]==15).sum()), eligible=len(valid),
                  sampled=int(json.loads((FOLDER/"plan.json").read_text())["n"]),
                  methods={name:dict(gain=estimate(z[:,0]), switch_rate=z[:,1].mean(),
                                     jobs=z[:,2].sum(), vs_model_two=estimate(z[:,0]-samples["model_two"][:,0]))
                           for name,z in samples.items()})
    report["race_vs_mixed"] = estimate(samples["race_two_plus_two"][:,0]-samples["mixed_three"][:,0])
    report["exit_third_vs_mixed"] = estimate(samples["exit_third"][:,0]-samples["mixed_three"][:,0])
    report["exit_present"] = int((choices[:,:,0]==15).any(1).sum())
    report["more_than_three_actions"] = int(((choices[:,:,0]>=0).sum(1)>3).sum())
    path = Path(__file__).parent/"output/branch-exit-1219.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
