"""CPU-only, synthetic tensors and existing logs. No game, optimizer or checkpoint writes."""
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent / "work"
RUNS = WORK / "Forkei-BalatroAI/engine-py/runs"
REV = "c2565fe31f2578b60cf87d4b9fc713a433b516ce"
BUNDLE = WORK / "walter-audit-1218/now" / ("balatro-ai-" + REV) / "balatro_v4_mod_bundle"


def load_walter():
    source = BUNDLE / "balatro_v4_model.py"
    weights = BUNDLE / "model_ema.pt"
    for path, digest in (
        (source, "53552f7a4a898afca27a827822f5da798dc6b21ac6534267120c76bf95196f56"),
        (weights, "325f1db617e9fd53db23c1c2f1f09433fd06a3326489f9d9c4008b444a753f9c"),
    ):
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unreviewed artifact {path}")
    spec = importlib.util.spec_from_file_location("walter_u33550", source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.BalatroV4PointerNet()
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(sd, strict=True)
    return net, sd


def fixture(shop, n=8):
    # Synthetic rows exercise the tensor contract only. No hidden state or game data.
    h = 8
    e = h + 2 + 1 + 2 + 1
    tm = torch.zeros(n, 23, dtype=torch.bool)
    tm[:, [5, 6, 8] if shop else [0, 1, 17]] = True
    em = torch.zeros(n, e, dtype=torch.bool)
    cm = torch.zeros(n, 5, h + 1, dtype=torch.bool)
    picks = torch.full((n, 5), h)
    if shop:
        em[:, h+3:h+5] = True
    else:
        picks[:, 0] = 0
        cm[:, 0, :h] = True
        cm[:, 1, 1:] = True  # STOP after one card
    hand = torch.zeros(n, h, 15)
    hand[:, :, 0] = torch.arange(2, 10) / 14
    hand[:, :, 1] = (torch.arange(h) % 4) / 3
    items = torch.zeros(n, 2, 9)
    if shop:
        items[:, :, 0] = torch.tensor([1., 2.]) / 299
    else:
        items.zero_()
    g = torch.zeros(n, 235)
    g[:, 1] = float(not shop)
    return dict(global_feat=g, hand_card=hand, joker=torch.zeros(n, 2, 19),
                consumable=torch.zeros(n, 1, 7), shop_item=items,
                pack_card=torch.zeros(n, 1, 15),
                entity_counts=torch.tensor([[0 if shop else h, 2, 0, 2 if shop else 0, 0]] * n),
                type_mask=tm, ent_mask_for_type=em, ent_econ=torch.zeros(n, e, 4),
                act_type=torch.full((n,), 8 if shop else 0),
                act_ent=torch.full((n,), h+3 if shop else 0),
                act_has_ent=torch.full((n,), shop), act_card_picks=picks,
                act_card_active=cm.any(-1), act_card_masks=cm,
                act_card_previews=torch.zeros(n, 5, h+1, 12),
                stake_ids=torch.full((n,), 8), extra_global=torch.zeros(n, 116),
                prev_ctx=torch.zeros(n, 256))


def shop_only(net, x):
    """Benchmark a homogeneous buy batch. Reject incompatible actions."""
    if not (x["act_type"] == 8).all() or not x["act_has_ent"].all() or x["act_card_active"].any():
        raise ValueError("requires a batch of buy actions")
    ctx, entities, v, bins = net.encode_state(**{k: x[k] for k in (
        "global_feat", "hand_card", "joker", "consumable", "shop_item", "pack_card",
        "entity_counts", "stake_ids", "extra_global", "prev_ctx")})
    kind = torch.distributions.Categorical(logits=net.score_type(ctx, x["type_mask"]))
    slot = torch.distributions.Categorical(logits=net.score_entity(
        ctx, entities, x["ent_econ"], x["act_type"], x["ent_mask_for_type"]))
    lp = kind.log_prob(x["act_type"]) + slot.log_prob(x["act_ent"])
    return lp, kind.entropy() + slot.entropy(), v, bins


def backward(net, result):
    net.zero_grad(set_to_none=True)
    lp, entropy, v, bins = result
    loss = (-lp - 0.01 * entropy + v.square() - bins.log_softmax(-1)[:, 32]).mean()
    if not torch.isfinite(loss):
        raise ValueError("non-finite synthetic loss")
    loss.backward()
    grads = {}
    for name, param in net.named_parameters():
        if param.grad is not None:
            if not torch.isfinite(param.grad).all():
                raise ValueError(name)
            grads[name] = param.grad
    return grads


def probe():
    net, sd = load_walter()
    play, shop = fixture(False), fixture(True)
    full = net.evaluate_actions(**shop)
    fast = shop_only(net, shop)
    torch.testing.assert_close(full, fast)
    a, b = backward(net, full), backward(net, fast)
    for name, param in net.named_parameters():
        zero = torch.zeros_like(param)
        torch.testing.assert_close(a.get(name, zero), b.get(name, zero))
    # None and a zero gradient may behave differently in an optimizer.
    missing = sorted(a.keys() - b.keys())
    both = {k: torch.cat((play[k], shop[k])) for k in play}
    res = net.evaluate_actions(**both)
    grads = backward(net, res)
    heads = {}
    for prefix in ("blocks.0.", "type_head.", "entity_q_proj.", "card_q_proj.",
                   "combat_value_head.", "non_combat_value_head.",
                   "combat_cat_value_head.", "non_combat_cat_value_head."):
        norm = sum(float(v.square().sum()) for k, v in grads.items() if k.startswith(prefix)) ** 0.5
        if not norm > 0:
            raise ValueError(prefix)
        heads[prefix] = norm
    with torch.inference_mode():
        timings = {"full": [], "buy_only": []}
        for i in range(24):
            for name in (list(timings) if i % 2 else list(reversed(timings))):
                t = perf_counter()
                if name == "full":
                    net.evaluate_actions(**shop)
                else:
                    shop_only(net, shop)
                if i >= 4:
                    timings[name].append((perf_counter() - t) * 1000)
        for k, v in net.state_dict().items():
            torch.testing.assert_close(v, sd[k].to(v.dtype), rtol=0, atol=0)
    return dict(parameters=sum(p.numel() for p in net.parameters()),
                content_shape=list(sd["content_table"].shape),
                content_nonzero_rows=int(sd["content_table"].ne(0).any(1).sum()),
                grad_norms=heads, buy_skipped_zero_grads=missing,
                buy_forward_ms_median={k: median(v) for k, v in timings.items()})


def summary(name):
    run = RUNS / name
    with (run / "progress.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    cfg = json.loads((run / "config.json").read_text())
    steps = cfg["n_envs"] * cfg["rollout_len"]
    if any(int(b["global_step"]) - int(a["global_step"]) != steps
           for a, b in zip(rows, rows[1:])):
        raise ValueError("non-contiguous logs")
    tail = rows[-50:]
    data = dict(rows=len(rows), final_update=int(rows[-1]["update"]),
                steps_per_row=steps, global_step=int(rows[-1]["global_step"]),
                tail50={k: mean(float(row[k]) for row in tail)
                        for k in ("t_env", "t_act", "t_update", "ep_len", "sps")})
    if (run / "p1_timing.csv").exists():
        with (run / "p1_timing.csv").open(newline="") as f:
            timing = list(csv.DictReader(f))
        if [r["global_step"] for r in timing] != [r["global_step"] for r in rows]:
            raise ValueError("misaligned timing")
        tail = timing[-50:]
        means = {k: mean(float(row[k]) for row in tail)
                 for k in ("total_s", "env_s", "act_s", "learn_s", "gae_s")}
        share = means["env_s"] / means["total_s"]
        data.update(timing50=means, env_share=share, env_2x_speedup=1/(1-share/2),
                    env_zero_time_speedup=1/(1-share))
    return data


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(1219)
    report = dict(revision=REV, torch=torch.__version__, synthetic_cpu=probe(),
                  main=summary("bg-human-a1-1217-more-plain"),
                  night=summary("bg-night-1219-fixed9h"))
    result = json.dumps(report, indent=2)
    path = ROOT / "output/walter-feasibility-1219.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(result + "\n", encoding="utf8")
    print(result)
