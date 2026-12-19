"""Walter U33550 public interface probes. No optimizer, games or rollout.

Blue/Gold first blind and archived one-joker shops without consumables only.
The partial inputs omit unsupported fields. Their outputs must never be
treated as a faithful Jackdaw policy or sent to the main training environment.
"""
from hashlib import sha256
import io
import json
from pathlib import Path

import balatro_env as be
import numpy as np
import torch
from torch.distributions import Categorical

from walter_feasibility import BUNDLE, REV, RUNS, load_walter


OUTPUT = Path(__file__).resolve().parent / "output/walter-public-1219"
ROOTS = (7431, 13579, 8844, 5217)
WORLDS = (501, 1003, 1713)


def verify_mapping():
    raw = (BUNDLE / "id_mappings.json").read_bytes()
    if sha256(raw).hexdigest() != "7122f94a35412c60a569199dfc56d53f5db9a982da7db27e641cc4b4a52afcb2":
        raise ValueError("unreviewed action mappings")
    mapping = json.loads(raw)
    ids = mapping["action_types"]
    spec = be.env_spec()
    if (len(ids) != 23 or (ids["SelectBlind"], ids["SkipBlind"]) != (2,3)
            or spec["ACTION_TYPES"][:2] != ["select_blind","skip_blind"]
            or spec["GLOBAL_LEN"] != 359 or spec["N_ACTION_TYPES"] != 19):
        raise ValueError("unsupported action or observation layout")
    return mapping


def openings():
    """Group each fixed root with respun copies. Only two public slices leave here."""
    verify_mapping()
    cfg = dict(deck="blue",stake=8,unlock_mode="full",obs_version=5,ordered_targets=True,
               auto_order=False,auto_card_order=False,preview=False,move_budget=8,hand_move_budget=8)
    env = be.BalatroVecEnv(len(ROOTS), cfg, threads=1)
    live = env.buffers()
    env.reset_arrays(list(ROOTS))
    layout = be.env_spec()["PACKED"]
    def read(b,rows):
        def section(key, field):
            info = layout[key][field]
            start = info["offset"]
            return b[key][rows, start:start+info["len"]].copy()
        return section("obs_f","global"), section("mask_b","action_type_mask")
    pairs = []
    for i in range(len(ROOTS)):
        pairs.append(read(live,slice(i,i+1)))
        scratch = env.fork_worlds(i,list(WORLDS))
        pairs.append(read(scratch.buffers(),slice(None)))
    return tuple(np.concatenate(rows) for rows in zip(*pairs))


def project(g, mask):
    """Forkei core.rs global block -> Jackdaw env-now/observation.rs encode_global.

    No promotion of IDs, tag counts or unknown fields to Walter features. No
    hidden objects, seed, save, score preview or decision history are accepted.
    """
    n = len(g)
    if not n or g.shape != (n,359) or mask.shape != (n,19):
        raise ValueError("expected v5 public rows")
    if not (np.all(mask[:,:2] == 1) and np.all(mask[:,2:] == 0)):
        raise ValueError("all and only SelectBlind and SkipBlind must be legal")
    # Blue deck is slot 1 of the local 15-deck one-hot block. No current
    # blind, hands, jokers, consumables, vouchers or acquired tags at reset.
    if not (np.all(g[:,[0,6,20,35,39,46,52,274,345]] == 1) and np.all(g[:,17] == .125)
            and np.all(g[:,[9,19,29,31,34,36]] == 0) and np.all(g[:,129:185] == 0)
            and np.all(g[:,1:6] == 0) and np.all(g[:,7:9] == 0)):
        raise ValueError("unsupported opening")
    x = common_inputs(g)
    w = x["global_feat"].numpy()
    w[:,0] = w[:,7] = w[:,130] = 1  # BlindSelect, Small on deck and first selectable
    # The fixed opening has $4, zero interest units and zero debt.
    if not (np.allclose(g[:,21],np.log2(5)) and np.all(g[:,25] == 0)):
        raise ValueError("unexpected opening economy")
    w[:,233] = g[:,21]
    allowed = torch.zeros(n,23,dtype=torch.bool)
    allowed[:,2:4] = torch.from_numpy(mask[:,:2].astype(bool))
    return x, allowed


def common_inputs(g):
    n = len(g)
    w = np.zeros((n,235),np.float32)
    w[:,10] = g[:,17]
    w[:,12] = g[:,21]               # both use signed log2(1+abs(dollars))
    w[:,13:15] = g[:,26:28]/10
    w[:,15] = g[:,28]*16/15
    w[:,16] = g[:,30]
    w[:,17] = g[:,33]*4/5
    w[:,21] = np.expm1(g[:,37]*np.log(2))/10
    w[:,22] = np.minimum(g[:,38],5)/5
    w[:,23] = g[:,24]/4
    w[:,27] = np.log2(1+52*g[:,35])
    # Both enums run from Flush Five to High Card. Forkei additionally
    # includes played_this_round and encodes the level logarithmically.
    src = g[:,57:129].reshape(n,12,6)
    dst = w[:,30:90].reshape(n,12,5)
    dst[:,:,0] = np.expm1(src[:,:,0]*np.log(2))/20
    dst[:,:,1:4] = src[:,:,1:4]
    dst[:,:,4] = src[:,:,5]
    if not np.isfinite(w).all():
        raise ValueError("non-finite public field")
    # The reference bridge pads every empty group to one row. The count
    # mask still excludes all five placeholders from attention and pooling.
    x = dict(global_feat=torch.from_numpy(w), entity_counts=torch.zeros(n,5,dtype=torch.long),
             stake_ids=torch.full((n,),8,dtype=torch.long), extra_global=None, prev_ctx=None)
    for key,width in (("hand_card",15),("joker",19),("consumable",7),("shop_item",9),("pack_card",15)):
        x[key] = torch.zeros(n,1,width)
    return x


def to_local(action):
    if action.dtype != torch.long or not ((action == 2)|(action == 3)).all():
        raise ValueError("no action mapping outside the opening")
    return action - 2


def probe():
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1219)
        net, weights = load_walter()
        net.eval()
        g, mask = openings()
        x, legal = project(g, mask)
        n = len(g)
        def invariant(rows):
            groups = rows.reshape(len(ROOTS),len(WORLDS)+1,-1)
            torch.testing.assert_close(groups,groups[:,:1].expand_as(groups),rtol=0,atol=0)
        for item in (*x.values(), legal):
            if item is not None:
                invariant(item)
        with torch.no_grad():
            ctx, _, value, bins = net.encode_state(**x)
            logits = net.score_type(ctx, legal)
            invariant(logits)
            dist = Categorical(logits=logits)
            sampled = dist.sample()
            logp = dist.log_prob(sampled)
            local = to_local(sampled)
            if not mask[np.arange(n),local.numpy()].all() or dist.probs[~legal].any():
                raise ValueError("illegal sample or probability")
        # Re-evaluate exactly the model's own samples. Neither entity nor
        # card steps participate. The five mandatory placeholder steps carry
        # zero previews, zero activation and a dummy STOP slot.
        scored, entropy, v, cat = net.evaluate_actions(
            **x, type_mask=legal, act_type=sampled, act_ent=torch.zeros_like(sampled),
            act_has_ent=torch.zeros(n,dtype=torch.bool),
            ent_mask_for_type=torch.zeros(n,5,dtype=torch.bool), ent_econ=torch.zeros(n,5,4),
            act_card_picks=torch.ones(n,5,dtype=torch.long),
            act_card_active=torch.zeros(n,5,dtype=torch.bool),
            act_card_masks=torch.zeros(n,5,2,dtype=torch.bool),
            act_card_previews=torch.zeros(n,5,2,12))
        torch.testing.assert_close((scored,entropy,v,cat),(logp,dist.entropy(),value,bins))
        # Differentiate the sampled log-probability only. No labels or optimizer.
        (-scored.mean()).backward()
        norms = {}
        for prefix in ("blocks.0.", "type_head."):
            norm = sum(float(p.grad.square().sum()) for k,p in net.named_parameters()
                       if k.startswith(prefix) and p.grad is not None)**.5
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError("bad gradient for " + prefix)
            norms[prefix] = norm
        for key,p in net.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise ValueError("non-finite gradient")
            if key.startswith(("extra_num_proj.","prev_ctx_proj.","card_preview_proj.")):
                if p.grad is not None and p.grad.count_nonzero():
                    raise ValueError("excluded input path active")
        for k, p in net.state_dict().items():
            torch.testing.assert_close(p,weights[k].to(p.dtype),rtol=0,atol=0)
        return dict(scope="First Blue/Gold small blind, partial 235-vector only, no policy execution",
                    revision=REV, roots=len(ROOTS), resampled_per_root=len(WORLDS), rows=n,
                    device="CPU, one thread", extra_global=None, prev_ctx=None, card_previews=False,
                    local_to_walter={"select_blind":[0,2],"skip_blind":[1,3]},
                    public_inputs_invariant=True, logits_invariant=True, illegal_samples=0,
                    logp_abs_error=float((scored.detach()-logp).abs().max()), gradient_l2=norms,
                    weights_unchanged=True, optimizer_steps=0, game_actions_executed=0)


PUBLIC_SHA = "624442a603fbcce9286b1c1c82b0f16eca42d96f99ad0c707fba422b2293358b"


def shop_rows():
    """Read only the archived public tensors, never labels or rollout results."""
    raw = (RUNS/"bg-coach-1218-main/lessons/public.npz").read_bytes()
    if sha256(raw).hexdigest() != PUBLIC_SHA:
        raise ValueError("unreviewed shop fixture")
    fields = {"obs_f": ("global","shop","shop_x","jokers"),
              "obs_i": ("shop_id","jokers_id"),
              "mask_b": ("action_type_mask","joker_mask","shop_mask",
                         "shop_buy_and_use_mask","pack_open_mask","mask_x5")}
    layout = be.env_spec()["PACKED"]
    rows = {}
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        for block, names in fields.items():
            buf = z[block]
            for name in names:
                s = layout[block][name]
                i = s["offset"]
                rows[name] = buf[:,i:i+s["len"]].reshape(len(buf),*s["shape"])
    g = rows["global"]
    keep = (g[:,31] == .1) & (g[:,34] == 0)
    return {k:v[keep] for k,v in rows.items()}, len(g)


def project_shops(rows):
    mapping = verify_mapping()
    catalog = be.catalog_keys()
    centers = mapping["center_key_to_id"]
    types = mapping["action_types"]
    names = be.env_spec()["ACTION_TYPES"]
    if [names[i] for i in (4,8,9,10,11,15)] != [
            "sell_joker","buy","buy_and_use","reroll","open_pack","end_shop"]:
        raise ValueError("unexpected local actions")
    g, jk, shop = (rows[k] for k in ("global","jokers","shop"))
    n = len(g)
    if not (n and np.all(g[:,[3,20,274,345]] == 1) and np.all(g[:,31] == .1)
            and np.all(g[:,[29,34]] == 0) and np.all(jk[:,0,0] == 1)
            and not jk[:,1:,0].any() and not rows["mask_x5"].any()):
        raise ValueError("unsupported shop")
    def center(idx,prefix):
        if not (0 < idx < len(catalog) and catalog[idx].startswith(prefix)
                and catalog[idx] in centers):
            raise ValueError("unknown or obscured item")
        return centers[catalog[idx]]/299
    def money(v):
        return np.sign(v)*np.rint(np.exp2(abs(v))-1)
    x = common_inputs(g)
    w = x["global_feat"].numpy()
    dollars, debt = money(g[:,21]), money(g[:,22])
    interest = np.rint(g[:,25]*5)
    spend = np.maximum(0,dollars-5*interest)
    w[:,3] = 1
    w[:,7:10] = g[:,6:9]
    w[:,11] = money(g[:,19])/30
    w[:,229] = interest/np.maximum(1,g[:,24]*5)
    w[:,233] = np.log2(1+spend)
    counts = np.count_nonzero(shop[:,:,0],axis=1)
    width = max(1,int(counts.max()))
    x["entity_counts"][:,1] = 1
    x["entity_counts"][:,3] = torch.from_numpy(counts)
    x["shop_item"] = torch.zeros(n,width,9)
    # Group widths are [1,1,1,width,1], even when group count is zero.
    econ = np.zeros((n,width+4,4),np.float32)
    actions = []
    for r in range(n):
        j = jk[r,0]
        v = x["joker"][r,0].numpy()
        v[0] = center(rows["jokers_id"][r,0],"j_")
        v[2:9] = j[3]/4,j[2],j[4],j[5],j[15] if j[5] else 1,j[6],j[7]
        v[14] = 1-j[7]
        econ[r,1,1] = np.log1p(money(j[2]))/5
        slots = {}
        for p,s in enumerate(np.flatnonzero(shop[r,:,0])):
            item = shop[r,s]
            idx = rows["shop_id"][r,s]
            kind = tuple(item[1:6])
            if kind == (1,0,0,0,0):
                prefix, group = "j_",2
            elif kind == (0,1,0,0,0):
                prefix = "c_"
                group = next((k for k,a,b in ((3,"c_fool","c_world"),
                    (4,"c_mercury","c_eris"),(5,"c_familiar","c_black_hole"))
                    if catalog.index(a) <= idx <= catalog.index(b)),None)
                if group is None:
                    raise ValueError("unknown consumable")
            elif kind == (0,0,0,1,0):
                prefix, group = "v_",6
            elif kind == (0,0,0,0,1):
                prefix, group = "p_",7
            else:
                raise ValueError("unsupported merchandise")
            cost = money(item[6])
            affordable = cost <= 0 or cost <= dollars[r]-debt[r]
            bonus = int(item[7] == 4)
            space = (1 < round(g[r,30]*10)+bonus if group == 2 else
                     0 < round(g[r,33]*4)+bonus if group < 6 else True)
            x["shop_item"][r,p].numpy()[:] = (
                center(idx,prefix),group/9,item[6],affordable,space,item[7]/4,
                *rows["shop_x"][r,s,:3])
            slots[s] = (group,3+p)
            econ[r,3+p] = np.log1p(cost)/5,0,np.clip(spend[r]-cost,-25,25)/25,affordable
        legal = set(np.flatnonzero(rows["action_type_mask"][r]))
        pairs = {}
        for t, name in ((10,"Reroll"),(15,"NextRound")):
            if t in legal:
                pairs[t,-1] = types[name],-1
        for t, key in ((4,"joker_mask"),(8,"shop_mask"),(9,"shop_buy_and_use_mask"),(11,"pack_open_mask")):
            for ptr in np.flatnonzero(rows[key][r]):
                if t == 4:
                    if ptr:
                        raise ValueError("unexpected sell slot")
                    pairs[t,0] = types["SellJoker"],1
                    continue
                group,ent = slots.get(ptr+7 if t == 11 else ptr,(None,None))
                if (group is None or (t == 11) != (group == 7)
                        or (t == 9 and group not in (3,4,5))):
                    raise ValueError("unmapped merchandise target")
                name = ("OpenBooster" if t == 11 else "BuyAndUse" if t == 9 else
                        "RedeemVoucher" if group == 6 else "BuyCard")
                pairs[t,int(ptr)] = types[name],ent
        if not pairs or {t for t,_ in pairs} != legal or len(set(pairs.values())) != len(pairs):
            raise ValueError("incomplete or ambiguous shop action map")
        actions.append(pairs)
    if not np.isfinite(econ).all() or any(v is not None and not torch.isfinite(v).all() for v in x.values()):
        raise ValueError("non-finite public field")
    return x,torch.from_numpy(econ),actions


@torch.inference_mode()
def shop_probe():
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        net,_ = load_walter()
    net.eval()
    rows,total = shop_rows()
    x,econ,pairs = project_shops(rows)
    # Verify selected omitted fields never enter the network. This is a
    # projection test, not a rerandomization of a private shop save.
    rows["global"][:,129:274] = np.nan
    rows["shop"][:,:,8:] = np.nan
    rows["shop_x"][:,:,3] = np.nan
    rows["jokers"][:,:,8:15] = np.nan
    other,other_econ,other_pairs = project_shops(rows)
    torch.testing.assert_close((x,econ),(other,other_econ),atol=0,rtol=0)
    if pairs != other_pairs:
        raise ValueError("action map changed")
    n = len(pairs)
    tm = torch.zeros(n,23,dtype=torch.bool)
    em = torch.zeros(n,23,econ.shape[1],dtype=torch.bool)
    candidates = []
    for r,forward in enumerate(pairs):
        reverse = {v:k for k,v in forward.items()}
        for local,(kind,slot) in forward.items():
            if reverse[kind,slot] != local:
                raise ValueError("lossy shop action mapping")
            tm[r,kind] = True
            if slot >= 0:
                em[r,kind,slot] = True
            candidates.append((r,kind,slot))
    row,t,slot = torch.tensor(candidates).T
    m = len(row)
    has = slot >= 0
    ent = slot.clamp_min(0)
    ctx,tokens,*_ = net.encode_state(**x)
    t_logits = net.score_type(ctx,tm)
    other_ctx,other_tokens,*_ = net.encode_state(**other)
    torch.testing.assert_close((t_logits,tokens),(net.score_type(other_ctx,tm),other_tokens),rtol=0,atol=0)
    valid = em[row,t].clone()
    valid[~has,0] = True
    e_logits = net.score_entity(ctx[row],tokens[row],econ[row],t,valid)
    logp = t_logits.log_softmax(-1)[row,t]+e_logits.log_softmax(-1)[torch.arange(m),ent]
    mass = torch.zeros(n).index_add_(0,row,logp.exp())
    torch.testing.assert_close(mass,torch.ones_like(mass),rtol=0,atol=2e-6)
    scored,*_ = net.evaluate_actions(
        **{k:v[row] if v is not None else None for k,v in x.items()},
        type_mask=tm[row],act_type=t,act_ent=ent,act_has_ent=has,
        ent_mask_for_type=em[row,t],ent_econ=econ[row],
        act_card_picks=torch.ones(m,5,dtype=torch.long),
        act_card_active=torch.zeros(m,5,dtype=torch.bool),
        act_card_masks=torch.zeros(m,5,2,dtype=torch.bool),
        act_card_previews=torch.zeros(m,5,2,12))
    torch.testing.assert_close(scored,logp,atol=2e-5,rtol=0)
    return dict(scope="Blue/Gold one joker, no held consumables, partial features, archived shops only",
                revision=REV,public_sha256=PUBLIC_SHA,archive_rows=total,rows=n,
                antes=sorted(set(np.rint(rows["global"][:,17]*8).astype(int).tolist())),
                joint_actions=m,counts_by_walter_type={name:int((t==idx).sum()) for name,idx
                    in verify_mapping()["action_types"].items() if (t==idx).any()},
                probability_mass_abs_error=float((mass-1).abs().max()),
                logp_abs_error=float((scored-logp).abs().max()),
                ignored_columns_invariant=True,extra_global=None,prev_ctx=None,card_previews=False,
                optimizer_steps=0,game_actions_executed=0)


if __name__ == "__main__":
    report = json.dumps(probe(),indent=2)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/"summary.json").write_text(report+"\n",encoding="utf8")
    print(report)
    report = json.dumps(shop_probe(),indent=2)
    (OUTPUT/"shop.json").write_text(report+"\n",encoding="utf8")
    print(report)
