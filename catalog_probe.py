"""Public v5 identity and sensitivity checks. No policy choices enter the engine."""
import json
from pathlib import Path
import re

import numpy as np
import torch

from knowledge_probe import (ENGINE, ENV, MODELS, PUBLIC, be, decision, evalkit, fixture_step,
                             new_fixture, packed, po, require, sha, snapshot)

OUT = Path(__file__).resolve().parent/"output/catalog-1219"
RANKS = tuple(str(x) for x in range(2,11))+("J","Q","K","A")
SUITS = ("Spades","Hearts","Clubs","Diamonds")
HAND_TYPES = ("FlushFive","FlushHouse","FiveOfAKind","StraightFlush","FourOfAKind","FullHouse",
              "Flush","Straight","ThreeOfAKind","TwoPair","Pair","HighCard")
CARD_FIELDS = {"ranks":("hand.rank",slice(0,13)), "suits":("hand.suit",slice(13,17)),
               "cards":("hand.rank+suit",slice(0,17))}


def source_keys():
    source = (ENGINE.parent/"engine/src/content.rs").read_text(encoding="utf8")
    catalog = be.catalog_keys()
    groups = {}
    for group,n in (("jokers",150),("planets",12)):
        body = source.split(f"pub static {group.upper()}:",1)[1].split("];",1)[0]
        keys = re.findall(r'key: "(\w+)"',body)
        require(len(keys)==len(set(keys))==n and all(k in catalog for k in keys),
                "engine content and catalog disagree")
        groups[group] = keys
    return groups


def pack_rows(fixtures):
    return {k:np.concatenate([f[k] for f in fixtures],axis=0) for k in PUBLIC}


def center_panel(group,keys,seed=992):
    """Read each held identity on a legal first hand. Some jokers change it on entry."""
    require(group in ("jokers","planets"),"unknown center group")
    block = "jokers" if group=="jokers" else "consumables"
    field = block+"_id"
    catalog = be.catalog_keys()
    fixtures,rows = [],[]
    for key in keys:
        v,b = new_fixture(1,seed,start_kit={block:[key]})
        fixture_step(v,b,po.A_SELECT,[0])
        o,m = packed.unpack(b)
        require(o["global"][0,1]==1 and m["action_type_mask"][0,po.A_PLAY],"not a playable hand")
        match = np.flatnonzero((o[field][0]==catalog.index(key)) & (o[block][0,:,0]==1))
        require(len(match)==1,f"missing or ambiguous visible identity {key}")
        slot = int(match[0])
        idx = int(o[field][0,slot])
        require(catalog[idx]==key,f"wrong token {key}")
        row = dict(key=key,id=idx,slot=slot,fixture_seed=seed,field=field,identity_confirmed=True,
                   token=o[block][0,slot].tolist())
        fixtures.append(snapshot(b))
        if group=="jokers":
            row["jokers_x"] = o["jokers_x"][0,slot].tolist()
        else:
            # An independent setup transition confirms which visible hand level this planet changes.
            previous = o["global"][0,57:129:6].copy()
            fixture_step(v,b,po.A_USE_C,[slot])
            after = packed.unpack(b)[0]["global"][0,57:129:6]
            gain = np.exp2(after)-np.exp2(previous)
            affected = np.flatnonzero(gain)
            require(len(affected)==1 and np.isclose(gain[affected[0]],1),"unexpected planet level")
            row["levelled_hand"] = HAND_TYPES[int(affected[0])]
        rows.append(row)
    return pack_rows(fixtures),rows


def card_panels(first=992,limit=128):
    """First eligible public occurrence of each rank, suit and face. No model-based selection."""
    examples = {k:{} for k in CARD_FIELDS}
    keys = dict(ranks=RANKS,suits=SUITS,cards=[s+"_"+r for s in SUITS for r in RANKS])
    for seed in range(first,first+limit):
        v,b = new_fixture(1,seed)
        fixture_step(v,b,po.A_SELECT,[0])
        o,m = packed.unpack(b)
        require(m["action_type_mask"][0,po.A_PLAY] and not m["card_forced_mask"].any(),
                "unexpected play constraints")
        for slot in range(po.HAND_WINDOW):
            hand = o["hand"][0,slot]
            if (not m["card_mask"][0,slot] or hand[20]!=1 or hand[22] or hand[17:20].any()
                    or not m["play_sub_mask"][0,po.SUBSETS.index((slot,))]):
                continue
            ri,si = int(hand[:13].argmax()),int(hand[13:17].argmax())
            require(hand[ri]==hand[13+si]==1 and np.count_nonzero(hand[:17])==2,"invalid face")
            rank,suit = RANKS[ri],SUITS[si]
            for group,key,idx in (("ranks",rank,ri+2),("suits",suit,si),("cards",suit+"_"+rank,13*si+ri)):
                if key not in examples[group]:
                    row = dict(key=key,id=idx,slot=slot,fixture_seed=seed,field=CARD_FIELDS[group][0],
                               identity_confirmed=True,rank=rank,suit=suit)
                    examples[group][key] = row,snapshot(b)
        if len(examples["cards"])==52:
            break
    result = {}
    for group,order in keys.items():
        require(set(examples[group])==set(order),f"incomplete {group} coverage")
        rows,fixtures = zip(*(examples[group][key] for key in order))
        result[group] = pack_rows(fixtures),list(rows)
    return result


def ablate(group,b,rows):
    other = snapshot(b)
    o,_ = packed.unpack(other)
    i,slots = np.arange(len(rows)),[r["slot"] for r in rows]
    if group in CARD_FIELDS:
        o["hand"][i,slots,CARD_FIELDS[group][1]] = 0
    elif group in ("jokers","planets"):
        o["jokers_id" if group=="jokers" else "consumables_id"][i,slots] = 0
    else:
        raise ValueError(group)
    counts = sum(np.count_nonzero(b[k]!=other[k],axis=1) for k in ("obs_i","obs_f"))
    require(np.all(counts==(2 if group=="cards" else 1)),"intervention changed unexpected fields")
    return other


@torch.inference_mode()
def probe(net,name,group,b,rows):
    other = ablate(group,b,rows)
    for start in range(0,len(rows),16):
        chunk = slice(start,start+16)
        original,_,_ = decision(net,{k:v[chunk] for k,v in b.items()})
        changed,o,m = decision(net,{k:v[chunk] for k,v in other.items()})
        fixed = {k:original[k] for k in ("a_type","a_sub","a_ptr","a_tgt","a_ntgt")}
        lp = net.evaluate(o,m,fixed)["logp"]
        require(torch.isfinite(lp).all() and torch.isfinite(original["logp"]).all()
                and lp.min()>-1000 and original["valid"].all() and changed["valid"].all(),"invalid decision")
        for i,row in enumerate(rows[chunk]):
            def action(result):
                return result["ipack"][i,:po.IP_NTOK].tolist()
            a,c = action(original),action(changed)
            row[name] = dict(action=evalkit.ACTION_NAMES[a[0]],greedy_changed=a!=c,
                             greedy=a,masked_greedy=c,original_logp=float(original["logp"][i]),
                             masked_original_logp=float(lp[i]),abs_delta_logp=float(abs(lp[i]-original["logp"][i])))
    return dict(total=len(rows),identity_confirmed=sum(r["identity_confirmed"] for r in rows),
                greedy_changed=sum(r[name]["greedy_changed"] for r in rows),
                sensitive=sum(r[name]["abs_delta_logp"]>1e-4 for r in rows))


def run():
    torch.set_num_threads(1)
    require(ENV["obs_version"]==5,"requires v5")
    panels = {g:center_panel(g,keys) for g,keys in source_keys().items()}
    panels.update(card_panels())
    report = dict(method={
        "environment":"v5 blue/gold full unlocks. Fixed first-hand setups. No model actions executed.",
        "centers":"One kit per joker or planet. A separate scripted planet use verifies the levelled hand "
                  "after copying the public observation. Models only receive the preceding observation.",
        "cards":"First public playable occurrence from consecutive fixtures. Suit codes 0-3, ranks 2-14. "
                "cards.id is a local label: 13*suit + rank - 2. Seeds identify fixtures only.",
        "ablation":"Zero one held ID, rank or suit. cards zeroes both rank and suit at one slot. Legality "
                   "and all other fields including score previews and visible effects remain unchanged.",
        "metrics":"Absolute log probability change for the same full greedy action, threshold >1e-4. "
                  "Greedy and masked_greedy encode [type,subset,pointer,target_count,valid,target0,1,2]. "
                  "Identity and sensitivity do not establish rule mastery, quality or generalization.",
    },models={})
    for name,(relative,digest) in MODELS.items():
        path = ENGINE/"runs"/relative
        require(sha(path)==digest,"unexpected checkpoint")
        net = evalkit.load_policy(path,"cpu").eval()
        report["models"][name] = dict(sha256=digest,has_desc=net.has_desc,has_rules=hasattr(net,"rules"),
            groups={g:probe(net,name,g,*data) for g,data in panels.items()})
    report.update({g:r for g,(_,r) in panels.items()})
    return report


if __name__=="__main__":
    result = run()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(result["models"],indent=2))
