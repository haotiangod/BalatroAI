"""Single-CPU audit of public, legal special-card fixtures and two frozen local policies."""
from pathlib import Path
import json
import numpy as np
import torch

from knowledge_probe import (ENGINE, MODELS, PUBLIC, be, coarse_effects, decision, evalkit,
                             new_fixture, packed, po, require, sha, snapshot)

OUT = Path(__file__).resolve().parent/"output/special-1219"
CATALOG = be.catalog_keys()
SPECTRALS = CATALOG[CATALOG.index("c_familiar"):CATALOG.index("c_black_hole")+1]
LEGENDS = CATALOG[CATALOG.index("j_caino"):CATALOG.index("j_perkeo")+1]
EDITIONS = ("base","foil","holo","polychrome","negative")
ENHANCE = ("c_heirophant","c_empress","c_lovers","c_justice","c_chariot","c_tower","c_devil","c_magician")
SEALS = ("c_talisman","c_deja_vu","c_trance","c_medium")


def start(jokers=(),cons=(),seed=992,boss=None):
    extra = {"force_boss":boss} if boss else {}
    return new_fixture(1,seed,start_kit=dict(jokers=list(jokers),consumables=list(cons)),**extra)


def step(v,b,kind,cards=(),targets=()):
    """Fixture transitions only. No policy output is passed to this function."""
    o,m = packed.unpack(b)
    require(m["action_type_mask"][0,kind],"unavailable setup action")
    sub = 0
    if kind in (po.A_PLAY,po.A_DISCARD):
        sub = po.SUBSETS.index(tuple(cards))
        lo,hi = m["select_bounds"][0,int(kind==po.A_DISCARD)]
        require(lo<=len(cards)<=hi and m["card_mask"][0,list(cards)].all()
                and not m["card_forced_mask"].any(),"illegal fixture subset")
        if kind==po.A_PLAY:
            require(m["play_sub_mask"][0,sub],"illegal fixture play")
    elif kind==po.A_USE_C:
        lo,hi = m["use_target_bounds"][0,0]
        require(m["consumable_use_mask"][0,0] and lo<=len(targets)<=hi
                and o["hand"][0,list(targets),20].all(),"illegal fixture consumable")
    else:
        require(kind in (po.A_SELECT,po.A_SKIP,po.A_CASH_OUT,po.A_END_SHOP),"unknown setup action")
    z = np.zeros(1,np.int64)
    tgt = np.array([list(targets)+[-1]*(3-len(targets))],np.int64)
    v.step_arrays(z+kind,z+sub,z,tgt,z+len(targets))
    require(not any(b[k].any() for k in ("terminated","fallback","truncated")),"invalid fixture transition")
    return packed.unpack(b)[0]


def stack(rows):
    return {k:np.concatenate([r[k] for r in rows]) for k in PUBLIC}


def single_score(o,slot):
    p = o["sub_play"][0,po.SUBSETS.index((slot,))]
    require(p[0]==1,"no visible single-card preview")
    return dict(score=round(2**(16*float(p[2]))-1),luck_flag=bool(p[10]),clears=bool(p[8]))


def descriptors():
    matrix,names = be.desc_catalog()
    def describe(keys):
        data = matrix[[CATALOG.index(k) for k in keys]]
        require(np.isfinite(data).all(),"invalid descriptor")
        return dict(count=len(keys),unique=len(np.unique(data,axis=0)),
                    nonzero={k:{names[j]:float(x[j]) for j in np.flatnonzero(x)}
                             for k,x in zip(keys,data,strict=True)})
    return dict(spectral=describe(SPECTRALS),legendary=describe(LEGENDS),
                enhancement=describe([k for k in CATALOG if k.startswith("m_")]),
                consumable_rarity_columns=[k for k in names if k.startswith("c:")
                                           and any(t in k for t in ("legend","rarity","rare"))])


def spectral_rows():
    fixtures,rows = [],[]
    for key in SPECTRALS:
        v,b = start(["j_joker"],[key])
        o = step(v,b,po.A_SELECT)
        m = packed.unpack(b)[1]
        idx = int(o["consumables_id"][0,0])
        require(CATALOG[idx]==key and m["consumable_use_mask"][0,0]
                and m["consumable_sell_mask"][0,0],"unavailable consumable")
        require(not o["hand"][0,:,18].any(),"Aura targets must be editionless")
        rows.append(dict(key=key,id=idx,effect=o["consumables"][0,0,3:9].tolist(),
                         target_bounds=m["use_target_bounds"][0,0].tolist()))
        fixtures.append(snapshot(b))
    batch = stack(fixtures)
    return batch,dict(rows=rows,effect_groups=coarse_effects(SPECTRALS,batch))


def legend_rows():
    fixtures,rows = [],[]
    for key in LEGENDS:
        for code,edition in enumerate(EDITIONS):
            v,b = start([dict(id=key,edition=edition) if code else key])
            o = step(v,b,po.A_SELECT)
            j = o["jokers"][0,0]
            idx = int(o["jokers_id"][0,0])
            require(CATALOG[idx]==key and j[1]==4 and j[3]==code,"wrong legendary token")
            require(o["hand"][0,1,10]==1,"expected Queen in slot 1")
            rows.append(dict(key=key,id=idx,edition=edition,token=j.tolist(),
                             jokers_x=o["jokers_x"][0,0].tolist(),
                             joker_slots=round(float(o["global"][0,30])*10),
                             queen=single_score(o,1),ace=single_score(o,0)))
            fixtures.append(snapshot(b))
    return stack(fixtures),rows


def hand_rows():
    cases = [("edition",18,c,"c_aura",s) for c,s in [(1,994),(2,990),(3,992)]]
    cases += [("enhancement",17,c,k,992) for c,k in enumerate(ENHANCE,1)]
    cases += [("seal",19,c,k,992) for c,k in enumerate(SEALS,1)]
    names = {"edition":EDITIONS,"enhancement":[""]+[k for k in CATALOG if k.startswith("m_")],
             "seal":["","gold","red","blue","purple"]}
    fixtures,rows = [],[]
    for family,col,code,key,seed in cases:
        v,b = start(cons=[key],seed=seed)
        before = step(v,b,po.A_SELECT)
        plain = single_score(before,0)
        require(not before["hand"][0,0,17:20].any(),"expected unmodified card")
        o = step(v,b,po.A_USE_C,targets=(0,))
        require(o["hand"][0,0,col]==code and not o["hand"][0,0,22],"bad card fixture")
        rows.append(dict(key=names[family][code],family=family,column=col,code=code,
                         setup_card=key,fixture_seed=seed,plain=plain,modified=single_score(o,0)))
        fixtures.append(snapshot(b))
    return stack(fixtures),rows


def dynamic_rows():
    """Verify public consequences at the trigger, without simulating a full run."""
    rows,fixtures = [],[]
    def keep(key,field,col,**measurements):
        rows.append(dict(key=key,field=field,column=col,**measurements))
        fixtures.append(snapshot(b))

    v,b = start(["j_caino"],["c_hanged_man"])
    o = step(v,b,po.A_SELECT)
    require(o["hand"][0,1,10]==o["hand"][0,2,9]==1,"expected Q and J")
    initial = float(o["jokers"][0,0,11])
    o = step(v,b,po.A_USE_C,targets=(1,2))
    keep("j_caino","jokers",11,destroyed=["Q","J"],xmult=[round(2**initial-1),
         round(2**float(o["jokers"][0,0,11])-1)])

    v,b = start(["j_triboulet"])
    o = step(v,b,po.A_SELECT)
    with_joker = [single_score(o,s)["score"] for s in (1,0)]
    v0,b0 = start()
    plain = step(v0,b0,po.A_SELECT)
    require(np.array_equal(o["hand"],plain["hand"]),"unmatched hands")
    keep("j_triboulet","jokers_id",0,ranks=["Q","A"],with_joker=with_joker,
         without_joker=[single_score(plain,s)["score"] for s in (1,0)])

    v,b = start(["j_yorick","j_merry_andy"])
    o = step(v,b,po.A_SELECT)
    track = []
    for n in (0,5,5,5,5,3):
        if n:
            o = step(v,b,po.A_DISCARD,cards=tuple(range(n)))
        x,remaining = [round(2**float(t)-1) for t in o["jokers"][0,0,11:13]]
        track.append(dict(discarded=n,xmult=x,remaining=remaining))
        if remaining==3:
            keep("j_yorick","jokers",12,remaining=remaining)
    keep("j_yorick","jokers",11,progress=track)

    v,b = start(["j_chicot"],boss="bl_wall")
    step(v,b,po.A_SKIP)
    step(v,b,po.A_SKIP)
    o = step(v,b,po.A_SELECT)
    require(o["global"][0,12]==1 and o["global_ids"][0,1]==be.blind_keys().index("bl_wall")+1,
            "wrong boss")
    keep("j_chicot","global",276,boss="bl_wall",disabled=bool(o["global"][0,276]))

    v,b = start(["j_perkeo","j_stuntman","j_joker"],["c_hermit"])
    o = step(v,b,po.A_SELECT)
    require(single_score(o,0)["clears"],"fixture must enter the shop")
    step(v,b,po.A_PLAY,cards=(0,))
    o = step(v,b,po.A_CASH_OUT)
    require(o["consumables"][0,:,0].sum()==1,"unexpected inventory")
    o = step(v,b,po.A_END_SHOP)
    keep("j_perkeo","consumables",1,slot=1,items=[CATALOG[i] for i in o["consumables_id"][0,:2]],
         negative=o["consumables"][0,:2,1].tolist())
    return stack(fixtures),rows


def spectral_results():
    out = {}
    for key in ("c_soul","c_wraith","c_hex","c_ectoplasm"):
        v,b = start(["j_joker"],[key])
        step(v,b,po.A_SELECT)
        o = step(v,b,po.A_USE_C)
        out[key] = dict(held=[CATALOG[i] for i in o["jokers_id"][0] if i],
                        rarity=o["jokers"][0,:2,1].tolist(),edition=o["jokers"][0,:2,3].tolist(),
                        joker_slots=round(float(o["global"][0,30])*10),
                        hand_size=round(float(o["global"][0,28])*16),cash=round(2**float(o["global"][0,21])-1))
    return out


def ablate(b,rows,field):
    alt = snapshot(b)
    o,_ = packed.unpack(alt)
    if field in ("jokers_id","consumables_id"):
        o[field][:,0] = 0
    elif field=="effect":
        o["consumables"][:,0,3:9] = 0
    elif field=="joker_edition":
        o["jokers"][:,0,3] = 0
    elif field=="modifier":
        o["hand"][np.arange(len(rows)),0,[r["column"] for r in rows]] = 0
    elif field=="dynamic":
        for i,r in enumerate(rows):
            token = o[r["field"]][i]
            if token.ndim==2:
                token = token[r.get("slot",0)]
            token[r["column"]] = 0
    elif field=="score_preview":
        o["sub_play"][:] = 0
        o["g_pv"][:,[0,1,2,5,6]] = 0
    else:
        raise ValueError(field)
    return alt


def ratio(net,o,m,section):
    """Use vs sell, play Queen vs Ace, or play vs discard. Score full policy paths."""
    n = len(o["hand"])
    def logp(kind,slot=None):
        require(m["action_type_mask"][:,kind].all(),"illegal decision")
        z = torch.zeros(n,dtype=torch.long)
        action = dict(a_type=z+kind,a_sub=z-1,a_ptr=z-1,a_ntgt=z,a_tgt=torch.full((n,3),-1))
        if slot is not None:
            sub = po.SUBSETS.index((slot,))
            bounds = m["select_bounds"][:,int(kind==po.A_DISCARD)]
            require(m["card_mask"][:,slot].all() and not m["card_forced_mask"].any()
                    and (bounds[:,0]<=1).all() and (bounds[:,1]>=1).all(),"unavailable card")
            if kind==po.A_PLAY:
                require(m["play_sub_mask"][:,sub].all(),"unavailable play")
            action["a_sub"] = z+sub
        else:
            action["a_ptr"] = z
            if kind==po.A_USE_C:
                bounds = m["use_target_bounds"][:,0]
                require(m["consumable_use_mask"][:,0].all() and (bounds[:,0]==bounds[:,1]).all()
                        and (bounds[:,1]<=1).all() and (bounds[:,0]>=0).all(),"invalid use")
                action["a_ntgt"] = bounds[:,0].long()
                action["a_tgt"][bounds[:,0]==1,0] = 0
            else:
                require(kind==po.A_SELL_C and m["consumable_sell_mask"][:,0].all(),"invalid sale")
        lp = net.evaluate(o,m,action)["logp"]
        require(torch.isfinite(lp).all() and lp.min()>-1000,"invalid logp")
        return lp
    if section=="spectral":
        return logp(po.A_USE_C)-logp(po.A_SELL_C)
    if section=="legendary":
        return logp(po.A_PLAY,1)-logp(po.A_PLAY,0)
    if section=="hand":
        return logp(po.A_PLAY,0)-logp(po.A_DISCARD,0)
    raise ValueError(section)


@torch.inference_mode()
def probe(net,name,section,b,rows,fields):
    base,o,m = decision(net,b)
    if section!="dynamic":
        reference = ratio(net,o,m,section)
    for i,r in enumerate(rows):
        r[name] = dict(action=evalkit.ACTION_NAMES[int(base["a_type"][i])],ablations={})
        if section!="dynamic":
            r[name]["log_ratio"] = float(reference[i])
    totals = {}
    for field in fields:
        alt = ablate(b,rows,field)
        changed = np.logical_or.reduce([(b[k]!=alt[k]).any(axis=1) for k in PUBLIC])
        other,oo,mm = decision(net,alt)
        flips = (base["ipack"][:,:po.IP_NTOK]!=other["ipack"][:,:po.IP_NTOK]).any(1)
        value = other["value"]-base["value"]
        if section=="dynamic":
            act = {k:base[k] for k in ("a_type","a_sub","a_ptr","a_tgt","a_ntgt")}
            delta = net.evaluate(oo,mm,act)["logp"]-base["logp"]
        else:
            delta = ratio(net,oo,mm,section)-reference
        require(torch.isfinite(delta).all() and torch.isfinite(value).all(),"nonfinite result")
        for i,r in enumerate(rows):
            r[name]["ablations"][field] = dict(changed_input=bool(changed[i]),
                greedy_changed=bool(flips[i]),delta=float(delta[i]),delta_value=float(value[i]))
        totals[field] = dict(n=len(rows),input_changed=int(changed.sum()),
            greedy_changed=int(flips.sum()),sensitive=int((delta.abs()>1e-4).sum()),
            value_sensitive=int((value.abs()>1e-4).sum()))
    return totals


def run():
    torch.set_num_threads(1)
    spectral,info = spectral_rows()
    legends,legend = legend_rows()
    hand,cards = hand_rows()
    triggered,dynamic = dynamic_rows()
    panels = {
        "spectral":(spectral,info["rows"],("consumables_id","effect")),
        "legendary":(legends,legend,("jokers_id","joker_edition","score_preview")),
        "hand":(hand,cards,("modifier","score_preview")),
        "dynamic":(triggered,dynamic,("dynamic",)),
    }
    out = dict(method={
        "sampling":"Engine v5 blue/gold fixed kits, seed 992 unless specified. Scripted legal setup only. "
                   "No actions executed from policy, no updates and no win-rate evaluation.",
        "spectral":"One held Spectral and j_joker. log P(use slot 0, target 0 when required) - log P(sell slot 0).",
        "legendary":"One legendary at a time. log P(play slot 1 Queen) - log P(play slot 0 Ace).",
        "hand":"One legal modifier applied to hand slot 0. log P(play slot 0) - log P(discard slot 0).",
        "dynamic":"Change in log probability of the original greedy action, rescored after zeroing the named field.",
        "sensitivity":"Delta = ablated minus original. Absolute threshold 1e-4. Value changes reported separately.",
        "limits":"One decision per fixture. Zeroing fields may be out of distribution. Other cues including "
                 "sell price, slots, legality and score previews remain unless explicitly zeroed. "
                 "Score preview intervention clears sub_play and g_pv[0,1,2,5,6]. Sensitivity is not mastery. "
                 "Public fixture identifiers are metadata only. Descriptor rows are optional metadata.",
        "tokens":"jokers columns 1 rarity, 3 edition, 11 log2(1+xmult), 12 log2(1+chips or Yorick remaining). "
                 "hand columns 17 enhancement, 18 edition, 19 seal. consumables columns 3:9 approximate effects.",
    },spectral=info,legendary=legend,hand=cards,dynamic=dynamic,spectral_results=spectral_results(),
        descriptors=descriptors(),models={})
    for name,(relative,digest) in MODELS.items():
        path = ENGINE/"runs"/relative
        require(sha(path)==digest,"checkpoint mismatch")
        net = evalkit.load_policy(path,"cpu").eval()
        out["models"][name] = dict(sha256=digest,has_desc=net.has_desc,has_rules=hasattr(net,"rules"),
            sections={k:probe(net,name,k,*data) for k,data in panels.items()})
    return out


if __name__=="__main__":
    result = run()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(result["models"],indent=2))
