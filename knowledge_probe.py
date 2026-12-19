"""CPU-only public observations. Fixture actions never come from a model."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import balatro_env as be

from voucher_train import ENGINE, ENV, PARENT, sha
from policy_audit import audit_env

sys.path.insert(0,str(ENGINE/"python"))
import evalkit
import packed
import policy as po

PUBLIC = ("obs_f","obs_i","mask_b","mask_i")
OUT = Path(__file__).resolve().parent/"output/knowledge-1219"
MODELS = {
    "main": ("bg-human-a1-1217-more-plain/checkpoints/final.pt", PARENT),
    "night": ("bg-night-1219-fixed9h/checkpoints/final_model.pt",
              "d02f755726eeea26ffaa01f4bde26016954b0a75fd326d6e0a33308f6c80b4ac"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def coverage():
    src = (ENGINE.parent/"engine/src/content.rs").read_text(encoding="utf8")
    def keys_for(section, predicate=""):
        body = src.split(f"pub static {section}:",1)[1].split("];",1)[0]
        return [k for line in body.splitlines() if predicate in line
                for k in re.findall(r'key: "(\w+)"',line)]
    keys = dict(tarot=keys_for("TAROTS"),voucher=keys_for("VOUCHERS"),
                boss=keys_for("BLINDS","boss: true"),tag=keys_for("TAGS"))
    require({k:len(v) for k,v in keys.items()} == dict(tarot=22,voucher=32,boss=28,tag=24),
            "unexpected engine content")
    catalog = be.catalog_keys()
    require(keys["tag"] == be.tag_keys() and keys["boss"] == be.blind_keys()[2:]
            and keys["voucher"] == [k for k in catalog if k.startswith("v_")],
            "engine and source disagree")
    tables = dict(tarot=be.desc_catalog()[0][[catalog.index(k) for k in keys["tarot"]]],
                  voucher=be.desc_voucher()[0][1:],boss=be.desc_blind()[0][3:],tag=be.desc_tag()[0])
    stats = {}
    for name, x in tables.items():
        require(x.shape[0]==len(keys[name]) and np.isfinite(x).all(),"descriptor layout changed")
        groups = {}
        for key,row in zip(keys[name],x,strict=True):
            groups.setdefault(tuple(row.tolist()),[]).append(key)
        stats[name] = dict(width=x.shape[1],covered=int(np.any(x!=0,axis=1).sum()),
                           unique_rows=len(groups),collisions=[v for v in groups.values() if len(v)>1])
    return keys,stats


def new_fixture(n,seed=992,**extras):
    cfg = dict(ENV,deck="blue",stake=8,unlock_mode="full",**extras)
    problems = audit_env(cfg)
    require(not problems,"unsafe configuration: " + ", ".join(problems))
    v = be.BalatroVecEnv(n,cfg,threads=1)
    b = v.buffers()
    v.reset_arrays([seed]*n)
    return v,b


def snapshot(b):
    return {k:b[k].copy() for k in PUBLIC}


def fixture_step(v,b,kind,slots):
    require(kind in (po.A_SELECT,po.A_USE_C),"invalid fixture step")
    m = packed.unpack(b)[1]
    require(m["action_type_mask"][:,kind].all(),"unavailable setup action")
    if kind == po.A_USE_C:
        require(m["consumable_use_mask"][np.arange(len(slots)),slots].all(),"unavailable setup slot")
    z = np.zeros(len(slots),np.int64)
    v.step_arrays(z+kind,z,np.asarray(slots,np.int64),np.full((len(z),3),-1,np.int64),z)
    require(not any(b[k].any() for k in ("terminated","fallback","truncated")),"invalid fixture")


def fool_case(seed=992,*,observe=None):
    # Equal money and inventory, different last public Tarot. Temperance pays
    # zero with no jokers, Hermit doubles the same starting cash on both paths.
    kit = dict(vouchers=["v_crystal_ball"],consumables=["c_fool","c_hermit","c_temperance"])
    extra = {} if observe is None else dict(observe_last_tarot_planet=observe)
    v,b = new_fixture(2,seed,start_kit=kit,**extra)
    history = [[],[]]
    catalog = be.catalog_keys()
    for slots in ([1,2],[1,1]):
        ids = packed.unpack(b)[0]["consumables_id"]
        for i,j in enumerate(slots):
            history[i].append(catalog[ids[i,j]])
        fixture_step(v,b,po.A_USE_C,slots)
    before = snapshot(b)
    obs,_ = packed.unpack(before)
    require(all(catalog[i]=="c_fool" for i in obs["consumables_id"][:,0]),"wrong fixture")
    equal = {k:x[0].tobytes()==x[1].tobytes() for k,x in before.items()}
    cash = (np.exp2(obs["global"][:,21])-1).round().astype(int).tolist()
    fixture_step(v,b,po.A_USE_C,[0,0])
    results = [catalog[i] for i in packed.unpack(b)[0]["consumables_id"][:,0]]
    require(results==[h[-1] for h in history] and results[0]!=results[1],"unexpected copy")
    return dict(history=history,cash=cash,equal_inputs=equal,results=results),before


def history_case(original, seed=992):
    """Compare identical fixtures on both sides of the optional public-history flag."""
    result,enabled = fool_case(seed,observe=True)
    stripped = snapshot(enabled)
    start = po.R5["LAST_TP_SET"]
    end = po.R5["LAST_TP_SLOT"] + po.R5["LAST_TP_SLOTS"]
    features = packed.unpack(stripped)[0]["g_r5"][:,start:end]
    result["features"] = features.astype(int).tolist()
    require(not np.array_equal(features[0],features[1]),"history still aliases the two targets")
    features[:] = 0
    require(all(stripped[k].tobytes()==original[k].tobytes() for k in PUBLIC),
            "history changed other inputs or masks")
    result["only_history_changed"] = True
    return result,enabled


def fixtures(kind, names):
    """One fixed state per key. Tag changes are synthetic and not transitions."""
    if kind=="tag":
        v,b = new_fixture(len(names))
        obs,_ = packed.unpack(b)
        obs["global"][:,185:209] = 0
        obs["g_r5"][:,25:37] = 0
        for i,key in enumerate(names):
            obs["global"][i,185+be.tag_keys().index(key)] = 1
            if key=="tag_orbital":
                obs["g_r5"][i,25] = 1
        return snapshot(b)
    rows = []
    for key in names:
        if kind=="boss":
            v,b = new_fixture(1,force_boss=key)
            require(packed.unpack(b)[0]["global_ids"][0,0]==be.blind_keys().index(key)+1,key)
        elif kind=="tarot":
            v,b = new_fixture(1,start_kit=dict(consumables=[key]))
            fixture_step(v,b,po.A_SELECT,[0])
            require(packed.unpack(b)[0]["consumables_id"][0,0]==be.catalog_keys().index(key),key)
        elif kind=="voucher":
            v,b = new_fixture(1,start_kit=dict(vouchers=[key]))
            index = [k for k in be.catalog_keys() if k.startswith("v_")].index(key)
            require(packed.unpack(b)[0]["global"][0,129+index]==1,key)
        elif kind=="money":
            v,b = new_fixture(1,start_kit=dict(dollars=key-4))
            require(round(2.**float(packed.unpack(b)[0]["global"][0,21])-1)==key,"cash mismatch")
        else:
            raise ValueError(kind)
        rows.append(snapshot(b))
    return {k:np.concatenate([r[k] for r in rows]) for k in PUBLIC}


def coarse_effects(names,b):
    data = packed.unpack(b)[0]["consumables"][:,0,3:9]
    groups = {}
    for key,x in zip(names,data,strict=True):
        groups.setdefault(tuple(x.tolist()),[]).append(key)
    return [dict(features=list(x),keys=v) for x,v in groups.items()]


def masked(kind, b):
    """Ablate only the stated fields. Related public cues may remain visible."""
    alt = snapshot(b)
    obs,_ = packed.unpack(alt)
    if kind=="tarot":
        obs["consumables_id"][:,0] = 0
    elif kind=="voucher":
        obs["global"][:,129:161] = 0
    elif kind=="boss":
        obs["global_ids"][:,0] = 0
    elif kind=="tag":
        obs["global"][:,185:209] = 0
        obs["g_r5"][:,25:37] = 0
    elif kind=="money":
        obs["global"][:,21] = 0
    else:
        raise ValueError(kind)
    return alt


def decision(net,b):
    obs,m = packed.unpack({k:torch.from_numpy(b[k].copy()) for k in PUBLIC})
    out = net.act(obs,m,greedy=True)
    evalkit.require_policy_actions(out["a_type"].numpy(),m["action_type_mask"].numpy())
    return out,obs,m


@torch.inference_mode()
def compare(net,kind,names,b):
    original,orig_obs,orig_m = decision(net,b)
    other,obs,m = decision(net,masked(kind,b))
    fixed = {k:original[k] for k in ("a_type","a_sub","a_ptr","a_tgt","a_ntgt")}
    logp = net.evaluate(obs,m,fixed)["logp"]
    require(torch.isfinite(logp).all(),"nonfinite action likelihood")
    delta = (logp-original["logp"]).abs()
    changed = (original["ipack"][:,:po.IP_NTOK]!=other["ipack"][:,:po.IP_NTOK]).any(1)
    result = dict(n=len(names),choice_changed=int(changed.sum()),logp_sensitive=int((delta>1e-4).sum()),
                  rows=[dict(key=key,original=evalkit.ACTION_NAMES[int(original["a_type"][i])],
                             changed=bool(changed[i]),abs_delta_logp=float(delta[i])) for i,key in enumerate(names)])
    if kind!="tarot":
        # A near-certain select can obscure changes in the probability of skipping.
        # Evaluate the full policy, including the action-group head if present.
        def skip_odds(inputs,masks):
            require(masks["action_type_mask"][:,[po.A_SELECT,po.A_SKIP]].all(),"not a skip decision")
            def lp(kind_id):
                action = dict(fixed,a_type=torch.full_like(fixed["a_type"],kind_id))
                return net.evaluate(inputs,masks,action)["logp"]
            odds = lp(po.A_SKIP)-lp(po.A_SELECT)
            require(torch.isfinite(odds).all(),"invalid skip log odds")
            return odds
        base = skip_odds(orig_obs,orig_m)
        alt = skip_odds(obs,m)
        difference = (base-alt).abs()
        result.update(select_greedy=int((original["a_type"]==po.A_SELECT).sum()),
                      skip_log_odds_sensitive=int((difference>1e-4).sum()),
                      skip_log_odds_range=[float(base.min()),float(base.max())],
                      masked_skip_log_odds_range=[float(alt.min()),float(alt.max())])
        for i,row in enumerate(result["rows"]):
            row.update(skip_log_odds=float(base[i]),masked_skip_log_odds=float(alt[i]),
                       abs_delta_skip_log_odds=float(difference[i]))
    return result


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    keys,tables = coverage()
    keys["money"] = [0,4,5,9,10,14,15,19,20,24,25,30]
    cases = {k:fixtures(k,v) for k,v in keys.items()}
    fool, before = fool_case()
    results = dict(descriptor_coverage=tables,tarot_six_fields=coarse_effects(keys["tarot"],cases["tarot"]),
                   fool=fool,models={},
                   method="One synthetic fixed decision per key. IDs or specified fields masked only. "
                          "Sensitivity counts absolute changes > 1e-4 in original-action log probability "
                          "or log(P(skip)/P(select)). They do not measure mastery. "
                          "No policy choices executed. Only fixture setup uses the environment.")
    enabled = None
    if "LAST_TP_SET" in po.R5:
        results["fool_with_history"],enabled = history_case(before)
    for name,(relative,digest) in MODELS.items():
        path = ENGINE/"runs"/relative
        require(sha(path)==digest,"unexpected checkpoint")
        net = evalkit.load_policy(path,"cpu").eval()
        out,_,_ = decision(net,before)
        results["models"][name] = dict(sha256=digest,has_desc=net.has_desc,has_rules=hasattr(net,"rules"),
            fool_outputs_identical=all(torch.equal(out[k][0],out[k][1]) for k in ("ipack","fpack")),
            fool_action=[evalkit.ACTION_NAMES[i] for i in out["a_type"].tolist()],
            probes={k:compare(net,k,v,cases[k]) for k,v in keys.items()})
        if enabled is not None:
            new,_,_ = decision(net,enabled)
            results["models"][name]["fool_with_history"] = dict(
                obs_r5=net.obs_r5,actions=[evalkit.ACTION_NAMES[i] for i in new["a_type"].tolist()],
                logp=new["logp"].tolist(),values=new["value"].tolist(),
                note="Frozen checkpoint. The formerly zero columns have not been trained for this use.")
    return results


if __name__=="__main__":
    result = run()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for model in result["models"].values():
        for probe in model["probes"].values():
            probe.pop("rows")
    print(json.dumps(result,indent=2))
