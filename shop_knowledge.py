"""Frozen policies, archived public shop inputs. Only score legal action pairs."""
from collections import Counter
import json
import numpy as np
import torch

from knowledge_probe import ENGINE, MODELS, OUT, PUBLIC, be, evalkit, packed, po, require, sha, snapshot

SOURCE = ENGINE/"runs/bg-coach-1218-main/lessons/public.npz"
DIGEST = "624442a603fbcce9286b1c1c82b0f16eca42d96f99ad0c707fba422b2293358b"
ROW = po.SHOP_VOUCHER_ROW
FIELDS = ("price","cash","shop_id","global_voucher_id","both_ids")


def dollars(x):
    raw = np.sign(x)*(np.exp2(np.abs(x.astype(np.float64)))-1)
    require(np.allclose(raw,np.rint(raw),atol=1e-5),"fractional money needs separate decoding")
    return np.rint(raw).astype(int)


def eligible(b):
    o,m = packed.unpack(b)
    v = o["shop"][:,ROW]
    return ((o["global"][:,3]==1) & (v[:,0]==1) & (v[:,4]==1)
            & po.voucher_rows(m["action_type_mask"],m["shop_mask"]))


def load_shops():
    require(sha(SOURCE)==DIGEST,"unreviewed fixture")
    with np.load(SOURCE,allow_pickle=False) as z:
        require(set(z.files)==set(PUBLIC),"unexpected archive fields")
        b = {k:z[k] for k in PUBLIC}
    o,m = packed.unpack(b)
    price = dollars(o["shop"][:,ROW,6])
    cash = dollars(o["global"][:,21])
    debt = dollars(o["global"][:,22])
    keys = be.catalog_keys()
    voucher_keys = [""]+[k for k in keys if k.startswith("v_")]
    offers = [keys[i] for i in o["shop_id"][:,ROW]]
    require(all(key.startswith("v_") and voucher_keys[i]==key
                for key,i in zip(offers,o["global_ids"][:,2],strict=True)),"inconsistent voucher IDs")
    require(np.array_equal(m["shop_mask"][:,ROW],cash-debt>=price),"affordability mismatch")
    idx = np.flatnonzero(eligible(b))
    require(len(idx)>0,"no legal pairs")
    rows = [dict(row=int(i),voucher=offers[i],price=int(price[i]),cash=int(cash[i]),
                 bankrupt_at=int(debt[i])) for i in idx]
    meta = dict(public_sha256=DIGEST,archive_rows=len(price),all_prices=Counter(price.tolist()),
                selected=len(rows),prices=Counter(price[idx].tolist()),cash=Counter(cash[idx].tolist()),
                vouchers=Counter(r["voucher"] for r in rows),
                sample="All archived shops with legal Buy(main voucher) and EndShop, no outcome filter. "
                       "The archive sampled at most one eligible shop per game with an ante threshold of 2-4.",
                method="Frozen CPU evaluation. log(P(Buy,slot=6)/P(EndShop)), including item selection. "
                       "Only the indicated fields are zeroed. No actions, rollouts, labels or updates.",
                limits="The two ID locations duplicate the voucher. Even with both hidden, the slot, "
                       "kind, ownership and discount clues remain. Masks, interest bracket, debt and "
                       "other prices remain. Artificial zeros can be inconsistent with the original shop. "
                       "Sensitivity does not establish mastery or a causal effect of changing prices.")
    return {k:x[idx] for k,x in b.items()},rows,meta


def ablate(b,field):
    require(field in FIELDS,"unknown intervention")
    alt = snapshot(b)
    o,_ = packed.unpack(alt)
    if field=="price":
        o["shop"][:,ROW,6] = 0
    if field=="cash":
        o["global"][:,21] = 0
    if field in ("shop_id","both_ids"):
        o["shop_id"][:,ROW] = 0
    if field in ("global_voucher_id","both_ids"):
        o["global_ids"][:,2] = 0
    return alt


@torch.inference_mode()
def score(net,b):
    require(eligible(b).all(),"illegal pair")
    result = []
    for start in range(0,len(b["obs_f"]),16):
        obs,m = packed.unpack({k:torch.from_numpy(x[start:start+16]) for k,x in b.items()})
        n = len(obs["shop"])
        def lp(kind,ptr):
            z = torch.zeros(n,dtype=torch.long)
            a = dict(a_type=z+kind,a_ptr=z+ptr,a_sub=z-1,a_ntgt=z,
                     a_tgt=torch.full((n,3),-1,dtype=torch.long))
            return net.evaluate(obs,m,a)["logp"].numpy()
        result.append(lp(po.A_BUY,ROW)-lp(po.A_END_SHOP,-1))
    x = np.concatenate(result)
    require(np.isfinite(x).all() and np.abs(x).max()<100,"invalid action probability")
    return x


def run():
    torch.set_num_threads(1)
    b,rows,meta = load_shops()
    report = dict(**meta,rows=rows,models={})
    for name,(path,digest) in MODELS.items():
        path = ENGINE/"runs"/path
        require(sha(path)==digest,"unexpected checkpoint")
        net = evalkit.load_policy(path,"cpu").eval()
        base = score(net,b)
        stats = dict(sha256=digest,buy_above_exit=int((base>0).sum()),
                     median_log_ratio=float(np.median(base)),ablations={})
        report["models"][name] = stats
        for row,value in zip(rows,base,strict=True):
            row[name] = dict(base=float(value))
        for field in FIELDS:
            new = score(net,ablate(b,field))
            delta = new-base
            stats["ablations"][field] = dict(changed_gt_1e_4=int((np.abs(delta)>1e-4).sum()),
                flips=int(((new>0)!=(base>0)).sum()),median_abs_delta=float(np.median(np.abs(delta))),
                median_signed_delta_masked_minus_base=float(np.median(delta)))
            for row,value in zip(rows,new,strict=True):
                row[name][field] = float(value)
    return report


if __name__=="__main__":
    report = run()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"shop.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    report.pop("rows")
    print(json.dumps(report,indent=2))
