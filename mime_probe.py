"""Paired held-card retrigger diagnostics. No execution of network choices."""
import json
import numpy as np
import torch

from joker_inputs import ENV, OUTPUT, RUN, be, evalkit, packed, po
from voucher_train import sha


def first_hands(mime, n):
    kit = {"consumables":["c_chariot"], "jokers":["j_mime"] if mime else []}
    v = be.BalatroVecEnv(n, dict(ENV, deck="blue", stake=8, unlock_mode="full",
                                start_kit=kit), threads=1)
    b = v.buffers()
    v.reset_arrays(list(range(932,932+n)))
    z = np.zeros(n,dtype=np.int64)
    targets = np.full((n,3),-1,dtype=np.int64)
    def snapshot():
        if b["fallback"].any() or b["terminated"].any() or b["truncated"].any():
            raise RuntimeError("invalid fixture")
        return packed.unpack({k:torch.from_numpy(b[k].copy()) for k in ("obs_f","obs_i","mask_b","mask_i")})
    v.step_arrays(z,z,z,targets,z)
    plain = snapshot()
    targets[:,0] = np.arange(n)%8
    v.step_arrays(z+po.A_USE_C,z,z,targets,z+1)
    return plain,snapshot()


@torch.inference_mode()
def run(n=32):
    torch.set_num_threads(1)
    ck = RUN/"checkpoints/final_model.pt"
    if sha(ck) != json.loads((RUN/"status.json").read_text())["weights"]:
        raise ValueError("wrong checkpoint")
    net = evalkit.load_policy(ck,"cpu").eval()
    (before,_),(control,_) = first_hands(False,n)
    (before_m,_),(obs,m) = first_hands(True,n)
    torch.testing.assert_close(before["sub_play"],before_m["sub_play"],rtol=0,atol=0)
    torch.testing.assert_close(control["hand"],obs["hand"],rtol=0,atol=0)
    row = torch.arange(n)
    slot = row % 8
    assert torch.all(obs["hand"][row,slot,po.C_ENH]==5)
    assert torch.all(obs["jokers_id"][:,0]==be.catalog_keys().index("j_mime"))
    uses = net.SUBF[:,slot].T.bool()
    pv = obs["sub_play"]
    valid = pv[:,:,po.SP_OK].bool()
    score = pv[:,:,po.SP_LSCORE]
    ref = control["sub_play"][:,:,po.SP_LSCORE]
    assert torch.equal(valid,control["sub_play"][:,:,po.SP_OK].bool())
    assert torch.equal(score[valid & uses],ref[valid & uses])
    assert (score[valid & ~uses] > ref[valid & ~uses]).all()
    # Isolate the extra scoring information while preserving Mime and the hand.
    alt = dict(obs, sub_play=control["sub_play"], g_pv=control["g_pv"])
    actual = net.act(obs,m,greedy=True)
    ablated = net.act(alt,m,greedy=True)
    fixed = {k:actual[k] for k in ("a_type","a_ptr","a_sub","a_tgt","a_ntgt")}
    d = net.evaluate(alt,m,fixed)["logp"] - actual["logp"]
    result = dict(first_hands=n, equal_plain_previews=True,
                  steel_held_higher=int((valid & ~uses).sum()),steel_played_equal=int((valid & uses).sum()),
                  choice_changed=int((actual["ipack"][:,:po.IP_NTOK]!=ablated["ipack"][:,:po.IP_NTOK]).any(1).sum()),
                  logp_sensitive=int((d.abs()>.0001).sum()))
    for name, act in (("with_retrigger_preview",actual),("without_retrigger_preview",ablated)):
        t = act["a_type"]
        evalkit.require_policy_actions(t.numpy(),m["action_type_mask"].numpy())
        cards = (t==po.A_PLAY)|(t==po.A_DISCARD)
        result[name] = dict(play=int((t==po.A_PLAY).sum()), discard=int((t==po.A_DISCARD).sum()),
                            other=int((~cards).sum()), steel_kept=int((~uses[row[cards],act["a_sub"][cards]]).sum()))
    return result


if __name__ == "__main__":
    report = json.dumps(run(),indent=2)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/"mime.json").write_text(report+"\n",encoding="utf8")
    print(report)
