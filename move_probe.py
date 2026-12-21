"""Stop at the first non-movement choice. Never execute a play or discard."""
import json
import hashlib
import numpy as np
import torch

from joker_inputs import be, po, packed, RUN, OUTPUT, ENV, audit_env, evalkit, combo_snapshot


def two_joker_probability(model, obs, mask):
    # With exactly two movable jokers, both directed moves swap the same pair.
    n = len(obs["jokers_id"])
    mass = torch.zeros(n)
    for i in (0,1):
        a = dict(a_type=torch.full((n,),7), a_ptr=torch.full((n,),i), a_sub=torch.full((n,),-1),
                 a_ntgt=torch.ones(n,dtype=torch.long),a_tgt=torch.tensor([[1-i,-1,-1]]*n))
        mass += model.evaluate(obs,mask,a)["logp"].exp()
    return float(mass.mean())


@torch.inference_mode()
def inspect(model, jokers, hand_moves=0, n=16, *, first_only=False):
    cfg = dict(ENV, deck="blue", stake=8, unlock_mode="full", hand_move_budget=hand_moves)
    if getattr(model, "observe_last_tarot_planet", False):
        cfg["observe_last_tarot_planet"] = True
    if jokers:
        cfg["start_kit"] = {"jokers": list(jokers)}
    assert not audit_env(cfg)
    v = be.BalatroVecEnv(n, cfg, threads=1)
    b = v.buffers()
    v.reset_arrays(list(range(880,880+n)))
    z = np.zeros(n, np.int64)
    v.step_arrays(z,z,z,np.full((n,3),-1,np.int64),z)
    if b["fallback"].any():
        raise RuntimeError("unexpected setup fallback")
    initial = None
    moves = []
    for _ in range(cfg["move_budget"] + hand_moves + 1):
        obs, mask = packed.unpack({k:torch.from_numpy(b[k].copy()) for k in ("obs_f","obs_i","mask_b","mask_i")})
        if initial is None:
            initial = obs["jokers_id"].clone()
        act = model.act(obs,mask,greedy=True)
        types = act["a_type"].numpy()
        evalkit.require_policy_actions(types, mask["action_type_mask"].numpy())
        prob = 0.
        if len(jokers) == 2 and mask["action_type_mask"][:,7].all():
            prob = two_joker_probability(model, obs, mask)
        moves.append(dict(types={evalkit.ACTION_NAMES[t]:int((types==t).sum()) for t in np.unique(types)},
                          at_start=int((obs["jokers_id"] == initial).all(1).sum()),
                          p_move=prob, legal=int(mask["action_type_mask"][:,7].sum())))
        if first_only or not np.isin(types,[7,16]).all():
            # Stop the entire batch before any non-movement is executed.
            break
        ip = act["ipack"].numpy()
        v.step_arrays(*[np.ascontiguousarray(x) for x in
                        (types,ip[:,po.IP_SUB],ip[:,po.IP_PTR],ip[:,po.IP_TGT:po.IP_TGT+3],ip[:,po.IP_NTGT])])
        if b["fallback"].any():
            raise RuntimeError("unexpected movement fallback")
    return moves


def main():
    torch.set_num_threads(1)
    path = RUN/"checkpoints/final_model.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == json.loads((RUN/"status.json").read_text())["weights"]
    model = evalkit.load_policy(path, "cpu").eval()
    results = {}
    for name, keys, budget in [
        ("blueprint_active",["j_blueprint","j_joker"],0),
        ("blueprint_inactive",["j_joker","j_blueprint"],0),
        ("brainstorm_active",["j_joker","j_brainstorm"],0),
        ("brainstorm_inactive",["j_brainstorm","j_joker"],0),
        ("ordinary",["j_joker","j_mime"],0),
        ("hand_only",[],8),
        ("manual",["j_blueprint","j_joker"],8),
    ]:
        rows = inspect(model,keys,budget)
        results[name] = rows
        print(name,len(rows),rows[0],rows[-1],flush=True)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/"move_trace.json").write_text(json.dumps(results,indent=2))
    # One snapshot per checkpoint, identical masks regardless of historical settings.
    o, m = combo_snapshot("j_blueprint", True)
    series = {}
    ckpts = [RUN.parent/"bg-human-a1-1217-more-plain/checkpoints/final_model.pt",
             RUN.parent/"clean-parent-1219/clean_parent.pt",
             *sorted((RUN/"checkpoints").glob("hour-*.pt")), path]
    with torch.inference_mode():
        for ck in ckpts:
            net = evalkit.load_policy(ck, "cpu").eval()
            action = net.act(o, m, greedy=True)
            kinds = action["a_type"].numpy()
            evalkit.require_policy_actions(kinds, m["action_type_mask"].numpy())
            series[ck.relative_to(RUN.parent).as_posix()] = dict(
                greedy_moves=int((kinds==7).sum()), p_move=two_joker_probability(net, o, m))
    (OUTPUT/"move_history.json").write_text(json.dumps(series,indent=2))
    print(series)


if __name__ == "__main__":
    main()
