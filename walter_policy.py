"""A separate, zero-initialized policy correction trained only on returns from its own runs.

The local Walter instance is read-only. Never store its weights, logits or
hidden activations in a checkpoint. Rollout features live for one PPO update.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

import walter_draw
from walter_eval import check_inputs, check_previews, ESTIMATE

WIDTH = 256
N_TYPES = 23
HID = 96


def zero_head(n, m):
    out = nn.Linear(n, m)
    nn.init.zeros_(out.weight)
    nn.init.zeros_(out.bias)
    return out


class RunPolicy(nn.Module):
    """Shared state, then type and conditional entity/hand/STOP scores."""
    def __init__(self):
        super().__init__()
        self.pool = nn.Sequential(nn.Linear(walter_draw.JOINT_DIM, 64), nn.SiLU(),
                                  nn.Linear(64, 48), nn.SiLU())
        self.state = nn.Sequential(nn.Linear(WIDTH + 5 * walter_draw.DIM + 48, HID),
                                   nn.LayerNorm(HID), nn.SiLU())
        self.types = zero_head(HID, N_TYPES)
        self.value = zero_head(HID, 1)
        self.kind = nn.Embedding(N_TYPES, 24)
        self.pos = nn.Embedding(6, 12)
        self.query = nn.Sequential(nn.Linear(HID+WIDTH+36, 64), nn.SiLU(), zero_head(64, 48))
        self.key = nn.Sequential(nn.Linear(WIDTH+17, 48), nn.SiLU())

    def read(self, ctx, draws, cards, base_prob):
        # A multiset of complete card variants, not independent card attributes.
        valid = cards[:, :, :1]
        pooled = (self.pool(cards)*valid).sum(1)/valid.sum(1).clamp_min(1)
        h = self.state(torch.cat([F.layer_norm(ctx, (WIDTH,)), draws.flatten(1), pooled], 1))
        prob = torch.sigmoid(torch.logit(base_prob, eps=1e-5) + self.value(h).squeeze(1))
        return h, prob

    def pointer(self, h, typ, indices, stage, state, keys):
        q = self.query(torch.cat([h[indices], self.kind(typ[indices]), self.pos(stage),
                                  F.layer_norm(state, (WIDTH,))], -1))
        return (self.key(keys)*q[:, None]).sum(-1)/math.sqrt(48.)


def log_prob(logits, valid, choice):
    logp = F.log_softmax(logits.masked_fill(~valid, -torch.inf), dim=-1)
    return logp.gather(1, choice[:, None]).squeeze(1)


def pick(logits, valid, generator):
    # Categorical sampling uses a dedicated stream. A second sample for a
    # branch must never advance the main action stream.
    scores = logits.masked_fill(~valid, -torch.inf)
    if generator is None:
        idx = scores.argmax(1)
    else:
        noise = torch.empty_like(scores).exponential_(generator=generator).log_()
        idx = (scores-noise).argmax(1)
    if not torch.isfinite(scores.gather(1,idx[:,None])).all():
        raise ValueError("empty mask or invalid policy choice")
    return idx, log_prob(logits, valid, idx)


@dataclass
class Encoded:
    ctx: torch.Tensor
    ent: torch.Tensor
    counts: torch.Tensor
    masks: torch.Tensor
    entities: torch.Tensor
    econ: torch.Tensor
    hidden: torch.Tensor
    draws: torch.Tensor
    cards: torch.Tensor
    pw: torch.Tensor
    hand_width: int

    def lane(self, i):
        return Encoded(**{k: x[i:i+1] if isinstance(x, torch.Tensor) else x
                          for k,x in vars(self).items()})


@torch.no_grad()
def encode(net, widths, rows, memory):
    n = len(rows)
    if len(widths) != 5 or n != len(memory) or min(widths)<1:
        raise ValueError("inconsistent simulator batch")
    device = memory.device
    arrays = tuple(zip(*rows, strict=True))
    d, extra, cnt, tm, em, econ, hidden = [
        torch.tensor(x, dtype=t) for x,t in zip(arrays[:-1],
          [torch.float32, torch.float32, torch.long, torch.bool, torch.bool, torch.float32, torch.bool],
          strict=True)]
    check_inputs(d[:,:235], extra)
    draws, cards = walter_draw.encode(arrays[-1])
    g, *parts = d.to(device).split([235]+[w*f for w,f in zip(widths,[15,19,7,9,15],strict=True)],1)
    groups = [x.reshape(n,w,-1) for x,w in zip(parts,widths,strict=True)]
    ctx, ent, _, _ = net.encode_state(g,*groups,cnt.to(device),
        stake_ids=torch.full((n,),8,dtype=torch.int32,device=device),
        extra_global=extra.to(device),prev_ctx=memory)
    pw = net.predict_win_prob(ctx)
    return Encoded(ctx,ent,cnt,tm.to(device),em.view(n,N_TYPES,-1).to(device),
                   econ.view(n,-1,4).to(device),hidden,draws.to(device),cards.to(device),pw,widths[0])


@dataclass
class Pointer:
    indices: torch.Tensor
    stage: torch.Tensor
    state: torch.Tensor
    keys: torch.Tensor
    base: torch.Tensor
    valid: torch.Tensor
    choice: torch.Tensor


@dataclass
class Sample:
    ctx: torch.Tensor
    draws: torch.Tensor
    cards: torch.Tensor
    pw: torch.Tensor
    base: torch.Tensor
    valid: torch.Tensor
    choice: torch.Tensor
    pointers: list
    old: torch.Tensor
    value: torch.Tensor

    def score(self, policy):
        h, value = policy.read(self.ctx,self.draws,self.cards,self.pw)
        logp = log_prob(self.base+policy.types(h),self.valid,self.choice)
        for p in self.pointers:
            logits = p.base+policy.pointer(h,self.choice,p.indices,p.stage,p.state,p.keys)
            logp = logp.index_add(0,p.indices,log_prob(logits,p.valid,p.choice))
        return logp, value


def keyed(tokens, econ=None, preview=None):
    vectors = F.layer_norm(tokens, (WIDTH,))
    if econ is not None:
        return F.pad(torch.cat([vectors,econ],-1), (0,13))
    features = F.pad(vectors,(0,4,0,1))
    stop = torch.zeros_like(preview[:,:,:1])
    stop[:,-1] = 1.
    return torch.cat([features,preview,stop], -1)


@torch.no_grad()
def sample(net, policy, obs, request, generator, lane=None):
    n, device = len(obs.ctx), obs.ctx.device
    h, value = policy.read(obs.ctx,obs.draws,obs.cards,obs.pw)
    base = net.score_type(obs.ctx,obs.masks)
    typ, total = pick(base+policy.types(h),obs.masks,generator)
    all_idx = torch.arange(n,device=device)
    ptrs = []

    def select(ix, stage, state, keys, scores, valid):
        step = torch.full_like(ix,stage)
        delta = policy.pointer(h,typ,ix,step,state,keys)
        choice, lp = pick(scores+delta,valid,generator)
        total.index_add_(0,ix,lp)
        ptrs.append(Pointer(ix,step,state,keys,scores,valid,choice))
        return choice

    mask = obs.entities[all_idx,typ]
    has = mask.any(1)
    slot = torch.zeros_like(typ)
    ix = all_idx[has]
    if len(ix):
        scores = net.score_entity(obs.ctx,obs.ent,obs.econ,typ,mask)
        slot[ix] = select(ix,0,obs.ctx[ix],keyed(obs.ent[ix],obs.econ[ix]),scores[ix],mask[ix])
    types = typ.tolist()
    slots = slot.tolist()
    commands = [[-1,t,s if ok else -1] for t,s,ok in zip(types,slots,has.tolist(),strict=True)]
    active = [i for i,t in enumerate(types) if t in (0,1,11,14) and obs.counts[i,0]>0]
    hand_width = obs.hand_width
    if active:
        state = net.init_card_state(obs.ctx,obs.ent,typ,slot,has)
    for k in range(5):
        if not active:
            break
        data = request([[i if lane is None else lane,types[i],slots[i],*commands[i][3:]]
                        for i in active])
        if len(data)!=len(active):
            raise ValueError("missing pointer row")
        mask_cpu = torch.tensor([a+[s] for a,s,_ in data],dtype=torch.bool)
        pv = torch.tensor([v for _,_,v in data],dtype=torch.float32).view(len(data),hand_width+1,12)
        check_previews(pv,ESTIMATE,obs.hidden[active],torch.tensor([types[i] for i in active]))
        engaged = mask_cpu.any(1)
        if not engaged.any():
            break
        ix = torch.tensor(active)[engaged].to(device)
        hand = obs.ent[ix,:hand_width]
        previews, valid = pv[engaged].to(device),mask_cpu[engaged].to(device)
        scores = net.score_card_step(state[ix],hand,previews,k,valid)
        choice = select(ix,k+1,state[ix],keyed(hand,preview=previews),scores,valid)
        take = choice < hand_width
        state[ix] = net.update_card_state(state[ix],hand,choice.masked_fill(~take,0),take)
        active = ix[take].tolist()
        for i,j in zip(active,choice[take].tolist(),strict=True):
            commands[i].append(j)
    if not torch.isfinite(total).all() or not torch.isfinite(value).all():
        raise ValueError("nonfinite action or value")
    return commands, Sample(obs.ctx,obs.draws,obs.cards,obs.pw,base,obs.masks,typ,ptrs,total,value)


def combine(batch):
    """Pack successive timesteps for gradient updates only. Padded slots are never legal."""
    if not batch:
        raise ValueError("empty rollout")
    def cat(name):
        return torch.cat([getattr(s,name) for s in batch])
    offsets, pointers, rows = [], [], 0
    for s in batch:
        for p in s.pointers:
            pointers.append(p)
            offsets.append(p.indices+rows)
        rows += len(s.ctx)
    merged = []
    if pointers:
        w = max(p.valid.shape[1] for p in pointers)
        def joined(name):
            return torch.cat([getattr(p,name) for p in pointers])
        def pad(name,tail=()):
            return torch.cat([F.pad(getattr(p,name),(*tail,0,w-p.valid.shape[1])) for p in pointers])
        merged.append(Pointer(torch.cat(offsets),joined("stage"),joined("state"),
                              pad("keys",(0,0)),pad("base"),pad("valid"),joined("choice")))
    m = max(s.cards.shape[1] for s in batch)
    cards=torch.cat([F.pad(s.cards,(0,0,0,m-s.cards.shape[1])) for s in batch])
    return Sample(cat("ctx"),cat("draws"),cards,cat("pw"),cat("base"),
                  cat("valid"),cat("choice"),merged,cat("old"),cat("value"))
