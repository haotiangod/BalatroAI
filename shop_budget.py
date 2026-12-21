"""Shop-only residual. Inputs use the displayed offer, balance and current interest rules."""
import torch
from torch import nn


class ShopBudget(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(15, 48), nn.SiLU(), nn.Linear(48, width, bias=False))
        nn.init.zeros_(self.net[-1].weight)

    @staticmethod
    def features(obs):
        g = obs["global"].float()
        shop = obs["shop"].float()
        # Dollar and debt floor are signed log2(|dollars|+1).
        z = g[:,21:23].clamp(-20,20)
        money = ((torch.exp2(z.abs())-1)*z.sign()).round()
        cash, floor = money[:,0:1], money[:,1:2]
        cost = (torch.exp2(shop[:,:,6].clamp(0,20))-1).round()
        cap = (25*g[:,24:25]).round()
        rate = g[:,23:24].clamp_min(0)
        before = (5*g[:,25:26]).round()
        after = (torch.minimum((cash-cost).clamp_min(0),cap)/5).floor()
        spare = (cash-5*before).clamp_min(0)
        # This is an immediate change of bracket, not a forecast of end-of-round interest.
        f = torch.stack([(cost/10).clamp_max(3), ((cash-floor-cost)/25).clamp(-1,2),
                         ((spare-cost)/25).clamp(-1,1), ((before-after)*rate/5).clamp(0,2),
                         (cost<=cash-floor).float(), (cost==0).float(),
                         ((cash-cost)/25).clamp(-1,2)],-1)
        # Include item type, and public eternal/perishable/rental flags.
        return torch.cat([f,shop[:,:,1:6],obs["shop_x"][:,:,:3].float()],-1)

    def forward(self, obs):
        gate = obs["global"][:,3:4,None] * obs["shop"][:,:,0:1]
        return self.net(self.features(obs)) * gate


def improved(logp, scores, legal, beta=3.0):
    """Conditional target over compared legal choices. Count only new boss thresholds.
    Estimate a conservative tilt by the smaller same-sign difference in two independent halves.
    """
    if scores.shape[-1] % 2 or scores.shape[-1] < 4:
        raise ValueError("need two equal nonempty splits")
    if not legal[:,0].all() or not (legal.sum(1)>=2).all():
        raise ValueError("missing original action or alternative")
    if not torch.equal((scores>=0).all(-1),legal) or (scores>2).any():
        raise ValueError("incomplete paired futures")
    x,y = (scores.float()/2).chunk(2,dim=-1)
    x,y = x.mean(-1),y.mean(-1)
    dx,dy = x-x[:,:1],y-y[:,:1]
    tilt = torch.where(dx*dy>0,dx.sign()*torch.minimum(dx.abs(),dy.abs()),0.)
    return (logp+beta*tilt).masked_fill(~legal,-torch.inf).softmax(-1), tilt.masked_fill(~legal,0.)
