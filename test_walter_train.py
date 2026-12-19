"""Small public-policy tests. Do not import archives or launch a live game."""
import pytest
import torch

import walter_train as tr
import walter_policy as wp


def test_run_returns_and_boundaries():
    end=torch.tensor([[False,True],[True,False]])
    won=torch.tensor([[0.,1.],[0.,0.]])
    val=torch.tensor([[.28,.8],[.55,.48]])
    a=tr.outcomes(val,end,won,torch.tensor([.7,.9]),1.)
    torch.testing.assert_close(a+val,torch.tensor([[0.,1.],[0.,.9]]))
    assert tr.paired_value(torch.tensor([.75]*4+[.5]*4))==.25
    with pytest.raises(ValueError):
        tr.paired_value(torch.zeros(7))


def test_verify_terminal_and_cap():
    seed=["ZZ000000"]
    stats=tr.Counter()
    row=dict(lane=0,seed=seed[0],next_seed="ZZ000001",error=None,actions=[0]*22+[2048],
             steps=2048,phase="Shop",capped=True,won=False,raw_won=False,ante=3,cashouts=4)
    assert tr.record_terminal([row],seed,1,"ZZ",stats)==2
    assert stats["capped"]==1 and not stats["wins"] and seed==["ZZ000001"]
    with pytest.raises(ValueError):
        tr.record_terminal([row],seed,2,"ZZ",stats)


def test_no_substitution():
    for g in (None,torch.Generator()):
        with pytest.raises(ValueError):
            wp.pick(torch.tensor([[.5, .2]]),torch.zeros(1,2,dtype=torch.bool),g)
        a,lp=wp.pick(torch.tensor([[.5, .2]]),torch.tensor([[False,True]]),g)
        assert a.item()==1 and lp.item()==0.


def fake_sample(width):
    n=2
    x=torch.randn(n,256)
    draws=torch.randn(n,5,104)
    cards=torch.randn(n,width,46)
    cards[:,:,0]=1.
    pw=torch.tensor([.2,.5])
    valid=torch.ones(n,23,dtype=torch.bool)
    base=torch.randn(n,23)
    step=wp.Pointer(torch.tensor([1]),torch.tensor([1]),torch.randn(1,256),
                    torch.randn(1,width,273),torch.randn(1,width),
                    torch.ones(1,width,dtype=torch.bool),torch.tensor([width-1]))
    choice=torch.tensor([2,0])
    old=wp.log_prob(base,valid,choice)
    old[1]+=wp.log_prob(step.base,step.valid,step.choice)[0]
    return wp.Sample(x,draws,cards,pw,base,valid,choice,[step],old,pw)


def test_zero_start_updates_and_microbatch():
    torch.manual_seed(1220)
    model=wp.RunPolicy()
    batch=[fake_sample(2+k) for k in range(8)]
    combined=wp.combine(batch)
    logp,p=combined.score(model)
    torch.testing.assert_close(logp,combined.old)
    torch.testing.assert_close(p,combined.pw)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003)
    metrics=tr.optimize(model,opt,batch,torch.randn(8,2)*.1,torch.zeros(8,2),lambda _:None)
    assert metrics["grad_norm"]>0
    assert model.value.weight.count_nonzero() and model.query[-1].weight.count_nonzero()
    assert model.types.weight.count_nonzero() and model.pool[0].weight.grad.abs().sum()>0
    combined_lp,combined_v=combined.score(model)
    separate=list(zip(*(s.score(model) for s in batch)))
    torch.testing.assert_close(combined_lp,torch.cat(separate[0]))
    torch.testing.assert_close(combined_v,torch.cat(separate[1]))


def test_read_only_base_checkpoint_and_recovery(tmp_path):
    model=wp.RunPolicy()
    opt=torch.optim.AdamW(model.parameters(),lr=.0003)
    tr.optimize(model,opt,[fake_sample(3) for _ in range(8)],torch.randn(8,2)*.1,
                torch.zeros(8,2),lambda _:None)
    cfg={"directory":str(tmp_path),"public":True}
    g,b=torch.Generator().manual_seed(15),torch.Generator().manual_seed(19)
    state=dict(update=7,next_seed=150)
    tr.checkpoint(tmp_path,cfg,model,opt,state,g,b,True)
    raw=torch.load(tmp_path/"checkpoints/latest.pt",weights_only=True)
    assert set(raw)=={"config","adapter","optimizer","state","generator","branch_rng"}
    assert not any("blocks." in k for k in raw["adapter"])
    other=wp.RunPolicy()
    opt2=torch.optim.AdamW(other.parameters())
    g2,b2=torch.Generator(),torch.Generator()
    assert tr.restore(tmp_path,cfg,other,opt2,g2,b2)==state
    assert torch.equal(g2.get_state(),g.get_state()) and torch.equal(b2.get_state(),b.get_state())
    assert len(opt2.state)==len(opt.state)>0
    for a,c in zip(model.parameters(),other.parameters(),strict=True):
        torch.testing.assert_close(a,c,rtol=0,atol=0)
    with pytest.raises(ValueError):
        tr.restore(tmp_path,dict(cfg,public=False),other,opt2,g2,b2)


def test_joint_feature_permutation_invariance():
    s=fake_sample(6)
    policy=wp.RunPolicy()
    x=policy.read(s.ctx,s.draws,s.cards,s.pw)
    y=policy.read(s.ctx,s.draws,s.cards.flip(1),s.pw)
    torch.testing.assert_close(x,y)
