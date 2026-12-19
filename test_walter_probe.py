import random
import pytest
from walter_probe import observe


class Simulator:
    def __init__(self):
        self.sent=[]

    def ask(self,request):
        self.sent.append(request)
        return {"joker":{"current":5,"adjacent":[[0,1,4]]},
                "refill":{"dims":[1]*5,"obs":[0]*4},
                "score":[12,None,4,None]}[request["probe"]]


def test_zero_cost_off_and_fixed_original_play():
    sim=Simulator()
    cmd=[-1,0,-1,3,0]
    r=random.Random(7)
    before=r.getstate()
    assert observe(sim,cmd,2,r) is None
    assert observe(sim,[-1,1,-1,1],2,r) is None
    assert not sim.sent and r.getstate()==before
    assert observe(sim,cmd,2,r,joker_order=True)["current"]==5
    assert cmd==[-1,0,-1,3,0] and sim.sent[0]["command"]==cmd


def test_immediate_points_per_decision_preserve_nonplays():
    sim=Simulator()
    cmd=[-1,1,-1,3,0]
    rng=random.Random(11)
    with pytest.raises(ValueError):
        observe(sim,cmd,0,rng,forward_score=True)
    result=observe(sim,cmd,0,rng,forward_score=True,
                   predict=lambda worlds,cb:[[-1,0,-1,2],[-1,1,-1,0]]*2)
    assert result==dict(worlds=4,plays=2,points_per_next_decision=4.,points_if_play=8.)
    assert len(sim.sent)==2 and cmd==[-1,1,-1,3,0]
