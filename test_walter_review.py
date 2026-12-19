import json

import pytest

import walter_review as review


def test_holdout_pairs_by_seed_and_keeps_truncations():
    x=dict(seed="WH000001",won=True,capped=False,error=None)
    y=dict(seed="WH000000",won=False,capped=True,error=None)
    r=review.pair([x,y],[dict(y,won=True,capped=False),x])
    assert (r["n"],r["both"],r["adapter_only"],r["delta_pp"])==(2,1,1,50.)
    for bad in ([x],[x,x],[x,dict(y,error="illegal")]):
        with pytest.raises(ValueError):
            review.pair([x,y],bad)


def test_status_does_not_need_model_or_checkpoint(tmp_path):
    s=dict(state="training",reason="",end_local="09:00",updated="01:00",attempts=1,latest=False,resources={})
    (tmp_path/"status.json").write_text(json.dumps(s))
    assert review.progress(tmp_path)["update"]==0
    (tmp_path/"progress.json").write_text(json.dumps(dict(update=2,total={"rows":4096,"reorders":135})))
    assert review.progress(tmp_path)["nonmove"]==3961
    with pytest.raises(ValueError,match="clean exit"):
        review.evaluate(tmp_path,5)
