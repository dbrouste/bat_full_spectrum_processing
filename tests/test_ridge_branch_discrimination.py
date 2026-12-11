import numpy as np
from benchmark.ridge_branch_discrimination import weights, cv, counts, positive_ratio


def row(group,chirp,y,e,c,w):
    return dict(group=group,chirp=chirp,y=y,evidence=e,contrast=c,width=w)


def test_weighting_balances_chirps_and_sessions():
    r=[row("a","1",0,.1,.1,1)]*3+[row("a","2",1,1,1,1),row("b","3",1,1,1,1)]
    w=weights(r)
    np.testing.assert_allclose(w,[1/6,1/6,1/6,.5,1])
    assert counts(r)["positive_chirps"]==2


def test_grouped_models_with_missing_features():
    r=[]
    for g in ("a","b","c"):
        r.extend([row(g,g+"0",0,.1,np.nan,1),row(g,g+"1",1,1.,1.,.5)])
    result=cv(r,("evidence","contrast"),True)
    assert result["counts"]["n"]==6
    assert len(result["folds"])==3
    assert result["metrics"]["auc"]==1.
    assert np.isnan(positive_ratio(1,0))
