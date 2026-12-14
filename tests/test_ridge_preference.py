from bat_analysis.reassignment_tracking import _prefer_descending


def candidate(role, selected, evidence, contrast, width, velocity):
    return dict(role=role,selected=selected,evidence=evidence,contrast=contrast,
                width_khz_eq=width,contrast_n=4,width_khz_eq_n=4,
                velocity_bins=velocity,points=[{}]*4,
                original_score=10 if selected else 7)


def test_preference_is_conditional_and_abstains_on_missing():
    p=candidate("continuation",True,1,.5,2,0)
    d=candidate("descending",False,.9,.49,3,3)
    seed=dict(contrast=.6,width_khz_eq=2.)
    assert _prefer_descending([p,d],dict(e_min=.8,c_min=.9,w_max=1.,seed_c_min=.6),seed)==3
    assert _prefer_descending([p,d],dict(e_min=.95),seed) is None
    assert _prefer_descending([p,d],dict(e_min=.8,c_min=1.),seed) is None
    d["width_khz_eq"]=None
    assert _prefer_descending([p,d],dict(e_min=.8,w_max=1.),seed) is None
    assert _prefer_descending([p,d],dict(e_min=.8),seed)==3
    p["selected"]=False
    assert _prefer_descending([p,d],dict(e_min=.8),seed) is None


def test_sustained_descent_can_replace_off_peak_dp_choice():
    selected = candidate("other", True, 1, .5, 2, 1)
    descent = candidate("descending", False, .9, .49, 2, 3)
    selected["points"] = [{"velocity_bins": 1}] * 4
    descent["points"] = [{"velocity_bins": v} for v in (3, 1, 1, 1)]
    options = dict(e_min=.8, min_descent_gain_bins=.5)
    assert _prefer_descending([selected, descent], dict(e_min=.8), {}) is None
    assert _prefer_descending([selected, descent], options, {}) == 3
    descent["points"][-1]["velocity_bins"] = 0
    assert _prefer_descending([selected, descent], options, {}) is None
    descent["points"] = descent["points"][:3]
    assert _prefer_descending([selected, descent], options, {}) is None

def test_protection_is_bounded_and_stops_at_plateau_or_weak_evidence():
    import numpy as np
    from bat_analysis.reassignment_tracking import _protected_descent_end
    t=np.arange(10)*.000073
    path=list(enumerate([9,8,7,6,5,5,5,4,3,2]))
    e=np.ones((10,10)); snr=np.full_like(e,20.)
    assert _protected_descent_end(path,[(1,0,1)],t,e,snr)==t[5]
    e[6,3]=.1
    assert _protected_descent_end(path,[(1,0,1)],t,e,snr)==t[2]
    assert _protected_descent_end(path,[],t,e,snr) is None
