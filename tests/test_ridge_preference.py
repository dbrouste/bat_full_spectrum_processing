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
