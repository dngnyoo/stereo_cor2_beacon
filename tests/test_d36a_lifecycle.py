import numpy as np

from experiments.ret_tracking.run_d36a import lifecycle_rows


def test_zero_patches_does_not_erase_accepted_association():
    ownership=np.zeros((2,2),dtype=int)
    trial=dict(track=10,component=0,eligible=True,accepted={"pa":41},s2=.027,
               absolute=19.,angular_fraction=.67,reason="fixed")
    ans=dict(states=[dict(track=10,state="associated")],
             objects=[dict(track=10,component=0,group=3,state="continue")],
             trials=[trial],expired=[])
    row,=lifecycle_rows("E7",38,39,2*10**9,ans,{10:10**9},{10:2*10**9},
                        ownership,ownership,ownership,np.array([[57.,3.9,10.]]))
    assert row["associated"] and row["science"]==0
    assert row["last_association_after"]!=row["last_association_utc"]
    assert row["selected_slot"]==0


def test_unsupported_track_has_trial_but_no_selected_slot():
    ownership=np.zeros((2,2),dtype=int)
    ans=dict(states=[dict(track=10,state="temporarily_unsupported")],objects=[],
             trials=[dict(track=10,component=0,eligible=False,accepted=None,s2=.022,
                          reason="frozen_model_ineligible")],expired=[])
    row,=lifecycle_rows("E7",39,40,3*10**9,ans,{10:10**9},{10:10**9},
                        ownership,ownership,ownership,np.array([[94.,44.,100.]]))
    assert not row["associated"] and row["selected_slot"] is None
    assert row["lifecycle_after"]=="temporarily_unsupported"
    assert row["trial_slot"]==0 and row["last_association_after"]==row["last_association_utc"]


def test_birth_preserves_delayed_as_a_separate_measurement():
    online=np.zeros((2,2),dtype=int)
    delayed=np.array([[10,0],[0,0]])
    ans=dict(states=[],objects=[dict(track=10,component=0,group=3,state="confirm")],trials=[],expired=[])
    row,=lifecycle_rows("E7",35,36,2*10**9,ans,{}, {10:2*10**9},
                        online,online,delayed,np.array([[41.,9.,20.]]))
    assert row["lifecycle_before"]=="unborn" and row["lifecycle_after"]=="confirmed_now"
    assert row["science"]==0 and row["delayed"]==1 and not online.any()
