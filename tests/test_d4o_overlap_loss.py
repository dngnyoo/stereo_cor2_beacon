import numpy as np

from experiments.ret_tracking.d4o_overlap_loss import compare_losses, overlap_stats


def test_fixed_weight_hand_calculation_and_validity():
    p, a, b, m = (np.array(x, dtype=float) for x in ([4,1,999],[2,1,999],[1,0,999],[3,2,0]))
    valid = np.array([True,True,False])
    weight = np.minimum(a,b)
    stats = overlap_stats(a,b,valid)
    assert stats == {"overlap_mass":1., "overlap_iou":1/3, "fraction_a":1/3, "fraction_b":1.}
    rows = compare_losses(p,a,b,m,valid,weight,(a[valid]+b[valid]).sum())
    assert [r["separate"] for r in rows] == [1,14,13,6.5,1,2.5]
    assert [r["merged"] for r in rows] == [2,2,1,1,1,1]
    assert [r["denominator"] for r in rows] == [17,17,16,16,16,4]
    assert rows[4]["preference"] == "tie"


def test_zero_and_machine_negligible_overlap_is_unsupported():
    a, p = np.array([1.,0.]), np.array([1.,1.])
    valid = np.array([True,True])
    for tail in (0., np.finfo(float).eps/8):
        b = np.array([tail,1.])
        result = compare_losses(p,a,b,a,valid,np.minimum(a,b),(a+b).sum())
        assert all(r["supported"] for r in result[:2])
        assert all(r["preference"]=="unsupported" and np.isnan(r["normalized_delta"]) for r in result[2:])


def test_swap_invariance_and_scale_normalization():
    p, a, b, m = (np.array(x,dtype=float) for x in ([4,1],[2,1],[1,.5],[3,2]))
    valid=np.ones(p.shape,bool)
    def evaluate(p,a,b,m):
        return compare_losses(p,a,b,m,valid,np.minimum(a,b),(a+b).sum())
    original=evaluate(p,a,b,m)
    swapped=evaluate(p,b,a,m)
    scaled=evaluate(1e-7*p,1e-7*a,1e-7*b,1e-7*m)
    for other in (swapped,scaled):
        np.testing.assert_allclose([r["normalized_delta"] for r in original],
                                   [r["normalized_delta"] for r in other])
