"""Unit tests for L7-F2 CDAW faint-remark detection and completeness."""
from scripts.run_l7f2_complete_cdaw import is_explicit_faint_remark


def test_is_explicit_faint_remark():
    assert is_explicit_faint_remark("Very Poor Event; faint diffuse front") is True
    assert is_explicit_faint_remark("Weak outflow") is True
    assert is_explicit_faint_remark("Poor Event; Only C2") is False
    assert is_explicit_faint_remark("") is False
