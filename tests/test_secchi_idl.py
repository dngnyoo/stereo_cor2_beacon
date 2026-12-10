import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from cme_pipeline.stages.preprocessing.secchi_idl import (
    parse_ip_operations, correct_sebip, get_biasmean, trim_image,
    block_reduce, calibrate_no_msb,
)


def header(ops, ipsum=4, div=False):
    h = fits.Header()
    h["IP_00_19"] = "".join(f"{x:3d}" for x in (ops + [0]*(20-len(ops))))
    h["IPSUM"] = ipsum
    h["DIV2CORR"] = div
    h["BIASMEAN"] = 2.
    h["OFFSETCR"] = 0.
    h["DETECTOR"] = "COR2"
    return h


@pytest.mark.parametrize("ops,ipsum,div,expected", [
    ([117,53,53,1],4,False,32),
    ([117,50,50,50],4,False,64),
    ([117,50,50,50,1],4,True,64),
    ([117,53],1,False,1),
    ([117,50,118,1],2,False,24),
    ([117,1],1,True,1),
    ([50,117,1],4,False,2),
    ([117,82,83,84],4,False,64),
])
def test_linear_sebip(ops, ipsum, div, expected):
    h = header(ops, ipsum, div)
    np.testing.assert_array_equal(correct_sebip(np.ones((2,2)), h), expected)


def test_nonlinear_order():
    h = header([117,1,2,50])
    np.testing.assert_array_equal(correct_sebip(np.array([[3.]]), h), [[144.]])


def test_bias():
    assert get_biasmean(header([117])) == 128
    assert get_biasmean(header([117,103])) == 0


def test_trim_coordinates():
    a = np.arange(272*256, dtype=np.float32).reshape(272,256)
    h = fits.PrimaryHDU(a).header
    h.update({"DSTART1":1,"DSTOP1":256,"DSTART2":7,"DSTOP2":262,
              "SUMMED":4,"R1COL":1,"R1ROW":1,"R2COL":2048,"R2ROW":2176,
              "CRPIX1":128.5,"CRPIX2":136.5,"CDELT1":.03,"CDELT2":.03,
              "CTYPE1":"HPLN-TAN","CTYPE2":"HPLT-TAN",
              "CUNIT1":"deg","CUNIT2":"deg","CRVAL1":0.,"CRVAL2":0.})
    old = WCS(h)
    b, h = trim_image(a,h)
    np.testing.assert_array_equal(b,a[6:262,:])
    assert b.shape == (256,256)
    assert (h["NAXIS1"],h["NAXIS2"]) == (256,256)
    assert h["R1ROW"] == 49
    xy = np.array([[0,0],[127,127],[255,255]])
    np.testing.assert_allclose(WCS(h).all_pix2world(xy,0),
                               old.all_pix2world(xy+[0,6],0),atol=1e-9)


def test_block_reduce():
    a = np.arange(16).reshape(4,4)
    np.testing.assert_array_equal(block_reduce(a,2,mode="sum"),[[10,18],[42,50]])
    np.testing.assert_array_equal(block_reduce(a,2,mode="mean"),[[2.5,4.5],[10.5,12.5]])


def test_calibration_fits(tmp_path):
    h = header([117,50,50,50])
    h.update({"DSTART1":1,"DSTOP1":2,"DSTART2":1,"DSTOP2":2,"EXPTIME":4.,
              "CTYPE1":"HPLN-TAN","CTYPE2":"HPLT-TAN",
              "CUNIT1":"deg","CUNIT2":"deg","CDELT1":.03,"CDELT2":.03,
              "CRPIX1":1.5,"CRPIX2":1.5,"CRVAL1":0.,"CRVAL2":0.})
    p = tmp_path/"sample.fits"
    fits.PrimaryHDU(np.full((2,2),10,dtype=np.float32),h).writeto(p)
    image, out = calibrate_no_msb(p)
    np.testing.assert_array_equal(image,128.)
    assert out["BUNIT"] == "DN/s"
    assert out["CALMETH"] == "secchi_idl_no_msb"
