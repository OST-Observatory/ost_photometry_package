"""ZWO ASIImg writes CCD-TEMP = 0: the sensor temperature comes from the file name."""

from __future__ import annotations

import math

from astropy.io import fits

from ost_photometry.archive.manifest import apply_header, asiimg_temperature

ASIIMG = fits.Header({"SWCREATE": "ASIImg", "CCD-TEMP": 0.0, "EXPTIME": 120.0,
                      "INSTRUME": "ZWO ASI2600MC Pro(2600)"})
NAME = "Light_ASIImg_120sec_Bin1_21.6C_gain0_2020-09-15_213116_frame0001.fit"


def test_temperature_from_the_asiimg_file_name():
    assert asiimg_temperature(ASIIMG, NAME) == 21.6
    assert asiimg_temperature(ASIIMG, "Dark_ASIImg_60sec_Bin1_-10.2C_gain0.fit") == -10.2
    #   no temperature in the name: unknown, not 0 degrees
    assert math.isnan(asiimg_temperature(ASIIMG, "frame0001.fit"))
    #   other software, or a real reading: the header stays
    assert asiimg_temperature(fits.Header({"SWCREATE": "MaxIm DL", "CCD-TEMP": 0.0}), NAME) is None
    assert asiimg_temperature(fits.Header({"SWCREATE": "ASIImg", "CCD-TEMP": -9.8}), NAME) is None


def test_manifest_row_gets_the_file_name_temperature():
    row = {"file_name": NAME}
    apply_header(row, ASIIMG)
    assert row["ccd_temp"] == 21.6
    other = {"file_name": "NGC7635-0001_120s.fit"}
    apply_header(other, fits.Header({"SWCREATE": "MaxIm DL", "CCD-TEMP": -10.5, "SET-TEMP": -10.0}))
    assert other["ccd_temp"] == -10.5 and other["set_temp"] == -10.0
