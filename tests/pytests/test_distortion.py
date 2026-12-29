import pytest
from unittest.mock import MagicMock

import numpy as np

from ale.base.type_distortion import CahvorDistortion, RadialDistortion, KaguyaSeleneDistortion, JunoCamDistortion, Chandrayaan1M3Distortion, LoHighDistortion, LoMediumDistortion


def test_radial_distortion():
    radial_distortion = RadialDistortion()
    radial_distortion.odtk = [0.0, 0.1, 0.2]
    assert radial_distortion.usgscsm_distortion_model["radial"]["coefficients"] == [0.0, 0.1, 0.2]

def test_kaguyaselene_distortion():
    kaguyaselene_distortion = KaguyaSeleneDistortion()
    kaguyaselene_distortion._odkx = [1,2,3,4]
    kaguyaselene_distortion._odky = [1,2,3,4]
    kaguyaselene_distortion.boresight_x = 0.1
    kaguyaselene_distortion.boresight_y = -0.1

    assert kaguyaselene_distortion.usgscsm_distortion_model['kaguyalism']['x'] == [1,2,3,4]
    assert kaguyaselene_distortion.usgscsm_distortion_model['kaguyalism']['y'] == [1,2,3,4]
    assert kaguyaselene_distortion.usgscsm_distortion_model['kaguyalism']['boresight_x'] == 0.1
    assert kaguyaselene_distortion.usgscsm_distortion_model['kaguyalism']['boresight_y'] == -0.1

def test_junocam_distortion():
    junocam_distortion = JunoCamDistortion()
    junocam_distortion.ikid = -61500
    junocam_distortion.naif_keywords = {'INS-61500_PIXEL_PITCH': 0.0074,
                                        'INS-61500_DISTORTION_K1': -5.9624209455667325e-08,
                                        'INS-61500_DISTORTION_K2': 2.7381910042256151e-14}
    coeffs = junocam_distortion.usgscsm_distortion_model['junocam']['coefficients']
    assert coeffs[0] == 0.0
    assert coeffs[1] == pytest.approx(-5.9624209455667325e-08 / 0.0074**2)
    assert coeffs[2] == pytest.approx(2.7381910042256151e-14 / 0.0074**4)


def test_chandrayaan1_m3_distortion():
    m3_distortion = Chandrayaan1M3Distortion()
    m3_distortion.ikid = -86520
    m3_distortion.naif_keywords = {'INS-86520_PP': [0.0, 0.0],
                                   'INS-86520_OD_K': [0.000379921103637315, 0.000213226448051461,
                                                      -4.01862878758592E-08],
                                   'INS-86520_DECENTER': [0.004047, -0.000005]}
    coeffs = m3_distortion.usgscsm_distortion_model['chandrayaan1m3']['coefficients']
    assert coeffs == [0.0, 0.0, 0.000379921103637315, 0.000213226448051461,
                      -4.01862878758592E-08, 0.004047, -0.000005]

def test_lohigh_distortion():
    # LO3 high resolution camera values, matching the usgscsm LUNARORBITER tests
    lo_distortion = LoHighDistortion()
    lo_distortion.ikid = -533001
    lo_distortion.naif_keywords = {'INS-533001_PERSPECTIVE_FACTORS': [-3.0e-06, 8.0e-07],
                                   'INS-533001_POINT_OF_SYMMETRY': [-1.11, 0.30],
                                   'INS-533001_OD_K': [2.7963e-04, -2.869e-08, 0.0]}
    model = lo_distortion.usgscsm_distortion_model['lunarorbiter']
    assert model == {'perspective_x': -3.0e-06,
                     'perspective_y': 8.0e-07,
                     'center_point_x': -1.11,
                     'center_point_y': 0.30,
                     'k0': 2.7963e-04,
                     'k1': -2.869e-08}

def test_lomedium_distortion():
    lo_distortion = LoMediumDistortion()
    lo_distortion.ikid = -533002
    lo_distortion.detector_center_sample = 5624.274
    lo_distortion.detector_center_line = 4543.709
    lo_distortion.naif_keywords = {'INS-533002_POINT_OF_SYMMETRY': [4.608, -4.608],
                                   'INS-533002_OD_K': [23.3145, 0.9998, -17.4798]}
    model = lo_distortion.usgscsm_distortion_model['lunarorbitermedium']
   
    assert model['center_line'] == pytest.approx(4543.709 - 4.608)
    assert model['coefficients'] == [23.3145, 0.9998, -17.4798]
    assert model['reference_radius'] == 5000.0

def test_lomedium_distortion_missing_keyword():
    lo_distortion = LoMediumDistortion()
    lo_distortion.ikid = -533002
    lo_distortion.detector_center_sample = 5624.274
    lo_distortion.detector_center_line = 4543.709
    lo_distortion.naif_keywords = {'INS-533002_POINT_OF_SYMMETRY': [4.608, -4.608]}
    with pytest.raises(KeyError):
        lo_distortion.usgscsm_distortion_model

@pytest.fixture()
def cahvor_camera_dict():
    camera_dict = {}
    camera_dict['C'] = np.array([0.9050933, 0.475724, -1.972196])
    camera_dict['A'] = np.array([0.3791357, 0.9249998, 0.02481062])
    camera_dict['H'] = np.array([-4099.206, 2247.006, 34.41227])
    camera_dict['V'] = np.array([59.37479, 85.92623, 4648.751])
    camera_dict['O'] = np.array([0.377433, 0.9257466, 0.02284064])
    camera_dict['R'] = np.array([-1.510000e-04, -1.391890e-01, -1.250336e+00])
    return camera_dict

def test_cahvor_distortion(cahvor_camera_dict):
    cahvor_distortion = CahvorDistortion()
    cahvor_distortion.pixel_size = 0.007319440022615588
    cahvor_distortion.focal_length = 34.0

    cahvor_distortion.cahvor_camera_dict = cahvor_camera_dict
    h_c = np.dot(cahvor_distortion.cahvor_camera_dict['A'], cahvor_distortion.cahvor_camera_dict['H'])
    v_c = np.dot(cahvor_distortion.cahvor_camera_dict['A'], cahvor_distortion.cahvor_camera_dict['V'])
    cahvor_distortion.compute_h_c = MagicMock(return_value=h_c)
    cahvor_distortion.compute_v_c = MagicMock(return_value=v_c)
    coefficients = cahvor_distortion.usgscsm_distortion_model['cahvor']['coefficients']
    np.testing.assert_allclose(coefficients, [-0.000151, -0.00012040570934256056, -9.35644927622993e-07, 0.06295036132043122, 0.06727152372705038])

    cahvor_distortion.cahvor_camera_dict = cahvor_camera_dict
    cahvor_distortion.cahvor_camera_dict.pop('O')
    cahvor_distortion.cahvor_camera_dict.pop('R')
    coefficients = cahvor_distortion.usgscsm_distortion_model['cahvor']['coefficients']
    assert coefficients == [0, 0, 0, 0, 0]
