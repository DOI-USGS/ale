import datetime
from pathlib import Path

import pytest

from ale.base.label_pds4 import Pds4Label

# A minimal PDS4 observational label with the classes Pds4Label reads. The
# instrument comes before the host, to check that components are selected by
# type, and a mission dictionary (msn) is declared alongside img.
LABEL = """<?xml version="1.0" encoding="UTF-8"?>
<Product_Observational
    xmlns="http://pds.nasa.gov/pds4/pds/v1"
    xmlns:img="http://pds.nasa.gov/pds4/img/v1"
    xmlns:msn="http://example.org/pds4/mission/v1">
  <Observation_Area>
    <Time_Coordinates>
      <start_date_time>2024-01-02T03:04:05.250Z</start_date_time>
      <stop_date_time>2024-01-02T03:04:06.750Z</stop_date_time>
    </Time_Coordinates>
    <Observing_System>
      <Observing_System_Component>
        <name>TESTCAM</name>
        <type>Instrument</type>
      </Observing_System_Component>
      <Observing_System_Component>
        <name>TEST ORBITER</name>
        <type>Host</type>
      </Observing_System_Component>
    </Observing_System>
    <Target_Identification>
      <name>Moon</name>
      <type>Satellite</type>
    </Target_Identification>
    <Discipline_Area>
      <img:Imaging>
        <img:Image_Product_Information>
          <img:Exposure>
            <img:exposure_duration unit="{exposure_unit}">{exposure}</img:exposure_duration>
          </img:Exposure>
          <img:Optical_Filter>
            <img:filter_number>3</img:filter_number>
          </img:Optical_Filter>
        </img:Image_Product_Information>
      </img:Imaging>
    </Discipline_Area>
    <Mission_Area>
      <msn:Mission_Information>
        <msn:orbit_number>42</msn:orbit_number>
      </msn:Mission_Information>
    </Mission_Area>
  </Observation_Area>
  <File_Area_Observational>
    <Array_2D_Image>
      <axis_index_order>Last Index Fastest</axis_index_order>
      <Axis_Array>
        <axis_name>Line</axis_name>
        <elements>200</elements>
        <sequence_number>1</sequence_number>
      </Axis_Array>
      <Axis_Array>
        <axis_name>Sample</axis_name>
        <elements>150</elements>
        <sequence_number>2</sequence_number>
      </Axis_Array>
    </Array_2D_Image>
  </File_Area_Observational>
</Product_Observational>
"""


class Pds4Driver(Pds4Label):
    def __init__(self, file):
        self._file = file


def write_label(tmp_path, exposure="12.5", exposure_unit="ms"):
    path = tmp_path / "label.xml"
    path.write_text(LABEL.format(exposure=exposure, exposure_unit=exposure_unit))
    return str(path)


@pytest.fixture()
def driver(tmp_path):
    return Pds4Driver(write_label(tmp_path))


def test_namespaces(driver):
    namespaces = driver.namespaces
    assert namespaces["pds"] == "http://pds.nasa.gov/pds4/pds/v1"
    assert namespaces["img"] == "http://pds.nasa.gov/pds4/img/v1"
    assert namespaces["msn"] == "http://example.org/pds4/mission/v1"


def test_mission_dictionary(driver):
    assert driver._find_text(".//msn:Mission_Information/msn:orbit_number") == "42"


def test_observing_system(driver):
    assert driver.instrument_id == "TESTCAM"
    assert driver.instrument_host_id == "TEST ORBITER"
    assert driver.spacecraft_name == "TEST ORBITER"


def test_target_name(driver):
    assert driver.target_name == "Moon"


def test_times(driver):
    utc = datetime.timezone.utc
    assert driver.utc_start_time == datetime.datetime(2024, 1, 2, 3, 4, 5, 250000, tzinfo=utc)
    assert driver.utc_stop_time == datetime.datetime(2024, 1, 2, 3, 4, 6, 750000, tzinfo=utc)


def test_invalid_time(tmp_path):
    path = tmp_path / "label.xml"
    path.write_text(LABEL.format(exposure="12.5", exposure_unit="ms").replace(
        "2024-01-02T03:04:05.250Z", "not a time"))
    with pytest.raises(ValueError, match="invalid UTC time 'not a time'"):
        Pds4Driver(str(path)).utc_start_time


@pytest.mark.parametrize("as_label", [
    lambda text, path: text,
    lambda text, path: text.encode("utf-8"),
    lambda text, path: Path(path),
], ids=["str", "bytes", "Path"])
def test_label_sources(tmp_path, as_label):
    path = write_label(tmp_path)
    with open(path) as label_file:
        text = label_file.read()
    driver = Pds4Driver(as_label(text, path))
    assert driver.instrument_id == "TESTCAM"
    assert driver.namespaces["msn"] == "http://example.org/pds4/mission/v1"
    assert driver.image_lines == 200


def test_label_text_errors_do_not_echo_the_label():
    text = LABEL.format(exposure="12.5", exposure_unit="ms")
    with pytest.raises(ValueError, match="^The PDS4 label text has no .*not_there$"):
        Pds4Driver(text)._find_text(".//pds:not_there")
    with pytest.raises(ValueError, match="^The PDS4 label text is not a valid PDS4 label$"):
        Pds4Driver("<Product_Observational>").label


def test_image_size(driver):
    assert driver.image_lines == 200
    assert driver.image_samples == 150


@pytest.mark.parametrize("exposure, unit, seconds", [
    ("12.5", "ms", 12.5e-3),
    ("0.5", "s", 0.5),
    ("250", "microseconds", 250e-6),
])
def test_exposure_duration(tmp_path, exposure, unit, seconds):
    driver = Pds4Driver(write_label(tmp_path, exposure, unit))
    assert driver.exposure_duration == pytest.approx(seconds)


def test_unsupported_time_unit(tmp_path):
    driver = Pds4Driver(write_label(tmp_path, "1", "min"))
    with pytest.raises(ValueError, match="time unit"):
        driver.exposure_duration


def test_filter_number(driver):
    assert driver.filter_number == 3


def test_invalid_label(tmp_path):
    path = tmp_path / "not_a_label.lbl"
    path.write_text("OBJECT = IMAGE\nEND_OBJECT\nEND\n")
    with pytest.raises(ValueError, match="not a valid PDS4 label"):
        Pds4Driver(str(path)).label


def test_missing_element(driver):
    with pytest.raises(ValueError, match="no .*not_there"):
        driver._find_text(".//pds:not_there")


def test_namespace_declared_below_root(tmp_path):
    text = LABEL.format(exposure="12.5", exposure_unit="ms")
    text = text.replace('\n    xmlns:msn="http://example.org/pds4/mission/v1">', ">")
    text = text.replace("<msn:Mission_Information>",
                        '<msn:Mission_Information xmlns:msn="http://example.org/pds4/mission/v1">')
    path = tmp_path / "label.xml"
    path.write_text(text)
    driver = Pds4Driver(str(path))
    assert driver.namespaces["msn"] == "http://example.org/pds4/mission/v1"
    assert driver._find_text(".//msn:Mission_Information/msn:orbit_number") == "42"
