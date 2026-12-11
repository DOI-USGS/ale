import pyspiceql

from ale import util
from ale.base.data_naif import NaifSpice
from ale.base.label_isis import IsisLabel
from ale.base.type_sensor import Framer
from ale.base.type_distortion import JunoCamDistortion
from ale.base.base import Driver
from ale.base import WrongInstrumentException

class JunoJunoCamIsisLabelNaifSpiceDriver(Framer, IsisLabel, NaifSpice, JunoCamDistortion, Driver):
    """
    Driver for reading Juno ISIS labels.
    """

    @property
    def detector_center_line(self):
        """
        ISIS JunoCamera sets the focal-plane detector origin at the full-CCD
        boresight (INS<ikid>_BORESIGHT_LINE) but starts each filter framelet's
        detector lines at that filter's offset in the CCD, via
        detMap->SetStartingDetectorLine(INS<filter>_FILTER_OFFSET). So in the
        framelet's own line coordinates the boresight sits at
        BORESIGHT_LINE - FILTER_OFFSET. The base driver returns BORESIGHT_LINE, so
        subtract the per-filter offset here.

        Returns
        -------
        : float
          detector center line in framelet coordinates
        """
        filter_code = self.label['IsisCube']['BandBin']['NaifIkCode']
        filter_offset = self.naif_keywords['INS{}_FILTER_OFFSET'.format(filter_code)]
        # The +0.5 converts the ISIS 0.5-based detector-coordinate convention to
        # the CSM 0-based one. The line correction is +0.5 (not -0.5 as on the
        # sample axis below) because ISIS starts the framelet detector lines at the
        # filter offset, which reverses the line-axis half-pixel sign.
        return super().detector_center_line - filter_offset + 0.5

    @property
    def detector_center_sample(self):
        # ISIS 0.5-based detector coordinates to CSM 0-based. The full-CCD
        # boresight sample (INS<ikid>_BORESIGHT_SAMPLE) has no per-filter offset.
        return super().detector_center_sample - 0.5

    @property
    def instrument_id(self):
        """
        Expects instrument_id to be defined in the IsisLabel mixin. This should be
        a string of the form 'JNC'

        Returns
        -------
        : str
          instrument id
        """
        look_up = {'JNC': 'JUNO_JUNOCAM'}
        key = super().instrument_id
        if key not in look_up:
            raise WrongInstrumentException(f"Unknown instrument id: {key}.")
        return look_up[key]

    @property
    def ephemeris_start_time(self):
        """
        Junos camera is split into stacked frames where an image is made
        of sets of RGBM chunks. We need to account for these chunks since
        ISIS produces some number of cubes N where N = M*4.
        Computation obtained from JunoCamera.cpp

        Returns
        -------
        : double
          Starting ephemeris time
        """
        if not hasattr(self, '_ephemeris_start_time'):
            initial_time = super().ephemeris_start_time
            frame_number = self.label['IsisCube']['Instrument']['FrameNumber']
            inter_frame_delay = self.label['IsisCube']['Instrument']['InterFrameDelay'].value
            start_time_bias = self.naif_keywords[f'INS{self.ikid}_START_TIME_BIAS']
            inter_frame_delay_bias = self.naif_keywords[f'INS{self.ikid}_INTERFRAME_DELTA']
            self._ephemeris_start_time = initial_time + start_time_bias + (frame_number - 1) * (inter_frame_delay + inter_frame_delay_bias)
        return self._ephemeris_start_time

    @property
    def sensor_model_version(self):
        """
        Returns
        -------
        : int
          ISIS sensor model version
        """
        return 1

    @property
    def naif_keywords(self):
        """
        Updated set of naif keywords containing the NaifIkCode for the specific
        Juno filter used when taking the image.

        Returns
        -------
        : dict
          Dictionary of keywords and values that ISIS creates and attaches to the label
        """
        if not hasattr(self, "_naif_keywords"):
          filter_code = self.label['IsisCube']['BandBin']['NaifIkCode']
          filter_keywords = pyspiceql.findMissionKeywords(key=f"*{filter_code}*", mission=self.spiceql_mission, searchKernels=self.search_kernels, useWeb=self.use_web)[0]
          self._naif_keywords = super().naif_keywords
          if filter_keywords:
            self._naif_keywords = self._naif_keywords | filter_keywords
        return self._naif_keywords
