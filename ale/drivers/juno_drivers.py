import pyspiceql

from ale import util
from ale.base.data_naif import NaifSpice
from ale.base.label_isis import IsisLabel
from ale.base.type_sensor import Framer
from ale.base.base import Driver
from ale.base import WrongInstrumentException

class JunoJunoCamIsisLabelNaifSpiceDriver(Framer, IsisLabel, NaifSpice, Driver):
    """
    Driver for reading Juno ISIS labels.
    """

    @property
    def usgscsm_distortion_model(self):
        """
        The JunoCam optical distortion model, matching the ISIS JunoDistortionMap:
        the undistorted-to-distorted map is
          distorted = undistorted * (1 + k0 + k1*r^2 + k2*r^4)
        where r^2 is the squared radius of the undistorted focal-plane point. ISIS
        reads INS<ikid>_DISTORTION_K0/K1/K2 (K0 defaults to 0) and scales the
        pixel-based K1 and K2 to focal-plane units by the pixel pitch: odk1 =
        K1/pp^2, odk2 = K2/pp^4. The emitted coefficients are in those focal-plane
        units, so the USGSCSM JUNOCAM distortion type applies them directly.

        Returns
        -------
        : dict
          Dictionary containing the usgscsm distortion model
        """
        pp = self.naif_keywords['INS{}_PIXEL_PITCH'.format(self.ikid)]
        k0 = self.naif_keywords.get('INS{}_DISTORTION_K0'.format(self.ikid), 0.0)
        k1 = self.naif_keywords['INS{}_DISTORTION_K1'.format(self.ikid)]
        k2 = self.naif_keywords['INS{}_DISTORTION_K2'.format(self.ikid)]
        return {"junocam": {"coefficients": [k0, k1 / pp**2, k2 / pp**4]}}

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
