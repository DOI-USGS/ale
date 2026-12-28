import numpy as np

class LegendreDistortion():
    """
    Mix-in for sensors that use a legendre distortion model.
    """

    @property
    def usgscsm_distortion_model(self):
        """
        Expects odtx and odty to be defined. These should be lists containing
        the legendre distortion coefficients

        Returns
        -------
        : dict
          Dictionary containing the usgscsm distortion model
        """
        return {
            "legendre":{
                "x_coefficients" : self.odtx,
                "y_coefficients" : self.odty
            }
        }


class RadialDistortion():
    """
    Mix-in for sensors that use a radial distortion model.
    """

    @property
    def usgscsm_distortion_model(self):
        """
        Expects odtk to be defined. This should be a list containing
        the radial distortion coefficients

        Returns
        -------
        : dict
          Dictionary containing the usgscsm distortion model
        """
        return {
            "radial": {
                "coefficients" : self.odtk
            }
        }


class NoDistortion():
    """
    Mix-in for sensors and data sets that do not have a distortion model.
    """

    @property
    def usgscsm_distortion_model(self):
        """
        Returns the specification for no distortion in usgscsm.

        Returns
        -------
        : dict
          Dictionary containing the usgscsm specification for no distortion.
        """
        return {"radial": {"coefficients": [0.0, 0.0, 0.0]}}


class CassisDistortion():
    """
    Mix-in for the TGO CaSSIS rational (ratio-of-quadratics) distortion model
    by Tulyakov/Ivanov (EPFL), the same model ISIS uses in TgoCassisDistortionMap.
    With chi = [x^2, x*y, y^2, x, y, 1] the two directions are
        corrected = (A1_corr.chi)/(A3_corr.chi), ...    (distorted -> undistorted)
        distorted = (A1_dist.chi)/(A3_dist.chi), ...    (undistorted -> distorted)
    each using three 6-vectors. The 36 coefficients live in the IK/IAK as
    INS<ikid>_OD_A{1,2,3}_{CORR,DIST}.
    """

    @property
    def usgscsm_distortion_model(self):
        """
        Returns
        -------
        : dict
          Dictionary with the 36 CaSSIS distortion coefficients, packed in the
          order A1_corr, A2_corr, A3_corr, A1_dist, A2_dist, A3_dist (6 each),
          matching the unpacking in USGSCSM Distortion.cpp.
        """
        coefficients = []
        for vec in ["A1_CORR", "A2_CORR", "A3_CORR", "A1_DIST", "A2_DIST", "A3_DIST"]:
            coefficients.extend(self.naif_keywords["INS{}_OD_{}".format(self.ikid, vec)])
        return {"cassis": {"coefficients": coefficients}}


class JunoCamDistortion():
    """
    Mix-in for the JunoCam radial distortion model, the same model ISIS uses in
    JunoDistortionMap. The undistorted-to-distorted map is
        distorted = undistorted * (1 + k0 + k1*r^2 + k2*r^4)
    where r^2 is the squared radius of the undistorted focal-plane point. ISIS
    reads INS<ikid>_DISTORTION_K0/K1/K2 (K0 defaults to 0) and scales the
    pixel-based K1 and K2 to focal-plane units by the pixel pitch.
    """

    @property
    def usgscsm_distortion_model(self):
        """
        Returns
        -------
        : dict
          Dictionary with the three JunoCam distortion coefficients in
          focal-plane units, [k0, K1/pp^2, K2/pp^4], which the USGSCSM JUNOCAM
          distortion type applies directly.
        """
        pp = self.naif_keywords['INS{}_PIXEL_PITCH'.format(self.ikid)]
        k0 = self.naif_keywords.get('INS{}_DISTORTION_K0'.format(self.ikid), 0.0)
        k1 = self.naif_keywords['INS{}_DISTORTION_K1'.format(self.ikid)]
        k2 = self.naif_keywords['INS{}_DISTORTION_K2'.format(self.ikid)]
        return {"junocam": {"coefficients": [k0, k1 / pp**2, k2 / pp**4]}}


class Chandrayaan1M3Distortion():
    """
    Mix-in for the Chandrayaan-1 Moon Mineralogy Mapper (M3) optical distortion,
    the same model ISIS uses in Chandrayaan1M3DistortionMap. The
    distorted-to-undistorted map, with x and y the distorted focal-plane
    coordinates relative to the principal point (xp, yp), is
        rr = x^2 + y^2,  dr = k1 + k2*rr + k3*rr^2
        ux = dx + x*dr + p1*(rr + 2*x^2) + 2*p2*x*y
        uy = dy + y*dr + 2*p1*x*y + p2*(rr + 2*y^2)
    ISIS reads INS<ikid>_PP, INS<ikid>_OD_K, and INS<ikid>_DECENTER.
    """

    @property
    def usgscsm_distortion_model(self):
        """
        Returns
        -------
        : dict
          Dictionary with the seven M3 distortion coefficients
          [xp, yp, k1, k2, k3, p1, p2], in focal-plane units (mm), which the
          USGSCSM CHANDRAYAAN1M3 distortion type applies directly.
        """
        pp = self.naif_keywords['INS{}_PP'.format(self.ikid)]
        od_k = self.naif_keywords['INS{}_OD_K'.format(self.ikid)]
        decenter = self.naif_keywords['INS{}_DECENTER'.format(self.ikid)]
        coeffs = [*pp, *od_k, *decenter]
        return {"chandrayaan1m3": {"coefficients": [float(c) for c in coeffs]}}


class KaguyaSeleneDistortion():
    """
    Mix-in for sensors on the Kaguya/Selene mission. 
    """

    @property
    def usgscsm_distortion_model(self):
        """
        Kaguya uses a unique radial distortion model so we need to overwrite the
        method packing the distortion model into the ISD.

        from the IK:

        Line-of-sight vector of pixel no. n can be expressed as below.

        Distortion coefficients information:
        INS<INSTID>_DISTORTION_COEF_X  = ( a0, a1, a2, a3)
        INS<INSTID>_DISTORTION_COEF_Y  = ( b0, b1, b2, b3),

        Distance r from the center:
        r = - (n - INS<INSTID>_CENTER) * INS<INSTID>_PIXEL_SIZE.

        Line-of-sight vector v is calculated as
        v[X] = INS<INSTID>BORESIGHT[X] + a0 + a1*r + a2*r^2 + a3*r^3 ,
        v[Y] = INS<INSTID>BORESIGHT[Y] + r+a0 + a1*r +a2*r^2 + a3*r^3 ,
        v[Z] = INS<INSTID>BORESIGHT[Z]

        Expects odkx and odky to be defined. These should be a list of optical
        distortion x and y coefficients respectively.

        Returns
        -------
        : dict
            radial distortion model

        """
        return {
            "kaguyalism": {
                "x" : self._odkx,
                "y" : self._odky,
                "boresight_x" : self.boresight_x,
                "boresight_y" : self.boresight_y
            }
        }

class CahvorDistortion():
    """
    Mix-in for sensors and data sets that have a CAHVOR distortion model.

    This model is based on info from https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2003JE002199
    Expects that cahvor_camera_dict and focal_length to be defined. This should be
    a dictionary defining the CAHVOR distortion parameters.
    """

    @property
    def usgscsm_distortion_model(self):
        """
        Dictionary containing the usgscsm specification for CAHVOR distortion.
        This will be a list of coeffs for radial distortion (x0, x1, x2)
        followed by the optical center (x, y)

        Returns
        -------
        : dict
        """
        R = [0, 0, 0]
        x = 0
        y = 0
        # If our model contains OR in the CAHVOR model
        # then compute the distortion coeffs/offset
        if (len(self.cahvor_camera_dict.keys()) >= 6):
            A = self.cahvor_camera_dict.get("A", [0, 0, 0])
            H = self.cahvor_camera_dict.get("H", [0, 0, 0])
            V = self.cahvor_camera_dict.get("V", [0, 0, 0])
            O = self.cahvor_camera_dict.get("O", [0, 0, 0])
            i = np.dot(O, H) / np.dot(O, A)
            j = np.dot(O, V) / np.dot(O, A)
            x = self.pixel_size * (i - self.compute_h_c())
            y = self.pixel_size * (self.compute_v_c() - j)
            R = self.cahvor_camera_dict.get("R", [0, 0, 0])
            R[1] /= self.focal_length**2
            R[2] /= self.focal_length**4
        return {
            "cahvor": {
                "coefficients": [*R, x, y]
            }
        }


class ChandrayaanMrffrDistortion():
    @property
    def usgscsm_distortion_model(self):
        """
        Returns the specification for ChandrayaanMrffr distortion in usgscsm.

        Returns
        -------
        : dict
          Dictionary containing the usgscsm specification for ChandrayaanMrffr distortion.
        """

        transx = [-1* self.scaled_pixel_height, self.scaled_pixel_height, 0.0]
        transy = [0,0,0]
        transs = [1.0, 1.0 / self.scaled_pixel_height, 0.0]
        transl = [0.0, 0.0, 0.0]

        return {
            "ChandrayaanMrffr":{
                "x_coefficients" : transx,
                "y_coefficients" : transy
            }
        }
    
class LoHighDistortion():
    @property
    def usgscsm_distortion_model(self):
        """
        Returns the specification for Lo high distortion in usgscsm.

        Returns
        -------
        : dict
          Dictionary containing the usgscsm specification for Lo high distortion.
        """
        # From ISIS LoHighDistortionMap::SetDistortion()
        # Get the perspective correction factors for x and y and the distortion
        # center (point of symmetry of distortion)
        perspective_key = 'INS{}_PERSPECTIVE_FACTORS'.format(self.ikid)
        center_key = 'INS{}_POINT_OF_SYMMETRY'.format(self.ikid)
        od_k_key = 'INS{}_OD_K'.format(self.ikid)

        perspective_x = float(self.naif_keywords[perspective_key][0])
        perspective_y = float(self.naif_keywords[perspective_key][1])
        center_point_x = float(self.naif_keywords[center_key][0])
        center_point_y = float(self.naif_keywords[center_key][1])
        
        od_k = self.naif_keywords[od_k_key]
        k0 = float(od_k[0])
        k1 = float(od_k[1])

        # Get the distortion coefficients
        # CameraDistortionMap::SetDistortion(naifIkCode);
        return {
            "lunarorbiter":{
                "perspective_x" : perspective_x,
                "perspective_y" : perspective_y,
                "center_point_x" : center_point_x,
                "center_point_y" : center_point_y,
                "k0" : k0,
                "k1" : k1
            }
        }
    
class LoMediumDistortion():
    @property
    def usgscsm_distortion_model(self):
        """
        Returns the specification for Lo medium distortion in usgscsm.

        Returns
        -------
        : dict
          Dictionary containing the usgscsm specification for Lo medium distortion.
        """
        od_k = self.naif_keywords['INS{}_OD_K'.format(self.ikid)]
        symmetry = self.naif_keywords['INS{}_POINT_OF_SYMMETRY'.format(self.ikid)]

        center_sample = float(self.detector_center_sample) - float(symmetry[0])
        center_line = float(self.detector_center_line) + float(symmetry[1])
        return {
            "lunarorbitermedium": {
                "center_sample": center_sample,
                "center_line": center_line,
                "coefficients": [float(k) for k in od_k[:3]],
                "reference_radius": 5000.0
            }
        }


class ThemisIrDistortion():
    @property
    def usgscsm_distortion_model(self):
        """
        Returns the specification for ThemisIR distortion in usgscsm.

        Returns
        -------
        : dict
          Dictionary containing the usgscsm specification for ThemisIR distortion.
        """
        return {
            "themisir":{
                "p_alpha1" : 0.00447623,
                "p_alpha2" : 0.00107556,
                "p_k" : 0.996005
            }
        }