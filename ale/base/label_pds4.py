from xml.etree import ElementTree


class Pds4Label():
    """
    Mix-in for parsing PDS4 XML labels.

    Properties read the classes of the PDS4 common (``pds``) and imaging
    (``img``) dictionaries. Element paths use the namespace prefixes the label
    itself declares (``namespaces``), so mission dictionaries (e.g. ``psa``)
    are available to drivers under the label's own prefixes.
    """

    @property
    def label(self):
        """
        The parsed PDS4 label.

        Returns
        -------
        : xml.etree.ElementTree.Element
          Root element of the label

        Raises
        ------
        ValueError
          Raised when the file is not a valid XML label.
        """
        # Not cached in _label: Driver keeps the pre-parsed PVL label there.
        if not hasattr(self, "_pds4_label"):
            try:
                # Parse the bytes, so that the label's XML declaration sets
                # the encoding.
                with open(self._file, "rb") as label_file:
                    self._pds4_label = ElementTree.fromstring(label_file.read())
            except Exception as e:
                raise ValueError("{} is not a valid PDS4 label".format(self._file)) from e
        return self._pds4_label

    @property
    def namespaces(self):
        """
        Namespace prefixes declared in the label, with the PDS4 common
        dictionary as ``pds`` (it is usually the default namespace). A prefix
        declared more than once keeps its first URI, so the root element's
        declarations win.

        Returns
        -------
        : dict
          Prefix to namespace URI
        """
        if not hasattr(self, "_namespaces"):
            self.label  # raises for a file that is not a valid label
            # ElementTree keeps no namespace declarations on the parsed
            # elements: collect them while parsing, in document order.
            namespaces = {}
            for _, (prefix, uri) in ElementTree.iterparse(self._file, events=("start-ns",)):
                if prefix:
                    namespaces.setdefault(prefix, uri)
            namespaces.setdefault("pds", "http://pds.nasa.gov/pds4/pds/v1")
            self._namespaces = namespaces
        return self._namespaces

    def _find_text(self, path):
        """
        Text of the first element matching ``path``.

        Raises
        ------
        ValueError
          Raised when the label has no such element.
        """
        element = self.label.find(path, namespaces=self.namespaces)
        if element is None or element.text is None:
            raise ValueError("{} has no {}".format(self._file, path))
        return element.text.strip()

    @property
    def instrument_id(self):
        """
        Returns
        -------
        : str
          Name of the observing system component of type Instrument
        """
        return self._find_text(".//pds:Observing_System_Component[pds:type='Instrument']/pds:name")

    @property
    def instrument_host_id(self):
        """
        Returns
        -------
        : str
          Name of the observing system component of type Host
        """
        return self._find_text(".//pds:Observing_System_Component[pds:type='Host']/pds:name")

    @property
    def spacecraft_name(self):
        """
        Returns
        -------
        : str
          Name of the instrument host
        """
        return self.instrument_host_id

    @property
    def target_name(self):
        """
        Returns
        -------
        : str
          Name of the first target in Target_Identification
        """
        return self._find_text(".//pds:Target_Identification/pds:name")

    @property
    def utc_start_time(self):
        """
        Returns
        -------
        : str
          Start time of the observation, UTC (Time_Coordinates/start_date_time)
        """
        return self._find_text(".//pds:Time_Coordinates/pds:start_date_time")

    @property
    def utc_stop_time(self):
        """
        Returns
        -------
        : str
          Stop time of the observation, UTC (Time_Coordinates/stop_date_time)
        """
        return self._find_text(".//pds:Time_Coordinates/pds:stop_date_time")

    def _axis_elements(self, axis_name):
        return int(self._find_text(
            ".//pds:Array_2D_Image/pds:Axis_Array[pds:axis_name='{}']/pds:elements".format(axis_name)))

    @property
    def image_lines(self):
        """
        Returns
        -------
        : int
          Number of lines of the Array_2D_Image
        """
        return self._axis_elements("Line")

    @property
    def image_samples(self):
        """
        Returns
        -------
        : int
          Number of samples of the Array_2D_Image
        """
        return self._axis_elements("Sample")

    @staticmethod
    def _seconds(element):
        """
        Value of a PDS4 time element in seconds, from its ``unit`` attribute.
        """
        scale = {"s": 1.0, "ms": 1e-3, "microseconds": 1e-6}
        unit = element.attrib.get("unit")
        if unit not in scale:
            raise ValueError("Unsupported time unit {!r} for {}".format(unit, element.tag))
        return float(element.text) * scale[unit]

    @property
    def exposure_duration(self):
        """
        Returns
        -------
        : float
          Exposure duration in seconds (img:Exposure/img:exposure_duration)
        """
        element = self.label.find(".//img:Exposure/img:exposure_duration", namespaces=self.namespaces)
        if element is None:
            raise ValueError("{} has no img:exposure_duration".format(self._file))
        return self._seconds(element)

    @property
    def filter_number(self):
        """
        Returns
        -------
        : int
          Filter number (img:Optical_Filter/img:filter_number)
        """
        return int(self._find_text(".//img:Optical_Filter/img:filter_number"))
