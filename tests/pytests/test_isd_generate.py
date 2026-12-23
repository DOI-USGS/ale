#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""This module has unit tests for the isd_generate functions."""

# This is free and unencumbered software released into the public domain.
#
# The authors of ale do not claim copyright on the contents of this file.
# For more details about the LICENSE terms and the AUTHORS, you will
# find files of those names at the top level of this repository.
#
# SPDX-License-Identifier: CC0-1.0

import os
import sys
import tempfile
import unittest
from unittest.mock import call, patch

import ale.isd_generate as isdg


class TestMain(unittest.TestCase):

    @patch.dict(os.environ, {}, clear=True)
    @patch.object(sys, "argv", ["isd_generate", "dummy.cub"])
    def test_main_errors_on_missing_alespiceroot(self):
        with self.assertRaises(SystemExit) as ctx:
            isdg.main()
        self.assertIn("ALESPICEROOT", str(ctx.exception))

    @patch.dict(os.environ, {"ALESPICEROOT": "/some/path"})
    @patch("ale.isd_generate.file_to_isd")
    @patch.object(sys, "argv", ["isd_generate", "dummy.cub"])
    def test_main_default_reduction_is_linear(self, m_file_to_isd):
        isdg.main()
        self.assertEqual(m_file_to_isd.call_args.kwargs.get("reduction"), "linear")

    @patch.dict(os.environ, {"ALESPICEROOT": "/some/path"})
    @patch("ale.isd_generate.file_to_isd")
    @patch.object(sys, "argv", ["isd_generate", "dummy.cub", "--reduction", "none"])
    def test_main_reduction_none_override(self, m_file_to_isd):
        isdg.main()
        self.assertEqual(m_file_to_isd.call_args.kwargs.get("reduction"), "none")

    @patch.dict(os.environ, {"ALESPICEROOT": "/some/path"})
    @patch("ale.isd_generate.file_to_isd")
    @patch.object(sys, "argv", ["isd_generate", "dummy.cub", "--ephem_sample_rate", "5"])
    def test_main_reduction_custom_sample_rate(self, m_file_to_isd):
        isdg.main()
        self.assertEqual(m_file_to_isd.call_args.kwargs.get("reduction"), "linear")
        self.assertEqual(m_file_to_isd.call_args.kwargs.get("ephem_sample_rate"), 5)

    @patch.dict(os.environ, {}, clear=True)
    @patch("ale.isd_generate.file_to_isd")
    def test_main_kernel_is_a_metakernel(self, m_file_to_isd):
        with tempfile.TemporaryDirectory() as tmp_dir:
            metakernel = os.path.join(tmp_dir, "test.tm")
            with open(metakernel, "w") as f:
                f.write("KPL/MK\n\n\\begindata\n\nKERNELS_TO_LOAD = ( 'naif0012.tls' )\n\n\\begintext\n")
            with patch.object(sys, "argv", ["isd_generate", "-k", metakernel, "dummy.cub"]):
                isdg.main()
        self.assertEqual(m_file_to_isd.call_args.kwargs.get("kernels"), [metakernel])


class TestFile(unittest.TestCase):

    @patch("ale.isd_generate.Path.write_text")
    def test_file_to_isd(self, m_path_wt):

        json_text = "some json text"
        cube_str = "dummy.cub"

        with patch("ale.loads", return_value=json_text) as m_loads:
            cube_str = "dummy.cub"
            isdg.file_to_isd(cube_str)
            self.assertEqual(
                m_loads.call_args_list, [call(cube_str, props={}, verbose=False, only_isis_spice=False, only_naif_spice=False)]
            )
            self.assertEqual(
                m_path_wt.call_args_list, [call(json_text)]
            )

        m_path_wt.reset_mock()
        with patch("ale.loads", return_value=json_text) as m_loads:
            out_str = "dummy.json"
            kernel_val = ["list of kernels"]
            isdg.file_to_isd(cube_str, out=out_str, kernels=kernel_val)
            self.assertEqual(
                m_loads.call_args_list,
                [call(cube_str, props={'kernels': kernel_val}, verbose=False, only_isis_spice=False, only_naif_spice=False)]
            )
            self.assertEqual(
                m_path_wt.call_args_list, [call(json_text)]
            )
