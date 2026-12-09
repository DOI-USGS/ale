# coding: utf-8

import os
from setuptools import setup, Extension
from setuptools.command.build_py import build_py

conda_path = os.environ.get("CONDA_PREFIX", None)
if not conda_path:
    raise Exception("A conda environment is expected to build this package.")

ale_c_module = Extension(
    name='ale/_ale_c',
    sources=['ale/ale_c.i', 'src/States.cpp', 'src/Orientations.cpp', 'src/InterpUtils.cpp', 'src/Rotation.cpp', 'src/Vectors.cpp'],
    depends=['include/ale/States.h', 'include/ale/Orientations.h', 'include/ale/InterpUtils.h', 'include/ale/Rotation.h', 'include/ale/Vectors.h'],
    language="c++",
    swig_opts=['-c++'],
    extra_compile_args=["-std=c++17"],
    include_dirs=[os.path.join(conda_path, "include/eigen3"), "include/"]
)

class BuildPy(build_py):
    def run(self):
        self.run_command('build_ext')
        super().run()

setup(
    ext_modules=[ale_c_module],
    cmdclass={'build_py': BuildPy},
)
