# pulled from https://github.com/rochacbruno/python-project-template/blob/main/setup.py

import os
import subprocess

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext


class ZigExtension(Extension):
    def __init__(self, name, cmake_lists_dir=".", **kwargs):
        super().__init__(self, name, sources=[], **kwargs)
        self.cmake_lists_dir = os.path.abspath(cmake_lists_dir)


class ZigBuild(build_ext):
    def build_extensions(self):
        # Confirm zig version
        try:
            zig_version = subprocess.check_output(["zig", "version"])
        except OSError:
            raise RuntimeError("Cannot find CMake executable")
        assert zig_version.startswith(b"0.16")

        for ext in self.extensions:
            extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
            cfg = "Debug" if options["--debug"] == "ON" else "Release"

            zig_args = []

            # We can handle some platform-specific settings at our discretion
            if platform.system() == "Windows":
                plat = "x64" if platform.architecture()[0] == "64bit" else "Win32"
                cmake_args += [
                    # These options are likely to be needed under Windows
                    "-DCMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=TRUE",
                    "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_{}={}".format(
                        cfg.upper(), extdir
                    ),
                ]
                # Assuming that Visual Studio and MinGW are supported compilers
                if self.compiler.compiler_type == "msvc":
                    cmake_args += [
                        "-DCMAKE_GENERATOR_PLATFORM=%s" % plat,
                    ]
                else:
                    cmake_args += [
                        "-G",
                        "MinGW Makefiles",
                    ]

            cmake_args += cmake_cmd_args

            if not os.path.exists(self.build_temp):
                os.makedirs(self.build_temp)

            # Config
            subprocess.check_call(
                ["cmake", ext.cmake_lists_dir] + cmake_args, cwd=self.build_temp
            )

            # Build
            subprocess.check_call(
                ["cmake", "--build", ".", "--config", cfg], cwd=self.build_temp
            )


setup(
    name="dnd_dice_calc",
    version="0.1.1",
    description="A simple UI tool for calculating D&D dice roll probabilities.",
    author="CrepeGoat",
    packages=find_packages(include=["dice", "dice.*"], exclude=["test_*.py"]),
    package_data={"": ["assets/*"]},
    install_requires=["taipy", "numpy"],
    # TODO add entry point for running server
    # entry_points={"console_scripts": ["debug_server = dnd_dice_calc.__main__:main"]},
    extras_require={"test": ["pytest", "hypothesis"]},
    ext_modules=[ZigExtension(c_module_name)],
    cmdclass={"build_ext": ZigBuild},
)
