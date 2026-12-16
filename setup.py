# pulled from https://github.com/rochacbruno/python-project-template/blob/main/setup.py

import os
import pathlib
import sysconfig

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext


class ZigBuilder(build_ext):
    def build_extension(self, ext):
        assert ext.name == "pydistr"
        assert len(ext.sources) == 1
        path_build_zig = ext.sources[0]
        path_pythonh = sysconfig.get_paths()["include"]

        path_lib_out = pathlib.Path(self.get_ext_fullpath(ext.name)).absolute()

        self.spawn(
            [
                "zig",
                "build",
                "--build-file",
                f"{path_build_zig}",
                f"-Dpyhpath={path_pythonh}",
                "--prefix-lib-dir",
                f"{path_lib_out.parent}",
            ]
        )

        dylib_name = "libpydistr.dylib"
        os.rename(path_lib_out.parent / dylib_name, path_lib_out)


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
    ext_modules=[Extension("pydistr", sources=[os.path.abspath("./build.zig")])],
    cmdclass={"build_ext": ZigBuilder},
    setup_requires=["setuptools-zig", "ziglang==0.17.1"],
)
