"""
Compile core DSP and backend modules to native C/C++ (.pyd / .so) via Cython
and remove raw .py/.c source files before packaging.
"""

import glob
import os
import sys
from setuptools import Extension, setup
from Cython.Build import cythonize


def main() -> None:
    targets = [p for p in sorted(glob.glob(os.path.join("dsp", "*.py"))) if not p.endswith("__init__.py")]
    targets.append(os.path.join("mobile_pydroid", "pydroid_app.py"))

    exts = []
    for p in targets:
        mod_name = p[:-3].replace("/", ".").replace("\\", ".")
        exts.append(Extension(mod_name, [p]))

    setup(
        name="distorted_core",
        packages=[],
        py_modules=[],
        ext_modules=cythonize(
            exts,
            compiler_directives={"language_level": "3", "annotation_typing": False},
        ),
        script_args=["build_ext", "--inplace"],
    )

    compiled_ext = ".pyd" if sys.platform.startswith("win") else ".so"
    for p in targets:
        stem = p[:-3]
        built = glob.glob(stem + "*" + compiled_ext)
        if not built:
            raise RuntimeError(f"Cython build missing binary for {p}")
        if os.path.exists(p):
            os.remove(p)
        c_file = stem + ".c"
        if os.path.exists(c_file):
            os.remove(c_file)

    print(f"Cython native C++ compilation succeeded for {len(targets)} modules.")


if __name__ == "__main__":
    main()
