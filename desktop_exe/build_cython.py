"""
Compile core DSP and backend modules to native C/C++ (.pyd / .so) via Cython
and remove raw .py/.c source files before packaging.
"""

import glob
import os
import sys
from setuptools import Extension, setup
from Cython.Build import cythonize


def _compile_one(path: str) -> bool:
    mod_name = path[:-3].replace("/", ".").replace("\\", ".")
    ext = Extension(mod_name, [path])
    setup(
        name="distorted_core",
        packages=[],
        py_modules=[],
        ext_modules=cythonize(
            [ext],
            compiler_directives={"language_level": "3", "annotation_typing": False},
        ),
        script_args=["build_ext", "--inplace"],
    )
    compiled_ext = ".pyd" if sys.platform.startswith("win") else ".so"
    stem = path[:-3]
    built = glob.glob(stem + "*" + compiled_ext)
    if not built:
        return False
    if os.path.exists(path):
        os.remove(path)
    c_file = stem + ".c"
    if os.path.exists(c_file):
        os.remove(c_file)
    return True


def main() -> None:
    targets = [p for p in sorted(glob.glob(os.path.join("dsp", "*.py"))) if not p.endswith("__init__.py")]
    targets.append(os.path.join("mobile_pydroid", "pydroid_app.py"))

    critical = {
        os.path.join("dsp", "security_shield.py"),
        os.path.join("mobile_pydroid", "pydroid_app.py"),
    }

    compiled_count = 0
    for p in targets:
        try:
            ok = _compile_one(p)
            if ok:
                compiled_count += 1
            elif p in critical:
                raise RuntimeError(f"Critical module failed Cython compilation: {p}")
        except Exception as exc:
            print(f"[WARN] Cython skipped {p}: {exc}")
            if p in critical:
                raise

    print(f"Cython native C++ compilation succeeded for {compiled_count}/{len(targets)} modules.")


if __name__ == "__main__":
    main()
