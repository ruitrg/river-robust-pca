from setuptools import Extension, setup
import numpy as np

try:
    from Cython.Build import cythonize
    ext_modules = cythonize(
        [
            Extension(
                "_rspca",
                ["_rspca.pyx"],
                include_dirs=[np.get_include()],
                extra_compile_args=["-O3"],
                define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
            )
        ],
        language_level=3,
    )
except ImportError:
    ext_modules = []

setup(ext_modules=ext_modules)
