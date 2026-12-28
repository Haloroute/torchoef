import os, sys

from pathlib import Path
from setuptools import setup


# 1. Constants
BASE_VERSION = (Path(__file__).resolve().parent / "VERSION").read_text(encoding="utf-8").strip()
VALID_CUDA_TAGS = {"cu12", "cu13"}
cuda_tag = os.environ.get("TORCHOEF_CUDA_TAG", "").strip()
if cuda_tag and cuda_tag not in VALID_CUDA_TAGS:
    raise ValueError(f"Unsupported TORCHOEF_CUDA_TAG={cuda_tag!r}; expected one of {sorted(VALID_CUDA_TAGS)}")

# 2. Default branch (py3-none-any, zero torch/nvcc imports)
version = BASE_VERSION
ext_modules = []
cmdclass = {}
options = {}

# 3. CUDA branch (+cu12 / +cu13, cp310-abi3 + PyTorch 2.10 Stable ABI)
if cuda_tag:
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension
    version = f"{BASE_VERSION}+{cuda_tag}"
    cxx_flags = ["/O2"] if sys.platform == "win32" else ["-O3"]
    nvcc_flags = [
        "-O3",
        "--fmad=false", # For numerical parity across backends, not for making the CUDA kernel more accurate
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_OPERATORS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    ]
    if cuda_tag == "cu12":
        nvcc_flags += [
            "-Wno-deprecated-gpu-targets", # Disable deprecated warning for Maxwell to Volta GPU architecture
            "-Xfatbin=-compress-all",
        ]
    elif cuda_tag == "cu13":
        nvcc_flags += [
            "--compress-mode=size",
        ]

    ext_modules = [
        CUDAExtension(
            name="torchoef._C",
            sources=[
                "torchoef/csrc/module.cpp", # PyModuleDef / PyInit__C (CPython Limited API)
                "torchoef/csrc/accelerated_scan.cu", # Accelerated scan CUDA kernels + STABLE_TORCH_LIBRARY
                "torchoef/csrc/exact_loop.cu", # Exact One-Euro filter CUDA kernels + STABLE_TORCH_LIBRARY
            ],
            define_macros=[
                ("Py_LIMITED_API", "0x030a0000"), # Python 3.10+ abi3
                ("TORCH_TARGET_VERSION", "0x020a000000000000"), # PyTorch 2.10+
                ("TORCH_STABLE_ONLY", None), # Reject unstable ATen/c10 headers
            ],
            extra_compile_args={
                "cxx": cxx_flags,
                "nvcc": nvcc_flags,
            },
            py_limited_api=True,
        )
    ]
    cmdclass = {"build_ext": BuildExtension}
    options = {
        "bdist_wheel": {
            "py_limited_api": "cp310",
        },
    }

# 4. Single setup() call
setup(
    version=version,
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    options=options,
)
