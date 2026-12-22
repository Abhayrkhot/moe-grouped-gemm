"""Builds the CUDA extension `mgg._C`.

    TORCH_CUDA_ARCH_LIST="8.0+PTX" python setup.py build_ext --inplace
"""
import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

SOURCES = [
    "csrc/ext.cpp",
    "csrc/cublas_baseline.cpp",
    "csrc/schedule.cu",
    "csrc/routing.cu",
    "csrc/elementwise.cu",
    "csrc/wgrad_fp16.cu",
    "csrc/wgrad_bf16.cu",
    "csrc/gemm_fp16_plain.cu",
    "csrc/gemm_fp16_swiglu.cu",
    "csrc/gemm_bf16_plain.cu",
    "csrc/gemm_bf16_swiglu.cu",
]

setup(
    name="mgg",
    version="0.1.0",
    description="Grouped GEMM kernels for mixture-of-experts layers (FP16/BF16, Ampere tensor cores)",
    packages=["mgg"],
    ext_modules=[
        CUDAExtension(
            "mgg._C",
            SOURCES,
            libraries=["cublas"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "-std=c++17", "-lineinfo", "-Xptxas=-v", "--expt-relaxed-constexpr"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=bool(int(os.environ.get("MGG_NINJA", "1"))))},
)
