from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    ext_modules=[
        CUDAExtension(
            name="attoinfer_kernels",
            sources=["csrc/binding.cpp",
                     "csrc/gptq_marlin/gptq_marlin.cu",
                     "csrc/gptq_marlin/gptq_marlin_repack.cu"],
            include_dirs=["csrc"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "-std=c++17", "-gencode=arch=compute_89,code=sm_89"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
