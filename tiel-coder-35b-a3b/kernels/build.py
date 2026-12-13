"""Build kernels/moe_int4_gemv2.sycl into b70_moe_gemv2.so. Needs icpx 2026.x (a build with icpx 2025.3 links
libsycl.so.8 and will not load beside torch 2.14.0+xpu) and the same torch as the serving venv.
  TORCH_XPU_ARCH_LIST=bmg-g31 MAX_JOBS=2 python build.py [out_dir]"""
import pathlib, sys
import torch.utils.cpp_extension as ce
here = pathlib.Path(__file__).resolve().parent
out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else here / "out"
out.mkdir(parents=True, exist_ok=True)
ce.load(name="b70_moe_gemv2", sources=[str(here / "moe_int4_gemv2.sycl")], build_directory=str(out),
        is_python_module=False, extra_cflags=["-O3"], verbose=False)
print("BUILD_OK", out / "b70_moe_gemv2.so")
