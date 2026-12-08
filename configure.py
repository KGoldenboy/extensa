#!/usr/bin/env python3
"""Generate build.ninja for Extensa (C++20 + CUDA sm_86/sm_89/sm_120a)."""
import argparse
import os
import shutil
import subprocess
import sys

CORE_CXX = [
    "src/core/json.cpp",
    "src/core/safetensors.cpp",
    "src/core/io_uring_store.cpp",
    "src/ops/cpu_nvfp4.cpp",
    "src/ops/vk_igpu_nvfp4.cpp",
    "src/tokenizer/tiktoken_bpe.cpp",
    "src/server/json_grammar.cpp",
    "src/server/http_server.cpp",
    "src/server/tool_calling.cpp",
    "src/server/anthropic_protocol.cpp",
]

CORE_CU = [
    "src/core/memory.cu",
    "src/ops/fp8_pack.cu",
    "src/ops/gemv.cu",
    "src/ops/gemm.cu",
]

MODEL_SOURCES = {
    "qwen4_moe": {
        "cxx": [
            "src/models/qwen4_moe/config.cpp",
            "src/models/qwen4_moe/weights.cpp",
            "src/models/qwen4_moe/dflash2.cpp",
            "src/models/qwen4_moe/engine.cpp",
        ],
        "cu": [
            "src/models/qwen4_moe/ops.cu",
            "src/models/qwen4_moe/dflash2_ops.cu",
        ],
        "define": "EXTENSA_MODEL_QWEN4_MOE=1",
    },
}


def detect_cuda_path():
    env_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if env_home and os.path.exists(os.path.join(env_home, "bin", "nvcc")):
        return env_home
    nvcc_bin = shutil.which("nvcc")
    if nvcc_bin:
        cand = os.path.dirname(os.path.dirname(os.path.realpath(nvcc_bin)))
        if os.path.exists(os.path.join(cand, "include", "cuda_runtime.h")):
            return cand
    for candidate in ("/opt/cuda", "/usr/local/cuda"):
        if os.path.exists(os.path.join(candidate, "bin", "nvcc")):
            return candidate
    return "/opt/cuda"


def detect_cuda_arch():
    cc_map = {"8.6": "86", "8.9": "89", "12.0": "120a", "12.1": "121a"}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip().splitlines()
        if out:
            cc = out[0].strip()
            if cc in cc_map:
                return cc_map[cc]
    except Exception:
        pass
    return "120a"


def detect_cpu_flags(portable=False):
    flags = ["-O3"]
    if not portable:
        flags.append("-march=native")
    cpu_features = set()
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("flags"):
                    cpu_features.update(line.split(":", 1)[1].split())
                    break
    except Exception:
        pass
    # AVX2 + FMA + F16C are required for CPU MoE miss kernels (portable across AMD Zen & Intel Haswell+).
    # AVX-VNNI is auto-enabled only when supported by the host CPU (clean AVX2 fallback otherwise!).
    for feat, flag in (("avx2", "-mavx2"), ("fma", "-mfma"), ("f16c", "-mf16c")):
        if not cpu_features or feat in cpu_features:
            flags.append(flag)
    if not portable and "avx_vnni" in cpu_features:
        flags.append("-mavxvnni")
    return " ".join(flags)


def main():
    ap = argparse.ArgumentParser(description="Configure Extensa ninja build")
    ap.add_argument("--models", default="qwen4_moe", help="Comma-separated model modules (default: qwen4_moe)")
    ap.add_argument("--cuda-arch", default=None, help="CUDA SM architecture: 86 (RTX 30xx), 89 (RTX 40xx), 120a (RTX 50xx), 121a (default: auto)")
    ap.add_argument("--cuda-path", default=detect_cuda_path(), help="CUDA toolkit root")
    ap.add_argument("--portable", action="store_true", help="Build portable x86_64 AVX2 binary (no -march=native/-mavxvnni)")
    ap.add_argument("--lto", action="store_true", help="Enable GCC link-time optimization (-flto=auto) for C++ translation units")
    ap.add_argument("--debug", action="store_true", help="Build with debug symbols (-O1 -g)")
    args = ap.parse_args()
    if args.cuda_arch is None:
        args.cuda_arch = detect_cuda_arch()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in MODEL_SOURCES:
            sys.exit(f"Unknown model module: {m} (available: {', '.join(MODEL_SOURCES)})")

    cxx_sources = list(CORE_CXX)
    cu_sources = list(CORE_CU)
    defines = [MODEL_SOURCES[m]["define"] for m in models]
    for m in models:
        cxx_sources.extend(MODEL_SOURCES[m]["cxx"])
        cu_sources.extend(MODEL_SOURCES[m]["cu"])

    opt_cxx = "-O1 -g -mavx2 -mfma -mf16c" if args.debug else detect_cpu_flags(portable=args.portable)
    opt_cu = "-O1 -g" if args.debug else "-O3 --use_fast_math"
    lto_cxx = " -flto=auto" if (args.lto and not args.debug) else ""
    lto_ld = f"-flto=auto {opt_cxx} " if (args.lto and not args.debug) else ""
    def_flags = " ".join(f"-D{d}" for d in defines)

    cuda_inc = f"{args.cuda_path}/include"
    cuda_lib = f"{args.cuda_path}/lib64"
    nvcc = f"{args.cuda_path}/bin/nvcc"
    gencode = f"arch=compute_{args.cuda_arch},code=sm_{args.cuda_arch}"

    lines = [
        "# Generated by configure.py — do not edit by hand",
        "ninja_required_version = 1.7",
        "",
        "cxx = g++",
        f"nvcc = {nvcc}",
        f"cxxflags = -std=c++20 {opt_cxx}{lto_cxx} -Wall -Wextra -Wno-unused-parameter -fno-rtti -Iinclude -I{cuda_inc} {def_flags}",
        f"nvccflags = -std=c++20 {opt_cu} -gencode {gencode} --expt-relaxed-constexpr -Iinclude -I{cuda_inc} {def_flags}",
        f"ldflags = {lto_ld}-L{cuda_lib} -Wl,-rpath,{cuda_lib} -lcudart -lcublas -luring -lpcre2-8 -lpthread -ldl -lm",
        "",
        "rule cxx",
        "  depfile = $out.d",
        "  deps = gcc",
        "  command = $cxx $cxxflags -MMD -MF $out.d -c $in -o $out",
        "  description = CXX $out",
        "",
        "rule cu",
        "  depfile = $out.d",
        "  deps = gcc",
        "  command = $nvcc $nvccflags -MD -MF $out.d -c $in -o $out",
        "  description = NVCC $out",
        "",
        "rule link",
        "  command = $cxx $in -o $out $ldflags",
        "  description = LINK $out",
        "",
    ]

    lib_objs = []
    for src in cxx_sources:
        obj = f"build/obj/{src}.o"
        lib_objs.append(obj)
        lines.append(f"build {obj}: cxx {src}")
    for src in cu_sources:
        obj = f"build/obj/{src}.o"
        lib_objs.append(obj)
        lines.append(f"build {obj}: cu {src}")

    main_obj = "build/obj/src/main.cpp.o"
    test_obj = "build/obj/tests/test_phase1.cpp.o"
    lines.append(f"build {main_obj}: cxx src/main.cpp")
    lines.append(f"build {test_obj}: cxx tests/test_phase1.cpp")
    lines.append("")
    lines.append(f"build build/extensa: link {main_obj} {' '.join(lib_objs)}")
    lines.append(f"build build/extensa-test: link {test_obj} {' '.join(lib_objs)}")
    lines.append("")
    lines.append("default build/extensa build/extensa-test")
    lines.append("")

    with open("build.ninja", "w") as f:
        f.write("\n".join(lines))
    print(f"Configured build.ninja: models={models}, cuda={args.cuda_path}, arch=sm_{args.cuda_arch}, cxx='{opt_cxx}', lto={bool(lto_cxx)}")


if __name__ == "__main__":
    main()
