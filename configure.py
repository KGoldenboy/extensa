#!/usr/bin/env python3
"""Generate build.ninja for Extensa (C++20 + CUDA sm_86/sm_89/sm_120a) on Linux & Windows (MSVC + Ninja)."""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys

CORE_CXX = [
    "src/core/json.cpp",
    "src/core/safetensors.cpp",
    "src/core/expert_store.cpp",
    "src/core/io_uring_store.cpp",
    "src/core/radix_prefix_cache.cpp",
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
            "src/models/qwen4_moe/lora.cpp",
            "src/models/qwen4_moe/weights.cpp",
            "src/models/qwen4_moe/vision.cpp",
            "src/models/qwen4_moe/dflash2.cpp",
            "src/models/qwen4_moe/engine.cpp",
        ],
        "cu": [
            "src/models/qwen4_moe/ops.cu",
            "src/models/qwen4_moe/lora_ops.cu",
            "src/models/qwen4_moe/vision_ops.cu",
            "src/models/qwen4_moe/dflash2_ops.cu",
        ],
        "define": "EXTENSA_MODEL_QWEN4_MOE=1",
    },
    "inkling2_mini": {
        "cxx": [
            "src/models/inkling2_mini/config.cpp",
            "src/models/inkling2_mini/weights.cpp",
            "src/models/inkling2_mini/engine.cpp",
        ],
        "cu": [
            "src/models/inkling2_mini/ops.cu",
        ],
        "define": "EXTENSA_MODEL_INKLING2_MINI=1",
    },
}


def _version_key(path):
    m = re.search(r"v(\d+)\.(\d+)", os.path.basename(path))
    if m:
        return (int(m.group(1)), int(m.group(2)))
    return (0, 0)


def detect_cuda_path(target_os="linux"):
    host_is_win = sys.platform == "win32"
    if target_os == "windows":
        env_home = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
        if env_home:
            if host_is_win and os.path.exists(os.path.join(env_home, "bin", "nvcc.exe")):
                return env_home.rstrip("\\/")
            if not host_is_win and not env_home.startswith("/"):
                return env_home.rstrip("\\/")
        if host_is_win:
            nvcc_bin = shutil.which("nvcc.exe") or shutil.which("nvcc")
            if nvcc_bin:
                cand = os.path.dirname(os.path.dirname(os.path.realpath(nvcc_bin)))
                if os.path.exists(os.path.join(cand, "include", "cuda_runtime.h")):
                    return cand.rstrip("\\/")
            prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
            cuda_root = os.path.join(prog_files, "NVIDIA GPU Computing Toolkit", "CUDA")
            versions = sorted(glob.glob(os.path.join(cuda_root, "v*")), key=_version_key, reverse=True)
            for cand in versions:
                if os.path.exists(os.path.join(cand, "bin", "nvcc.exe")):
                    return cand.rstrip("\\/")
        return r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"

    env_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if env_home and os.path.exists(os.path.join(env_home, "bin", "nvcc")):
        return env_home.rstrip("/")
    nvcc_bin = shutil.which("nvcc")
    if nvcc_bin:
        cand = os.path.dirname(os.path.dirname(os.path.realpath(nvcc_bin)))
        if os.path.exists(os.path.join(cand, "include", "cuda_runtime.h")):
            return cand.rstrip("/")
    for candidate in ("/opt/cuda", "/usr/local/cuda"):
        if os.path.exists(os.path.join(candidate, "bin", "nvcc")):
            return candidate
    return "/opt/cuda"


def detect_pcre2_windows(pcre2_dir=None, pcre2_static=False):
    """Locate PCRE2 include/lib prefix and library name on Windows."""
    host_is_win = sys.platform == "win32"
    candidates = []
    if pcre2_dir:
        candidates.append(pcre2_dir)
    if os.environ.get("PCRE2_DIR"):
        candidates.append(os.environ["PCRE2_DIR"])
    triplet = "x64-windows-static" if pcre2_static else "x64-windows"
    for env_var in ("VCPKG_ROOT", "VCPKG_INSTALLATION_ROOT"):
        root = os.environ.get(env_var)
        if root:
            candidates.append(os.path.join(root, "installed", triplet))
            if not pcre2_static:
                candidates.append(os.path.join(root, "installed", "x64-windows-static"))
    if host_is_win:
        candidates.append(os.path.join(r"C:\vcpkg\installed", triplet))
        if not pcre2_static:
            candidates.append(r"C:\vcpkg\installed\x64-windows-static")

    chosen = None
    for cand in candidates:
        cand = cand.rstrip("\\/")
        if not cand:
            continue
        if pcre2_dir and cand == pcre2_dir.rstrip("\\/"):
            chosen = cand
            break
        if os.path.exists(os.path.join(cand, "include", "pcre2.h")):
            chosen = cand
            break

    is_static = bool(pcre2_static)
    lib_name = "pcre2-8-static.lib" if is_static else "pcre2-8.lib"
    if chosen and os.path.isdir(os.path.join(chosen, "lib")):
        lib_dir = os.path.join(chosen, "lib")
        if not is_static and not os.path.exists(os.path.join(lib_dir, "pcre2-8.lib")):
            if os.path.exists(os.path.join(lib_dir, "pcre2-8-static.lib")):
                is_static = True
                lib_name = "pcre2-8-static.lib"

    return chosen, lib_name, is_static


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


def _win_join(base, *rest):
    parts = [base.rstrip("\\/")]
    for p in rest:
        if p:
            parts.append(p.strip("\\/"))
    return "\\".join(parts)


def generate_windows_ninja(args, models, cxx_sources, cu_sources, defines):
    pcre2_dir, pcre2_lib, pcre2_is_static = detect_pcre2_windows(
        pcre2_dir=args.pcre2_dir, pcre2_static=args.pcre2_static
    )

    cuda_root = args.cuda_path.rstrip("\\/")
    cuda_inc = _win_join(cuda_root, "include")
    cuda_lib = _win_join(cuda_root, "lib", "x64")
    nvcc = _win_join(cuda_root, "bin", "nvcc.exe")
    gencode = f"arch=compute_{args.cuda_arch},code=sm_{args.cuda_arch}"

    msvc_defs = ["NOMINMAX", "WIN32_LEAN_AND_MEAN", "_CRT_SECURE_NO_WARNINGS"] + defines
    if pcre2_is_static:
        msvc_defs.append("PCRE2_STATIC")

    cxx_opt = "/Od /Zi /FS /Fd\"build/extensa_cxx.pdb\" /arch:AVX2" if args.debug else "/O2 /arch:AVX2"
    cu_opt = "-O1 -g" if args.debug else "-O3 --use_fast_math"
    cu_host_opt = "/Od,/Zi,/FS" if args.debug else "/O2"

    def_cxx = " ".join(f"/D{d}" for d in msvc_defs)
    def_cu = " ".join(f"-D{d}" for d in defines + (["PCRE2_STATIC"] if pcre2_is_static else []))
    inc_flags = f'/Iinclude /I"{cuda_inc}"'
    cu_inc_flags = f'-Iinclude -I"{cuda_inc}"'
    libpath_flags = f'/LIBPATH:"{cuda_lib}"'
    if pcre2_dir:
        pcre2_inc = _win_join(pcre2_dir, "include")
        pcre2_lib_dir = _win_join(pcre2_dir, "lib")
        inc_flags += f' /I"{pcre2_inc}"'
        cu_inc_flags += f' -I"{pcre2_inc}"'
        libpath_flags += f' /LIBPATH:"{pcre2_lib_dir}"'

    link_debug = "/DEBUG " if args.debug else ""
    xcompiler = (
        f"/std:c++20,/utf-8,{cu_host_opt},/EHsc,/GR-,/MD,"
        "/DNOMINMAX,/DWIN32_LEAN_AND_MEAN,/D_CRT_SECURE_NO_WARNINGS"
    )

    lines = [
        "# Generated by configure.py (target=windows, MSVC + NVCC + Ninja) — do not edit by hand",
        "ninja_required_version = 1.7",
        "",
        "cxx = cl.exe",
        f"nvcc = {nvcc}",
        "link = link.exe",
        f"cxxflags = /nologo /std:c++20 /utf-8 {cxx_opt} /EHsc /GR- /MD /W3 {inc_flags} {def_cxx}",
        f"nvccflags = -std=c++20 {cu_opt} -gencode {gencode} --expt-relaxed-constexpr -allow-unsupported-compiler -Xcompiler {xcompiler} {cu_inc_flags} {def_cu}",
        f"ldflags = {link_debug}{libpath_flags} cudart.lib cublas.lib {pcre2_lib} ws2_32.lib kernel32.lib",
        "",
        "rule cxx",
        "  deps = msvc",
        '  command = $cxx $cxxflags /showIncludes /c "$in" /Fo"$out"',
        "  description = CXX $out",
        "",
        "rule cu",
        '  command = "$nvcc" $nvccflags -c "$in" -o "$out"',
        "  description = NVCC $out",
        "",
        "rule link",
        '  command = $link /nologo /OUT:"$out" $in $ldflags',
        "  description = LINK $out",
        "",
    ]

    lib_objs = []
    for src in cxx_sources:
        obj = f"build/obj/{src}.obj"
        lib_objs.append(obj)
        lines.append(f"build {obj}: cxx {src}")
    for src in cu_sources:
        obj = f"build/obj/{src}.obj"
        lib_objs.append(obj)
        lines.append(f"build {obj}: cu {src}")

    main_obj = "build/obj/src/main.cpp.obj"
    test_obj = "build/obj/tests/test_phase1.cpp.obj"
    lines.append(f"build {main_obj}: cxx src/main.cpp")
    lines.append(f"build {test_obj}: cxx tests/test_phase1.cpp")
    lines.append("")
    lines.append(f"build build/extensa.exe: link {main_obj} {' '.join(lib_objs)}")
    lines.append(f"build build/extensa-test.exe: link {test_obj} {' '.join(lib_objs)}")
    lines.append("")
    lines.append("default build/extensa.exe build/extensa-test.exe")
    lines.append("")

    summary = (
        f"Configured {args.out}: target=windows, models={models}, cuda='{cuda_root}', "
        f"arch=sm_{args.cuda_arch}, pcre2='{pcre2_dir or 'env'}' ({pcre2_lib}), cxx='{cxx_opt}'"
    )
    return lines, summary


def generate_linux_ninja(args, models, cxx_sources, cu_sources, defines):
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

    summary = (
        f"Configured {args.out}: models={models}, cuda={args.cuda_path}, "
        f"arch=sm_{args.cuda_arch}, cxx='{opt_cxx}', lto={bool(lto_cxx)}"
    )
    return lines, summary


def main():
    ap = argparse.ArgumentParser(description="Configure Extensa ninja build")
    ap.add_argument("--models", default="qwen4_moe", help="Comma-separated model modules (default: qwen4_moe)")
    ap.add_argument("--target-os", choices=["auto", "linux", "windows"], default="auto",
                    help="Target OS for generated Ninja rules (default: auto-detect)")
    ap.add_argument("--out", default="build.ninja", help="Output Ninja file path (default: build.ninja)")
    ap.add_argument("--cuda-arch", default=None,
                    help="CUDA SM architecture: 86 (RTX 30xx), 89 (RTX 40xx), 120a (RTX 50xx), 121a (default: auto)")
    ap.add_argument("--cuda-path", default=None, help="CUDA toolkit root (default: auto-detect)")
    ap.add_argument("--pcre2-dir", default=None,
                    help="PCRE2 prefix containing include/ and lib/ on Windows (e.g. C:\\vcpkg\\installed\\x64-windows)")
    ap.add_argument("--pcre2-static", action="store_true",
                    help="Link against static PCRE2 (pcre2-8-static.lib + /DPCRE2_STATIC) on Windows")
    ap.add_argument("--portable", action="store_true", help="Build portable x86_64 AVX2 binary (no -march=native/-mavxvnni)")
    ap.add_argument("--lto", action="store_true", help="Enable GCC link-time optimization (-flto=auto) for C++ translation units on Linux")
    ap.add_argument("--debug", action="store_true", help="Build with debug symbols")
    args = ap.parse_args()

    target_os = ("windows" if sys.platform == "win32" else "linux") if args.target_os == "auto" else args.target_os
    if args.cuda_path is None:
        args.cuda_path = detect_cuda_path(target_os=target_os)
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

    if target_os == "windows":
        lines, summary = generate_windows_ninja(args, models, cxx_sources, cu_sources, defines)
    else:
        lines, summary = generate_linux_ninja(args, models, cxx_sources, cu_sources, defines)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(summary)


if __name__ == "__main__":
    main()
