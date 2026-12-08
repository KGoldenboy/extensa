# Extensa — Agent Guide

## Principles
- **Zero Python at runtime:** Single native C++20 + CUDA (`sm_120a`) binary built via `python3 configure.py && ninja`.
- **Raw safetensors first:** Never require proprietary repacking; load Hugging Face safetensors directly (with optional on-load FP8 dense packing for 8 GB VRAM).
- **Compile-time model specialization:** Keep `core/` and `ops/` model-agnostic via C++20 templates instantiated per model shape (`--models=qwen4_moe`). Never pay virtual dispatch inside the token loop.
- **TigerStyle discipline:** Release-active invariants (`EXTENSA_ASSERT`), explicit memory arenas, zero hidden allocations in hot paths.

## Build & Test
- Configure: `python3 configure.py --models=qwen4_moe` (auto-detects `/opt/cuda` or `/usr/local/cuda`, `sm_120a`).
- Build: `ninja` (produces `./build/extensa` and `./build/extensa-test`).
- Unit tests: `./build/extensa-test`
- Real-model Phase 1 verification (requires RTX 5060 + `~/.local/share/models/qwen4-35b-a3b-nvfp4`):
  - `./build/extensa inspect ~/.local/share/models/qwen4-35b-a3b-nvfp4`
  - `./build/extensa tokenize ~/.local/share/models/qwen4-35b-a3b-nvfp4 --prompt "Write a Python function to merge two sorted linked lists. <think>"`
  - `./build/extensa load-test ~/.local/share/models/qwen4-35b-a3b-nvfp4`

## Hardware Target (Primary Workstation)
- NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120a`, 26 SMs, 8 GiB GDDR7, 32 MiB L2, 384 GB/s, PCIe Gen5 x8)
- Intel Core Ultra 7 255H (16 cores, AVX-VNNI, 30 GiB RAM)
- NVMe SSD (`liburing` async reads for 19.07 GiB FP8 PLE table)

## Releases & Git Hygiene
- **Cut GitHub releases at milestones:** After a meaningful batch of user-facing features, platform ports, or major performance/architecture milestones lands on `main` (with green CI), create an annotated semver tag (`vX.Y.Z`) and publish a GitHub Release (`gh release create`) summarizing the changes since the previous tag.
- **No AI co-author trailers:** Do not add `Co-Authored-By:` or session trailers for AI agents/models to commit messages, and strip them when merging external PRs if present.
