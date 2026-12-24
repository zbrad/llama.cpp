llama-server-tuned + llama-quantize-tuned + llama-fit-params-tuned + 17 shared libraries, single-arch (sm_121a), built against CUDA 13.5. Includes the Ollama-format GGUF compatibility shim. Web UI: llama-ui-tuned-202612241342 (audited dependency set, tarball sha256 3ea78bcfa04c79e1b3928af1c6d1b174f193ead50cf218e9cdbce8a205d9e52a). Easiest setup: curl -fsSL https://raw.githubusercontent.com/zbrad/llama.cpp/tuned-builds/install.sh | bash -- fetches this release, models/aliases.json, and llmsrv.sh for you (that URL always has the current installer; it takes the helper files from this release's own tag). To deploy into an Ollama installation instead, see zbrad/ollama's tuned-builds fetch script, or manually: extract and copy llama-server + libs to your Ollama lib directory, symlinking llama-server into place (see zbrad/ollama's docs/local-llama-cpp.md).

NCCL 2.32.6: from zbrad/nccl v0.20261113.0-gb10-cu135, built for cu135, linked statically into libggml-cuda; no libnccl.so is shipped or needed.

**Pre-release: an upstream development snapshot, not an upstream release.** Built from upstream llama.cpp master at build tag `b13445` (commit `7de71dc21`, 2026-12-17), 347 upstream commits after `b13098` (the previous gb10 pre-release, v1.1.1-20261210.x). Upstream's version now reads 1.2.0-dev; there is no upstream v1.2.0 release yet. For the latest full release, use v1.1.1-20261204.0. New in this base: Mistral NemoChonk Nano and Flash support (upstream PRs #35028, with built-in MTP from #35052). The fork's own source changes (the Ollama compatibility shim and a model-loader hook) carry over unchanged.

Tested: the ctest suite passed on this build (log attached), and the tarball was checked as extracted (version, ldd, RUNPATH, toolkit libraries).

### CUDA / driver compatibility

- **Built with:** CUDA 13.5.
- **Minimum driver:** R580 (>= 580). CUDA 13.x applications run on any driver from that branch on; see "CUDA minor version compatibility" in NVIDIA's [CUDA toolkit release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html).
- Features introduced after CUDA 13.0 need newer driver branches. Ones this build uses: none. CUDA 13.4 FP8-to-BF16 conversions (`CUDART_VERSION >= 13040`) are compiled into the cubin and need no newer driver.
- **GPU code:** cubin for sm_121a (248 modules) plus PTX. Runs only on that GPU; the driver loads the cubin directly, so nothing is JIT-compiled at load.
- **Host libraries required:** `libcublasLt.so.13`, `libcublas.so.13`, `libcudart.so.13` from any CUDA 13.x install (DGX OS ships 13.0). `libcuda.so.1` comes with the NVIDIA driver.
- **Tested on (driver):**
  - 580.178.04, tested with v10931-gb10-cu133: DGX OS 7.6.0, kernel 7.0.0-1019-nvidia, host CUDA 13.0 runtime; 38 GB GGUF fully on GPU (-ngl 99), completions served
  - 610.57.04, tested with v10931-gb10-cu133: same environment and result; this driver branch has a separate memory leak, unrelated to llama.cpp
  - 615.71.09, tested with v10931-gb10-cu133: same environment and result
  - 620.70.06, tested with v0.20261113.0-gb10-cu134: DGX OS 7.6.0, kernel 7.0.0-1025-nvidia (open kernel module); full ctest suite 72/72 passed (llama.cpp v1.0.0 merge, 2026-11-13)
