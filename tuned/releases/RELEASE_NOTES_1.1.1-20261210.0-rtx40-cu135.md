llama-server-tuned + llama-quantize-tuned + llama-fit-params-tuned + 17 shared libraries, single-arch (sm_89), built against CUDA 13.5. Includes the Ollama-format GGUF compatibility shim. Web UI: llama-ui-tuned-20261204 (audited dependency set, tarball sha256 ccd62042be45100cdc7a9149498de7b13a92745b3881f16fc16b70c1fc6ccecb). Easiest setup: curl -fsSL https://raw.githubusercontent.com/zbrad/llama.cpp/tuned-builds/install.sh | bash -- fetches this release, models/aliases.json, and llmsrv.sh for you (that URL always has the current installer; it takes the helper files from this release's own tag). To deploy into an Ollama installation instead, see zbrad/ollama's tuned-builds fetch script, or manually: extract and copy llama-server + libs to your Ollama lib directory, symlinking llama-server into place (see zbrad/ollama's docs/local-llama-cpp.md).

NCCL 2.32.6: from zbrad/nccl v2.32.6-20261114.1-rtx40-cu135, built for cu135, linked statically into libggml-cuda; no libnccl.so is shipped or needed.

**This release: upstream llama.cpp v1.1.1 for rtx40, and the first rtx40 build with CUDA 13.5.** Same source as the gb10 v1.1.1-20261204.0 releases (upstream `v1.1.1` tag, from `v1.0.0`), plus two packaging commits: NCCL for rtx40 cu135 (below) and a `filelock` floor in the converter-test venv. The fork's own source changes (the Ollama compatibility shim and a model-loader hook) carry over unchanged. Upstream moved the web UI from `tools/ui` to `ui/apps/chat`; the embedded web UI is llama-ui-tuned-20261204, the same tarball as the gb10 v1.1.1 releases (134 bundled packages, none with a known advisory; `dompurify` raised to 3.5.1 for GHSA-qm7q-q8h9-jg8q and GHSA-hrxw-jjj6-2g2j). The previous rtx40 release was v1.0.0-20261115.0-rtx40-cu134.

NCCL is new for this toolkit: zbrad/nccl v2.32.6-20261114.1-rtx40-cu135 (NCCL 2.32.6, single-arch sm_89, CUDA 13.5), published alongside this release.

Tested: the full ctest suite passed on this build, 76/76 (log attached). The tarball was checked as extracted (version, ldd, RUNPATH, toolkit libraries) and the smoke test installed it with install.sh and served a completion from a ~1 MB test model. Not tested on this release: a full-size model, and the Ollama vision shim check (run on the gb10 v1.1.1 packages from the same source).

### CUDA / driver compatibility

- **Built with:** CUDA 13.5.
- **Minimum driver:** R580 (>= 580). CUDA 13.x applications run on any driver from that branch on; see "CUDA minor version compatibility" in NVIDIA's [CUDA toolkit release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html).
- Features introduced after CUDA 13.0 need newer driver branches. Ones this build uses: none. CUDA 13.4 FP8-to-BF16 conversions (`CUDART_VERSION >= 13040`) are compiled into the cubin and need no newer driver.
- **GPU code:** cubin for sm_89 (231 modules) plus PTX. Runs only on that GPU; the driver loads the cubin directly, so nothing is JIT-compiled at load.
- **Host libraries required:** `libcublas.so.13`, `libcublasLt.so.13`, `libcudart.so.13` from any CUDA 13.x install. `libcuda.so.1` comes with the NVIDIA driver.
- **Tested on (driver):**
  - 621.47, tested with v1.1.1-20261210.0-rtx40-cu135: Windows host driver through WSL2 Ubuntu 24.04, RTX 4090; full ctest suite 76/76 and smoke test
  - 621.14, tested with v0.20261107.0-rtx40-cu134: Windows host driver through WSL2 Ubuntu 24.04, RTX 4090; ctest suite and smoke test (completion from a ~1 MB test model); Qwen3-30B-A3B Q4_K_M (18.6 GB GGUF) fully on GPU (-ngl 99, 16k ctx), completions served at ~233 tok/s
