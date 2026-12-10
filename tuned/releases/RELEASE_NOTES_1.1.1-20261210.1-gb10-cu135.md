llama-server-tuned + llama-quantize-tuned + llama-fit-params-tuned + 17 shared libraries, single-arch (sm_121a), built against CUDA 13.5. Includes the Ollama-format GGUF compatibility shim. Web UI: llama-ui-tuned-20261209 (audited dependency set, tarball sha256 9ff8ab1258006088a74a0c10d8f32bebc2f31950056e67fd5b849fe8d091ed0c). Easiest setup: curl -fsSL https://raw.githubusercontent.com/zbrad/llama.cpp/tuned-builds/install.sh | bash -- fetches this release, models/aliases.json, and llmsrv.sh for you (that URL always has the current installer; it takes the helper files from this release's own tag). To deploy into an Ollama installation instead, see zbrad/ollama's tuned-builds fetch script, or manually: extract and copy llama-server + libs to your Ollama lib directory, symlinking llama-server into place (see zbrad/ollama's docs/local-llama-cpp.md).

NCCL 2.32.6: from zbrad/nccl v0.20261113.0-gb10-cu135, built for cu135, linked statically into libggml-cuda; no libnccl.so is shipped or needed.

**Pre-release: an upstream development snapshot, not an upstream release.** Built from upstream llama.cpp master at build tag `b13098` (commit `7b9a6d7ec`, 2026-12-08), 121 upstream commits after the `v1.1.1` release; the version still reads 1.1.1 because upstream has not tagged a newer release. For the latest upstream release, use v1.1.1-20261204.0. The fork's own source changes (the Ollama compatibility shim and a model-loader hook) carry over unchanged.

Web UI: upstream changed the chat UI again after v1.1.1 (339 files under `ui/`), so it was rebuilt as llama-ui-tuned-20261209 from this tree. All 134 bundled packages passed the bundle gate (no known advisory at high or above), with the same overrides as llama-ui-tuned-20261204 (`dompurify` 3.5.1 for GHSA-qm7q-q8h9-jg8q and GHSA-hrxw-jjj6-2g2j). Built from source without Hugging Face sharing or sign-in, as upstream builds from source by default.

Test environment only: the converter-test venv now requires `filelock>=4.3.0` (4.2.10 had 30 advisories), so the venv audit passes. Nothing shipped depends on it.

Tested: the full ctest suite passed on this build, 77/77 (log attached). The tarball was checked as extracted (version, ldd, RUNPATH, toolkit libraries), and the smoke test installed it with install.sh and served a completion. Ollama compatibility shim, checked on the shipped llama-server-tuned with Ollama's single-file `qwen3-vl:2b` (used as both model and mmproj): with the shim a chat completion describes `tools/mtmd/test-1.jpeg` correctly; with `OLLAMA_LLAMA_CPP_COMPAT=0` the same file fails to load. Upstream now returns that model's thinking in `reasoning_content`, so the answer needs a few hundred tokens of budget. Not tested on this release: a full-size model.

### CUDA / driver compatibility

- **Built with:** CUDA 13.5.
- **Minimum driver:** R580 (>= 580). CUDA 13.x applications run on any driver from that branch on; see "CUDA minor version compatibility" in NVIDIA's [CUDA toolkit release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html).
- Features introduced after CUDA 13.0 need newer driver branches. Ones this build uses: none. CUDA 13.4 FP8-to-BF16 conversions (`CUDART_VERSION >= 13040`) are compiled into the cubin and need no newer driver.
- **GPU code:** cubin for sm_121a (231 modules) plus PTX. Runs only on that GPU; the driver loads the cubin directly, so nothing is JIT-compiled at load.
- **Host libraries required:** `libcublasLt.so.13`, `libcublas.so.13`, `libcudart.so.13` from any CUDA 13.x install (DGX OS ships 13.0). `libcuda.so.1` comes with the NVIDIA driver.
- **Tested on (driver):**
  - 620.70.06, tested with v1.1.1-20261210.1-gb10-cu135: kernel 7.0.0-1025-nvidia (open kernel module); full ctest suite 77/77, smoke test, Ollama vision shim check
  - 580.178.04, tested with v10931-gb10-cu133: DGX OS 7.6.0, kernel 7.0.0-1019-nvidia, host CUDA 13.0 runtime; 38 GB GGUF fully on GPU (-ngl 99), completions served
  - 610.57.04, tested with v10931-gb10-cu133: same environment and result; this driver branch has a separate memory leak, unrelated to llama.cpp
  - 615.71.09, tested with v10931-gb10-cu133: same environment and result
  - 620.70.06, tested with v0.20261113.0-gb10-cu134: DGX OS 7.6.0, kernel 7.0.0-1025-nvidia (open kernel module); full ctest suite 72/72 passed (llama.cpp v1.0.0 merge, 2026-11-13)
