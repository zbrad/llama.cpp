llama-server-tuned + llama-quantize-tuned + llama-fit-params-tuned + 17 shared libraries, single-arch (sm_121a), built against CUDA 13.5. Includes the Ollama-format GGUF compatibility shim. Web UI: llama-ui-tuned-20261204 (audited dependency set, tarball sha256 ccd62042be45100cdc7a9149498de7b13a92745b3881f16fc16b70c1fc6ccecb). Easiest setup: curl -fsSL https://raw.githubusercontent.com/zbrad/llama.cpp/tuned-builds/install.sh | bash -- fetches this release, models/aliases.json, and llmsrv.sh for you (that URL always has the current installer; it takes the helper files from this release's own tag). To deploy into an Ollama installation instead, see zbrad/ollama's tuned-builds fetch script, or manually: extract and copy llama-server + libs to your Ollama lib directory, symlinking llama-server into place (see zbrad/ollama's docs/local-llama-cpp.md).

NCCL 2.32.6: from zbrad/nccl v0.20261113.0-gb10-cu135, built for cu135, linked statically into libggml-cuda; no libnccl.so is shipped or needed.

**This release: upstream llama.cpp v1.1.1.** Merges upstream's `v1.1.1` tag (from `v1.0.0`, 618 upstream commits); the fork's own source changes (the Ollama compatibility shim and a model-loader hook) carry over unchanged. Upstream moved the web UI from `tools/ui` to `ui/apps/chat` ("Llama Chat", built from the `ui/lib` packages beside it), so llama-ui-tuned now builds from that tree. The embedded web UI is llama-ui-tuned-20261204 (134 bundled packages, none with a known advisory), which overrides:

- `dompurify` 3.4.17 (upstream's lock) -> 3.5.1: GHSA-qm7q-q8h9-jg8q and GHSA-hrxw-jjj6-2g2j (high).
- `@sveltejs/kit` 3.2.0 and `katex` 0.19.0: raised to upstream's own locked versions. Kit 3 also clears the two low kit advisories listed in the previous notes.

It is built from source without Hugging Face sharing or sign-in, as upstream builds from source by default. Three tracked files that matched the repository's own ignore rules moved to `ignored_tracked/` (among them `build-xcframework.sh`, used by upstream's Apple builds, not by this one).

Tested: the full ctest suite passed on this build, 76/76 (log attached). The tarball was checked as extracted (version, ldd, RUNPATH, toolkit libraries). Ollama compatibility shim, checked on the shipped llama-server-tuned with Ollama's single-file `qwen3-vl:2b` (used as both model and mmproj): with the shim a chat completion describes `tools/mtmd/test-1.jpeg` correctly; with `OLLAMA_LLAMA_CPP_COMPAT=0` the same file fails to load. Not tested on this release: a full-size model.

### CUDA / driver compatibility

- **Built with:** CUDA 13.5.
- **Minimum driver:** R580 (>= 580). CUDA 13.x applications run on any driver from that branch on; see "CUDA minor version compatibility" in NVIDIA's [CUDA toolkit release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html).
- Features introduced after CUDA 13.0 need newer driver branches. Ones this build uses: none. CUDA 13.4 FP8-to-BF16 conversions (`CUDART_VERSION >= 13040`) are compiled into the cubin and need no newer driver.
- **GPU code:** cubin for sm_121a (231 modules) plus PTX. Runs only on that GPU; the driver loads the cubin directly, so nothing is JIT-compiled at load.
- **Host libraries required:** `libcublasLt.so.13`, `libcublas.so.13`, `libcudart.so.13` from any CUDA 13.x install (DGX OS ships 13.0). `libcuda.so.1` comes with the NVIDIA driver.
- **Tested on (driver):**
  - 580.178.04, tested with v10931-gb10-cu133: DGX OS 7.6.0, kernel 7.0.0-1019-nvidia, host CUDA 13.0 runtime; 38 GB GGUF fully on GPU (-ngl 99), completions served
  - 610.57.04, tested with v10931-gb10-cu133: same environment and result; this driver branch has a separate memory leak, unrelated to llama.cpp
  - 615.71.09, tested with v10931-gb10-cu133: same environment and result
  - 620.70.06, tested with v1.1.1-20261204.0-gb10-cu135: DGX OS 7.6.0, kernel 7.0.0-1025-nvidia (open kernel module); full ctest suite 76/76, smoke test, Ollama vision shim check
  - 620.70.06, tested with v0.20261113.0-gb10-cu134: DGX OS 7.6.0, kernel 7.0.0-1025-nvidia (open kernel module); full ctest suite 72/72 passed (llama.cpp v1.0.0 merge, 2026-11-13)
