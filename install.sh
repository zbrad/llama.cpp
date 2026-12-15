#!/usr/bin/env bash
# install.sh -- one-shot setup for tuned/llmsrv.sh on a machine with no git
# checkout of this repo: fetches the matching zbrad/llama.cpp GPU release
# (llama-server + llama-quantize + libs, checksum-verified), models/aliases.json,
# the chat templates it references, and llmsrv.sh itself, all into one
# directory.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/zbrad/llama.cpp/tuned-builds/install.sh | bash
#   # a specific directory (current folder, or anywhere else):
#   curl -fsSL .../install.sh | bash -s -- --dir .
#   # skip the post-install tiny-model completion test:
#   curl -fsSL .../install.sh | bash -s -- --skip-smoke-test
#   # tell llmsrv.sh where this machine keeps its GGUFs (both repeatable /
#   # optional; written to <dir>/models/search_paths.local):
#   curl -fsSL .../install.sh | bash -s -- --models-dir /data/gguf --hf-cache /data/hf/hub
#   # or, from a checkout:
#   bash install.sh [--dir <path>]
#
# The GPU release is resolved first, by variant + CUDA version (or pinned via
# LLAMA_CPP_TAG). models/aliases.json, the chat templates and llmsrv.sh are then
# fetched from that same release tag, so they are exactly the files the release
# was made from (the release tag is created on the tuned-builds branch head at
# release time). Set REPO_REF to any tag/commit to take them from somewhere else.
#
# Default install dir is $XDG_DATA_HOME/llmsrv (usually
# ~/.local/share/llmsrv) -- this matches llmsrv.sh's own hardcoded
# fallback, so the default install needs no extra env var: llmsrv.sh
# (symlinked onto ~/.local/bin) just works. Installing to any other --dir
# needs LLMSRV_HOME=<dir> set when running the installed llmsrv.sh --
# there's no fixed path to autodetect a custom location from, and this
# script tells you the exact command to use at the end.
#
# Self-contained (curl-pipeable) -- doesn't source anything else, and
# doesn't require a local git checkout (fetches models/aliases.json and
# its templates from GitHub directly via raw.githubusercontent.com).
#
# Env overrides:
#   INSTALL_DIR                same as --dir
#   LLAMA_CPP_VARIANT/LLAMA_CPP_CUDA_VERSION/LLAMA_CPP_TAG  (GPU release matching)
#   LLAMA_CPP_PRERELEASE=1      let the automatic choice pick a GitHub pre-release too
#                                (by default it skips them; LLAMA_CPP_TAG installs any tag)
#
# Every choice made without being told (variant, CUDA version, install dir, release,
# helper-file ref) is printed with what was chosen, why, and the setting that overrides it.
#   REPO_REF                    tag/commit to fetch aliases.json/llmsrv.sh/templates
#                                from (default: the release tag itself)
#   LLAMA_CPP_LOCAL_TARBALL     test an unpublished release: install this tarball (its
#   LLAMA_CPP_LOCAL_REPO         .sha256 sidecar beside it is verified) and copy the helper
#                                files from this checkout, with no GitHub access. Both are
#                                required together; used by tuned/smoke_test.sh
#   HF_HUB_CACHE                default for --hf-cache (a Hugging Face hub cache,
#                                the directory holding models--<org>--<name>/)
#
# --models-dir <path> (repeatable) adds a directory llmsrv.sh searches for
# GGUF files; --hf-cache <path> adds a Hugging Face hub cache, searched for
# aliases.json entries that name an "hf_repo". Both are written to
# <dir>/models/search_paths.local (one path per line, "hf:" before a cache),
# which llmsrv.sh reads before aliases.json's own search_paths. Given
# neither (and no HF_HUB_CACHE), an existing file is left as it is.
set -euo pipefail

REPO="zbrad/llama.cpp"
REPO_REF="${REPO_REF:-}"   # default: the release tag, set once it is resolved
LOCAL_TARBALL="${LLAMA_CPP_LOCAL_TARBALL:-}"
LOCAL_REPO="${LLAMA_CPP_LOCAL_REPO:-}"
if [ -n "$LOCAL_TARBALL" ] || [ -n "$LOCAL_REPO" ]; then
    [ -f "$LOCAL_TARBALL" ] && [ -d "$LOCAL_REPO/models" ] || { echo "ERROR: LLAMA_CPP_LOCAL_TARBALL must be a file and LLAMA_CPP_LOCAL_REPO a checkout (both are required together)." >&2; exit 1; }
fi

DEFAULT_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/llmsrv"
INSTALL_DIR_FROM_ENV="${INSTALL_DIR:+1}"
INSTALL_DIR="${INSTALL_DIR:-$DEFAULT_DIR}"
IS_DEFAULT_DIR=true
VARIANT="${LLAMA_CPP_VARIANT:-}"
CUDA_VERSION="${LLAMA_CPP_CUDA_VERSION:-}"
EXACT_TAG="${LLAMA_CPP_TAG:-}"
ALLOW_PRERELEASE="${LLAMA_CPP_PRERELEASE:-0}"
SKIP_SMOKE_TEST=false
MODELS_DIRS=()
HF_CACHE="${HF_HUB_CACHE:-}"
SMOKE_MODEL_URL="https://huggingface.co/ggml-org/test-model-stories260K/resolve/main/stories260K-f32.gguf"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir)     INSTALL_DIR="$2"; IS_DEFAULT_DIR=false; shift 2 ;;
        --dir=*)   INSTALL_DIR="${1#--dir=}"; IS_DEFAULT_DIR=false; shift ;;
        --skip-smoke-test) SKIP_SMOKE_TEST=true; shift ;;
        --models-dir)   MODELS_DIRS+=("$2"); shift 2 ;;
        --models-dir=*) MODELS_DIRS+=("${1#--models-dir=}"); shift ;;
        --hf-cache)     HF_CACHE="$2"; shift 2 ;;
        --hf-cache=*)   HF_CACHE="${1#--hf-cache=}"; shift ;;
        *) echo "ERROR: unknown argument: $1" >&2; exit 1 ;;
    esac
done

status() { echo ">>> $*" >&2; }
die() { echo "ERROR: $*" >&2; exit 1; }

command -v curl >/dev/null 2>&1 || die "curl is required but not found"
command -v tar >/dev/null 2>&1 || die "tar is required but not found"

mkdir -p "${INSTALL_DIR}"
INSTALL_DIR="$(cd "${INSTALL_DIR}" && pwd)"  # absolute, symlinks resolved

# --- Detect GPU variant ---
if [ -z "$VARIANT" ]; then
    command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found; pass LLAMA_CPP_VARIANT=gb10|rtx40|rtx50 explicitly"
    gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"
    case "$gpu_name" in
        *GB10*)   VARIANT="gb10" ;;
        *RTX*40*) VARIANT="rtx40" ;;
        *RTX*50*) VARIANT="rtx50" ;;
        *) die "could not auto-detect GPU variant from nvidia-smi output ('$gpu_name'); pass LLAMA_CPP_VARIANT explicitly" ;;
    esac
    VARIANT_WHY="detected: nvidia-smi reports GPU '$gpu_name'; set LLAMA_CPP_VARIANT to override"
else
    VARIANT_WHY="from LLAMA_CPP_VARIANT"
fi

# --- Verify CPU architecture matches the variant ---
machine_arch="$(uname -m)"
case "$VARIANT" in
    gb10)        expected_arch="aarch64" ;;
    rtx40|rtx50) expected_arch="x86_64" ;;
    *)           expected_arch="" ;;
esac
if [ -n "$expected_arch" ] && [ "$machine_arch" != "$expected_arch" ]; then
    die "architecture mismatch: this machine is $machine_arch, but variant '$VARIANT' releases are built for $expected_arch (set LLAMA_CPP_VARIANT explicitly if auto-detection got this wrong)"
fi

# --- Detect CUDA toolkit version ---
if [ -z "$CUDA_VERSION" ]; then
    if command -v nvcc >/dev/null 2>&1; then
        CUDA_VERSION="$(nvcc --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}')"
        [ -n "$CUDA_VERSION" ] && CUDA_WHY="detected: the toolkit of the first nvcc on PATH ($(command -v nvcc)); set LLAMA_CPP_CUDA_VERSION to override"
    fi
    if [ -z "$CUDA_VERSION" ]; then
        CUDA_VERSION="$(nvidia-smi 2>/dev/null | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | awk '{print $3}')"
        [ -n "$CUDA_VERSION" ] && CUDA_WHY="detected: no nvcc on PATH, so the newest CUDA the driver supports (nvidia-smi); set LLAMA_CPP_CUDA_VERSION to override"
    fi
    [ -n "$CUDA_VERSION" ] || die "could not auto-detect CUDA version; pass LLAMA_CPP_CUDA_VERSION explicitly"
else
    CUDA_WHY="from LLAMA_CPP_CUDA_VERSION"
fi
CUDA_TAG="cu${CUDA_VERSION//./}"
CUDA_MAJOR="${CUDA_VERSION%%.*}"

if [ "$IS_DEFAULT_DIR" = true ]; then
    if [ -n "${INSTALL_DIR_FROM_ENV:-}" ]; then DIR_WHY="from INSTALL_DIR"; else DIR_WHY="default, where llmsrv.sh looks without LLMSRV_HOME; --dir to change"; fi
else
    DIR_WHY="from --dir"
fi
status "Install dir:  $INSTALL_DIR ($DIR_WHY)"
status "Variant:      $VARIANT ($VARIANT_WHY)"
status "CUDA version: $CUDA_VERSION ($CUDA_TAG; $CUDA_WHY)"

# newest_tag: reads tags on stdin, prints the newest. Four shapes exist:
#   v<upstream-version>-<YYYYMMDDhhmm>-<variant>-cu<N>    (current, the UTC stamp, from 2026-12-15; e.g. v1.1.1-202612152147-gb10-cu134)
#   v<upstream-version>-<YYYYMMDD>.<seq>-<variant>-cu<N>  (2026-11-13 to 2026-12-15; e.g. v1.0.0-20261114.0-gb10-cu134)
#   v0.<YYYYMMDD>.<seq>-<variant>-cu<N>                   (date label without a version; reads as version 0)
#   v<build>-<variant>-cu<N>                              (older counter; below any date-label tag)
# Date-label tags rank by upstream version (numeric per component), then label: every stamp above every
# <YYYYMMDD>.<seq> (as PEP 440 and tuned-common order them), then date or stamp, then sequence.
newest_tag() {
    awk '{ t = $0; n = split(t, p, "-"); k = ""
           if (t ~ /^v0\.[0-9]{8}\.[0-9]+-/) { split(substr(p[1], 2), d, "."); ver = "0"; fm = 0; dt = d[2]; sq = d[3] }
           else if (t ~ /^v[0-9]+(\.[0-9]+)*-[0-9]{12}-/) { ver = substr(p[1], 2); fm = 1; dt = p[2]; sq = 0 }
           else if (t ~ /^v[0-9]+(\.[0-9]+)*-[0-9]{8}\.[0-9]+-/) { ver = substr(p[1], 2); split(p[2], d, "."); fm = 0; dt = d[1]; sq = d[2] }
           else { print sprintf("0 %09d", substr(p[1], 2)) "\t" t; next }
           m = split(ver, vp, "."); for (i = 1; i <= 4; i++) k = k sprintf("%09d", (i <= m ? vp[i] : 0))
           print "1 " k " " fm " " dt " " sprintf("%09d", sq) "\t" t }' | sort | tail -1 | cut -f2
}

# --- Resolve release tag: exact CUDA match preferred, else newest release
# sharing the same CUDA major -- CUDA's own minor version compatibility
# guarantees a binary built with toolkit X.y runs on any driver reporting
# CUDA X.0 or newer, regardless of how the release's minor compares to
# the host's reported minor (confirmed live: node-2's driver reports
# "CUDA Version: 13.0" yet already runs cu133 releases fine -- an
# X.y-must-be-<=-host-minor gate here would wrongly reject that) ---
if [ -n "$LOCAL_TARBALL" ]; then
    # An unpublished release under test: the tag comes from the tarball's own name.
    base="$(basename "$LOCAL_TARBALL")"
    TAG="v${base#llama-cpp-}"; TAG="${TAG%.tar.gz}"
    [[ "$TAG" =~ ^v([0-9]+(\.[0-9]+)*-[0-9]{12}|([0-9]+(\.[0-9]+)*-|0\.)[0-9]{8}\.[0-9]+)-${VARIANT}-cu[0-9]+$ ]] || die "$base is not a llama-cpp-<version>-<YYYYMMDDhhmm>-${VARIANT}-cu<N>.tar.gz (or older <version>-<date>.<seq>) package"
    RELEASE_WHY=("local package under test (LLAMA_CPP_LOCAL_TARBALL)")
elif [ -z "$EXACT_TAG" ]; then
    # "<tag> <rel|pre>" per release: GitHub lists "tag_name" before "prerelease" in each release object.
    # grep -o pulls out just those two fields, so it works whether the JSON is pretty-printed or on one line.
    releases="$(
        curl -fsSL "https://api.github.com/repos/${REPO}/releases?per_page=100" \
            | grep -o -E '"(tag_name|prerelease)": *("[^"]*"|true|false)' \
            | awk '/"tag_name":/ { t = $0; sub(/.*"tag_name": *"/, "", t); sub(/".*/, "", t) }
                   /"prerelease":/ { if (t != "") print t, ($0 ~ /true/ ? "pre" : "rel"); t = "" }' \
            | grep -E "^(v[0-9]+|v0\.[0-9]{8}\.[0-9]+|v[0-9]+(\.[0-9]+)*-[0-9]{12}|v[0-9]+(\.[0-9]+)*-[0-9]{8}\.[0-9]+)-${VARIANT}-cu[0-9]+ " || true
    )"
    [ -n "$releases" ] || die "no releases found on $REPO matching variant '$VARIANT'"
    stable="$(echo "$releases" | awk '$2 == "rel" { print $1 }')"
    pre="$(echo "$releases" | awk '$2 == "pre" { print $1 }')"
    if [ "$ALLOW_PRERELEASE" = 1 ]; then pool="$(printf '%s\n%s\n' "$stable" "$pre" | sed '/^$/d')"; else pool="$stable"; fi

    exact_cuda() { grep -- "-${CUDA_TAG}\$" || true; }
    same_major() { while read -r t; do [ -n "$t" ] || continue; t_cuda="${t##*-cu}"; [ "${t_cuda:0:2}" = "$CUDA_MAJOR" ] && echo "$t"; done; true; }

    match=exact_cuda
    TAG="$(echo "$pool" | exact_cuda | newest_tag)"
    if [ -z "$TAG" ]; then
        match=same_major
        TAG="$(echo "$pool" | same_major | newest_tag)"
    fi
    kind="release"; [ "$ALLOW_PRERELEASE" = 1 ] && kind="release or pre-release (LLAMA_CPP_PRERELEASE=1)"
    if [ -z "$TAG" ]; then
        newest_pre="$(echo "$pre" | same_major | newest_tag)"
        [ -n "$newest_pre" ] && die "no full release for variant '$VARIANT' and CUDA ${CUDA_MAJOR}.x; only pre-releases (newest: $newest_pre). Install one with LLAMA_CPP_TAG=$newest_pre, or let the choice include them with LLAMA_CPP_PRERELEASE=1"
        die "no release found matching variant '$VARIANT' and CUDA major ${CUDA_MAJOR}.x"
    fi
    n_matching="$(echo "$pool" | $match | grep -c . || true)"
    if [ "$match" = exact_cuda ]; then
        RELEASE_WHY=("newest $kind for ${VARIANT} ${CUDA_TAG} (of ${n_matching}; ranked by upstream version, then date, then sequence); set LLAMA_CPP_TAG to pin another")
    else
        RELEASE_WHY=("no $kind for ${VARIANT} ${CUDA_TAG}, so the newest for CUDA ${CUDA_MAJOR}.x (of ${n_matching}): CUDA minor-version compatibility lets a ${CUDA_MAJOR}.y build run on this driver; set LLAMA_CPP_TAG to pin another")
    fi
    if [ "$ALLOW_PRERELEASE" != 1 ]; then
        newer_pre="$(echo "$pre" | $match | while read -r p; do
            [ -n "$p" ] && [ "$(printf '%s\n%s\n' "$TAG" "$p" | newest_tag)" = "$p" ] && echo "$p"; done; true)"
        if [ -n "$newer_pre" ]; then
            RELEASE_WHY+=("skipped $(echo "$newer_pre" | grep -c .) newer pre-release(s): $(echo "$newer_pre" | paste -sd " ")")
            RELEASE_WHY+=("(pre-releases are skipped unless asked for: LLAMA_CPP_TAG=<tag> installs one, LLAMA_CPP_PRERELEASE=1 lets the choice include them)")
        fi
    fi
else
    TAG="$EXACT_TAG"
    RELEASE_WHY=("from LLAMA_CPP_TAG")
fi
status "Release: $TAG"
for line in "${RELEASE_WHY[@]}"; do status "  $line"; done
if [ -z "$REPO_REF" ]; then REF_WHY="the release's own tag; set REPO_REF to override"; else REF_WHY="from REPO_REF"; fi
REPO_REF="${REPO_REF:-$TAG}"
RAW_BASE="https://raw.githubusercontent.com/${REPO}/${REPO_REF}"
if [ -n "$LOCAL_REPO" ]; then status "Helper files: from the checkout ${LOCAL_REPO} (local test)"; else status "Helper files: from ${REPO_REF} (${REF_WHY})"; fi

# fetch_file <path in the repo> <destination>: the file at REPO_REF, or from the local checkout.
fetch_file() {
    if [ -n "$LOCAL_REPO" ]; then cp "${LOCAL_REPO}/$1" "$2"; else curl -fsSL "${RAW_BASE}/$1" -o "$2"; fi
}

if [ -n "$LOCAL_TARBALL" ]; then
    asset_name="$(basename "$LOCAL_TARBALL")"
else
    asset_name="$(
        curl -fsSL "https://api.github.com/repos/${REPO}/releases/tags/${TAG}" \
            | grep -o '"name": *"[^"]*\.tar\.gz"' | sed 's/.*"name": *"\([^"]*\)"/\1/' | head -1 || true
    )"
    [ -n "$asset_name" ] || die "no .tar.gz asset found in release $TAG"
fi

WORK_DIR="$(mktemp -d)"
SERVER_PID=""
trap 'if [ -n "$SERVER_PID" ]; then kill "$SERVER_PID" 2>/dev/null || true; fi; rm -rf "$WORK_DIR"' EXIT

sha_name="${asset_name}.sha256"
have_sha=false
if [ -n "$LOCAL_TARBALL" ]; then
    [ -f "${LOCAL_TARBALL}.sha256" ] || die "${LOCAL_TARBALL}.sha256 not found (a local test needs the sidecar tuned/package.sh writes)"
    cp "${LOCAL_TARBALL}.sha256" "$WORK_DIR/release.tar.gz.sha256"; have_sha=true
elif curl -fsSL "https://github.com/${REPO}/releases/download/${TAG}/${sha_name}" -o "$WORK_DIR/release.tar.gz.sha256" 2>/dev/null; then
    have_sha=true
else
    status "WARNING: no checksum (${sha_name}) published for this release -- skipping integrity verification"
fi

if [ -n "$LOCAL_TARBALL" ]; then
    status "Using the local package $asset_name..."
    cp "$LOCAL_TARBALL" "$WORK_DIR/release.tar.gz"
else
    status "Downloading $asset_name..."
    curl -fsSL "https://github.com/${REPO}/releases/download/${TAG}/${asset_name}" -o "$WORK_DIR/release.tar.gz"
fi

if $have_sha; then
    expected="$(awk '{print $1}' "$WORK_DIR/release.tar.gz.sha256")"
    actual="$(sha256sum "$WORK_DIR/release.tar.gz" | awk '{print $1}')"
    [ "$expected" = "$actual" ] || die "checksum mismatch for ${asset_name}: expected ${expected}, got ${actual} -- download may be corrupted, try again"
    status "Checksum verified ($actual)"
fi

# Flat layout: llama-server/llama-quantize + every lib land directly in
# INSTALL_DIR (RPATH in the release is $ORIGIN -- resolved from the
# binary's own canonical directory even when invoked through a symlink --
# so there's no need to split binaries and libs into separate dirs).
tar -xzf "$WORK_DIR/release.tar.gz" -C "$INSTALL_DIR"
# New releases ship llama-server-tuned; older pinned tags (tuning-vN) ship llama-server.
SERVER=llama-server-tuned; QUANT=llama-quantize-tuned
if [ ! -x "$INSTALL_DIR/$SERVER" ] && [ -x "$INSTALL_DIR/llama-server" ]; then SERVER=llama-server; QUANT=llama-quantize; fi
[ -x "$INSTALL_DIR/$SERVER" ] || die "$SERVER not found after extracting $TAG"

# --- Self-check: every file from the tarball resolves its shared libraries,
# and llama-server sees a CUDA device. Only the tarball's own files are
# checked, since --dir may already hold unrelated libraries. ---
status "Checking that every library resolves..."
missing=""
while IFS= read -r f; do
    f="${f#./}"
    if [ -z "$f" ] || [ ! -f "$INSTALL_DIR/$f" ] || [ -L "$INSTALL_DIR/$f" ]; then
        continue
    fi
    if nf="$({ LD_LIBRARY_PATH="$INSTALL_DIR" ldd "$INSTALL_DIR/$f" 2>/dev/null || true; } | grep 'not found' | sort -u)"; then
        missing+="  ${f}:"$'\n'"${nf}"$'\n'
    fi
done < <(tar -tzf "$WORK_DIR/release.tar.gz")
if [ -n "$missing" ]; then
    echo "$missing" >&2
    rel_cuda="${TAG##*-cu}"
    die "some libraries did not resolve (above). libcudart/libcublas come from any CUDA ${rel_cuda:0:2}.x toolkit install; libcuda.so.1 comes from the NVIDIA driver"
fi

status "Checking that llama-server sees a CUDA device..."
devices="$(LD_LIBRARY_PATH="$INSTALL_DIR" "$INSTALL_DIR/$SERVER" --list-devices </dev/null 2>&1 || true)"
if ! grep -qE '^ *CUDA[0-9]+:' <<<"$devices"; then
    echo "$devices" >&2
    die "llama-server --list-devices listed no CUDA device (output above); check the NVIDIA driver (nvidia-smi) and CUDA_VISIBLE_DEVICES"
fi
grep -E '^ *CUDA[0-9]+:' <<<"$devices" | sed 's/^ */    /' >&2

# --- Optional smoke test: a completion from a ~1 MB model on a temporary
# local port. Skip with --skip-smoke-test. ---
if ! $SKIP_SMOKE_TEST; then
    status "Smoke test: tiny-model completion (skip with --skip-smoke-test)..."
    curl -fsSL "$SMOKE_MODEL_URL" -o "$WORK_DIR/stories260K-f32.gguf" \
        || die "could not download the smoke-test model from $SMOKE_MODEL_URL (rerun with --skip-smoke-test to skip)"
    port=$((20000 + RANDOM % 40000))
    LD_LIBRARY_PATH="$INSTALL_DIR" "$INSTALL_DIR/$SERVER" -m "$WORK_DIR/stories260K-f32.gguf" \
        --host 127.0.0.1 --port "$port" -ngl 99 </dev/null >"$WORK_DIR/smoke.log" 2>&1 &
    SERVER_PID=$!
    ready=false
    for _ in $(seq 1 60); do
        kill -0 "$SERVER_PID" 2>/dev/null || break
        # kill -0 again after /health answers: on a port collision, another
        # process could answer while our server has already exited
        if curl -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1 && kill -0 "$SERVER_PID" 2>/dev/null; then
            ready=true
            break
        fi
        sleep 1
    done
    if ! $ready; then
        tail -20 "$WORK_DIR/smoke.log" >&2
        die "smoke test: llama-server did not become ready on 127.0.0.1:${port} (log above; rerun, or use --skip-smoke-test)"
    fi
    reply="$(curl -fsS "http://127.0.0.1:${port}/completion" -H 'Content-Type: application/json' \
        -d '{"prompt": "Once upon a time", "n_predict": 8}' 2>&1 || true)"
    if ! grep -qE '"content": *"[^"]' <<<"$reply"; then
        echo "$reply" >&2
        tail -20 "$WORK_DIR/smoke.log" >&2
        die "smoke test: no completion text returned (reply and log above)"
    fi
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
    status "Smoke test passed"
fi

# --- Fetch models/aliases.json + only the templates it references ---
status "Fetching models/aliases.json..."
mkdir -p "$INSTALL_DIR/models/templates"
fetch_file models/aliases.json "$INSTALL_DIR/models/aliases.json"

templates="$(grep -oE '"chat_template_file": *"[^"]*"' "$INSTALL_DIR/models/aliases.json" \
    | sed -E 's/.*"([^"]+)"$/\1/' | sort -u)"
copied=0
while IFS= read -r rel; do
    [ -n "$rel" ] || continue
    mkdir -p "$(dirname "$INSTALL_DIR/$rel")"
    if fetch_file "${rel}" "$INSTALL_DIR/${rel}"; then
        copied=$((copied + 1))
    else
        echo "warning: failed to fetch ${rel}, skipping" >&2
    fi
done <<<"$templates"
status "aliases.json + ${copied} referenced template(s) fetched"

# --- Write models/search_paths.local from --models-dir/--hf-cache ---
SEARCH_PATHS_LOCAL="$INSTALL_DIR/models/search_paths.local"
search_paths_note=""
if [ "${#MODELS_DIRS[@]}" -gt 0 ] || [ -n "$HF_CACHE" ]; then
    new_paths="$WORK_DIR/search_paths.local"
    {
        echo "# Written by install.sh. One GGUF directory per line; \"hf:<path>\" is a"
        echo "# Hugging Face hub cache. Read by llmsrv.sh before aliases.json's search_paths."
        for d in "${MODELS_DIRS[@]}"; do
            realpath -m "${d/#\~/$HOME}"
        done
        if [ -n "$HF_CACHE" ]; then
            echo "hf:$(realpath -m "${HF_CACHE/#\~/$HOME}")"
        fi
    } > "$new_paths"
    while IFS= read -r p; do
        case "$p" in "#"*) continue ;; esac
        [ -d "${p#hf:}" ] || status "WARNING: ${p#hf:} does not exist (yet)"
    done < "$new_paths"
    if [ ! -e "$SEARCH_PATHS_LOCAL" ]; then
        cp "$new_paths" "$SEARCH_PATHS_LOCAL"
        search_paths_note="written"
    elif cmp -s "$new_paths" "$SEARCH_PATHS_LOCAL"; then
        search_paths_note="unchanged"
    else
        backup="${SEARCH_PATHS_LOCAL}.bak.$(date +%Y%m%d%H%M%S)"
        cp -p "$SEARCH_PATHS_LOCAL" "$backup"
        cp "$new_paths" "$SEARCH_PATHS_LOCAL"
        search_paths_note="replaced (previous version saved as $backup)"
    fi
elif [ -e "$SEARCH_PATHS_LOCAL" ]; then
    search_paths_note="kept existing file (no --models-dir/--hf-cache given)"
fi

# --- Fetch llmsrv.sh itself ---
status "Fetching llmsrv.sh..."
fetch_file tuned/llmsrv.sh "$INSTALL_DIR/llmsrv.sh"
chmod +x "$INSTALL_DIR/llmsrv.sh"

echo ""
status "Installed to ${INSTALL_DIR}"
if [ -f "$INSTALL_DIR/BUILD_INFO.json" ]; then
    status "Release: $(grep -o '"release":"[^"]*"' "$INSTALL_DIR/BUILD_INFO.json" | head -1 | cut -d'"' -f4) (build info: $INSTALL_DIR/BUILD_INFO.json)"
fi
if [ -n "$search_paths_note" ]; then
    status "Model search paths, ${SEARCH_PATHS_LOCAL}: ${search_paths_note}"
    grep -v '^#' "$SEARCH_PATHS_LOCAL" | sed 's/^/    /' >&2 || true
fi
if $IS_DEFAULT_DIR; then
    BIN_DIR="${HOME}/.local/bin"
    mkdir -p "$BIN_DIR"
    ln -sf "$INSTALL_DIR/llmsrv.sh" "$BIN_DIR/llmsrv.sh"
    ln -sf "$INSTALL_DIR/$SERVER" "$BIN_DIR/$SERVER"
    ln -sf "$INSTALL_DIR/$QUANT" "$BIN_DIR/$QUANT"
    status "Symlinked onto ${BIN_DIR} (make sure it's on PATH)"
    echo ""
    echo "Run it:"
    echo "  llmsrv.sh --model <name> start"
else
    echo ""
    echo "This isn't the default location, so llmsrv.sh needs to be told"
    echo "where to find its resources explicitly:"
    echo "  LLMSRV_HOME=${INSTALL_DIR} ${INSTALL_DIR}/llmsrv.sh --model <name> start"
fi
