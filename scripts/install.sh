#!/usr/bin/env bash
# Prepare the rank-0 DGX Spark to serve DeepSeek-V4.1-Flash-1214 across four Sparks:
# verify/install the host prerequisites, write scripts/local.sh and the fleet file, build the
# C++/CUDA engine (dsgb10_rank) and the Rust frontend (dsfront), and optionally install the
# systemd user unit. Weights (510 GB checkpoint + per-rank files) are NOT downloaded here:
# ./start.sh runs scripts/prepare-weights.sh automatically on first start (AUTO_DOWNLOAD=1).
#
# Usage:
#   ./scripts/install.sh [options]
#
# Options:
#   --dry-run          Print what would be done without changing anything (same as DRY_RUN=1)
#   --check            Only verify prerequisites and configuration; change nothing (exit 1 on gaps)
#   --yes, -y          Assume yes for apt-get, rustup, and Python venv installs
#   --no-system        Do not run apt-get
#   --no-vision        Skip the vision side-encoder Python check (VISION=0 serving)
#   --with-systemd     Install ~/.config/systemd/user/ds41f-1214.service for this checkout
#   --skip-build       Do not build the engine / dsfront
#   --skip-config      Do not create scripts/local.sh or the fleet file
#   -h, --help         Show this help
#
# Environment (see scripts/config.sh): FLEET_FILE, CHECKPOINT_DIR, DERISKED, VISION,
# VISION_PYTHON, REBUILD, BUILD_JOBS (default 4 — more jobs can OOM and hang a GB10).
#
# After this script: edit ~/fleet.conf (RANK*_HOSTNAME, RANK*_SSH, RANK*_*_IP*), then ./start.sh
set -euo pipefail
case "${1:-}" in
  help|-h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
esac

# shellcheck source=scripts/common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

OPT_YES=0 OPT_SYSTEM=1 OPT_VISION=1 OPT_SYSTEMD=0 OPT_BUILD=1 OPT_CONFIG=1 OPT_CHECK=0
while (($#)); do
  case "$1" in
    --dry-run) export DRY_RUN=1 ;;
    --check) OPT_CHECK=1 ;;
    --yes|-y) OPT_YES=1 ;;
    --no-system) OPT_SYSTEM=0 ;;
    --no-vision) OPT_VISION=0 ;;
    --with-systemd) OPT_SYSTEMD=1 ;;
    --skip-build) OPT_BUILD=0 ;;
    --skip-config) OPT_CONFIG=0 ;;
    *) fail E_USAGE "Unknown argument '$1' (see --help)" ;;
  esac
  shift
done
load_config
[[ "$OPT_CHECK" == 1 ]] && DRY_RUN=1

export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$HOME/venvs/ds41f-hf/bin:$PATH"
BUILD_JOBS="${BUILD_JOBS:-4}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
ENGINE_DIR="$ROOT_DIR/ds41f-4xgx10-switchless"
ENG_BIN="$ENGINE_DIR/engine/build/server/dsgb10_rank"
FRONT_BIN="$ENGINE_DIR/frontend/target/release/dsfront"

PROBLEMS=()
APT_PKGS=()
export DEBIAN_FRONTEND=noninteractive

have() { command -v "$1" >/dev/null 2>&1; }
# ver_ge HAVE NEED: true when version HAVE >= NEED (sort -V)
ver_ge() { [[ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" == "$2" ]]; }

section() { printf '\n=== %s ===\n' "$*"; }
problem() { PROBLEMS+=("$*"); warn INSTALL "$*"; }
ok() { printf '  ok   %s\n' "$*"; }
miss() { printf '  MISS %s\n' "$*"; }

need_bin() {  # cmd pkg label
  local cmd="$1" pkg="$2" label="${3:-$1}"
  if have "$cmd"; then
    ok "$label"
    return 0
  fi
  miss "$label (missing '$cmd')"
  [[ -z "$pkg" ]] || APT_PKGS+=("$pkg")
  return 1
}

nearest_dir() {  # nearest existing parent directory of $1
  local d="$1"
  while [[ ! -d "$d" && "$d" != / ]]; do d=$(dirname "$d"); done
  printf '%s\n' "$d"
}

find_vision_python() {  # prints a python with CUDA torch + PIL + safetensors (and av if possible)
  if [[ "$VISION_PYTHON" != auto ]]; then
    [[ -x "$VISION_PYTHON" ]] || return 1
    "$VISION_PYTHON" -c "import torch, PIL, safetensors; assert torch.cuda.is_available()" >/dev/null 2>&1 || return 1
    printf '%s\n' "$VISION_PYTHON"
    return 0
  fi
  local py best="" fallback=""
  for py in "$HOME"/venvs/*/bin/python /usr/bin/python3 "$HOME"/exlr8-venv/bin/python "$HOME"/ablit-venv/bin/python; do
    [[ -x "$py" ]] || continue
    if "$py" -c "import av, torch, PIL, safetensors; assert torch.cuda.is_available()" >/dev/null 2>&1; then
      printf '%s\n' "$py"
      return 0
    fi
    if [[ -z "$fallback" ]] && "$py" -c "import torch, PIL, safetensors; assert torch.cuda.is_available()" >/dev/null 2>&1; then
      fallback="$py"
    fi
  done
  [[ -n "$fallback" ]] || return 1
  best="$fallback"
  printf '%s\n' "$best"
}

check_prereqs() {
  section "Checking build and runtime prerequisites"

  # --- Build toolchain -------------------------------------------------------------------------------------------
  if have cmake; then
    local cv; cv=$(cmake --version | head -1 | awk '{print $3}')
    if ver_ge "$cv" 3.28; then ok "cmake $cv (>= 3.28)"; else miss "cmake $cv too old (need >= 3.28; engine/CMakeLists.txt)"; APT_PKGS+=("cmake"); fi
  else
    miss "cmake >= 3.28"; APT_PKGS+=("cmake")
  fi

  if have g++; then
    local gv; gv=$(g++ -dumpfullversion -dumpversion 2>/dev/null | head -1)
    if ver_ge "$gv" 13; then ok "g++ $gv (C++20)"; else ok "g++ $gv (repo validated on g++ 13.3; older compilers may fail on C++20)"; fi
  else
    miss "g++ 13.x"; APT_PKGS+=("build-essential")
  fi

  local nvcc=""
  [[ -x "$CUDA_HOME/bin/nvcc" ]] && nvcc="$CUDA_HOME/bin/nvcc"
  [[ -z "$nvcc" ]] && nvcc=$(command -v nvcc || true)
  if [[ -n "$nvcc" ]]; then
    ok "nvcc $("$nvcc" --version | awk '/release/ {print $6}' | tr -d ',') ($nvcc)"
  else
    miss "CUDA 13.0 toolkit ($CUDA_HOME/bin/nvcc not executable; engine targets GB10 sm_121a)"
    problem "CUDA 13.0 toolkit is required to build the engine (install CUDA 13.0 or set CUDA_HOME / -DCMAKE_CUDA_COMPILER)"
  fi

  if [[ -f /usr/include/infiniband/verbs.h ]] || pkg-config --exists libibverbs 2>/dev/null || ldconfig -p 2>/dev/null | grep -q libibverbs; then
    ok "libibverbs headers"
  else
    miss "libibverbs-dev (rdma-core); the engine links ibverbs"
    APT_PKGS+=("libibverbs-dev" "rdma-core")
  fi

  if have cargo && have rustc; then
    local rv; rv=$(cargo --version | awk '{print $2}')
    if ver_ge "$rv" 1.78; then ok "cargo $rv (frontend/ Cargo.lock v4)"; else miss "cargo $rv too old for frontend/ Cargo.lock v4 (need >= 1.78)"; fi
  else
    miss "Rust toolchain (cargo/rustc) for frontend/ dsfront"
  fi

  # --- Runtime utilities -----------------------------------------------------------------------------------------
  need_bin ssh openssh-client "ssh" || true
  need_bin rsync rsync "rsync" || true
  need_bin curl curl "curl" || true
  need_bin flock util-linux "flock" || true
  need_bin sha256sum coreutils "sha256sum" || true
  need_bin tar tar "tar" || true
  need_bin python3 python3 "python3" || true

  # make_hashmap_stdlib.py reproduces numpy's token map bit for bit and checks the validated sha256; the
  # Unicode database differs across Python versions, so the docs pin Python 3.12 (Unicode 15.0).
  if have python3; then
    local uni; uni=$(python3 -c 'import unicodedata; print(unicodedata.unidata_version)' 2>/dev/null || echo "?")
    if [[ "$uni" == 15.0 ]]; then
      ok "python3 $(python3 -V 2>&1 | awk '{print $2}') (Unicode 15.0 — make_hashmap_stdlib.py expects it)"
    else
      miss "python3 has Unicode $uni; make_hashmap_stdlib.py was validated with Python 3.12 / Unicode 15.0 (Ubuntu 24.04 default)"
      problem "use Python 3.12 (python3.12) as python3, or run scripts/prepare-weights.sh with a 3.12 interpreter on PATH"
    fi
  fi

  if have hf || have huggingface-cli; then
    ok "Hugging Face CLI ($(command -v hf || command -v huggingface-cli))"
  else
    miss "hf / huggingface-cli (downloads the 510 GB checkpoint)"
  fi

  # --- GPU / kernel prerequisites --------------------------------------------------------------------------------
  if have nvidia-smi; then
    local gpu; gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
    ok "GPU: ${gpu:-unknown} ($(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || echo '?') driver)"
    if [[ -n "$gpu" && "$gpu" != *GB10* && "$gpu" != *Spark* ]]; then
      problem "GPU '$gpu' is not a GB10 / DGX Spark; the engine is compiled for sm_121a only"
    fi
  else
    miss "nvidia-smi (NVIDIA driver / DGX Spark GPU)"
    problem "nvidia-smi not found: this must run on a DGX Spark (GB10) with the NVIDIA driver installed"
  fi

  if grep -q 'kho=off' /proc/cmdline 2>/dev/null; then
    ok "kernel booted with kho=off"
  else
    miss "kho=off in /proc/cmdline (required on every Spark: without it ibv_reg_mr fails)"
    problem "add kho=off to the kernel command line (see INSTALL.md, step 2)"
  fi

  # --- Four-Spark fleet checks -----------------------------------------------------------------------------------
  if [[ -f "$FLEET_FILE" ]]; then
    ok "fleet file: $FLEET_FILE"
    local r host
    for r in 1 2 3; do
      local v="WORKER$([ "$r" = 1 ] || echo "$r")"
      host="${!v}"
      if ssh -n -o BatchMode=yes -o ConnectTimeout=5 "$host" true 2>/dev/null; then
        ok "passwordless ssh to rank $r ($host)"
      else
        miss "passwordless ssh to rank $r ($host) — see WORKER/WORKER2/WORKER3 in scripts/local.sh and ssh-copy-id"
      fi
    done
  else
    miss "fleet file not found: $FLEET_FILE (scripts/install.sh writes one from fleet/homelab.conf)"
  fi

  # --- Disk space ------------------------------------------------------------------------------------------------
  if [[ "$DERISKED" == 0 ]]; then rank0_need=650; else rank0_need=400; fi
  local ckpt_dir avail
  ckpt_dir=$(nearest_dir "$CHECKPOINT_DIR")
  avail=$(df -B1G --output=avail "$ckpt_dir" 2>/dev/null | tail -1 | tr -d ' ' || true)
  if [[ -n "$avail" ]]; then
    if (( avail >= rank0_need )); then
      ok "disk free under $(dirname "$CHECKPOINT_DIR"): ${avail} GB (rank 0 wants ~${rank0_need} GB: checkpoint + rank 0 files)"
    else
      warn INSTALL "only ${avail} GB free under $(dirname "$CHECKPOINT_DIR"); rank 0 wants ~${rank0_need} GB (510 GB checkpoint + ~90 GB rank 0 files)"
    fi
  fi

  # --- Vision side-encoder Python --------------------------------------------------------------------------------
  if [[ "$VISION" == 1 && "$OPT_VISION" == 1 ]]; then
    local vpy
    if vpy=$(find_vision_python); then
      if "$vpy" -c "import av" >/dev/null 2>&1; then
        ok "vision python: $vpy (torch CUDA + PIL + safetensors + av)"
      else
        warn INSTALL "vision python $vpy has no PyAV ('av'): images work, video needs 'pip install av'"
      fi
    else
      miss "vision python with CUDA PyTorch, Pillow, safetensors, PyAV (set VISION=0 to serve text only)"
    fi
  else
    log "vision side-encoder check skipped (VISION=$VISION)"
  fi
}

install_system_deps() {
  ((${#APT_PKGS[@]})) || return 0
  mapfile -t APT_PKGS < <(printf '%s\n' "${APT_PKGS[@]}" | awk 'NF && !seen[$0]++')
  section "System packages: ${APT_PKGS[*]}"
  if [[ "$OPT_SYSTEM" != 1 ]]; then
    log "--no-system: install manually: sudo apt-get install -y ${APT_PKGS[*]}"
    return 0
  fi
  if [[ "$DRY_RUN" == 1 ]]; then
    log "would run: sudo apt-get update && sudo apt-get install -y ${APT_PKGS[*]}"
    return 0
  fi
  if ! have apt-get; then
    problem "apt-get not found; install manually: ${APT_PKGS[*]}"
    return 0
  fi
  if [[ "$OPT_YES" != 1 && ! -t 0 ]]; then
    problem "missing packages: ${APT_PKGS[*]} — rerun with --yes (or install them manually), then re-run install.sh"
    return 0
  fi
  local sudo_cmd=()
  [[ "${EUID:-$(id -u)}" == 0 ]] || sudo_cmd=(sudo)
  log "apt-get update ..."
  "${sudo_cmd[@]}" apt-get update || warn INSTALL "apt-get update failed (offline?)"
  if ! "${sudo_cmd[@]}" apt-get install -y "${APT_PKGS[@]}"; then
    problem "apt-get install failed for: ${APT_PKGS[*]}"
  else
    log "Installed: ${APT_PKGS[*]}"
  fi
  # cmake from an older distro may still be too old for 3.28: say so clearly
  if have cmake; then
    local cv; cv=$(cmake --version | head -1 | awk '{print $3}')
    ver_ge "$cv" 3.28 || problem "apt's cmake is $cv (< 3.28): install CMake 3.28+ (Ubuntu 24.04 ships 3.28.3; or https://cmake.org/download/)"
  fi
}

ensure_rust() {
  have cargo && return 0
  section "Rust toolchain"
  if [[ "$DRY_RUN" == 1 ]]; then
    log "would install Rust via rustup (cargo/rustc for frontend/)"
    return 0
  fi
  if [[ "$OPT_YES" != 1 && ! -t 0 ]]; then
    problem "cargo not found: install Rust (rustup) or rerun with --yes"
    return 0
  fi
  if ! have curl; then
    problem "cannot install Rust without curl: https://rustup.rs"
    return 0
  fi
  log "Installing Rust via rustup (minimal profile) ..."
  if curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal; then
    export PATH="$HOME/.cargo/bin:$PATH"
    ok "cargo $(cargo --version | awk '{print $2}')"
  else
    problem "rustup install failed; install Rust from https://rustup.rs and re-run"
  fi
}

ensure_hf_cli() {
  if have hf || have huggingface-cli; then return 0; fi
  section "Hugging Face CLI"
  local venv="$HOME/venvs/ds41f-hf"
  if [[ "$DRY_RUN" == 1 ]]; then
    log "would create $venv and pip install huggingface_hub hf_transfer, symlinking hf into ~/.local/bin"
    return 0
  fi
  if ! have python3; then
    problem "python3 missing; cannot install the Hugging Face CLI (needed by scripts/prepare-weights.sh)"
    return 0
  fi
  if [[ "$OPT_YES" != 1 && ! -t 0 ]]; then
    problem "hf CLI missing: rerun with --yes, or: python3 -m venv $venv && $venv/bin/pip install huggingface_hub hf_transfer && ln -sf $venv/bin/hf ~/.local/bin/hf"
    return 0
  fi
  mkdir -p "$HOME/venvs" "$HOME/.local/bin"
  if [[ ! -x "$venv/bin/python" ]]; then
    python3 -m venv "$venv" || { problem "python3 -m venv failed (install python3-venv)"; return 0; }
  fi
  if "$venv/bin/pip" install -q --upgrade pip && "$venv/bin/pip" install -q huggingface_hub hf_transfer; then
    local b
    for b in hf huggingface-cli; do
      [[ -x "$venv/bin/$b" ]] && ln -sf "$venv/bin/$b" "$HOME/.local/bin/$b"
    done
    export PATH="$HOME/.local/bin:$venv/bin:$PATH"
    ok "hf -> $(command -v hf || echo "$venv/bin/hf")"
  else
    problem "pip install huggingface_hub failed; install it manually (see INSTALL.md)"
  fi
}

ensure_vision_python() {
  [[ "$VISION" == 1 && "$OPT_VISION" == 1 ]] || return 0
  if find_vision_python >/dev/null 2>&1; then return 0; fi
  section "Vision side-encoder Python (torch + Pillow + safetensors + PyAV)"
  local venv="$HOME/venvs/ds41f-vision"
  local py="$venv/bin/python"
  local manual="python3 -m venv $venv && $venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu130 && $venv/bin/pip install Pillow safetensors av numpy"
  if [[ "$DRY_RUN" == 1 ]]; then
    log "would create $venv with CUDA PyTorch, Pillow, safetensors, av (or set VISION=0 / VISION_PYTHON=/path)"
    return 0
  fi
  if [[ "$OPT_YES" != 1 || ! -t 0 ]]; then
    problem "no Python with CUDA PyTorch + Pillow + safetensors + PyAV found (needed for VISION=1). Install with:
    $manual
  then set VISION_PYTHON=$py in scripts/local.sh — or set VISION=0 to serve text only"
    return 0
  fi
  mkdir -p "$HOME/venvs"
  python3 -m venv "$venv" || { problem "python3 -m venv failed (install python3-venv)"; return 0; }
  if "$venv/bin/pip" install -q --upgrade pip \
    && "$venv/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cu130 \
    && "$venv/bin/pip" install -q Pillow safetensors av numpy \
    && "$py" -c "import av, torch, PIL, safetensors; assert torch.cuda.is_available()"; then
    ok "vision python: $py"
  else
    problem "vision venv setup failed; install manually:
    $manual"
  fi
}

setup_config() {
  [[ "$OPT_CONFIG" == 1 ]] || { log "--skip-config: leaving scripts/local.sh and $FLEET_FILE alone"; return 0; }
  section "Configuration"
  local example="$ROOT_DIR/scripts/local.sh.example" local_sh="$ROOT_DIR/scripts/local.sh"
  if [[ -f "$local_sh" ]]; then
    log "scripts/local.sh already exists — left untouched"
  elif [[ "$DRY_RUN" == 1 ]]; then
    log "would write scripts/local.sh from scripts/local.sh.example"
  else
    cp "$example" "$local_sh"
    log "Wrote scripts/local.sh from scripts/local.sh.example"
  fi

  local fleet="${FLEET_FILE/#\~/$HOME}"
  if [[ -f "$fleet" ]]; then
    log "fleet file already exists — left untouched: $fleet"
  elif [[ "$DRY_RUN" == 1 ]]; then
    log "would write $fleet from ds41f-4xgx10-switchless/fleet/homelab.conf"
  else
    mkdir -p "$(dirname "$fleet")"
    cp "$ENGINE_DIR/fleet/homelab.conf" "$fleet"
    log "Wrote $fleet from ds41f-4xgx10-switchless/fleet/homelab.conf — EDIT it for your four Sparks"
  fi

  # Parse RING_LOCK from the fleet file, if present, and make sure its directory exists.
  if [[ -f "$fleet" && "$DRY_RUN" != 1 ]]; then
    local lock; lock=$(awk -F= '$1=="RING_LOCK" {print $2; exit}' "$fleet")
    if [[ -n "$lock" ]]; then
      lock="${lock/#\~/$HOME}"
      mkdir -p "$(dirname "$lock")" 2>/dev/null || warn INSTALL "cannot create $(dirname "$lock") for RING_LOCK=$lock (create it with sudo, or point RING_LOCK at a writable directory)"
    fi
  fi
}

engine_needs_build() {
  if [[ "$REBUILD" == 1 || ! -x "$ENG_BIN" ]]; then return 0; fi
  [[ -n "$(find "$ENGINE_DIR/engine" -maxdepth 3 -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.h' -o -name 'CMakeLists.txt' \) -newer "$ENG_BIN" -print -quit 2>/dev/null)" ]]
}

front_needs_build() {
  if [[ "$REBUILD" == 1 || ! -x "$FRONT_BIN" ]]; then return 0; fi
  [[ -n "$(find "$ENGINE_DIR/frontend/src" "$ENGINE_DIR/frontend/Cargo.toml" -type f -newer "$FRONT_BIN" -print -quit 2>/dev/null)" ]]
}

cmake_ok() { have cmake && ver_ge "$(cmake --version | head -1 | awk '{print $3}')" 3.28; }
verbs_ok() { [[ -f /usr/include/infiniband/verbs.h ]] || pkg-config --exists libibverbs 2>/dev/null || ls /usr/include/infiniband/verbs.h >/dev/null 2>&1; }

build_all() {
  [[ "$OPT_BUILD" == 1 ]] || { log "--skip-build: not building"; return 0; }
  section "Building engine (C++20/CUDA, sm_121a) and frontend (Rust dsfront)"
  local eng_need=0 front_need=0
  if engine_needs_build; then eng_need=1; fi
  if front_needs_build; then front_need=1; fi
  [[ "$DRY_RUN" != 1 ]] || warn INSTALL "DRY_RUN: build readiness is checked but nothing is compiled"

  if [[ "$eng_need" == 1 ]]; then
    local eng_blocker=""
    if ! { [[ -x "$CUDA_HOME/bin/nvcc" ]] || have nvcc || [[ -n "${CMAKE_CUDA_COMPILER:-}" ]]; }; then
      eng_blocker="nvcc (CUDA 13.0)"
    elif ! cmake_ok; then
      eng_blocker="cmake >= 3.28"
    elif ! have g++; then
      eng_blocker="g++ (C++20)"
    elif ! verbs_ok; then
      eng_blocker="libibverbs-dev"
    fi
    if [[ -n "$eng_blocker" ]]; then
      problem "cannot build engine: missing $eng_blocker (see INSTALL.md)"
    elif [[ "$DRY_RUN" == 1 ]]; then
      log "would run: cmake -S engine -B engine/build && cmake --build engine/build -j$BUILD_JOBS  (in $ENGINE_DIR)"
    else
      log "Building $ENG_BIN (-j$BUILD_JOBS; more jobs can OOM a GB10) ..."
      (
        cd "$ENGINE_DIR"
        extra=()
        if [[ ! -x "$CUDA_HOME/bin/nvcc" ]] && [[ -n "${CMAKE_CUDA_COMPILER:-}" ]]; then extra=(-DCMAKE_CUDA_COMPILER="$CMAKE_CUDA_COMPILER"); fi
        cmake -S engine -B engine/build "${extra[@]}" && cmake --build engine/build -j"$BUILD_JOBS"
      ) || problem "engine build failed (see output above)"
      [[ -x "$ENG_BIN" ]] && log "Built $ENG_BIN" || problem "engine binary missing after build: $ENG_BIN"
    fi
  else
    log "engine binary is up to date: $ENG_BIN"
  fi

  if [[ "$front_need" == 1 ]]; then
    if ! have cargo; then
      problem "cannot build frontend: cargo (Rust) not found"
    elif [[ "$DRY_RUN" == 1 ]]; then
      log "would run: cargo build --release -j$BUILD_JOBS  (in $ENGINE_DIR/frontend)"
    else
      log "Building $FRONT_BIN (-j$BUILD_JOBS) ..."
      (cd "$ENGINE_DIR/frontend" && cargo build --release -j"$BUILD_JOBS") || problem "frontend build failed (see output above)"
      [[ -x "$FRONT_BIN" ]] && log "Built $FRONT_BIN" || problem "frontend binary missing after build: $FRONT_BIN"
    fi
  else
    log "frontend binary is up to date: $FRONT_BIN"
  fi
}

install_systemd() {
  [[ "$OPT_SYSTEMD" == 1 ]] || return 0
  section "systemd user unit"
  local unit="$HOME/.config/systemd/user/ds41f-1214.service"
  if [[ "$DRY_RUN" == 1 ]]; then
    log "would install $unit with WorkingDirectory=$ROOT_DIR"
    return 0
  fi
  mkdir -p "$(dirname "$unit")"
  local esc; esc=$(printf '%s\n' "$ROOT_DIR" | sed 's/[&|\\]/\\&/g')
  sed "s|^WorkingDirectory=.*|WorkingDirectory=$esc|" "$ROOT_DIR/systemd/ds41f-1214.service" > "$unit"
  log "Installed $unit (WorkingDirectory=$ROOT_DIR)"
  if have systemctl && systemctl --user show-environment >/dev/null 2>&1; then
    systemctl --user daemon-reload || true
    log "systemd user bus available: run 'systemctl --user enable --now ds41f-1214.service' (and 'sudo loginctl enable-linger $USER' for boot start)"
  else
    log "systemd user bus not reachable here; on the Spark run: systemctl --user daemon-reload && systemctl --user enable --now ds41f-1214.service"
  fi
}

print_next_steps() {
  local fleet="${FLEET_FILE/#\~/$HOME}"
  cat <<EOF

=== Next steps ===
  1. Edit scripts/local.sh         (WORKER, WORKER2, WORKER3, PORT, API_KEY_FILE, OEA, VISION...)
     Edit $fleet
       RANK<r>_HOSTNAME  = \`hostname\` on each Spark; RANK<r>_SSH = how rank 0 reaches ranks 1-3.
       RANK<r>_NEXT_IP<d>/PREV_IP<d> = per-rank addresses on the two ConnectX-7 rails.
         ring (./start-switchless.sh): each cable is its own /24; rank r NEXT_IP<d> pairs with rank r+1 PREV_IP<d>.
         switch (./start.sh): NEXT_DEV0/PREV_DEV0 = rocep1s0f1, NEXT_DEV1/PREV_DEV1 = roceP2p1s0f1,
         all four boxes in one /24 per rail.
       RANK<r>_SPILL / RANK<r>_WEIGHTS / RANK<r>_ENGRAM = fast NVMe paths; RING_LOCK's directory must exist.
  2. Passwordless SSH from this Spark (rank 0) to ranks 1-3:  ssh-copy-id <RANK1_SSH> (and rank 2, 3)
  3. Uniform GPU clock ceiling on all four Sparks:            sudo nvidia-smi -lgc 0,2200
  4. Boot every Spark with kho=off in /proc/cmdline (see INSTALL.md step 2); check: grep -o kho=off /proc/cmdline
  5. Preview, start, monitor, stop:
       DRY_RUN=1 ./start.sh        # resolves settings without changing anything
       ./start.sh                  # switch fabric; first run auto-downloads/converts 510 GB weights (AUTO_DOWNLOAD=1)
       ./start-switchless.sh       # direct ConnectX-7 ring instead of a switch
       ./status.sh ; ./stop.sh     # health/metrics ; graceful stop (./stop.sh --forget clears kept sessions)
  API: http://<spark1-lan-ip>:8888/v1/chat/completions (OpenAI), /v1/messages (Anthropic), /metrics
EOF
}

# --- Run -----------------------------------------------------------------------------------------------------------
log "Installing DeepSeek-V4.1-Flash-1214 for 4x DGX Sparks from $ROOT_DIR"
[[ "$DRY_RUN" != 1 ]] || log "DRY_RUN — nothing will be changed."

check_prereqs

if [[ "$OPT_CHECK" == 1 ]]; then
  section "Summary"
  if ((${#PROBLEMS[@]})); then
    printf '  %d problem(s):\n' "${#PROBLEMS[@]}"
    printf '    - %s\n' "${PROBLEMS[@]}"
    exit 1
  fi
  if ((${#PROBLEMS[@]} == 0)) && ((${#APT_PKGS[@]})); then
    printf '  missing apt packages: %s\n' "${APT_PKGS[*]}"
    exit 1
  fi
  log "All prerequisite checks passed."
  exit 0
fi

install_system_deps
ensure_rust
ensure_hf_cli
ensure_vision_python
setup_config
build_all
install_systemd

section "Summary"
missing_after=()
cmake_ok || missing_after+=("cmake >= 3.28")
have g++ || missing_after+=("g++")
[[ -x "$CUDA_HOME/bin/nvcc" ]] || have nvcc || missing_after+=("CUDA 13.0 nvcc")
verbs_ok || missing_after+=("libibverbs-dev")
have cargo || missing_after+=("cargo")
have hf || have huggingface-cli || missing_after+=("hf CLI")
have nvidia-smi || missing_after+=("nvidia-smi / driver")

if [[ "$DRY_RUN" == 1 ]]; then
  log "DRY_RUN complete — re-run without --dry-run to apply."
  print_next_steps
  exit 0
fi

if [[ "$OPT_BUILD" == 1 ]]; then
  [[ -x "$ENG_BIN" || "$DRY_RUN" == 1 ]] || missing_after+=("engine binary $ENG_BIN")
  [[ -x "$FRONT_BIN" || "$DRY_RUN" == 1 ]] || missing_after+=("frontend binary $FRONT_BIN")
fi

if ((${#missing_after[@]} || ${#PROBLEMS[@]})); then
  if ((${#missing_after[@]})); then
    warn INSTALL "prerequisites still missing:"
    printf '    - %s\n' "${missing_after[@]}" >&2
  fi
  if ((${#PROBLEMS[@]})); then
    warn INSTALL "problems:"
    printf '    - %s\n' "${PROBLEMS[@]}" >&2
  fi
  warn INSTALL "installation incomplete: fix the items above (see INSTALL.md) and re-run ./scripts/install.sh"
  print_next_steps
  exit 1
fi
log "Install complete."
print_next_steps
