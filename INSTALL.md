# Installing DeepSeek-V4.1-Flash-1214 on 4× DGX Sparks

This is the step-by-step install guide for rank 0 (the Spark that runs the API). It turns a stock
Ubuntu 24.04 DGX Spark (GB10) into a host that serves
`deepseek-ai/DeepSeek-V4.1-Flash-1214` at TP=4 across four Sparks.

```bash
./scripts/install.sh --check      # report what is missing (changes nothing)
./scripts/install.sh --yes        # prerequisites + config + build
DRY_RUN=1 ./start.sh              # resolve settings without changing anything
./start.sh                        # first start auto-downloads/converts 510 GB weights
```

`scripts/install.sh` is idempotent: it only creates files that do not exist and only rebuilds
binaries that are stale (`REBUILD=1` forces). It never downloads model weights — see step 6.

## 1. Hardware and topology

- Four DGX Spark / GB10 boxes (128 GB unified memory each), Ubuntu 24.04 with the NVIDIA driver
  (580.x), ranks 0–3. Rank 0 is the box you run `./start.sh` on; it reaches ranks 1–3 by
  **passwordless SSH**.
- Two fabrics are supported, both over the ConnectX-7 NICs:
  - **200G RoCE switch** — `./start.sh` (default). `NEXT_DEV0`/`PREV_DEV0` share `rocep1s0f1`,
    `NEXT_DEV1`/`PREV_DEV1` share `roceP2p1s0f1`; all four boxes sit in one `/24` per rail.
  - **Switchless ring** — `./start-switchless.sh`. Rank 0 → 1 → 2 → 3 → 0 cabled directly; port
    `f0` of rank *r* faces port `f1` of rank *r*+1, each cable is its own `/24`, and the devices
    are `rocep1s0f0` (PCI domain 0) and `roceP2p1s0f0` (PCI domain 2) — the example
    [`ds41f-4xgx10-switchless/fleet/homelab.conf`](ds41f-4xgx10-switchless/fleet/homelab.conf).
- Disk (NVMe strongly preferred): **~650 GB free on rank 0** (510 GB checkpoint + rank 0 weight
  file + Engram shards), **~200 GB on ranks 1–3** (~72 GiB rank file + ~50.7 GB Engram shards +
  spill space).

## 2. Operating system prerequisites (every Spark)

| Requirement | Check | If missing |
|---|---|---|
| `kho=off` in `/proc/cmdline` | `grep -o kho=off /proc/cmdline` | without it `ibv_reg_mr` fails. Add it: `echo 'GRUB_CMDLINE_LINUX_DEFAULT="$GRUB_CMDLINE_LINUX_DEFAULT kho=off"' \| sudo tee /etc/default/grub.d/kho-off.cfg`, `sudo update-grub`, reboot |
| CUDA 13.0 toolkit at `/usr/local/cuda-13.0` | `/usr/local/cuda-13.0/bin/nvcc --version` | the engine builds for `sm_121a` (GB10) only and defaults `CMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc`. Install CUDA 13.0 there, or set `CUDA_HOME` to another path and re-run the installer |
| NVIDIA driver / GPU | `nvidia-smi` | install the GB10 driver (580.x on the validated fleet) |
| `libibverbs-dev` (rdma-core) | `dpkg -l libibverbs-dev rdma-core` | `sudo apt-get install -y libibverbs-dev rdma-core` |
| CMake ≥ 3.28 | `cmake --version` | `sudo apt-get install -y cmake` (Ubuntu 24.04 ships 3.28.3) or cmake.org |
| g++ 13.x (C++20) | `g++ --version` | `sudo apt-get install -y build-essential` |
| Rust (cargo ≥ 1.78 for `Cargo.lock` v4) | `cargo --version` | `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \| sh -s -- -y --profile minimal` |
| Python 3.12 (Unicode 15.0) | `python3 -V` | `engine/engram/py/make_hashmap_stdlib.py` reproduces numpy's token map bit for bit and checks the validated sha256; Python 3.12 is what produced it. Ubuntu 24.04's default `python3` is 3.12 |
| `hf` (or `huggingface-cli`) | `hf --version` | the installer pip-installs `huggingface_hub[cli]` + `hf_transfer` into `~/venvs/ds41f-hf` and symlinks `hf` into `~/.local/bin` |
| `ssh`, `rsync`, `curl`, `flock`, `tar`, `sha256sum` | `command -v …` | `sudo apt-get install -y openssh-client rsync curl util-linux tar coreutils` |

**Vision / video side-encoder (enabled by default, `VISION=1`)** needs a Python with CUDA PyTorch,
Pillow, safetensors and PyAV (`av`). Details are in
[`ds41f-4xgx10-switchless/docs/vision.md`](ds41f-4xgx10-switchless/docs/vision.md). The installer
looks for one in `~/venvs/*/bin/python` and `/usr/bin/python3`; if none is found and you pass
`--yes`, it creates `~/venvs/ds41f-vision`:

```bash
python3 -m venv ~/venvs/ds41f-vision
~/venvs/ds41f-vision/bin/pip install torch --index-url https://download.pytorch.org/whl/cu130
~/venvs/ds41f-vision/bin/pip install Pillow safetensors av numpy
# scripts/local.sh:  VISION_PYTHON=/home/<you>/venvs/ds41f-vision/bin/python
```

Serving text only? Set `VISION=0` in `scripts/local.sh` (or pass `--no-vision` to the installer).
The vision encoder also imports the checkpoint's own `inference/vision.py` and
`inference/image_processor.py` from `$CHECKPOINT_DIR/inference/`.

On **all four boxes** raise the GPU clock ceiling to the same value (the ranks synchronize twice
per layer, so the slowest GPU sets the pace):

```bash
sudo nvidia-smi -lgc 0,2200
```

## 3. Build (rank 0 only)

The scripts copy binaries to ranks 1–3, so only rank 0 compiles:

```bash
./scripts/install.sh            # checks prerequisites, then builds what is missing/stale
```

or by hand (the installer runs exactly this):

```bash
cd ds41f-4xgx10-switchless
cmake -S engine -B engine/build && cmake --build engine/build -j4    # C++/CUDA engine, ~55 s on a Spark
cd frontend && cargo build --release -j4                             # Rust dsfront, ~13 s once crates are fetched
```

Use `-j4` (the installer's `BUILD_JOBS=4` default): more jobs need more memory, and an OOM can
hang a GB10. Outputs: `ds41f-4xgx10-switchless/engine/build/server/dsgb10_rank` and
`ds41f-4xgx10-switchless/frontend/target/release/dsfront`.

Optional sanity checks before starting:

```bash
# frontend unit tests + end-to-end against the mock engine (no GPU needed)
cd ds41f-4xgx10-switchless/frontend && cargo test --release
# ring check (needs the fleet configured, step 4): each rank prints `passed`, ~52 s
cd ds41f-4xgx10-switchless && engine/server/ring.sh engine/comm/run4.sh engine/build/comm/ring_test
```

## 4. Configuration

`./scripts/install.sh` creates both files from their examples if they do not exist. They are
gitignored — never commit them.

### `scripts/local.sh` (rank 0 settings; exported env vars override it)

Start from [`scripts/local.sh.example`](scripts/local.sh.example); every default and every knob
is documented in [`scripts/config.sh`](scripts/config.sh). The ones that usually need editing:

| Key | Default | Notes |
|---|---|---|
| `WORKER`, `WORKER2`, `WORKER3` | `spark2`, `spark3`, `spark4` | SSH targets for ranks 1–3; must match `RANK1_SSH`, `RANK2_SSH`, `RANK3_SSH` in the fleet file (checked at start). On a ring, list them in physical ring order |
| `PORT` | `8888` | `8888` is the production endpoint; other ports work as a test instance |
| `API_KEY_FILE` | `none` | keyless LAN default, or path to a `chmod 600` key file to require `Authorization: Bearer` / `x-api-key` |
| `VISION`, `VISION_PYTHON` | `1`, `auto` | see step 2 |
| `DERISKED` | `0` | `0` = `deepseek-ai/DeepSeek-V4.1-Flash-1214`; `1` = `Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8` |
| `OEA` | `off` | strictly lossless by default; `4,12,9` opts into +15–16 % c16 tok/s |
| `AUTO_DOWNLOAD` | `1` | `1` = `./start.sh` runs `scripts/prepare-weights.sh` automatically when weights are missing |

### `~/fleet.conf` (`FLEET_FILE`; fleet topology + per-rank paths)

Copy of [`ds41f-4xgx10-switchless/fleet/homelab.conf`](ds41f-4xgx10-switchless/fleet/homelab.conf).
Format: `KEY=value` lines and `#` comments — no spaces or quotes in values; an unknown or repeated
key is an error. A leading `~/` means each box's own home; `{rank}` expands to the rank. What to change:

1. `RANK<r>_HOSTNAME` — the output of `hostname` on each Spark (the engine finds its rank by it
   when started without `--rank`).
2. `RANK1_SSH`, `RANK2_SSH`, `RANK3_SSH` — how rank 0 reaches ranks 1–3 (IP or `user@host`);
   these must equal `WORKER`, `WORKER2`, `WORKER3` in `scripts/local.sh`.
3. `RANK<r>_NEXT_IP0/1` and `RANK<r>_PREV_IP0/1` — each rank's addresses on the two ConnectX-7
   rails. Rank *r*'s `NEXT_IP<d>` and rank *r*+1's `PREV_IP<d>` must share a `/24`, and rank 0's
   `PREV_IP0` is also the start's TCP handshake address. `NEXT_DEV0/1`, `PREV_DEV0/1`, `GID_INDEX`
   are the same on every box: ring uses `rocep1s0f0` / `roceP2p1s0f0`; a switch uses `rocep1s0f1`
   and `roceP2p1s0f1` for both `NEXT_DEV` and `PREV_DEV`.
4. `RANK<r>_WEIGHTS`, `RANK<r>_HASHMAP`, `RANK<r>_ENGRAM`, `RANK<r>_SPILL` — fast NVMe paths for
   the rank weight file (72.4 GiB), the Engram hash map, the Engram shard directory (50.7 GB) and
   the session spill directory. `RANK<r>_ENGRAM_READ_BATCH` is optional (8 for Samsung PM9C1a).
5. `RING_LOCK` — the ring lock on rank 0 (e.g. `/data/dsgb10/ring.lock`); its parent directory
   must exist. `BIN_DIR`, `LOG_DIR`, `SERVICE_DIR` default to `~/dsgb10/...` on every box.

Then check passwordless SSH from rank 0 to the three workers:

```bash
ssh-copy-id <RANK1_SSH>; ssh-copy-id <RANK2_SSH>; ssh-copy-id <RANK3_SSH>
ssh -o BatchMode=yes <RANK1_SSH> true && echo ok
./scripts/install.sh --check      # re-run: should now report only GPU/CUDA items that are truly absent
```

## 5. Optional: start at boot (systemd user unit)

```bash
./scripts/install.sh --with-systemd
# equivalent manual steps:
#   sed "s|^WorkingDirectory=.*|WorkingDirectory=$PWD|" systemd/ds41f-1214.service \
#     > ~/.config/systemd/user/ds41f-1214.service
sudo loginctl enable-linger "$USER"
systemctl --user daemon-reload
systemctl --user enable --now ds41f-1214.service
```

The unit runs `./start.sh` on login/boot (`AUTO_DOWNLOAD=0` in the unit — prepare the weights
first if you use it). The supervisor it starts is detached; `./status.sh` is the source of truth
for live rank health.

## 6. Weights (first start, ~650 GB on rank 0)

`./start.sh` calls `scripts/prepare-weights.sh` automatically when the converted rank files are
missing (`AUTO_DOWNLOAD=1`, the default):

1. `hf download` of the checkpoint at the pinned revision into `CHECKPOINT_DIR`
   (`deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `8108c1f4`, 510 GB; set `HF_TOKEN` if the repo needs
   auth — the default repo is public).
2. `dsw_convert` cuts one `72.38 GiB` rank file per rank (`rank0..3.dsw`) and `engram_pack`
   produces the `50.7 GB` Engram shard pairs; `dsw_verify` un-tiles every byte against the checkpoint.
3. Files are `rsync`ed over the ConnectX-7 fabric to ranks 1–3, CRC-verified on the GPU with
   `dsw_load --verify-crc`, and recorded in per-rank manifests so later starts skip all of this.
   `FORCE_PREPARE=1` forces a rebuild of the conversion.

To do it up front (service stopped, run from rank 0):

```bash
./scripts/prepare-weights.sh
# optional integrity manifests afterwards:
python3 scripts/weights-integrity.py --generate
```

## 7. Start, verify, stop

```bash
DRY_RUN=1 ./start.sh          # preview resolved settings (fleet, port, engine/frontend args)
./start.sh                    # 200G RoCE switch
./start-switchless.sh         # switchless ConnectX-7 ring (sets FABRIC_MODE=ring)
DERISKED=1 ./start.sh         # serve Blackfrost DERISKED FP8 instead (separate CHECKPOINT_DIR)
./status.sh                   # supervisor status, /health, /metrics summary
./stop.sh                     # graceful stop + archive logs + verify all 4 Sparks clean
./stop.sh --forget            # also clear kept sessions
```

On success the first start prints the OpenAI, Anthropic and metrics URLs and runs a smoke test
(`/health`, `/v1/models`, one OpenAI and one Anthropic completion, `/metrics`). `SKIP_SMOKE=1`
skips it. The engine takes ~60 s to load weights on a cold start.

```bash
# OpenAI
curl -s http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1214","messages":[{"role":"user","content":"Reply with one word: pong"}],"max_tokens":16,"temperature":0}'
# Anthropic / Claude Code
export ANTHROPIC_BASE_URL=http://<spark1-lan-ip>:8888 ANTHROPIC_API_KEY=none ANTHROPIC_MODEL=DeepSeek-V4.1-Flash-1214
```

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `E_KHO … missing kho=off` | boot the Spark with `kho=off` (step 2) |
| `E_CONFIG Fleet mismatch: … RANK1_SSH=…` | make `WORKER*` in `scripts/local.sh` match `RANK*_SSH` in the fleet file |
| `E_CONFIG Fleet file not found` | run `./scripts/install.sh` (writes the fleet file) or set `FLEET_FILE` |
| `comm: … unknown key …` / `not KEY=value` | the fleet parser is strict: fix the named line, no spaces/quotes in values |
| `comm: … cannot read the fleet file` | the engine reads `fleet.conf` beside its binary; start it through `./start.sh` / scripts that install it, or pass `--fleet FILE` |
| `dsw_convert` / engine build fails on `sm_121a` | CUDA 13.0 at `/usr/local/cuda-13.0` is required; `CUDA_HOME` or `-DCMAKE_CUDA_COMPILER` selects another path |
| `python3 … token map sha256 mismatch` | Python 3.12 (Unicode 15.0) must run `make_hashmap_stdlib.py`; put a 3.12 interpreter first on `PATH` |
| `not starting: MemAvailable under 100 GiB` | another model or a large page cache is resident; the start evicts model files itself — stop other GPU work and retry |
| Vision requests return 503 | the vision side-encoder is down or `VISION=0`: check `~/dsgb10/service/logs/vision.log`, and `./scripts/install.sh --check` for a CUDA-PyTorch Python |
| GPU OOM/hang during build | use `BUILD_JOBS=4` (or lower); more jobs can OOM a GB10 |

More detail: [`README.md`](README.md) (configuration table, performance), [`CHANGELOG.md`](CHANGELOG.md),
[`ds41f-4xgx10-switchless/docs/operations.md`](ds41f-4xgx10-switchless/docs/operations.md) (production
operations, metrics), [`ds41f-4xgx10-switchless/docs/ring.md`](ds41f-4xgx10-switchless/docs/ring.md)
(ring cabling and GIDs).
