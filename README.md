# Inkling 2 Mini — Single DGX Spark Recipe

A strictly **lossless**, production-ready [SGLang](https://github.com/sgl-project/sglang) + [DFlash 2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) recipe for serving Thinking Machines' [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B total / 3.4B active, looped MoE, multimodal, 1M context) on a **single NVIDIA DGX Spark (GB10, SM 12.1)**.

Built on top of the [official SGLang cookbook cell](https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini) and Inco AI's [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) block-diffusion drafter, this recipe adds minimal, read-only bind-mounted GB10 patches, draft-only W4A16 NVFP4 quantization, SGLang's sliding draft KV ring, verified DFlash runtime flags, and Cortex-X925 core pinning — pushing single-stream coding decode to **99.1 tok/s** (**+40% to +56% faster** than the stock cookbook baseline across mixed and coding workloads) and expanding the lossless BF16 KV pool to **1.24M full-attention tokens**, while keeping target verification **100% mathematically lossless** (native NVFP4/BF16 target weights, full 3× loop passes, full BF16 KV cache, native BF16/FP32 target unembed).

---

## Benchmarks (Single NVIDIA DGX Spark, GB10)

All runs verified on `thinkingmachines/Inkling-2-Mini` (`ed40e7da`) + `incoai/Inkling-2-Mini-DFlash2` (`4f9088ea`) with `tests/api_test.py` (**8/8 pass**: models, math chat, separated reasoning, reasoning effort scaling, single & parallel tool calls, streaming tool calls, vision).

### Mixed prompts (`tests/bench_quick.py` — 5 code + prose prompts × 2 runs)

| Config | `t0/none` (greedy) | `t1/low` (agent default) | `c=4` agg |
|---|---:|---:|---:|
| SGLang, no speculation | 39.0 tok/s | 39.0 tok/s | 62.0 tok/s |
| SGLang Cookbook DSpark b8 (stock baseline) | 46.6 tok/s | 46.2 tok/s | 87.0 tok/s |
| Previous recipe: DSpark b4 + W4A16 NVFP4 draft + SM121 MoE | 57.4 tok/s (`47–72`) | 61.2 tok/s (`46–75`) | 101.4 tok/s |
| DFlash2 b8, BF16 draft + SM121 MoE | 66.0 tok/s (`50–96`) | 63.6 tok/s (`49–104`) | 108.4 tok/s |
| **This recipe (DFlash2 b8 + W4A16 NVFP4 draft + KV ring + SM121 MoE)** | **70.0 tok/s** (`52–108`) | **69.2–76.8 tok/s** (`50–108`) | **105.8 tok/s** |
| **Gain vs. stock cookbook baseline** | **+50.2%** | **+49.8%–66.2%** | **+21.6%** |

### Coding, Concurrency & Long Context (`tests/bench.py`)

| Workload | Stock Baseline (DSpark b8) | Previous Recipe (DSpark b4) | **This Recipe (DFlash2 b8)** | Gain vs. Stock |
|---|---:|---:|---:|---:|
| Single-stream coding, `reasoning_effort=low` (2048 tok) | 71.0 tok/s | 74.6 tok/s | **99.1 tok/s** (peak `106.5`, TTFT `0.21s`) | **+39.6%** |
| Single-stream coding, `reasoning_effort=high` (2048 tok) | ~58.0 tok/s | 69.7 tok/s | **80.0 tok/s** (`73.3–85.1`, TTFT `0.21s`) | **+37.9%** |
| `c=2` coding aggregate / per-request | 73.0 / 37.0 | 85.9 / 48.5 | **124.5 / 71.1 tok/s** (TTFT `0.24s`) | **+70.5% / +92.2%** |
| `c=4` coding aggregate / per-request | 107.0 / 29.0 | 141.3 / 36.9 | **152.7 / 44.9 tok/s** (TTFT `0.26s`) | **+42.7% / +54.8%** |
| `c=8` coding aggregate / per-request | 168.0 / 26.0 | 182.3 / 26.6 | **213.1 / 33.9 tok/s** (TTFT `0.42s`) | **+26.8% / +30.4%** |
| Long context **17.7K** prefill / warm TTFT / cold & warm decode | — / `0.20s` / `67` | `3,420` / `0.16s` / `69.5` | **3,416 tok/s (`5.18s`) / `0.18s` / `90.9` cold, `67.5` warm** | **+35.7% cold decode** |
| Long context **70.7K** prefill / warm TTFT / cold & warm decode | — / `0.30s` / `61.5` | `3,040` / `0.27s` / `61.5` | **2,958 tok/s (`23.91s`) / `0.28s` / `78.3` cold, `62.7` warm** | **+27.3% cold decode** |

*Note on warm prefix-cached decode: SGLang's DFlash2 sliding KV ring (`SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1`) floors each request's draft window at its prefix-cache hit (`min_pos`), so a 100% prefix-cached follow-up refills its draft window from the newly generated tokens (`62.7–67.5 tok/s`, matching/beating DSpark) while cold turns populate the ring immediately (`78.3–90.9 tok/s`).*

---

## Quickstart

### Prerequisites
- NVIDIA DGX Spark (GB10 / SM 12.1, 128 GB unified memory)
- Docker + NVIDIA Container Toolkit (`docker compose` v2)
- ~21 GB free disk space for `thinkingmachines/Inkling-2-Mini` (~19 GB) and `incoai/Inkling-2-Mini-DFlash2` (~1 GB) weights in `~/.cache/huggingface`

### 1. Clone and configure
```bash
git clone https://github.com/rnijhara/inkling-2-mini-dgx-spark.git
cd inkling-2-mini-dgx-spark
cp .env.example .env
```

Edit `.env` to pick your bind address (`127.0.0.1` by default, or your Tailscale IP for private access across your own machines) and memory profile (`0.75` for dedicated 1M context, or `0.45` if sharing the Spark with other workloads).

### 2. Start the server
```bash
docker compose up -d
docker logs -f inkling2-mini-sglang
```

First launch downloads `thinkingmachines/Inkling-2-Mini` (~19 GB) and `incoai/Inkling-2-Mini-DFlash2` (~1 GB) if not already cached in `~/.cache/huggingface`, compiles FlashInfer CuTe-DSL kernels into `~/.cache/flashinfer`, and captures CUDA graphs (~6 minutes). Subsequent restarts reuse the cached kernels.

### 3. Verify health, correctness, and speed
```bash
curl -sf http://127.0.0.1:8000/health && echo " OK"
curl -sf http://127.0.0.1:8000/v1/models

# API smoke test (chat, reasoning split, tool calls, streaming, vision)
python3 -I tests/api_test.py

# Quick decode benchmark (greedy, agent default, c=4)
python3 -I tests/bench_quick.py

# Full coding / concurrency / long-context suite
python3 -I tests/bench.py single
python3 -I tests/bench.py conc 1,2,4,8
python3 -I tests/bench.py long 16000,64000
```

Set `INKLING_BASE_URL=http://<HOST>:<PORT>` (or pass the URL as a positional argument) if you bound `HOST` to a Tailscale or LAN IP.

---

## Memory & Context Profiles

Inkling 2 Mini's hybrid sliding-window attention (`swa_full_tokens_ratio=0.1`) combined with DFlash2's fixed sliding-window draft KV ring (`SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1`, **`2.16 GB` fixed** across 49 request slots instead of a full-length draft KV cache) expands the lossless BF16 target KV pool by **+21% over DSpark**:

| Profile | `MEM_FRACTION` | `CONTEXT_LENGTH` | Allocated Target KV Pool (full / SWA) | Draft KV Ring | Free Host RAM | Best For |
|---|---:|---:|---|---:|---:|---|
| **Dedicated 1M (default)** | `0.75` | `1048576` | **1,239,296 / 123,904** (~56.7 GB) | `2.16 GB` | ~18–20 GiB | Dedicated server; keeps 4–6+ concurrent agent threads hot in Radix prefix cache |
| **Shared box** | `0.45` | `262144` | **531,712 / 53,120** (~24.4 GB) | `2.16 GB` | ~55 GiB | Co-hosting alongside image/video or other GPU containers |

With the `1M` server profile, we recommend capping coding agents (like OpenCode) at **`524288` (512K)** so auto-compaction stays responsive while the 1.24M Radix pool absorbs multiple concurrent sessions without evicting prefixes.

---

## What Changed (and Why It's 100% Lossless)

Nine minimal files in `patches/` are read-only bind-mounted over the pinned `lmsysorg/sglang:inkling-2-mini@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de` image (`patches/inkling2_mtp.py` is also kept in the repo if you want the DSpark block-4 fallback):

| Patch / Setting | Upstream SGLang Target | What It Does | Measured Win |
|---|---|---|---|
| `patches/inkling2_model.py`, `inkling2_config.py`, `spec_aux_hidden_state.py`, `dflash.py`, `dflash_worker_v2.py` | Inkling2 + DFlash2 integration | Integrates [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (5-layer parallel block-diffusion drafter + candidate path selector) into the pinned SGLang image based on Inco AI's `sglang_inkling_dflash2.py`. | **+15–33% decode** over tuned DSpark (`99.1 tok/s` coding `c=1`) |
| `patches/dflash.py` + `dflash_worker_v2.py` (`SGLANG_INKLING2_NVFP4_DRAFT=1`) | `srt/models/dflash.py` & `dflash_worker_v2.py` | Pre-quantizes the **DFlash2 draft proposer only** (64-aligned `lm_head[:200064]` with 6 tail slots masked to `-inf`, `fc`, `kv_proj_only`, and all 5 draft layers' `qkv_proj`/`o_proj`/`gate_up_proj`/`down_proj`/`kernel_projection`) to W4A16 NVFP4 via FlashInfer `mm_bf16_fp4(..., backend="cute-dsl")` for decode (`M <= 256`, BF16 fallback for prefill). Target verification stays 100% native -> **mathematically lossless**. | **~4 ms/step** (`66.0 -> 70.0` `t0/none`, `63.6 -> 69.2–76.8` `t1/low`) |
| `patches/inkling2_grouped_sm120.py` | `kernels/ops/gemm/inkling2_grouped_sm120.py` | Changes NVFP4 grouped GEMM `tile_k` from `128 -> 256` for `tokens <= 128`. On GB10's 48 SMs, `256` raises bandwidth `224 -> 240.6 GB/s` (+8–12.6% across `tokens=1..128`, bit-exact). | **~1.65 ms/step** (`c=1`), **~4–6 ms/step** (`c=2..8`) |
| `patches/inkling2_route.py` | `kernels/ops/moe/inkling2_route.py` | Adds `route_metadata_sm120`, stripping dead SM100 schedule/barrier work for small routed batches (`<= 512` IDs). | **~0.62 ms/step** |
| `patches/inkling2_moe_kernel.py` + `inkling2_moe.py` | `kernels/ops/moe/inkling2_moe.py` & `srt/models/inkling_common/inkling2_moe.py` | Stores `routed_partial` output directly in `out_dtype` (BF16, `BLOCK=256`), eliminating an extra FP32 -> BF16 cast pass (bit-exact). | **~0.35 ms/step** |
| Draft KV ring + Safe DFlash runtime flags + Cortex-X925 pinning | `docker-compose.yml` | Enables `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1` (shrinks draft KV from `~17 GB -> 2.16 GB`, expanding target KV pool `+21%` to `1.24M` tokens), enables 6 safe lossless DFlash flags (`AUX_GRAPH`, `COMMIT_METADATA`, `DRAFT_L2_PREFETCH`, `BATCHED_SMALL_COPY`, `SMALL_FIELD_COPY_VECTORIZED`, `HEADROOM_PAGES=8`), pins container to GB10's 10 Cortex-X925 cores (`cpuset: "5-9,15-19"`), and caches FlashInfer kernels on host. | **+21% KV pool** (`1.02M -> 1.24M`), **~49.9 ms/step** |

### Tested & Explicitly Rejected
Every optimization was measured on GB10; these regressed or gave no net win and were deliberately left out:

| Candidate | Measured Result on DGX Spark | Why Rejected |
|---|---|---|
| DFlash2 Block 6 (`--speculative-num-draft-tokens 6`) | Dropped `70.9/71.9 -> 64.5/63.7 tok/s` | DFlash2's 2-tap dynamic convs & selector are trained for block 8; cutting to 6 lost more acceptance length than step-time saved |
| `SGLANG_RAGGED_VERIFY_MODE=cap-accept` (on DFlash2 without SPS table) | `cap len` stayed at `8.00`; `70.4 -> 69.9 tok/s` | No truncation without a GB10 SPS table; added slight planner overhead |
| `SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1` (bundle) | `c=4` agg dropped `87.0 -> 62.3 tok/s` (**-25%**) | Side-stream metadata forks hurt concurrency on GB10 |
| `SGLANG_RAGGED_VERIFY_MODE=compact` (on DSpark) | Dropped to `30.8 / 29.7 tok/s` (`68.5 ms/step`) | Severe regression on GB10 |
| `SGLANG_DSPARK_USE_GREEDY_DRAFT=1` | `t1/low` dropped `59.2 -> 54.7 tok/s` | Lowered acceptance under sampled `temp=1.0` |
| DSpark Block 3 & Block 5 | `t1/low`: `55.1` (b3) and `55.8` (b5) vs `59.2–61.2` (b4) | Both trailed Block 4 on DSpark (and all trailed DFlash2 Block 8) |
| `--speculative-dspark-lm-head-dtype fp8` | Rejected at startup (`requires gfx95`) | Replaced by W4A16 NVFP4 draft (also faster: `1.10 ms` vs `2.03 ms`) |
| `sm12x_bf16_gemv` `_BN=16` & split `_project_sources` | Slower than stock at `M=4` | Kept defaults |

---

## Practical Notes & Client Setup

### Sampling & Reasoning Defaults (Important)
- **Keep native `temperature=1.0` and default to `reasoning_effort=medium`.** Like other reasoning models, overriding temperature down to `0.0–0.2` under `high` reasoning can cause verbatim `<think>` repetition loops or obsessive constraint checking that exhaust `max_tokens`. On `medium` at native `temp=1.0`, Inkling finishes fast and handles 4–6 concurrent OpenCode agents cleanly on one Spark.
- **Model card safety caveat:** Keep destructive tool permissions (e.g., `bash` in real repos) on ask/confirm mode.

### OpenCode / T3 Code
A ready-to-use config template is in [`examples/opencode.json`](examples/opencode.json). Copy it to `~/.config/opencode/opencode.json` and update `baseURL` to your Spark's Tailscale or local address.

### Optional `systemd` User Service
See [`systemd/inkling2-mini.service.example`](systemd/inkling2-mini.service.example) for a boot-persistent `systemctl --user` unit (with an optional Tailscale IP wait check).

### Why SGLang (and How Spark Compares to Apple Silicon)
- **SGLang vs. vLLM:** Chosen based on `thefullctx`'s DGX Spark comparison showing SGLang prefilling ~2× faster on long prompts with ~40 GiB lower memory footprint.
- **DGX Spark vs. MacBook Pro M5 Max (128 GB):** Testing the identical unmodified native `thinkingmachines/Inkling-2-Mini` checkpoint on an M5 Max with `oMLX v0.8.2` + DSpark showed this tuned DGX Spark beating M5 Max across the board (**1.3×–2.6× faster decode**, **4.6×–5.0× faster long-context prefill** at 17.7K–70.7K) thanks to Blackwell's native NVFP4 Tensor Cores, CUDA graphs across 48 looped layers, and consistent sampled DSpark acceptance.

---

## Citations & Credits

This recipe builds directly on the work of the following teams and authors:

- **Thinking Machines Lab** — [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) model weights, looped MoE architecture, and bundled DSpark speculative decoder.
- **Inco AI** — [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (Apache-2.0) block-diffusion draft model and `sglang_inkling_dflash2.py` SGLang compatibility patch.
- **Mia's AI Lab** — [`Inkling-2-Mini-DGX-Spark-TensorFold`](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) (Apache-2.0) and **tonyd2wild** ([`Inkling-2-Mini-NVFP4-DGX-Spark`](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark)) for demonstrating DFlash2's DGX Spark decode gains that motivated porting DFlash2 + W4A16 NVFP4 drafting into this SGLang recipe.
- **SGLang (LMSYS)** — [Official Inkling-2-Mini DGX Spark Cookbook](https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini) and the [`lmsysorg/sglang:inkling-2-mini`](https://hub.docker.com/r/lmsysorg/sglang) container image (Apache-2.0). All files in `patches/` are minimal modifications of upstream SGLang files; see [`NOTICE`](NOTICE) for exact upstream paths and per-file change summaries.
- **FlashInfer** — [`flashinfer-ai/flashinfer`](https://github.com/flashinfer-ai/flashinfer) (Apache-2.0) for the CuTe-DSL W4A16 NVFP4 kernels (`fp4_quantize`, `prepare_bf16_fp4_weights`, `mm_bf16_fp4`) powering the draft proposer patch.
- **thefullctx** — DGX Spark SGLang vs. vLLM head-to-head prefill and memory benchmarks that motivated selecting SGLang for long-context coding agents.
- **OpenAI Triton** — [`triton-lang/triton`](https://github.com/triton-lang/triton) (MIT) used by SGLang's SM120 MoE routing and combine kernels.

---

## License

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Model weights remain governed by Thinking Machines Lab's license on Hugging Face.
