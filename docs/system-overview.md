# MTPLX system overview

A full system overview of the codebase as currently implemented on
`claude/system-overview-docs-rW5rB`. Every component below is anchored to the
file that owns it. Versions referenced: `mtplx 0.1.0rc3` / display
`0.1.0-preview.3` (`mtplx/version.py`).

## 1. What MTPLX is

MTPLX is a native-MTP speculative-decoding runtime for MLX on Apple Silicon,
plus an OpenAI/Anthropic-compatible serving surface, plus a CLI and onboarding
flow. The package is published as `mtplx` (`pyproject.toml:6-8`) with a single
console entry point `mtplx = "mtplx.cli:main"` (`pyproject.toml:60-62`). The
runtime depends on `mlx` / `mlx-lm` 0.31.x, `fastapi`, `uvicorn`, `pydantic`,
`safetensors`, `huggingface-hub`, `numpy`, and `rich` (`pyproject.toml:14-23`).

The top-level package lazy-imports the runtime so `import mtplx` does not pull
MLX (`mtplx/__init__.py:12-18`).

## 2. Layered architecture (as implemented)

```
+---------------------------------------------------------------+
|  CLI / onboarding (cli.py, commands/public.py, ui/)           |
+---------------------------------------------------------------+
|  OpenAI/Anthropic server (server/openai.py)                   |
|  EngineSessionManager (engine_session.py)                     |
|  SessionBank (session_bank.py)                                |
+---------------------------------------------------------------+
|  Generation loops (generation.py)                             |
|    generate_ar / generate_mtp1 / generate_mtpk / generate_mtpa|
|  Speculative math (sampling.py, speculative.py)               |
|  Adaptive depth (adaptive.py), reranker (proposal_reranker.py)|
|  Correctors (correctors/)                                     |
+---------------------------------------------------------------+
|  Runtime + MTP injection (runtime.py, mtp_patch.py,           |
|  deepseek/glm/mimo/nemotron_h_mtp_patch.py)                   |
|  Backends (backends/, backends/registry.py)                   |
|  Cache contracts (cache_state.py)                             |
+---------------------------------------------------------------+
|  Verify hot path (graphbank.py, gdn_capture.py, verify_qmv.py)|
|  Custom kernels (kernels/, native_extensions/verify_mlp/)     |
|  Draft LM head (draft_lm_head.py), MLP routing (native_mlp.py)|
+---------------------------------------------------------------+
|  Profiles (profiles.py), HF loader (hf_loader.py),            |
|  Artifacts/inspection (artifacts.py), Diagnostics             |
|  (diagnostics.py), Thermal/ThermalForge (thermal.py,          |
|  thermal_sidecar.py)                                          |
+---------------------------------------------------------------+
```

## 3. Runtime entry: `MTPLXRuntime` and `load`

`mtplx.runtime.load` (`runtime.py:149-201`) is the canonical entry point:

1. Calls `mlx_lm.utils.load(str(path))` to load the target.
2. Reads `config.json` via `artifacts.load_config`.
3. Resolves the family-appropriate MTP injector based on
   `is_nemotron_h_mtp_config` / `is_mimo_mtp_config` /
   `is_glm_mtp_config` / `is_deepseek_mtp_config`, falling back to
   `inject_mtp_support` for Qwen3-Next (`runtime.py:163-181`).
4. Validates with `validate_mtp_support` (`mtp_patch.py:663-677`).
5. Configures split-SDPA attention (`attention_split.configure_split_full_attention`)
   and the native-MLP routing context (`native_mlp.configure_native_mlp`)
   (`runtime.py:182-186`).
6. Optionally installs a saved MTP LoRA adapter
   (`mtp_adapters.install_saved_mtp_lora_adapter`) (`runtime.py:187-192`).
7. Returns `MTPLXRuntime(model, tokenizer, model_path, mtp_enabled, contract,
   mtp_adapter_path, mtp_adapter_metadata)` (`runtime.py:15-23`).

`MTPLXRuntime` exposes:

- `forward_ar` — target-only forward, optionally returning a hidden variant
  (`runtime.py:25-44`).
- `forward_ar_capture` — forward with the GDN-capture wrapper used by the
  verify hot path (`runtime.py:46-61`, defers to
  `gdn_capture.forward_with_gdn_capture`).
- `draft_mtp` — draft-time MTP forward through `model.mtp_forward` with
  optional `mtp_depth` override via `mtp_adapter_depth` context manager
  (`runtime.py:63-90`).
- `update_mtp_cache` — committed-history MTP cache updater
  (`runtime.py:92-125`).
- `make_cache` / `make_mtp_cache` — produce the trunk and MTP caches and
  configure owner-copy and tail-owner cache wrappers
  (`runtime.py:127-146`, `cache_state.configure_*`).

## 4. MTP injection (Qwen3-Next path)

`mtp_patch.inject_mtp_support` (`mtp_patch.py:306-660`) attaches Qwen native
MTP heads to a loaded `mlx_lm.models.qwen3_5` model.

- Reads MTP layer count from `text_config` (`mtp_num_hidden_layers` /
  `num_nextn_predict_layers`) (`mtp_patch.py:69-76`).
- Resolves the MTP weight source: `mtp.safetensors` sidecar, `mtp/weights.safetensors`,
  `model-mtp.safetensors`, or scans `model*.safetensors` shards for
  `mtp.*` / `language_model.mtp.*` keys (`artifacts.py:86-96`,
  `mtp_patch.py:248-303`).
- Detects pre-quantized vs BF16 MTP via the key set (`EXPECTED_*MTP_KEYS` in
  `constants.py`) and updates the `MTPContract` accordingly
  (`mtp_patch.py:175-204`).
- Builds `_MTPModule` with `pre_fc_norm_hidden`, `pre_fc_norm_embedding`, `fc`
  (Linear `2H -> H`, no bias), one `DecoderLayer` per MTP layer at
  `fa_idx = full_attention_interval - 1`, and a final `RMSNorm`
  (`mtp_patch.py:362-377`).
- Applies optional MTP-only quantization (`mtp_quant_bits`,
  `mtp_quant_group_size`, `mtp_quant_mode`, policies `all` /
  `cyankiwi`) (`mtp_patch.py:83-113`).
- Patches the `text_model.__class__` to a subclass that returns
  `(logits, hidden)` when `return_hidden=True`, exposes
  `mtp_forward` / `mtp_update_cache` / `make_mtp_cache`, and adds a
  `_mtp_full_attention_layer` that supports an optional paged-MTP fast path
  (`MTPLX_VLLM_METAL_PAGED_MTP_ATTN`) for single-token MTP draft / update
  (`mtp_patch.py:386-657`).
- Supports a `_mixed_hidden` system with aliases (`fc`, `pre_norm`,
  `post_norm`, `embedding`, `prev`) and a `mix:left:right:alpha` syntax for
  experimental hidden repair (`mtp_patch.py:420-454`).

The DeepSeek family follows the same pattern in `deepseek_mtp_patch.py`,
covering `deepseek_v3` / `deepseek_v32` / `glm_moe_dsa` model types
(`deepseek_mtp_patch.py:14-76`). Equivalent injectors live in
`glm_mtp_patch.py`, `mimo_mtp_patch.py`, and `nemotron_h_mtp_patch.py`. Only
the Qwen3-Next path is wired all the way to runtime contracts in v0.1.

## 5. Speculative-sampling math

`mtplx.sampling` is the correctness oracle (`sampling.py`):

- `SamplerConfig(temperature=0.6, top_p=0.95, top_k=20)` is the default
  (`sampling.py:14-19`) — same as the recorded benchmark sampler.
- `softmax` and `apply_top_p_top_k` enforce the local `mlx_lm` order: top-p
  *then* top-k (`sampling.py:63-117`). This is the order the
  draft and target distributions must share.
- `acceptance_probability(target_p, draft_q, token) = min(1, p/q)`
  (`sampling.py:143-148`).
- `residual_distribution = max(target_p - draft_q, 0) / sum`
  (`sampling.py:151-183`).
- `verify_one_token` implements one-token Leviathan/Chen acceptance with
  residual correction (`sampling.py:202-213`).
- `speculative_output_marginal` is a small-distribution oracle that integrates
  the marginal over every draft token; verifying that this returns `target_p`
  is the proof of correctness for the implementation (`sampling.py:216-235`).
- `SparseDistribution` keeps top-K probabilities as `(token_ids, probs)`
  pairs — the format used along the draft path to avoid dense vocab arrays
  (`sampling.py:21-57`).

`mtplx.speculative` re-exports these primitives so the runtime API is
backend-agnostic (`speculative.py:1-21`).

## 6. Generation loops

`mtplx.generation` (4,212 lines) hosts every loop:

- `generate_ar` (`generation.py:1379-1543`) — single-token AR reference loop.
- `generate_mtp1` (`generation.py:1545-2115`) — depth-1 MTP loop used for
  exactness gates.
- `generate_mtpk` (`generation.py:2117-3968`) — fixed-depth K speculative
  loop, the production hot path.
- `generate_mtpa` (`generation.py:3969-…`) — adaptive-depth loop driven by
  `AdaptiveDepthPolicy` / `ExpectedValueDepthPolicy` (`adaptive.py`).

The MTPK loop is the system's heart. Each cycle:

1. **Restore or prefill prompt state** via `restore_or_prefill_prompt_state`
   (`generation.py:774-898`) — uses the `SessionBank` if a verified prefix
   matches; otherwise prefills from cold.
2. **Draft K tokens** sequentially through the MTP head with optional
   `device-d2` fused two-step draft core (`generation.py:1124-1195`,
   `_make_device_d2_draft_core`), draft sampling via
   `_sample_draft_from_logits` and `_env_scaled_draft_sampler`
   (`generation.py:980-1015`).
3. **Verify** all K tokens in one batched forward through the target trunk,
   with one of:
   - `batched` — direct forward.
   - `capture_commit` — one capture forward followed by a commit recompute.
   - `graphbank` / `graphbank_capture_commit` — `mx.compile`-compiled
     verify shape from `SpecDecodeGraphBank`
     (`graphbank.py:37-220`), keyed by
     `(kind, length, cache_container_signature)` so each unique verify shape
     compiles once.
4. **Acceptance** uses `compute_acceptance_probability` on `(p, q)` in
   fp32 — the README's "fp32 p/q ratio" hygiene rule. Per-position random
   draws use `mx.random.split` so depth>1 is independently keyed.
5. **Residual correction** emits a clean replacement on rejection.
6. **Bonus token** falls out for free when all K accept.
7. **Commit / rollback** — `cache_state.rollback_after_verify` rolls the
   trunk cache to the committed prefix; `_rollback_mtp_cache` mirrors the MTP
   side.

The MTPK loop also tracks: `accepted_by_depth`, `drafted_by_depth`,
`accept_probability_sum_by_depth`, `verify_calls`, `bonus_tokens`,
`correction_tokens`, draft/verify time breakdowns, GraphBank stats, online
hidden-corrector deltas, correction-cache hits/stores, adapter-ensemble
counters, and per-token streaming events. Many fast-path knobs are env-gated
(`MTPLX_LAZY_VERIFY_LOGITS`, `MTPLX_BATCH_TARGET_ARRAYS`,
`MTPLX_LAZY_MTP_HISTORY_APPEND`, `MTPLX_DROP_EVENTS`,
`MTPLX_SKIP_VERIFY_SNAPSHOT`) — the `performance-cold` profile sets all five
(`profiles.py:27-33`).

`GenerationOutput` is the canonical return value (tokens + decoded text +
`GenerationStats`) (`generation.py:728-746`).

## 7. Verify hot path: GraphBank, GDN capture, kernels

### GraphBank

`SpecDecodeGraphBank` (`graphbank.py:37-220`) is a cache of compiled verify
graphs. `mx.compile` is used to compile a closure per
`(kind, length, cache_container_signature)`; the closure is reused across
verify cycles. Fallback paths include `python_cache_offsets`,
`length_outside_graphbank`, and `compile_error:*`. Cache offset promotion to
tensor offsets is handled by `promote_kv_cache_offsets`. `TensorOffsetKVCache`
(`graphbank.py:305-…`) lets the bank own its own cache containers when
needed.

### GDN capture

`gdn_capture.py` is the linear-attention (Gated Delta-Net) machinery. The
production verify backend is `linear-gdn-from-conv-tape` plus its
`-replay` companion (`gdn_capture.py:502-664`). The kernel records an
*innovation tape* of `(token, gate, state-delta)` tuples during draft, then
replays them deterministically on rollback when a draft is rejected. Other
backends ship for diagnostics: `linear-gdn`, `linear-gdn-from-conv`,
`linear-gdn-from-conv-stream`, `linear-gdn-from-conv-inline-g`,
`linear-gdn-final`, plus the `-len5` variants and the stock fall-through
(`gdn_capture.py:_make_*_kernel`, `cli.py:43-58`). `resolve_gdn_capture_backend`
maps user-facing names to internal capture identifiers
(`gdn_capture.py:898-957`).

### verify_qmv

`verify_qmv.py` is the standalone small-M qmv probe (`M=3` affine int4
kernel) that predates the MLX-fork qmv tuning. It still ships as a primitive
for diagnostic regressions. Eligibility checks gate to
`QuantizedLinear`, `bits=4`, `group_size in {32, 64, 128}`, `mode=affine`,
and shapes where `K` is a multiple of 512 and `N` is a multiple of 8
(`verify_qmv.py:19-54`).

### Custom Metal kernels (`mtplx/kernels/`)

- `verify_mlp_fused.gate_up_swiglu_qmv4_activation*` — fused gate/up + SwiGLU
  for `M<=6`, affine int4, group sizes 32/64/128
  (`kernels/verify_mlp_fused.py:18-73`).
- `verify_mlp_fused.small_m_qmm4_matmul` — fused small-M qmm4 multiplier.
- `fused_norm.fused_add_rmsnorm` and `fused_gdn_norm_gate` — fused residual +
  RMSNorm and GDN norm-gate.
- `native_gdn_tail.native_gdn_norm_gate_out_qmv8` — the fused GDN tail.
- `lm_head_topk.py` and `logits_topk.py` — top-K projections for the draft
  head and the verify-time logits.
- `sdpa_2pass.py` and `sdpa_2pass_paged.py` — two-pass SDPA primitives,
  including the paged variant gated by `MTPLX_VLLM_METAL_PAGED_*` env flags.
- `copy_leaf.py` — array-leaf detach helper used by `cache_state`.

### Optional native extension

`native_extensions/verify_mlp/` is an out-of-tree CMake/pybind11 extension
(`setup.py`, `bindings.cpp`, `gate_up/{cpp,h,metal}`, `gdn_tail/{cpp,h,metal}`)
that exposes `gate_up_swiglu_qmv4_rowwise` and
`gate_up_swiglu_down_qmv4_rowwise`. It is loaded by `native_mlp.py` only when
`MTPLX_NATIVE_MLP_ROWWISE` (or an equivalent `MTPLX_MLP_CALL_VARIANT` value)
is set (`native_mlp.py:35-95`).

### Draft-only LM head

`draft_lm_head.py` implements the requantized, smaller LM head used by the
draft path. `_make_requantized_head` dequantizes the existing target LM-head
into BF16 and re-quantizes at the spec'd bits/group-size/mode
(`draft_lm_head.py:51-110`). The default speed profile asks for
`bits=4, group_size=64, mode=affine` (`profiles.py:179-180`).

## 8. Caches and committed-history contract

`cache_state.py` (2,157 lines) is the cache hygiene layer:

- `CacheSnapshot(states, meta_states)` is the snapshot type used for rollback
  (`cache_state.py:20-23`).
- `TailOwnedKVCache` owner-copies the freshly produced tail K/V before
  insertion so the persistent cache does not chain MLX lazy lineage across
  cycles (`cache_state.py:36-100`).
- `configure_owned_recurrent_state_cache`,
  `configure_tail_owned_attention_kv_cache`, and
  `configure_mtp_attention_kv_cache` are the runtime hooks called from
  `MTPLXRuntime.make_cache` / `make_mtp_cache` (`runtime.py:127-146`).
- `rollback_after_verify`, `snapshot_untrimmable_cache`,
  `detach_array_leaf`, `detach_cache_state`, and
  `detach_recurrent_cache_state` implement the snapshot / rollback / detach
  primitives the MTPK loop relies on.
- `SUPPORTED_DETACH_MODES = {"eval_only", "contiguous_eval",
  "selected_slice_contiguous_eval", "metal_copy_leaf"}`
  (`cache_state.py:12-17`).

## 9. Profiles and runtime contract

`profiles.py` defines four profiles plus aliases (`profiles.py:208-223`):

| Name | Internal id | Notes |
|---|---|---|
| `stable` (alias `safe`) | `long_response_exact_staged` | exact paged + staged commit env |
| `performance-cold` (alias `default`, `native-mtp-60`) | `native_mtp_60_cold` | speed lane; requires the MLX-MTPLX fork |
| `exact` | `exact` | QA-only |
| `max-diagnostic` (alias `max`) | `max_diagnostic` | speed lane + ThermalForge fans |

Each profile carries:

- An env dict (`apply_profile_env` / `restore_profile_env` /
  `profile_env_status`).
- A `SamplerDefaults` (defaults to `temp 0.6, top_p 0.95, top_k 20`,
  matching the README claim).
- An optional `DraftLMHeadRequirement` (`bits=4, group_size=64,
  mode="affine"` for `performance-cold`).
- `required_mlx_fork_commit` / `required_mlx_fork_fragment` for the speed
  lane (`2377a99f` / `mlx-mtplx-0.31.2-qmm`) (`profiles.py:23-24`,
  `profiles.py:177-178`).
- `fan_control_allowed` and `clock_anchor_allowed` flags — only
  `max-diagnostic` opts in to either.
- `product_claim_eligible` — true only for `stable` and
  `performance-cold`.

The default model id is `Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed`,
served as `mtplx-qwen36-27b-optimized-speed` (`profiles.py:20-22`).

## 10. Compatibility registry and four-tier verdict

`backends/registry.py` owns the support matrix. Architecture ids:
`qwen3-next-mtp`, `deepseek-v3-mtp`, `glm-moe-dsa-mtp`, `glm4-moe-mtp`,
`glm4-moe-lite-mtp`, `mimo-mtp`, `nemotron-h-mtp`
(`backends/registry.py:14-22`).

Tiers (`backends/registry.py:24-28`):

- `verified`
- `family-compatible-unverified`
- `architecture-compatible-but-unverified`
- `incompatible-architecture`
- `no-MTP`

`compatibility_for_inspection(inspection)`
(`backends/registry.py:753-1069`) reads `mtplx_runtime.json` (the runtime
contract sidecar; `RUNTIME_CONTRACT_FILE`), checks architecture markers
(`mtp_num_hidden_layers` / `num_nextn_predict_layers`), and runs
family-specific gates (`_passes_appended_layer_gate`,
`_passes_mimo_layer_gate`, `_passes_nemotron_h_gate`,
`_passes_family_runtime_gate`). `require_verified_or_raise` raises one of
`ModelCompatibilityError` / `UnverifiedArchitectureError` /
`IncompatibleArchitectureError` / `NoMTPError` with deterministic exit codes
(2/3/4) for clean shell scripting (`backends/registry.py:30-49`).

## 11. Backends

Backends live in `mtplx/backends/`. Each implements the `MTPBackend` ABC
(`backends/__init__.py:31-59`) with `load`, `verify`, `propose`,
`recommended_profile`, and `health`. In v0.1, `verify` and `propose` are
NotImplementedError stubs because the speculative sampler is shared through
`generation.py` — backends just own loading and the contract surface.

- `Qwen3NextMTPBackend` — only fully wired backend; recommends `stable` from
  `recommended_profile` but the runtime defaults to `performance-cold`
  (`backends/qwen3_next.py`).
- `DeepSeekMTPBackend`, `GLMMTPBackend`, `MimoMTPBackend`,
  `NemotronHMTPBackend` — facades that load through the corresponding
  `*_mtp_patch.py` injector and stay contract-gated until verified weights
  pass the same gates as Qwen.

## 12. Serving stack

### FastAPI app

`server/openai.py` is the production server (5,214 lines). `create_app(state)`
(`server/openai.py:3787-3795`) constructs a FastAPI app with a CORS middleware
and an API-key + rate-limit middleware
(`server/openai.py:3805-3830`). Endpoints:

- `GET /` — embedded chat UI (`_chat_ui_html`).
- `HEAD /`, `GET /v1`, `GET /v1/` — landing payload describing the OpenAI
  base URL and Open WebUI hookup.
- `GET /health` — full status incl. profile, mtp-enabled, depth, context
  window, fast-path env, MLX-fork status (`server/openai.py:3880-…`).
- `GET /metrics` — last-N request metrics.
- `GET /admin/sessions`, `POST /admin/sessions/{session_id}/clear`,
  `POST /admin/cache/clear` — administrative endpoints.
- `GET /v1/models` — fixed model list.
- `POST /v1/chat/completions` — primary OpenAI surface, supports
  `tools` / `tool_choice` / streaming SSE / streamed `delta.tool_calls` /
  `generation_mode: "ar"|"mtp"` per-request.
- `POST /v1/messages` — Anthropic-compatible translator
  (`_anthropic_to_chat_request`, `_anthropic_stream_from_openai_sse`).
- `POST /v1/completions` — OpenAI completions endpoint.

### ServerState

`ServerState` (`server/openai.py:434-552`) constructs the runtime, draft
LM-head, draft sampler, template hash, context window resolver, an
`EngineSessionManager`, a single-thread `ThreadPoolExecutor` for generation
serialization (`max_workers=1`), and a startup warmup routine. Locking uses a
global `state.lock` plus a `foreground_lock` so background OpenWebUI tasks
(short title generations, embed reranks, etc.) can be detected and routed to
a non-blocking lane via `is_background_request`
(`engine_session.py:97-127`).

### EngineSession and SessionBank

`EngineSession` (`engine_session.py:129-253`) tracks per-chat committed
tokens, in-flight state, recorded boundaries, and idle TTL. It records 512-
token interval boundaries by default (`_record_interval_boundaries`,
`every=512`, `engine_session.py:221-225`).

`SessionBank` (`session_bank.py:110-410`) is an exact prefix table keyed by
the token tuple. Each `SessionBankEntry` stores a `CacheSnapshot`, the last
`logits` and `hidden`, optional MTP history snapshot, draft-head identity,
template hash, policy fingerprint, and a `snapshot_epoch` tied to the commit
boundary (`session_bank.py:68-95`). `prefill_target_with_session_bank`
(`session_bank.py:451-…`) is what the generation loop actually calls — it
either returns a warm restore or prefills cold and stores the entry.
Eviction is bytes/entries/idle-TTL bounded with explicit reasons
(`CacheMissReason`, `_evict_if_needed`).

### Tool calls

The server normalizes OpenAI-style tool specs (`_normalize_tool_specs`),
validates `tool_choice` (`_validate_tool_choice`), parses generated tool calls
out of Qwen JSON / XML markup (`_parse_generated_tool_calls`,
`_parse_json_tool_call`, `_parse_xml_tool_call`), and emits structured
`message.tool_calls` plus streamed `delta.tool_calls`. Malformed generated
markup returns an explicit protocol error rather than leaking to the client
(per CHANGELOG v0.1.0-preview.2).

## 13. CLI surface

`mtplx.cli` (2,885 lines) exposes the public subcommands listed in
`PUBLIC_COMMANDS` (`cli.py:63-73`) and an advanced set in
`ADVANCED_COMMANDS` (`cli.py:75-98`). Public verbs include `start`, `help`,
`setup`, `quickstart`, `connect`, `ask`, `status`, `inspect`, `models`. Each
public subcommand defers to `mtplx.commands.public` (`cli.py:506-625`),
which in turn lazy-imports the heavy runtime modules so `mtplx --help`,
`doctor`, `inspect`, `init`, `setup` all run on a fresh venv with no MLX
installed.

`start` is the onboarding entry: model picker -> mode picker (Medium / Max /
Stable) -> surface picker (web / cli) (`cli.py:1550-1619`).

## 14. Onboarding and UI

`mtplx/ui/` hosts:

- `onboarding.py` (1,486 lines) — the three-screen interactive flow plus the
  "same as last time?" prompt. State persists at `~/.mtplx/quickstart.json`
  (`ui/onboarding.py:31`). Local-folder model scanning has explicit timeouts
  (`LOCAL_SCAN_TIMEOUT_S=3.0`, `LOCAL_SCAN_CLASSIFY_TIMEOUT_S=4.0`,
  `ui/onboarding.py:47-48`).
- `download_progress.py` — single-line rich-rendered HF download bar with HF
  hub tqdm suppression.
- `chat_printer.py` — terminal chat rendering.
- `panels.py`, `banner.py`, `progress.py` — supporting rich widgets.

## 15. HuggingFace loader and model cache

`hf_loader.py` owns model installation:

- `cached_model_path(repo_id, cache_dir=...)` and `model_cache_dir()`
  (`hf_loader.py:84-104`) — default cache root, overridable via
  `MTPLX_MODEL_DIR`.
- `pull_model` (`hf_loader.py:302-412`) — verified download with checksum
  expectations and progress callbacks.
- `cached_model_is_complete(path)` — checks index manifests and per-shard
  presence (`hf_loader.py:105-160`).
- `validate_mtplx_model_files` — quick cache validity check used by `doctor`.
- `_query_repo_total_bytes`, `_suppress_hf_hub_progress` — HF-API plumbing.

## 16. Diagnostics, doctor, and observability

`diagnostics.py` is MLX-free on purpose so `mtplx doctor` works on a fresh
machine. It defines `SUPPORT_MATRIX`, the macOS / Python version gates,
memory thresholds (`MIN_RECOMMENDED_MEMORY_BYTES = 48 GiB`,
`diagnostics.py:30`), and the `DOCS` URL map.

`kpi/runtime_kpis.py` runs exactness and KPI reporting:

- `run_exactness_smoke` — verifies AR vs MTP `max_diff` on a small probe.
- `summarize_decode_trace` — aggregates per-cycle trace JSONL into KPIs.
- `apply_native_mtp_fast_path_env`, `exact_paged_attention_env`,
  `long_response_staged_env`, `public_bench_runtime_profile_env` —
  programmatic env scoping for nightly gates.
- `fast_path_env_status` — readback of the same env keys.

`kpi/reference_vllm.py` holds the vLLM CUDA reference numbers used to
compare MLX runs against the cosine>0.9998-through-D5 contract claim.

`trace_parity.py` records trace events for parity comparisons across
backends.

## 17. Thermal control (Max mode)

`thermal.py` (1,500 lines) is the ThermalForge integration:

- `detect_thermal_control` — locates the binary at
  `~/.mtplx/bin/thermalforge` or `$PATH` and reads its version
  (`thermal.py:84-100`).
- `set_thermal_profile_verified` / `restore_thermal_profile_verified`
  (`thermal.py:402-622`) — runs the profile change and verifies that fans
  *actually* ramped via `fan_summary`.
- `install_passwordless_sudoers_rule` — installs a NOPASSWD sudoers rule
  scoped to the single ThermalForge binary (`thermal.py:642-720`).
- `MaxSession` — context manager for the duration of a Max run; writes a
  marker file, registers signal/atexit handlers, spawns the detached
  sidecar, and tears everything down on exit (`thermal.py:927-1036`).
- `check_and_recover_stale_max` — boot-time recovery for marker files left
  behind by a hard kill (`thermal.py:800-832`).
- `_spawn_thermal_sidecar` (`thermal.py:834-877`) — forks
  `python -m mtplx.thermal_sidecar` as a detached child.

`thermal_sidecar.py` is the standalone fan-restore process. It detaches via
`setsid`, polls the parent PID, and runs `sudo -n thermalforge auto` the
moment the parent disappears (`thermal_sidecar.py:113-…`). This is the path
that handles SIGKILL / terminal-close / OOM, while signal-handler and
atexit paths cover recoverable shutdowns.

## 18. Adaptive depth, rerankers, correctors

- `adaptive.py` — `AdaptiveDepthPolicy` (streak-based) and
  `ExpectedValueDepthPolicy` (cost/accept-prior model). Used by
  `generate_mtpa` and the MTPK loop's `adaptive_policy` argument.
- `proposal_reranker.py` — `TopKProposalReranker` selects from the top-K
  draft candidates by expected target probability
  (`proposal_reranker.py:48-186`).
- `correctors/diagonal_affine.py` — `DiagonalAffineCorrector`,
  `NoOpCorrector`, plus diagonal `c0` / `c1` fitters.
- `correctors/low_rank.py` — `LowRankResidualCorrector` and `c2` fitter.
- `correctors/__init__.load_runtime_corrector` — loads a saved corrector
  artifact with optional blend toward identity.

## 19. Benchmarks

`mtplx/benchmarks/`:

- `prompts/*.jsonl` — `default`, `flappy`, `long_code`,
  `long_code_uncapped`, `python_modules_long`, `calibration_coding`. Packaged
  via `pyproject.toml:67`.
- `runners/` — `harness.py`, `mtp1_gate.py`, `mtp_depth_sweep.py`,
  `mtp_chain_probe.py`, `mtp_tree_probe.py`, `mtp_depth_grid.py`,
  `mtp_adaptive.py`, `truth.py`, `verify_profile.py`, `verify_qmm_probe.py`,
  `multi_qmv_probe.py`, `verify_ratio.py`, `batch_equivalence.py`,
  `capture_commit_equivalence.py`, `competitor_baselines.py`,
  `runtime_smoke.py`, `session_bank.py`, `contract_probe.py`,
  `mtp1_sampler_smoke.py`, `preflight.py`.
- `validators/basic.py` — minimal output validators.
- `schema.py` — benchmark JSON schema.

`scripts/` adds command-line bench utilities:
`fresh_venv_smoke.sh`, `hygiene_scan.sh`, `install_macos.sh`,
`install_preview_global.sh`, `phase0h_paged_verifier_exactness.py`,
`probe_mx_compile_buckets.py`, `run_context_degradation_diagnostics.py`,
`serve_openai_mtplx.py`.

## 20. Tests

`tests/` covers:

- Public CLI surface (`test_public_cli.py`).
- Profile env (`test_profiles.py`).
- HF loader and download progress
  (`test_hf_loader.py`, `test_download_progress.py`).
- MTP injection and adapters (`test_mtp_patch.py`, `test_artifacts.py`).
- Caches and degradation (`test_cache_state.py`,
  `test_context_degradation_profiles.py`).
- Sampling / correctors / adaptive
  (`test_sampling.py`, `test_correctors.py`, `test_adaptive.py`).
- Server (`test_openai_bridge.py`, `test_server_openai.py`).
- Trace parity, runtime KPIs, validators
  (`test_trace_parity.py`, `test_runtime_kpis.py`, `test_validators.py`).
- Thermal, sidecar, max watchdog
  (`test_thermal.py`, `test_thermal_sidecar.py`,
  `test_max_idle_watchdog.py`, `test_max_lifecycle.py`).
- Hygiene gates (`test_no_mlx_imports.py`, `test_hygiene_scan.py`).
- Onboarding / UI progress
  (`test_onboarding.py`, `test_ui_progress.py`).
- Phase 0h exactness probe (`test_phase0h_paged_verifier_exactness.py`).
- vLLM reference cross-check (`test_vllm_reference.py`).

## 21. Documentation

`docs/` ships user-facing reference: `architecture.md` (one-page mermaid),
`architectures.md`, `api.md`, `benchmarks.md`, `development.md`,
`install.md`, `model-compatibility.md`, `profiles.md`, `quickstart.md`,
`runtime-contract.md`, `server.md`, `troubleshooting.md`,
`PYPI_RELEASE.md`, `research/native-mtp-on-mlx.md`. README hero/flow/SVGs
under `docs/assets/readme/`.

`mtplx/docs/README.md` is the in-package technical-notes folder for
implementation-only docs (MTP tensor names, hidden-state contract results,
cache rollback design, kernel notes).

## 22. Notes on what is *not* implemented (per the code)

- Backend `verify` / `propose` methods are stubbed `NotImplementedError` for
  every backend in v0.1; the speculative loop is shared via
  `generation.py`. This is documented in
  `backends/qwen3_next.py:30-34` and the DeepSeek/GLM/Mimo/Nemotron
  facades.
- Only Qwen3-Next / Qwen3.6 has a verified runtime contract tier; every other
  family is contract-gated.
- The package guards against MLX imports at the CLI / doctor / inspect /
  init / setup paths (`test_no_mlx_imports.py`). MLX gets imported only when
  generation or serving begins.
- The `exact` profile is QA-only (`product_claim_eligible=False`).
  `max-diagnostic` is also `product_claim_eligible=False` — only `stable`
  and `performance-cold` are eligible for product claims.
