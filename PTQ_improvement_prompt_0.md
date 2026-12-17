# Prompt — Improve the `extension_cpp` INT8 PTQ runtime (accuracy + memory efficiency)

> Copy everything below the line into a coding agent session opened at `extension_cpp/`.

---

## Role and goal

You are a senior quantization / NPU-compiler engineer. Your job is to **improve the post-training
quantization (PTQ) path of the `extension_cpp` runtime** (the HVAI NPU backend: `to_flint`,
`HVAIConv2d`, `HVAILinear`, `ops.py`, `prepare.py`, `scale.py`, `db1.py`, `runtime/`) along two
axes:

1. **Accuracy**: reduce the INT8-vs-FP32 accuracy drop (primary gate: *D2* = coco128 mAP50-95 drop
   ≤ +0.02 for yolo26n@320; also track yolov13n and any model that has a `fuse_scale_v1` file).
2. **Memory and runtime efficiency**: reduce host memory traffic, peak RSS, temporaries and DMA
   bytes per inference, without breaking bit-exactness between Eager and Graph paths.

First review the state-of-the-art open-source PTQ toolkits (summary table below; verify and update it
against current upstream docs). Then decide which techniques transfer to **this hardware's
constraints**, implement the best ones in priority order, and measure each one.

## Current design (read this code first, and confirm or correct these notes)

| Area | Current behaviour | Where |
|---|---|---|
| Weight quant | Per-output-channel **symmetric** INT8, scale = `abs-max/127`, `round()` then `clamp(-128,127)`. No clipping search, no rounding optimisation. The NPU assumes this formula, so any offline PTQ that writes INT8 `.pt` files must match it. | `layers/conv2d.py::_prepare_npu`, `layers/linear.py::_prepare_npu` |
| Activation (input) quant | Per-tensor **symmetric** only (`act_scheme: symmetric` is a schema constant). Dynamic mode: `input.abs().max()` on **every call**, an extra full FP32 read. Static mode (`calib_in_max`, A-1): fixed `Sx` from the calibration file, with a margin already applied. | `ops.py::_conv2d_npu_float_cached` step 1, `prepare.inject_calib_in_max` |
| Output / requant scale | `calib_out_max` per channel when calibrated; otherwise a **5σ CLT estimate** (board measurement: about 1.66× overestimate, which wastes about 40% of the grid, and some layers saturate). Grid mode is `single` (one scale per tensor) or `per_channel` (`normal_onoff=1`). The requant multiplier is uint32 but read as **signed** on the NPU, so it is clamped at `0x7FFFFFFF`. | `ops.py::compute_per_channel_scale_u32`, `static_layer_constants`, `_estimate_y_scale` |
| Linear | Runs as conv 1×1. Without a calibration file, `y_scale` comes from the **first forward batch × 1.1 margin**. There is a SmoothQuant hook (`set_smooth_scale`), but it is not driven by any calibration tool. | `layers/linear.py` |
| Bias | INT32 = `bias/(Sx·Sw)`, re-quantized whenever `Sx` changes (cached only in static mode). | `_conv2d_npu_float_cached` step 2 |
| Mixed precision | Manual `fp_keep` list in the scale file. No sensitivity analysis. | `scale.py`, `to_flint._npu_layers` |
| Calibration format | `fuse_scale_v1` (JSON, sha256-bound to the weights and imgsz). `calib.out_method` / `in_method` are free strings, so new methods fit without a format change. | `scale.py`, `fuse_scale_v1.schema.json` |
| Memory | FP32 weight **and** INT8 cache are both kept resident (except in `from_int8`). Each layer dequantizes the output to FP32 and the next layer re-quantizes it. DB1 chains (`db1_sink`/`db1_source`) remove that round trip only for Conv→SiLU→Conv pairs on the shared bitstream. Weights and width are chunked for SRAM/DMA limits (geometry ≤ 62 blocks, DMA limit from env). | `ops.py`, `db1.py`, `runtime/plan.py` |
| HW constraints | INT8 symmetric with `W_ZP=0` enforced by the backend. Batch = 1. K ∈ {1,3,5,7}; depthwise K ∈ {3,5,7}. Banker's-rounding `>>32` requant. Eager and Graph must stay **bit-identical** (for example, quantization multiplies by `1/Sx` instead of dividing by `Sx`; see the Z6 note). | `ops.py`, `runtime/` |

## Survey: open-source PTQ toolkits (verify against current releases)
                                                       
| Toolkit (owner) | Target format/runtime | Calibration methods (activation ranges) | Weight-side PTQ algorithms | Granularity / schemes | Mixed precision / sensitivity | Memory and efficiency features | Relevance to this NPU |
|---|---|---|---|---|---|---|---|
| **ONNX Runtime quantization** (Microsoft) | ONNX QDQ / QOperator for ORT EPs | MinMax, Entropy (KL), Percentile, Distribution | Static/dynamic PTQ; SmoothQuant (via INC); weight-only INT4 (RTN, GPTQ, HQQ) for MatMul | Per-tensor / per-channel, sym/asym, `reduce_range`, U8/S8, INT4, FP8 (some EPs) | Op/node exclusion lists, `qdq_debugging` tensor-error tools | Calibration data reader streams batches; `CalibTensorRangeSymmetric`; pre-processing (shape inference, fusion) | Good reference for **calibrator variety** and QDQ debug tooling |
| **Intel Neural Compressor (INC)** | ONNX, PyTorch, TF | MinMax, KL, Percentile | SmoothQuant (auto-α), GPTQ, AWQ, RTN, TEQ, AutoRound | Per-tensor/channel, sym/asym, weight-only INT4/INT8 | **Accuracy-driven auto-tuning** (fall back ops until the accuracy target is met) | Layer-wise quant for large models | **Accuracy-aware auto fp_keep** loop |
| **NVIDIA TensorRT / ModelOpt** | TensorRT engines, ONNX QDQ | Entropy (KL), MinMax, Percentile, MSE | SmoothQuant, AWQ, INT4/FP8 weight-only, sparsity + quant | Per-tensor act, per-channel weight, symmetric, FP8/INT8/INT4/NVFP4 | Layer-wise precision via ONNX QDQ placement | Explicit QDQ, fused requant, calibration cache file | Symmetric-only INT8 like this NPU, so **MSE / percentile / entropy calibrators port directly** |
| **PyTorch `torch.ao` (PT2E) / torchao** | PyTorch → ExecuTorch, XNNPACK, Inductor | MinMax, MovingAverageMinMax, **Histogram** (L2-norm search), PerChannelMinMax | PTQ via observers; torchao: GPTQ, AWQ, SmoothQuant, HQQ | Sym/asym, per-tensor/channel, per-group, INT4/INT8/FP8 | Numeric suite (compare FP vs quant per layer) | `convert_pt2e` folds QDQ; quantizer API per backend | **HistogramObserver** gives a cheap MSE clipping baseline; the PT2E quantizer API could replace manual `replace_paths` |
| **Qualcomm AIMET** | PyTorch / ONNX → QNN / SNPE | TF (minmax), TF-Enhanced (MSE-style), percentile | **CLE** (cross-layer equalization), **bias correction**, **AdaRound**, Seq-MSE, AdaScale, BN re-estimation, AutoQuant | Per-tensor/channel, sym/asym, 4/8/16-bit | **Layer-wise sensitivity** + AMP (automatic mixed precision) | QuantSim reproduces HW rounding/clamping; encodings JSON | **Most transferable**: CLE + bias correction + AdaRound only change weights/scales and keep symmetric W_ZP=0 |
| **AMD Quark / Vitis AI quantizer** | ONNX (QDQ), PyTorch → Ryzen AI / DPU | MinMax, Percentile, **MinMSE**, Entropy, NonOverflow | CLE, **AdaRound, AdaQuant**, bias correction, SmoothQuant, GPTQ, AWQ | Power-of-2 scales (DPU), float scales, sym/asym, BF16/INT8/INT4 | Mixed precision, layer-wise accuracy analysis | Built for fixed-function NPUs with HW-exact simulation | **Closest analogue** (NPU-first, ONNX-centric, HW-exact quant simulator) |
| **Brevitas** (AMD/Xilinx) | PyTorch → ONNX QCDQ / FINN | Stats, percentile, MSE | Bias correction, act equalization, **GPTQ, GPFQ**, learned round (AdaRound-like) | Arbitrary bit-width, per-tensor/channel/group, minifloat | Manual per-layer configuration | QAT-ready graph, export to QONNX | Good for **sub-8-bit research** and GPFQ |
| **OpenVINO NNCF** (Intel) | OpenVINO IR, ONNX, PyTorch | MinMax, Mean-MinMax, Quantile, **range search** | **FastBiasCorrection / BiasCorrection**, SmoothQuant, AWQ, GPTQ, scale estimation | Presets (performance = sym, mixed = asym act), per-channel weight | **Accuracy-aware quantization** (ranked op revert) | Subset-size calibration, ignored scopes, model-type presets (transformer) | **Ignored-scope + accuracy-aware revert** maps well onto `fp_keep` |
| **PPQ** (OpenPPL / SenseTime) | ONNX → TensorRT, NCNN, OpenVINO, SNPE, and others | MinMax, KL, Percentile, MSE, **Isotone** | Layerwise equalization, bias correction, AdaRound, **LSQ (PTQ-finetune)**, BRECQ | Platform-specific QuantizationPolicy (sym/asym, power-of-2) | Graphwise / layerwise error analysis | Graph dispatcher splits FP/INT regions; HW-exact executor | **Error-analysis tooling** + platform policy abstraction |
| **MQBench** (ModelTC) | PyTorch → multiple backends | Various observers | AdaRound, BRECQ, **QDrop** | Backend-aligned (TensorRT, SNPE, Vitis, and others) | — | Research benchmark | Reference implementations of **BRECQ/QDrop** |
| **TFLite / LiteRT converter** (Google) | TFLite | MinMax over a representative dataset | — (QAT via TF-MOT) | INT8 sym weight per-channel, asym act; 16x8 mode | Selective quant via debugger | Full-integer models, no FP dequant between ops | Shows the **full-integer pipeline** (no inter-layer FP32), the target end state for memory |

### Algorithm cheat-sheet (what each family buys, and whether it fits here)

| Technique | Fixes | Offline cost | Needs HW change? | Fit with this NPU (sym INT8, W_ZP=0, per-tensor act) |
|---|---|---|---|---|
| Percentile / MSE / KL clipping (act) | Outlier-dominated ranges | Low (histograms) | No | ✅ Write into `calib.in/out_method`, same file format |
| MSE / L_p-optimal weight clipping per channel | Weight outliers | Low | No | ✅ Must keep scale = `clip/127` and the symmetric formula |
| Cross-Layer Equalization (CLE) | Per-channel weight range imbalance (depthwise, post-BN-fold) | Low (closed form) | No | ✅ Pure weight rescale. Watch SiLU: not positively homogeneous, so apply only across ReLU/identity or use activation-aware variants |
| Bias correction (empirical / analytic) | Systematic output mean shift from quantization | Low | No | ✅ Folds into FP bias → `bias_q` |
| AdaRound / AdaQuant / BRECQ / QDrop | Rounding error of weights (biggest win at ≤ 8 bit) | Medium (per-layer or per-block optimisation on ~1k images) | No | ✅ Output is still INT8 `w_q` + `Sw`; ship via the `from_int8` / `hvai_int8_fused_v1` path |
| SmoothQuant / activation equalization | Activation outliers in Linear/attention | Low | No (the hook exists) | ✅ For `HVAILinear` (attention, transformer blocks) |
| GPTQ / AWQ / HQQ | Weight-only low-bit LLM quantization | Medium | INT4 support | ⚠️ Only if the NPU gains INT4 weights; GPTQ also works as an INT8 rounding optimizer |
| Rotation (QuaRot / SpinQuant) | Outliers in transformer activations | Medium | Online Hadamard op | ❌/⚠️ Needs an extra op; low priority |
| Asymmetric activation (zero-point) | Wasted half-grid after SiLU/ReLU (min ≈ −0.28) | Low | Check whether `x_zp`/`y_zp` in `conv2d_npu2` are really honoured | ⚠️ Possibly a large win, but needs a `fuse_scale_v2` format and HW verification |
| Sensitivity-based mixed precision (HAWQ, AIMET AMP, NNCF accuracy-aware) | Picking `fp_keep` by hand | Medium | No | ✅ Automate the `fp_keep` list against the D2 gate |
| Power-of-2 scales | Cheaper requant | — | — | ➖ Not needed (HW has a 32-bit multiplier) |

## Tasks

Work in phases. **Measure each change on its own** before you stack changes.

### Phase 0: Baseline and harness
1. Record the FP32 and current-INT8 metrics (mAP50-95 on coco128 and any larger val set available), plus
   per-layer SQNR / cosine between the FP32 and INT8 outputs (`profile_layers`, `fpatch`, PC-sim
   `HVAI_DRIVER=cpu` mode).
2. Record memory: peak RSS, bytes read/written per inference (`get_npu_dma_*_total`,
   `get_npu_timing_us`), and the number of FP32 temporaries per layer.
3. Build a **HW-exact fake-quant simulator** in pure PyTorch that reproduces banker's rounding `>>32`,
   the `0x7FFFFFFF` signed clamp, bias INT32 and the per-channel / single output grid. Every offline
   algorithm below optimises against this simulator, not against an idealised fake-quant.

### Phase 1: Accuracy, offline-only (no runtime or format changes)
4. **Activation calibrators**: add percentile (99.9/99.99), MSE-optimal and KL/entropy range search
   for `in.max` / `out.max`. Store the method name in `calib.in_method` / `out_method` and its args in
   `*_method_args`. Pick the method per layer, or globally by D2.
5. **Remove the 5σ CLT fallback** from production paths. Any NPU layer without `calib_out_max` should
   be an error, or should be calibrated automatically. Also remove the Linear first-batch ×1.1 path.
6. **Weight clipping search** per output channel (MSE / L2.4 on weights or on layer output).
7. **CLE + bias correction** pre-pass on the BN-folded FP32 model (be careful around SiLU). Re-check
   the `per_channel` vs `single` choice afterwards, because CLE reduces the per-channel spread that
   motivated `per_channel`.
8. **AdaRound (or BRECQ/QDrop at block level)** producing `hvai_int8_fused_v1` files consumed by
   `inject_int8_weights` / `from_int8`. Show that the NPU result is bit-exact with the simulator.
9. **SmoothQuant** calibration tool that drives `HVAILinear.set_smooth_scale` (and the conv 1×1
   equivalent) for the attention blocks.
10. **Automatic `fp_keep`**: layer-wise sensitivity (single-layer-quantized mAP or output SQNR), then
    greedy or knapsack selection under the D2 budget. Write the `reason` field.

### Phase 2: Accuracy, needs a format or HW check
11. Investigate **asymmetric activations** (zero-point) for post-SiLU tensors: confirm on the board
    whether `x_zero_point` / `y_zero_point` are honoured with `normal_onoff=1`. If they are, draft
    `fuse_scale_v2` (`act_scheme: asymmetric`, `min` fields) with backward-compatible reading.
12. Check whether per-channel requant scales hit `0x7FFFFFFF` on the target models. If they do, consider
    a pre-shift or a split multiplier instead of routing the layer to GPGPU.

### Phase 3: Memory and efficiency
13. Make **static `Sx` (A-1) the default** when a scale file is present, so the per-call
    `abs().max()` pass disappears (about 22 MiB / 15.6% on yolo26n@320). Gate it with D2.
14. **Drop the FP32 weight** after `_prepare_npu` for `use_npu=True` layers (keep only `w_q`, `Sw`,
    `w_var`), or load INT8 directly (`from_int8`) by default. Report the RSS saving.
15. **Extend integer residency**: generalize DB1 chains beyond Conv→SiLU→Conv (Add, Concat, SPPF,
    upsample, attention) so activations stay INT8 between NPU layers, removing the
    dequant→FP32→re-quant round trip. This needs requant-to-consumer-scale on the producer, which
    exists for `db1_sink`. Use `runtime/plan.py` (PlanD/E/F) occupancy to fit the DB1 budget.
16. Pre-compute and cache all constants (`bias_q`, `per_ch_scale`, `scale_q32`) at load time via
    `static_layer_constants` for the Eager path too, not only for Graph export.
17. Reduce temporaries in `_conv2d_npu_float_cached` / `_conv1x1_npu_core` (in-place
    round/clamp, reuse `x_q` buffers, avoid `.contiguous()` copies, avoid `torch.cat` on chunked
    outputs by pre-allocating). Keep Eager and Graph bit-identical.
18. Housekeeping: remove `* - Copy.py` and `*.bak` duplicates from the package after confirming they
    are unused.

## Constraints (do not violate)
- Keep the weight-quantization formula that the NPU assumes (symmetric, `W_ZP=0`,
  scale = range/127, clamp [-128,127]). Offline algorithms may change **which** `w_q`/`Sw` you pick, but
  not the formula.
- **Eager ≡ Graph bit-exactness** and the existing regression tests must keep passing. Never silently
  fall back: follow the existing "RuntimeError instead of quiet fallback" style.
- `fuse_scale_v1` files already in use must still load. New fields go through a versioned
  format (`fuse_scale_v2`), and both the schema and `validate_scale` must be updated together.
- Calibration data must be separate from evaluation data. Record `images_sha256`.
- Batch = 1 and the K/groups limits stay as they are.

## Deliverables
1. A short design note: which surveyed techniques you adopted or rejected for this HW, and why.
2. Code changes plus unit tests (PC-sim) for each technique, each behind an option, with defaults
   unchanged until the technique passes D2.
3. A results table for each model:

   | Change | mAP50-95 | Δ vs FP32 | Per-layer SQNR (min/median) | Peak RSS | Host bytes/inference | Latency |
   |---|---|---|---|---|---|---|

4. Updated `fuse_scale` spec and schema, if Phase 2 changes the format.
5. A recommended default pipeline, for example: CLE → bias correction → MSE weight clip → AdaRound →
   percentile/MSE act calibration → auto `fp_keep` → static Sx → extended INT8 residency.
