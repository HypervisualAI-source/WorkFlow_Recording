# Prompt v2: improve the HVAI NPU INT8 PTQ library (accuracy + memory efficiency)

> Supersedes `PTQ_improvement_prompt.md` (v1). v2 adds a review of the calibration script
> (`Percentile_Calibration_YOLO26n.py`), ONNX Runtime's memory-related calibration options, and
> calibration-time memory goals.
> To use it, copy everything below the line into a coding-agent session opened at
> `E:\GPNPU_obsidian\CAIO\Calibration_NPU`.

---

## 1. Role and goal

You are a senior quantization and NPU-compiler engineer. Improve the **post-training quantization (PTQ)
pipeline** of the HVAI NPU library. It has three parts:

- **Calibration front end**: `Percentile_Calibration_YOLO26n.py`, which writes `npu_candidate.yml`
  and the `fuse_scale_v1` JSON.
- **Eager runtime**: `extension_cpp/` (`to_flint`, `layers/conv2d.py`, `layers/linear.py`, `ops.py`,
  `prepare.py`, `scale.py`, `db1.py`). `hvai_sim` is a public alias for it.
- **Graph runtime**: `extension_cpp/runtime/` (`extract_constants`, `export`, `.fuse` loader, `plan.py`).

Optimise on three axes, in this order:

1. **Accuracy**: shrink the INT8-vs-FP32 gap. Primary gate **D2**: mAP50-95 drop ≤ 0.02 for
   yolo26n@320 on coco128, and on VisDrone-val for the drone model. Also track per-layer SQNR.
2. **Inference memory and bandwidth**: lower peak RSS, host↔NPU bytes per inference, FP32
   temporaries and full-tensor passes. Eager and Graph results must stay bit-identical.
3. **Calibration cost**: lower calibration-time memory and wall-clock time, so that 500–1000
   calibration images become practical.

Start by checking the open-source survey in §3 against current upstream docs, and correct it where it
is out of date. Then pick the techniques that suit **this hardware's constraints**, implement them in
priority order, and measure each one on its own.

## 2. Current state (confirm or correct each point from the code)

### 2a. Runtime (`extension_cpp`)

| Area | Current behaviour | Where |
|---|---|---|
| Weight quant | Per-output-channel symmetric INT8: `Sw = absmax/127`, `round`, `clamp(-128,127)`. No clipping search and no rounding optimisation. The NPU assumes this formula. | `layers/conv2d.py`, `layers/linear.py` `_prepare_npu` |
| Input scale `Sx` | Per-tensor symmetric. **Dynamic** (default): `input.abs().max()` on every call, an extra full FP32 read per layer. **Static** (A-1, `calib_in_max`): `Sx = in.max/127`. `in.max` is used as is, with **no margin applied at runtime** (`prepare.inject_calib_in_max` docstring). | `ops.py:~897`, `prepare.py:321` |
| Output / requant scale | Uses `calib_out_max` when present. Otherwise falls back to a **5σ CLT estimate** (`ops.py:~991`, `~1038`), which measured about 1.66× too large and saturates some layers. Matmul, linear and elementwise use more CLT and abs-max heuristics (`ops.py:308–372, 400–410, 548, 627–698`). The requant multiplier is clamped at `0x7FFFFFFF` because the NPU reads it as signed. | `ops.py` |
| Linear | Runs as a 1×1 conv. Without calibration it sets `y_scale` from the first batch × 1.1. A SmoothQuant hook (`smooth_scale`) exists, but nothing calibrates it, and it is mutually exclusive with `calib_in_max` (`ops.py:571`). | `layers/linear.py`, `ops.py` |
| Bias | INT32 `bias/(Sx·Sw)`. Cached only in static mode. | `ops.py` |
| Zero-points | The reference formula carries `x_zp/w_zp/y_zp` (`ops.py:157–198`), but the schema fixes `act_scheme: symmetric` and the backend enforces `W_ZP=0`. | `ops.py`, `fuse_scale_v1.schema.json` |
| Mixed precision | `fp_keep` is a list maintained by hand. | `scale.py`, `to_flint` |
| Memory | The FP32 weight and the INT8 cache are both resident (except `from_int8`). Every layer dequantises to FP32 and the next layer re-quantises. DB1 chains keep data INT8 only between Conv→SiLU→Conv pairs. | `ops.py`, `db1.py`, `runtime/plan.py` |
| HW limits | Symmetric INT8, batch 1, K∈{1,3,5,7}, depthwise K∈{3,5,7}, banker's rounding `>>32`, a 62-block geometry limit, and a DMA limit. | `ops.py`, `runtime/` |

### 2b. Calibration script (`Percentile_Calibration_YOLO26n.py`): defects to fix first

These are cheap fixes, and they probably account for a large share of today's accuracy loss.

| # | Defect | Effect | Fix |
|---|---|---|---|
| C1 | `in.max = _inp[0].max()`: a signed max, not `abs().max()`, and it is **overwritten** on every image rather than accumulated. | `Sx` comes from the last image only and ignores negative inputs (post-SiLU minimum ≈ −0.28). This produces clipping or wasted range at random. | Accumulate a running `abs().max()`, or better, a histogram plus percentile/MSE for the input too (see C3). |
| C2 | `calib_out_max` is gathered with the **NPU already on** (`to_flint` before the hooks run). | Each layer's statistics include upstream quantisation error and are tied to the current scales. | Choose deliberately: FP32-reference statistics (the standard choice) or sequential/"error-aware" statistics (as in AdaRound or QDrop). Make it an option, compare both on D2, and record the choice in `calib.out_method_args`. |
| C3 | The percentile (99.99, 2048 bins) is applied **only to outputs**. Inputs stay at raw max. | Input outliers dominate `Sx`. | Apply the same calibrator to `in.max`. |
| C4 | The file records `margin: 1.1`, but the script **never applies it**, and the runtime does not apply it either. `out_method`, `in_method`, `tool`, `preprocess` and `images_sha256` are blanks or placeholders. | The file's metadata does not describe how the scales were made, so results cannot be reproduced. | Write the real method and its arguments (`percentile`, `pct`, `bins`, `n_images`), the real `images_sha256` and the tool version. `scale.validate_scale` should reject placeholders. |
| C5 | `out_granularity: channel` is written alongside `out_scale_mode: single`. | The per-channel ranges are collapsed to one value at runtime, so the percentile work is mostly lost. | Decide per layer, by SQNR, between `single` and `per_channel`. |
| C6 | Calibration takes `files[:calib_num]` from an unsorted `os.listdir`, joins paths by string concatenation, defaults to `--calib 1`, and calibrates on the **val** split. | The run is not deterministic and the calibration set overlaps the evaluation set. | Sort and seed the file list, use `os.path.join`, use a train-split subset, and default to ≥ 256 images. |
| C7 | Two to three full passes over the data (candidate list, abs-max, histogram). The histograms are float64, C×2048 per layer. | Calibration is slow and uses more memory than it needs. | Use one pass with streaming histograms whose range grows (ORT `HistogramCollector`-style re-binning), float32 or int64 counts, and `torch.inference_mode()`. |
| C8 | Only `nn.Conv2d` layers are calibrated. Linear, matmul (attention `qkv`) and elementwise ops fall back to the CLT and abs-max heuristics. | The attention blocks, which are the most outlier-heavy, have the worst scales. | Extend calibration to every NPU op that has a scale slot. |

## 3. Review of open-source PTQ toolkits (verify against current releases)

### 3a. Toolkit summary                                               
                                                                                    
| Toolkit (owner) | Target / runtime | Activation calibrators | Weight-side PTQ algorithms | Granularity / schemes | Mixed precision / debugging | Memory and efficiency features | Relevance to this NPU |
|---|---|---|---|---|---|---|---|
| **ONNX Runtime quantization** (Microsoft) | ONNX QDQ / QOperator → ORT EPs | MinMax, Entropy (KL), Percentile, Distribution | Static and dynamic PTQ. Weight-only INT4 (RTN, GPTQ, HQQ). SmoothQuant through INC | Per-tensor and per-channel, sym/asym, U8/S8, INT4/INT16, FP8 on some EPs | `nodes_to_exclude`, `qdq_debugging` (FP vs quantised tensor comparison) | `CalibrationDataReader` streaming, **`CalibStridedMinMax`** (calibrates in strides to bound memory), `CalibMaxIntermediateOutputs`, `use_external_data_format`, `quant_pre_process` (shape inference and fusion), `CalibMovingAverage` | The closest API to this library's role. Borrow its calibrator set, strided calibration and QDQ debug tooling |
| **Intel Neural Compressor** | ONNX, PyTorch, TF | MinMax, KL, Percentile | SmoothQuant (auto-α), GPTQ, AWQ, RTN, TEQ, AutoRound | Per-tensor/channel, sym/asym, weight-only INT4/8 | **Accuracy-driven auto-tuning** (falls back ops to FP until the target is met) | Layer-wise quantisation for large models | A model for an automatic `fp_keep` loop |
| **NVIDIA TensorRT / ModelOpt** | TRT engines, ONNX QDQ | Entropy, MinMax, Percentile, MSE | SmoothQuant, AWQ, INT4/FP8 weight-only | Symmetric INT8/FP8/INT4/NVFP4. Per-tensor activations, per-channel weights | QDQ placement per layer | Calibration cache file, fused requant | **Same scheme as this NPU** (symmetric, no zero-point), so its calibrators port directly |
| **PyTorch PT2E / torchao** | PyTorch → ExecuTorch, XNNPACK, Inductor | MinMax, MovingAverage, **Histogram** (L2 search), PerChannelMinMax | torchao: GPTQ, AWQ, SmoothQuant, HQQ | Sym/asym, per-tensor/channel/group, INT4/8, FP8 | Numeric suite (per-layer FP vs quantised comparison) | `convert_pt2e` folds QDQ. Per-backend quantizer API | HistogramObserver gives a cheap MSE-clipping baseline. The Quantizer API could replace `replace_paths` |
| **Qualcomm AIMET** | PyTorch / ONNX → QNN | TF (min-max), TF-Enhanced (MSE), percentile | **CLE**, **bias correction**, **AdaRound**, Seq-MSE, AdaScale, BN re-estimation, AutoQuant | Per-tensor/channel, 4/8/16-bit | **Layer-wise sensitivity + AMP** | QuantSim emulates HW rounding. Encodings JSON | **Most transferable**: CLE, bias correction and AdaRound change only weights and scales, so W_ZP=0 is kept |
| **AMD Quark / Vitis AI** | ONNX QDQ, PyTorch → Ryzen AI NPU / DPU | MinMax, Percentile, **MinMSE**, Entropy, NonOverflow | CLE, **AdaRound, AdaQuant**, bias correction, SmoothQuant, GPTQ, AWQ | Power-of-2 or float scales, sym/asym, BF16/INT8/INT4 | Mixed precision, layer-wise accuracy analysis | Exact simulation for NPU hardware | **Closest analogue**: NPU-first, ONNX-centric |
| **Brevitas** (AMD) | PyTorch → QONNX / FINN | Stats, percentile, MSE | Bias correction, activation equalisation, **GPTQ, GPFQ**, learned rounding | Any bit-width, minifloat | Manual configuration | QAT-ready graphs | Sub-8-bit research, GPFQ |
| **OpenVINO NNCF** (Intel) | OpenVINO IR, ONNX, PyTorch | MinMax, Mean-MinMax, Quantile, range search | **FastBiasCorrection**, SmoothQuant, AWQ, GPTQ, scale estimation | Presets (performance = symmetric), per-channel weights | **Accuracy-aware quantisation** (reverts the worst ops first), `ignored_scope` | `subset_size`, model-type presets | `ignored_scope` plus accuracy-aware revert maps directly onto `fp_keep` |
| **PPQ** (OpenPPL) | ONNX → TRT, NCNN, SNPE, and others | MinMax, KL, Percentile, MSE, Isotone | Layerwise equalisation, bias correction, AdaRound, LSQ-PTQ, BRECQ | Per-platform `QuantizationPolicy` | **Graphwise and layerwise error analysis** | FP/INT graph dispatcher, HW-exact executor | Error-analysis tooling, platform-policy abstraction |
| **MQBench** (ModelTC) | PyTorch → many backends | Various | AdaRound, **BRECQ, QDrop** | Matched to each backend | — | Research benchmark | Reference BRECQ and QDrop implementations |
| **TFLite / LiteRT** (Google) | TFLite | MinMax over a representative dataset | — | Per-channel symmetric weights, asymmetric activations, 16×8 mode | Quantisation debugger | **Full-integer graph** (no FP32 between ops) | Shows the target end state for memory |

### 3b. Technique cheat-sheet and fit with this NPU

| Technique | What it fixes | Offline cost | Needs HW or format change? | Fit (symmetric INT8, W_ZP=0, per-tensor activations) | Expected gain |
|---|---|---|---|---|---|
| Percentile / MSE / KL activation clipping | Outlier-dominated ranges | Low | No (`calib.*_method`) | ✅ | Medium–high |
| MSE / L_p weight clipping per channel | Weight outliers | Low | No | ✅ Keep `Sw = clip/127` | Low–medium |
| Cross-Layer Equalization | Unbalanced channel ranges (depthwise layers, after BN folding) | Low (closed form) | No | ✅ but SiLU is not positively homogeneous, so apply it only across ReLU or identity, or use an activation-aware variant | Medium for depthwise layers |
| Bias correction | Mean shift caused by quantisation | Low | No | ✅ Folds into `bias_q` | Low–medium |
| AdaRound / AdaQuant / BRECQ / QDrop | Weight rounding error | Medium (~1k images, per layer or per block) | No (ship through `from_int8` / `hvai_int8_fused_v1`) | ✅ | Medium–high |
| SmoothQuant / activation equalisation | Activation outliers in linear and attention layers | Low | No (the hook exists) | ✅ but resolve the exclusivity with static `Sx` first | High for attention |
| GPTQ / AWQ / HQQ | Low-bit weights | Medium | INT4 support | ⚠️ GPTQ can also serve as an INT8 rounding optimiser | — |
| Rotation (QuaRot / SpinQuant) | Transformer outliers | Medium | Online Hadamard op | ❌ low priority | — |
| Asymmetric activations | Half the grid is wasted after SiLU | Low | `fuse_scale_v2` and confirmation that the board honours `x_zp/y_zp` | ⚠️ | Up to 1 bit of resolution after SiLU |
| Sensitivity-based mixed precision (HAWQ, AMP, NNCF accuracy-aware) | Picking `fp_keep` by hand | Medium | No | ✅ | Makes D2 reachable |
| Power-of-2 scales | Cost of requant | — | — | ➖ Not needed (the HW has a 32-bit multiplier) | — |

## 4. Tasks (measure each change on its own before stacking)

### Phase 0: Baseline and harness
1. Record FP32 and current INT8 mAP50-95 (coco128, VisDrone-val), per-layer SQNR and cosine
   similarity (`profile_layers`, `fpatch`, PC simulation with `HVAI_DRIVER=cpu`), peak RSS, host
   bytes per inference (`get_npu_dma_*_total`), and latency (`get_npu_timing_us`).
2. Build a **HW-exact fake-quant simulator** in PyTorch that reproduces banker's rounding `>>32`, the
   `0x7FFFFFFF` clamp, INT32 bias, and single vs per-channel grids. Every offline algorithm optimises
   against this simulator. Prove it matches the PC simulation bit for bit.

### Phase 1: Fix the calibration front end (§2b C1–C8)
3. Turn the script into a reusable module, for example `extension_cpp/calib/` with a CLI.
   It should make one streaming pass, use pluggable calibrators (`absmax`, `percentile`, `mse`,
   `entropy`), and calibrate both `in` and `out`. It should offer FP32-reference and sequential
   statistics modes, cover conv, linear, matmul and elementwise ops, and write complete,
   reproducible metadata.
4. Choose a calibrator and a `single`/`per_channel` grid per layer by output SQNR, under the D2 gate.

### Phase 2: Offline weight and scale algorithms (no format change)
5. Remove the 5σ CLT and first-batch ×1.1 fallbacks from production paths. A missing calibration
   value raises a `RuntimeError`.
6. Add an MSE weight-clipping search per channel.
7. Add a pre-pass of CLE (where the activation is homogeneous) followed by bias correction.
8. Add AdaRound, or block-level BRECQ/QDrop, writing `hvai_int8_fused_v1`. The NPU result must be
   bit-exact with the simulator.
9. Add a SmoothQuant calibrator for `HVAILinear` and attention `qkv`. Make it compatible with static
   `Sx` by folding the smoothing into the previous layer's weights.
10. Generate `fp_keep` automatically: measure single-layer sensitivity, select greedily or by
    knapsack under the D2 budget, and write a `reason` for each entry.

### Phase 3: Changes that need a format or HW check
11. Asymmetric activations after SiLU: check on the board whether `x_zp/y_zp` are honoured with
    `normal_onoff=1`. If they are, write `fuse_scale_v2` and keep reading v1.
12. Find layers whose per-channel requant multiplier reaches `0x7FFFFFFF`. Try a pre-shift or a split
    multiplier before routing such a layer to the GPGPU.

### Phase 4: Inference memory and bandwidth
13. Make static `Sx` (A-1) the default whenever a scale file is present. This removes the per-call
    `abs().max()` pass (about 22 MiB, 15.6% of traffic on yolo26n@320).
14. Free the FP32 weights once `_prepare_npu` has run, or default to `from_int8`, and report the RSS
    saving.
15. Extend INT8 residency beyond Conv→SiLU→Conv DB1 chains to Add, Concat, SPPF, Upsample and
    attention. Size it with the `runtime/plan.py` occupancy model.
16. Precompute `bias_q`, `per_ch_scale` and `scale_q32` at load time for the Eager path as well
    (`static_layer_constants`).
17. Cut temporaries in `_conv2d_npu_float_cached` / `_conv1x1_npu_core`: in-place round and clamp,
    reused `x_q` buffers, no needless `.contiguous()` copies, and pre-allocated outputs instead of
    `torch.cat`. Keep Eager and Graph bit-identical.

### Phase 5: Calibration memory and time
18. Bound calibration memory the way ORT's `CalibStridedMinMax` does: calibrate in strides over
    layers or images, keep only histograms (never activations), and use `inference_mode`. Report
    peak RSS and seconds per image.
19. Housekeeping: delete the `* - Copy.py` and `*.bak` files once you have confirmed nothing imports
    them.

## 5. Constraints
- Keep the weight-quantisation formula: symmetric, `W_ZP=0`, `Sw = range/127`, clamp to [-128, 127].
  Algorithms may change **which** `w_q`/`Sw` you choose, but not the formula.
- Eager and Graph must stay bit-identical, and the existing tests must keep passing. Never fall back
  silently: raise a `RuntimeError`.
- `fuse_scale_v1` files must still load. New fields go through `fuse_scale_v2`, and the schema and
  `validate_scale` are updated together.
- Calibration data stays separate from evaluation data, and the record carries a real `images_sha256`.
- Batch 1 and the K/groups limits stay as they are.

## 6. Deliverables
1. A design note listing the adopted and rejected techniques, with a reason for each.
2. Code and PC-simulation unit tests for each technique, each behind an option, with defaults
   unchanged until the technique passes D2.
3. A results table per model:

   | Change | mAP50-95 | Δ vs FP32 | SQNR min/median | Peak RSS (infer) | Host bytes/infer | Latency | Calib RSS / time |
   |---|---|---|---|---|---|---|---|

4. An updated `fuse_scale` spec and schema, if Phase 3 changes the format.
5. A recommended default pipeline, for example: fix calibration (C1–C8) → CLE → bias correction →
   MSE weight clipping → AdaRound → percentile/MSE activation calibration with a per-layer grid →
   automatic `fp_keep` → static `Sx` → wider INT8 residency.
