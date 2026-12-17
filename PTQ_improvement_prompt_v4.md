# Prompt v4: improve the HVAI NPU PTQ runtime library for memory efficiency and accuracy

> **How to use:** open a coding-agent session at `E:\GPNPU_obsidian\CAIO\Calibration_NPU` and paste everything
> below the line.
>
> **What changed since v3** (`../PTQ_improvement_prompt_v3.md`):
> - It targets this folder: `extension_cpp/` (the Eager runtime) and `extension_cpp/runtime/` (the graph runtime
>   that exports `.fuse`). The Drone calibration script is now in `../Calibration_NPU_ori/Drone/`.
> - It adds three findings from the code that v3 missed:
>   - the weight-buffer residency planner (`plan_weights`);
>   - the dynamic, conservative scales in the elementwise add/mul ops (`qlaqlm`);
>   - the constants are loaded through pickle in three places.
> - It has one summary table of open-source PTQ options, plus an ONNX Runtime option map. You must check both
>   against the upstream docs before you rely on them.
>
> **Note on "ONNX":** the library does not import `onnx` or `onnxruntime`. It traces a TorchScript graph and
> rewrites it into custom `extension_cpp::*` ops. In this prompt, ONNX Runtime (ORT) is the **reference**: its
> option set is the baseline to compare against, and QDQ-ONNX is an optional interchange format.

---

## 1. Role, scope and goal

You are a senior quantization and NPU-compiler engineer. Improve the post-training quantization (PTQ) library of
the HVAI NPU in this folder:

| Part | Files | Role |
|---|---|---|
| Eager runtime | `extension_cpp/to_flint.py`, `prepare.py`, `ops.py`, `scale.py`, `layers/conv2d.py`, `layers/linear.py`, `db1.py`, `package.py`, `fpatch.py`; `hvai_sim.py` is an alias | Quantized execution layer by layer; reads `fuse_scale_v1` (`scale.py`, `fuse_scale_v1.schema.json`) |
| Graph runtime | `extension_cpp/runtime/`: `extract.py` → `exporter.py` (`trace.py` → `plan.py` v5 → `rewrite.py`) → `loader.py`, with `pcsim.py` as the PC stub | Freezes constants, plans SRAM and weight buffers, writes `.fuse`, runs it on the board |
| Calibration front end | `../Calibration_NPU_ori/Drone/Percentile_Calibration_YOLO26n.py` (v2) | Writes `npu_candidate.yml` and `fuse_scale_v1` JSON |

Optimise these three axes, in this order of priority:

1. **Accuracy.** The gate is **D2**: the mAP50-95 drop against FP32 must be ≤ 0.02, for yolo26n@320 on coco128
   and for the drone model on VisDrone-val. Also track SQNR and cosine similarity for every layer.
2. **Memory and bandwidth at inference.** Track:
   - peak host RSS during export, load and run;
   - the size of `.fuse` plus constants, and the load time;
   - DMA bytes per inference, split into weights and activations;
   - peak SRAM in DB0 and DB1 (`plan.occupancy`) and weight-buffer use (`plan_weights`);
   - the number of FP32 round trips between ops.

   Eager and Graph results must stay **bit-identical**.
3. **Calibration cost.** Track peak RSS and seconds per image, so that calibrating on 500–1000 images is practical.

Measure every change **on its own** before you combine it with others.

## 2. Current state: confirm or correct each row against the code first

| # | Area | Observed behaviour | Where | Why it matters |
|---|---|---|---|---|
| S1 | Weight quantization | Per-output-channel symmetric INT8: `Sw = absmax/127`, round to nearest, clamp to [-128, 127]. No clipping search and no rounding optimisation | `ops.py`, `extract.py` → `static_layer_constants` | Accuracy: this is the main gap that AdaRound and MSE clipping would close |
| S2 | Input scale `Sx` | Dynamic per call by default (`a.abs().max()`). Static if `calib_in_max` is given | `ops.py:~548-585` | Dynamic scales cost a reduction on every call and do not match the graph's static path |
| S3 | Output scale fallback | Without calibration, the code estimates the output range as 5σ (CLT) (`est_acc_max = 5·σ`), or uses first batch × 1.1 for Linear. The multiplier is clamped at `0x7FFFFFFF` | `ops.py:~328, 370, 407` | The output range is silently about 1.66× too large, so roughly 0.7 bit of resolution is lost |
| S4 | SmoothQuant | `smooth_scale` hook exists, but nothing calibrates it, and the code rejects it together with `calib_in_max` | `ops.py:571` | No outlier handling for Linear and attention |
| S5 | Elementwise add/mul (`qlaqlm`) | Scales come from the current tensors on every call. For add, `Sc = (‖a‖∞ + ‖b‖∞)/127` (worst case). For mul, `Sc = ‖a·b‖∞/127` | `ops.py:614-670` | Accuracy: the add output range assumes both maxima line up, so it is too wide. Not calibrated |
| S6 | Constants file | One pickled dict, read with `torch.load(weights_only=False)` and loaded **whole**, possibly twice (in `exporter._load_constants` and `plan.load_constants`). `to_flint(int8=...)` does the same | `exporter.py:39`, `plan.py:117`, `to_flint.py:401` | Memory (two full copies); loading a pickle can execute arbitrary code |
| S7 | SRAM planner | First-fit over DB0 and DB1, with `PER_DB_DEFAULT = 1835008` bytes. Host consumers (add, upsample, maxpool, attention, decode) force an FP32 variant laid out `[C][H][align32(4W)]`. `attn_sram` keeps `P[heads][N][N]` in FP32 | `plan.py` | An FP32 variant takes 4× the space of INT8, so fewer tensors stay resident |
| S8 | Weight buffer | `plan_weights` runs a 0/1 knapsack over `WBUF_LINES = 65536` lines of 32 B. Resident blocks are mode 2; the rest share one scratch slot of size S (mode 1). Addresses are 16-bit | `plan.py:1292-1400` | Every non-resident block is fetched from DRAM again on each inference (`nonres_dma`) |
| S9 | Requant between resident ops | `cat` and S1 chains requant with mode 0 (integer truncation), keyed by consumer geometry, scale, zp and mode | `plan.py:~320` | Truncation adds a −0.5 LSB bias at each hop |
| S10 | Mixed precision | `fp_keep` works in `static`/`nonshared` mode but `_reject_fp_keep_resident` rejects it in `resident` mode (G8) | `exporter.py:53` | Keeping a layer in float costs the bandwidth savings of resident mode |
| S11 | Sigmoid/decode | Sigmoid table persistent in SRAM (≈240 KB) | `plan.py` `PlanF` | Takes SRAM space from activations; check whether an INT8 LUT or a smaller table works |
| S12 | Housekeeping | `* - Copy.py` and `*.bak` files duplicate about 3.8 k lines | `extension_cpp/` | Risk of editing or importing the wrong file |

**Hardware constraints that limit which techniques fit:**
- symmetric INT8 with `W_ZP = 0`;
- per-tensor activations (`x_zp`/`y_zp` appear in the formula, but the schema fixes `act_scheme: symmetric`);
- a 32-bit signed requant multiplier with banker's rounding `>>32`;
- INT32 bias;
- batch 1;
- K ∈ {1,3,5,7} (depthwise K ∈ {3,5,7});
- the 62-block geometry limit and the DMA limit;
- SRAM of 2 × 1.75 MiB;
- a weight buffer of 64 k lines × 32 B with 16-bit addresses.

## 3. Open-source PTQ review

**Before you use these tables:**
1. Check each row against the current upstream docs and release notes: ORT, PyTorch AO/torchao, AIMET, AMD Quark,
   OpenVINO NNCF, Intel Neural Compressor, TensorRT Model Optimizer, PPQ, Brevitas, MQBench, LiteRT.
2. Note the version you checked.
3. Fix anything that is wrong or out of date. Mark option names that a release renamed or removed.

### 3a. Summary of the options in each tool

| Tool (licence) | Input → target | Activation calibrators | Weight and rounding algorithms | Granularity and data types | Mixed precision and debugging | Memory controls during calibration | What to borrow here |
|---|---|---|---|---|---|---|---|
| **ONNX Runtime quantization** (MIT) | ONNX → CPU/GPU, QNN, OpenVINO, TensorRT EPs | MinMax, Entropy (KL), Percentile, Distribution | RTN; SmoothQuant through INC; 4-bit weight-only `MatMulNBits` (RTN, HQQ, GPTQ) | QDQ or QOperator; U8/S8, U16/S16, some 4-bit; per-tensor or per-channel; symmetric switches | `nodes_to_exclude`, `op_types_to_quantize`, `TensorQuantOverrides`; `qdq_loss_debug` (weight and activation matching, SQNR) | `CalibMaxIntermediateOutputs`, `CalibStridedMinMax`, moving-average min/max, `use_external_data_format` | **Reference option set**; the SQNR debugger; `TensorQuantOverrides` as the model for a per-layer override file |
| **PyTorch AO / torchao, PT2E** (BSD) | PyTorch → ExecuTorch, XNNPACK, x86 Inductor | MinMax, MovingAverage, Histogram (MSE search), per-channel observers | RTN; GPTQ and AWQ in torchao (for LLMs) | Backend `Quantizer` API; per-tensor or per-channel; symmetric or asymmetric | Numeric suite for comparing layers | Observers keep only running stats or a histogram | `HistogramObserver` as an MSE baseline; `Quantizer` as a cleaner way to mark which ops quantize |
| **Qualcomm AIMET** (BSD) | PyTorch, ONNX → QNN/SNPE | TF (min-max), TF-Enhanced (MSE), Percentile | **CLE, bias correction, AdaRound**, Seq-MSE, BN re-estimation, AutoQuant | Per-tensor or per-channel; 4/8/16-bit; encodings JSON | **Layer sensitivity and AMP**; QuantSim emulates HW rounding | One layer at a time; cached activations for AdaRound | **Fits best**: changes only weights and scales, so `W_ZP = 0` still holds |
| **AMD Quark / Vitis AI** (MIT/Apache) | ONNX QDQ, PyTorch → Ryzen AI NPU, DPU | MinMax, Percentile, **MinMSE**, Entropy, NonOverflow | CLE, **AdaRound, AdaQuant**, bias correction, SmoothQuant, GPTQ, AWQ | Power-of-two or float scales; INT8/INT4/BF16 | Mixed precision; accuracy analysis per layer | Same as ORT (it calibrates through ORT) | **Closest analogue**: NPU-first and ONNX-centric |
| **OpenVINO NNCF** (Apache) | OpenVINO IR, ONNX, PyTorch | MinMax, Mean-MinMax, Quantile, range search | **FastBiasCorrection**, BiasCorrection, SmoothQuant, AWQ, GPTQ, scale estimation | Presets (performance = symmetric); per-channel weights | **Accuracy-aware quantization** (reverts the worst ops first); `ignored_scope` | `subset_size`; caches statistics and reuses them | Accuracy-aware revert, which maps onto generating `fp_keep` automatically |
| **Intel Neural Compressor** (Apache) | PyTorch, ONNX, TF | MinMax, KL, Percentile | SmoothQuant (auto α), GPTQ, AWQ, AutoRound, RTN | INT8, INT4, FP8 | Accuracy-driven **tuning loop** with a time budget | Sample-size setting | Auto-tuned SmoothQuant α; the tuning loop |
| **NVIDIA TensorRT Model Optimizer** (Apache) | PyTorch, ONNX → TensorRT | Max, Entropy, Percentile, MSE | SmoothQuant, AWQ, AutoQuantize | INT8, FP8, INT4, NVFP4; per-tensor, per-channel or per-block | `AutoQuantize` searches the format of each layer under a budget | The ONNX path calibrates through ORT | A template for searching per-layer settings under a budget |
| **PPQ / OpenPPL** (Apache) | ONNX → TRT, NCNN, SNPE | MinMax, KL, Percentile, MSE, Isotone | Layerwise equalization, bias correction, AdaRound, LSQ-PTQ, BRECQ | `QuantizationPolicy` per platform | **Error analysis per layer and across the graph** | Executor streams batches | Error-analysis tools; a policy object per platform |
| **Brevitas** (BSD) | PyTorch → QONNX, FINN | Stats, Percentile, MSE | Bias correction, activation equalization, **GPTQ, GPFQ**, learned rounding | Any bit width, minifloat | Manual configuration | — | GPFQ; research below 8 bits |
| **MQBench** (Apache) | PyTorch → many backends | Various | AdaRound, **BRECQ, QDrop** | Matched to each backend | — | — | Reference BRECQ and QDrop implementations |
| **TFLite / LiteRT** (Apache) | TF/JAX → TFLite | MinMax over a representative dataset | RTN | Symmetric per-channel weights, asymmetric activations, a 16×8 mode | Quantization debugger | — | The **full-integer graph** as the target end state |

### 3b. ONNX Runtime options mapped onto this library

Check the names against the installed `onnxruntime.quantization` version: `quantize_static`,
`StaticQuantConfig`, `extra_options`.

| ORT option | What it does | Equivalent here | Action |
|---|---|---|---|
| `calibrate_method` (MinMax, Entropy, Percentile, Distribution) | How activation ranges are computed | MinMax and Percentile, per layer group, in the Drone v2 script | Add Entropy (KL), MSE and EMA calibrators; choose one per layer by SQNR |
| `CalibMovingAverage`, `CalibMovingAverageConstant` | An EMA of the min/max of each batch | None | Add it as a cheap, outlier-robust option |
| `CalibMaxIntermediateOutputs`, `CalibStridedMinMax` | Limit memory: ORT exposes every tensor as an output | All layers are hooked at once | **Strided calibration** (a subset of layers per pass); report peak RSS |
| `CalibTensorRangeSymmetric`, `ActivationSymmetric`, `WeightSymmetric` | Symmetric grids | Always symmetric | Matches the HW. No change |
| `per_channel` | Per-channel weight scales | Always per output channel | Matches |
| `activation_type`, `weight_type`, `TensorQuantOverrides` | Data type, scale and symmetry for each tensor | `fp_keep` only (FP32 or INT8) | A **per-layer override file** modelled on `TensorQuantOverrides` |
| `reduce_range` | 7-bit weights | None | Reject: the multiplier is 32-bit |
| `quant_format` (QDQ or QOperator) | Float ops with Q/DQ nodes, or fused integer ops | Effectively QOperator (custom fused ops) | Optional QDQ-ONNX export for interop (Phase 5) |
| `QDQKeepRemovableActivations` | Keeps Q/DQ around ReLU/Clip | SiLU is merged in `to_flint(purpose="graph")` | Check that the requant uses the range **after** SiLU |
| `MinimumRealRange` | Floors tiny ranges | Floor of 1e-6 (Drone v2), 1e-8 in `ops.py` | Use a larger floor for dead channels |
| `QDQDisableWeightAdjustForInt32Bias` | Adjusts `Sw` so the INT32 bias does not overflow | No check | **Add an INT32 bias overflow check** |
| `nodes_to_exclude`, `op_types_to_quantize` | Keep some ops in float | `fp_keep`, `npu_candidate.yml` | Generate `fp_keep` automatically; lift G8 |
| `SmoothQuant`, `SmoothQuantAlpha`, `SmoothQuantFolding` | Moves activation outliers into the weights | Hook only (S4) | Calibrate α and fold it into the previous layer so it works with a static `Sx` |
| `use_external_data_format` | Stores weights outside the protobuf | Pickle, loaded whole (S6) | Safetensors or mmap (Phase 4) |
| `quant_pre_process` | Shape inference, graph optimisation, BN folding | `model.fuse()`, `trace_freeze`, `probe_shapes` | Check that BN is folded before weight statistics are taken |
| `qdq_loss_debug` | Compares float and quantized tensors layer by layer | `profile_layers`, `fpatch`, `pcsim` | Build **one SQNR report** tool that covers both paths |
| `MatMulNBitsQuantizer` | 4-bit weight-only quantization for LLMs | None | Out of scope, unless you reuse GPTQ as an INT8 rounding optimiser |

### 3c. Fit of each technique on this NPU

| Technique | Fixes | Offline cost | Format or HW change | Fit | Expected gain | Memory effect |
|---|---|---|---|---|---|---|
| Percentile, MSE, KL or EMA activation clipping | Ranges dominated by outliers | Low | No | ✅ | Medium–high | None |
| Calibrated add/mul scales (S5) | Add output range too wide | Low | No (static AC/BC) | ✅ | Medium on residual paths | Removes a reduction per call |
| MSE/L_p weight clipping per channel | Weight outliers | Low | No | ✅ | Low–medium | None |
| CLE | Unbalanced channels, depthwise layers | Low | No | ✅ only across ReLU/identity, because SiLU is not homogeneous | Medium for depthwise | None |
| Bias correction | Mean shift caused by quantization | Low | No (folds into `bias_q`) | ✅ | Low–medium; also cancels the mode-0 truncation bias (S9) | None |
| AdaRound, AdaQuant, BRECQ, QDrop | Weight rounding error | Medium (~1 k images) | No (ships through `hvai_int8_fused_v1`) | ✅ | Medium–high | None |
| SmoothQuant, activation equalization | Outliers in Linear and attention | Low | No | ✅ once S4 is resolved | High for attention | None |
| Mixed precision driven by sensitivity | Hand-picked `fp_keep` | Medium | G8 for `resident` mode | ✅ | Makes D2 reachable | Every kept layer costs SRAM and DMA, so give the search a budget |
| Round-half-even instead of truncation in mode-0 requant | −0.5 LSB bias at each hop | — | HW check | ⚠️ | Low–medium | None |
| Asymmetric activations after SiLU | Half the grid is unused | Low | `fuse_scale_v2` plus a board check | ⚠️ | Up to 1 bit | None |
| INT16 for a few tensors (16×8) | Precision of critical tensors | Low | HW support | ⚠️ check first | High where it applies | 2× for those tensors |
| GPTQ, AWQ, HQQ, rotation (QuaRot/SpinQuant) | Low-bit weights or transformer outliers | Medium | INT4 or a Hadamard op | ❌ low priority | — | — |
| Power-of-two scales | Requant cost | — | — | ➖ not needed | — | — |

## 4. Tasks

### Phase 0: Baseline and harness
1. Record FP32 and current INT8 mAP50-95 for both models, on Eager, Graph `static` and Graph `resident`. Record
   every metric in §1. Read DMA and timing with `get_npu_dma_*_total` and `get_npu_timing_us`, SRAM with
   `plan.occupancy`, and the weight buffer with the `plan_weights` output (`res_dma`, `nonres_dma`,
   `used_lines`).
2. Build a **fake-quant simulator that is exact to the HW**, in PyTorch. It must model banker's `>>32`, the
   `0x7FFFFFFF` clamp, INT32 bias, mode-0 truncating requant, `qlaqlm` AC/BC with `<<23`, and both requant grids
   (single and per-channel). Prove it matches `pcsim` bit for bit. Every offline algorithm optimises against this
   simulator.
3. Build one **SQNR report** tool in the style of ORT `qdq_loss_debug`. It covers weights and activations, lists
   the worst layers first, and runs on both paths.

### Phase 1: Calibration (parity with ORT)
4. Move calibration into `extension_cpp/calib/` with a CLI. The calibrators are pluggable: `absmax`,
   `percentile`, `ema`, `entropy`, `mse`. Each runs in a single streaming pass over int64 histograms.
5. Let the user choose where statistics come from: an FP32 reference run, or a sequential run with the NPU on.
   Compare the two on D2.
6. For each layer, choose the calibrator and the requant grid by output SQNR.
7. Add a per-layer **override file** in the spirit of ORT `TensorQuantOverrides`: method, percentile, grid, fixed
   range, keep FP. Validate it in `scale.validate_scale`.
8. **Calibrate `qlaqlm` add and mul** (S5). Store static input and output ranges and freeze AC/BC. Measure the
   SQNR on residual adds before and after.

### Phase 2: Offline algorithms (no format change)
9. Remove the 5σ CLT and first-batch × 1.1 fallbacks from production paths. If a calibration value is missing,
   raise `RuntimeError`.
10. Add per-channel MSE weight clipping.
11. Add CLE, only where it is valid, followed by bias correction. Bias correction also compensates for the
    mode-0 truncation bias (S9).
12. Add AdaRound, or BRECQ/QDrop over blocks, writing `hvai_int8_fused_v1`. The NPU result must be bit-exact
    with the simulator.
13. Calibrate SmoothQuant for `HVAILinear` and the attention `qkv` layer, folded into the previous layer and
    compatible with a static `Sx`.
14. Generate `fp_keep` automatically: rank layers by single-layer sensitivity, then select greedily or by
    knapsack under D2 **and** an SRAM/DMA budget, in the style of NNCF accuracy-aware quantization. Record a
    `reason` for each entry.
15. Add an INT32 bias overflow check and a check for requant multipliers that saturate at `0x7FFFFFFF`. When a
    multiplier saturates, try a pre-shift or a split multiplier before falling back.

### Phase 3: Changes that need a format or HW check
16. Check on the board whether `x_zp`/`y_zp` work with `normal_onoff=1`. If they do, write `fuse_scale_v2` for
    asymmetric activations after SiLU, and keep reading v1.
17. Check whether the NPU or GPGPU supports INT16 activations, or round-half-even in mode-0 requant.
18. **G8**: allow `fp_keep` in `resident` mode.

### Phase 4: Memory and bandwidth
19. **Constants (S6).** Replace the pickle with safetensors, or `torch.load(weights_only=True, mmap=True)`, plus a
    JSON header. Load the file once and share it between `exporter` and `plan`, and apply the same change to
    `to_flint(int8=...)`. Report peak RSS during export and load.
20. After loading `.fuse`, free the host copies of constants that are already on the device. Use lazy or mmap
    loading where TorchScript allows it.
21. **Fewer FP32 variants in SRAM (S7).** Move host consumers into INT8 resident ops:
    - add with requant (this depends on task 8);
    - nearest ×2 upsample;
    - concat;
    - maxpool.

    Measure each one with `plan.occupancy`.
22. **Attention scratch.** Tile `P[heads][N][N]` by query block, or store it as INT16/FP16. Check the accuracy
    effect with the SQNR tool.
23. **Weight buffer (S8).** Report `nonres_dma` for each model. Try these, one at a time:
    - ordering layers by reuse distance;
    - two scratch slots instead of one;
    - prefetching weights during the previous layer.

    Accept a change only if it lowers DMA bytes per inference without changing the result.
24. **Sigmoid table (S11).** Measure the SQNR of an INT8 LUT or a shorter table against the 240 KB table, and
    the SRAM it frees.
25. **Eager parity.** Precompute `bias_q`, `per_ch_scale` and `scale_q32` at load time. Make static `Sx` the
    default when a scale file exists. In the conv hot paths (`_conv2d_npu_float_cached`, `_conv1x1_npu_core`):
    - round and clamp in place;
    - reuse buffers;
    - remove `.contiguous()` calls that are not needed;
    - preallocate outputs instead of calling `torch.cat`.

    Free the FP32 weights after `_prepare_npu`.

### Phase 5: Calibration memory and interop
26. **Strided calibration.** Hook only a subset of layers per pass, run under `torch.inference_mode()`, and
    report peak RSS and seconds per image for 256, 512 and 1000 images.
27. Optional: **QDQ-ONNX export, plus import of ORT, Quark and AIMET encodings** into `fuse_scale`. This lets you
    compare third-party calibrators with ours on the same graph. Keep it only if the comparison shows it is
    useful.
28. Delete the `* - Copy.py` and `*.bak` files (S12), after you have confirmed that nothing imports them.

## 5. Constraints

- **Formula.** Keep the weight formula: symmetric, `W_ZP = 0`, `Sw = range/127`, clamp to [-128, 127].
  Algorithms may change **which** `w_q` and `Sw` you choose, not the formula.
- **Bit-exactness.** Eager and Graph results must stay bit-identical, `pcsim` must match the board, and the
  existing tests must keep passing.
- **Errors.** Never fall back silently: raise `RuntimeError`, `ExportError` or `RuntimeLoadError`.
- **Op schema.** The C++ op schema is the source of truth. Change `schema.py` only together with the C++ side and
  the S1 table.
- **File formats.**
  - Old `fuse_scale_v1` files and old constants files must still load, or fail with a message that says to
    re-extract.
  - New fields go into `fuse_scale_v2`, updated together with its JSON schema and `validate_scale`.
- **Data.** Keep calibration data separate from evaluation data, and record a real `images_sha256`.
- **Defaults.** A new technique sits behind an option until it passes D2. Only then can it become the default.

## 6. Deliverables

1. **Design note.** It lists the techniques and ORT options you adopted and the ones you rejected, with a reason
   for each, and includes the corrected §3 tables with the upstream versions you checked.
2. **Code.** Each technique sits behind an option and has a unit test that runs in PC simulation.
3. **Results table.** One per model and per path (Eager, Graph `static`, Graph `resident`):

   | Change | mAP50-95 | Δ vs FP32 | SQNR min/median | Peak RSS (export/load/run) | `.fuse` + constants | DMA/infer (W/A) | SRAM peak DB0/DB1 | WBUF used / nonres DMA | Latency | Calib RSS, s/img |
   |---|---|---|---|---|---|---|---|---|---|---|

4. **Specs.** Updated `fuse_scale` and constants specs and schemas, if any format changed.
5. **Recommended default pipeline.** A starting point to confirm or change with your results:
   1. choose a calibrator per layer by SQNR;
   2. calibrate the add/mul scales;
   3. CLE, then bias correction;
   4. MSE weight clipping;
   5. AdaRound;
   6. automatic `fp_keep` under a budget, usable in `resident` mode;
   7. static `Sx`;
   8. more INT8-resident ops;
   9. mmap'd safetensors constants;
   10. a tuned weight-buffer plan.
