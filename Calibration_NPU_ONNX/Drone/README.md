# `Percentile_MinMax_ONNX_Calibration_YOLO26n.py`: per-layer-group INT8 calibration of YOLO26n for the HVAI NPU

This script runs post-training quantization (PTQ) calibration for YOLO26n trained on VisDrone. It measures the
activation range of every NPU conv layer and writes them to a `fuse_scale_v1` scale file. The HVAI NPU simulator
(`hvai_sim.to_flint(calib=...)`) and the NPU toolchain read that file to set the INT8 scales.

Each layer gets the calibration method that suits its role (MinMax or Percentile). The statistics and the
percentile thresholds come from **ONNX Runtime quantization** (`onnxruntime.quantization.calibrate`, MIT license).

> A comparison with the original script (`Percentile_Calibration_YOLO26n_ori.py`) is in
> [README_comparison.md](README_comparison.md).

---

## 1. Quick start

Run from the folder that contains `Drone/`:

```powershell
python ./Drone/Percentile_MinMax_ONNX_Calibration_YOLO26n.py --model ./Drone/yolo26_2026-07-06_tiling.pt --data E:/Indonisiya/train_model/datasets/VisDrone/images/val/ --calib 68
```

Then evaluate with the simulator:

```python
hvai_sim.to_flint(model.model, npu="./Drone/npu_candidate.yml", calib="./Drone/calibration_scale/68/drone_scale.json")
```

`yolo26n_hvai_sim_int8_for_list.py` runs this for every folder in `calibration_scale/`.

> **Output path.** The current version ignores `--out` for the scale file. It writes to
> `E:/.../Percentile_Scale_ONNX/Drone/calibration_scale/<folder>/drone_scale.json`, where `folder = 548` is set in
> `main()` (lines 455–464). Set `folder` to the `--calib` value before each run, or restore the commented-out
> `with open(args.out, "w")` block. `--out` still decides where the ONNX model goes when `--onnx` is not given.

---

## 2. Workflow

### 2.1 Overview

```mermaid
flowchart TD
    A[".pt weights (--model)"] --> B["Ultralytics YOLO<br/>model.fuse(): fold BatchNorm into Conv"]
    C["image folder (--data)"] --> D["pick_images()<br/>sorted, or --seed sample<br/>SHA-256 of names and bytes"]
    E["npu_candidate.yml (--npu)"] --> F["read_npu_list()<br/>102 conv layers, imgsz check"]
    B -. "--regen-npu" .-> E
    F --> G["group_of(): regex → layer group<br/>first_conv / box_output / cls_output / attention / backbone_neck"]

    B --> H{"--stats"}
    H -- "ort (default)" --> I["export_onnx()<br/>torch.onnx.export, opset 17"]
    I --> J["map_conv_nodes()<br/>layer path ↔ ONNX Conv node (SHA-1 of weights)"]
    J --> K["add each conv input/output as a graph output<br/>onnxruntime.InferenceSession, CPU, ORT_DISABLE_ALL"]
    D --> L["preprocess(): LetterBox 320, pad 114<br/>BGR→RGB, /255, NCHW float32"]
    L --> K
    H -- "npu" --> M["hvai_sim.to_flint() + forward hooks<br/>model.predict()"]
    D --> M

    K --> N["GroupCalibrator.collect() — once per image"]
    M --> N
    G --> N
    N --> O["running abs-max<br/>input: per tensor, output: per channel"]
    N --> P["ORT HistogramCollector (percentile, symmetric)<br/>one per percentile value; Percentile groups only"]
    O --> Q["GroupCalibrator.ranges()"]
    P --> Q
    Q --> R["fuse_scale_v1 document + metadata"]
    R --> S["validate_scale() (extension_cpp.scale)"]
    S --> T["drone_scale.json"]
```

### 2.2 Step by step

| # | Step | Function | What happens |
|---|---|---|---|
| 1 | Parse arguments | `parse_args`, `layer_groups` | Applies `--pct`, `--pct-attn`, `--pct-cls` to `LAYER_GROUPS` and checks that each percentile is in (0, 100]. |
| 2 | Environment check | `main` | Prints the ultralytics, torch and onnxruntime versions; exits if onnxruntime is missing. Warns if `--data` looks like a validation split. |
| 3 | Load the model | `main` | SHA-256 of the weights file, then `YOLO(...)` and `fuse()` (Conv + BatchNorm folded, as the NPU sees them). |
| 4 | Choose the images | `pick_images` | Keeps image extensions only and sorts by name. Takes the first `--calib` images, or a random sample with `--seed`. Hashes the file names and bytes for reproducibility. |
| 5 | NPU layer list | `read_npu_list` (`regen_npu_list` with `--regen-npu`) | Reads the conv layers the NPU runs. The regenerate option hooks every `nn.Conv2d` and records the ones called in one forward pass, warning about convs the NPU cannot run (`conv_eligibility`). |
| 6 | Assign groups | `GroupCalibrator.__init__`, `group_of` | Each layer path takes the first matching regex in `LAYER_GROUPS`. One ORT `HistogramCollector` is created for each distinct percentile. |
| 7 | Collect activations | `ort_source` or `npu_source` | A generator that yields `{layer: (conv input, conv output)}` for one image at a time, so only one image's activations are in memory. |
| 8 | Accumulate statistics | `GroupCalibrator.collect` | Updates the running abs-max for every layer. For Percentile groups, it also feeds the input tensor and each output channel to the ORT histogram. |
| 9 | Compute ranges | `GroupCalibrator.ranges` | MinMax: abs-max. Percentile: `min(percentile threshold, abs-max)`. Both are multiplied by `--margin` and floored at `1e-6`. |
| 10 | Report | `main` | Prints "range / MinMax" per group (in and out), showing how much each group was clipped. |
| 11 | Write | `main` | Builds the `fuse_scale_v1` document with full metadata, validates it, and writes the JSON. |

### 2.3 Layer groups

`LAYER_GROUPS` is checked from top to bottom; the first regex that matches wins.

| Group | Regex | Layers | Method | Reason |
|---|---|---|---|---|
| `first_conv` | `^model\.0\.conv$` | 1 | MinMax | The input is a normalized image in [0, 1] with no outliers. Clipping it loses image information for every layer after it. |
| `box_output` | `^model\.\d+\.(one2one_)?cv2\.\d+\.2$` | 3 | MinMax | Box regression outputs: large values are real distances, so clipping them moves boxes. |
| `cls_output` | `^model\.\d+\.(one2one_)?cv3\.\d+\.2$` | 3 | Percentile 99.9 | Class logits have long tails, and the sigmoid saturates for large values, so a tighter clip gives finer resolution where scores are decided. |
| `attention` | `\.attn\.` | 6 | Percentile 99.99 | Attention projections (qkv, proj, pe) have a few outliers. |
| `backbone_neck` | `.*` | 89 | Percentile 99.99 | All other convs: cut rare outliers but keep most of the range. |

### 2.4 How a range is computed

For layer *L* with input *x* (N, C<sub>in</sub>, H, W) and output *y* (N, C<sub>out</sub>, H, W), over all calibration
images:

| | MinMax groups | Percentile groups (p) |
|---|---|---|
| `in.max` (one per tensor) | max \|x\| | min( P<sub>p</sub>(\|x\|), max \|x\| ) |
| `out.max[c]` (one per channel) | max \|y<sub>c</sub>\| | min( P<sub>p</sub>(\|y<sub>c</sub>\|), max \|y<sub>c</sub>\| ) |

Then `range = max(range × margin, 1e-6)`. The INT8 scale used later is `range / 127` (symmetric, zero point 0).

P<sub>p</sub> is computed by ORT's `HistogramCollector(method="percentile", symmetric=True)`:
1. **Collect.** It builds a histogram of |value| for each key (`"<layer>|in"`, `"<layer>|out|<c>"`), starting with
   `--bins` (2048) bins. When a later image has a larger maximum, ORT adds bins of the same width instead of
   rebuilding the histogram, so a single pass over the images is enough.
2. **Compute.** It normalizes the histogram into a CDF and takes the first bin edge where the CDF reaches p / 100.
   ORT returns a `(low, high)` pair, so the script uses `max(|low|, |high|)` and caps it at the abs-max.

---

## 3. Technologies used

| Technology | License | Where it is used | Purpose |
|---|---|---|---|
| **Ultralytics YOLO** | AGPL-3.0 | `YOLO()`, `fuse()`, `LetterBox`, `predict()` | Loads YOLO26n, folds BN into Conv, uses the same letterbox preprocessing as inference |
| **PyTorch** | BSD-3 | `nn.Conv2d`, `register_forward_hook`, `torch.onnx.export` | Model graph, layer discovery, hooks for `--stats npu` and `--regen-npu`, ONNX export |
| **torch.onnx (legacy TorchScript exporter)** | BSD-3 | `export_onnx` | Exports the fused FP32 model (opset 17, constant folding). `dynamo=False` keeps the weight tensors and Conv nodes one-to-one with the PyTorch modules. The Detect head is switched to `export=True, format="onnx"`, as Ultralytics' own exporter does. |
| **ONNX** | Apache-2.0 | `onnx.load`, `numpy_helper`, `helper.make_tensor_value_info` | Graph editing: finds each Conv node and adds its input and output tensors as graph outputs |
| **ONNX Runtime** | MIT | `InferenceSession` (CPUExecutionProvider) | Runs the FP32 graph and returns every conv activation in one `run()` call. `ORT_DISABLE_ALL` turns off graph optimizations so the added tensors are not fused away (ORT's own calibrators do the same). |
| **ONNX Runtime quantization** | MIT | `onnxruntime.quantization.calibrate.HistogramCollector` | Percentile calibration: histogram collection, dynamic histogram widening, CDF threshold. The MinMax groups reproduce `MinMaxCalibrater(symmetric=True)`. |
| **hvai_sim** | internal | `to_flint` (`--stats npu`) | HVAI NPU simulator; optional source of activations with the NPU path on |
| **extension_cpp.scale** | internal | `validate_scale` | Checks the `fuse_scale_v1` schema before the file is written |
| **OpenCV** | Apache-2.0 | `cv2.imread` | Reads images (BGR) |
| **NumPy** | BSD-3 | throughout | Abs-max, per-channel reductions, array conversion |
| **PyYAML** | MIT | `read_npu_list`, `regen_npu_list` | Reads and writes `npu_candidate.yml` |
| **hashlib** (SHA-256, SHA-1) | Python stdlib | `pick_images`, `main`, `map_conv_nodes` | Hashes the weights and images for the metadata; SHA-1 of the weight bytes maps a PyTorch conv to its ONNX node |
| **argparse, re, json, datetime, random** | Python stdlib | throughout | Command line, group regexes, output, timestamp, seeded sampling |

### 3.1 Why ONNX Runtime for the statistics

- **FP32 statistics, no simulator clipping.** With the NPU simulation on and no calib file, hvai_sim uses a fallback
  output scale. On 8 images, the NPU-on maximum was only 0.76–0.88 of the FP32 maximum on the first conv and the box
  outputs. Calibrating on FP32 activations, as ORT, TensorRT and OpenVINO do, avoids freezing that clipping into
  the scale file. `--stats npu` remains available to compare.
- **One run per image gives every layer.** Adding the conv tensors as graph outputs returns all 102 inputs and outputs
  from a single `sess.run()` with no Python hooks.
- **A maintained, MIT-licensed percentile implementation** whose dynamic histogram removes the separate abs-max
  pass.
- **Checked against PyTorch.** On 4 images, the ORT activations matched PyTorch FP32 to a relative difference of
  4.6e-6.

### 3.2 Mapping PyTorch layers to ONNX nodes

ONNX node names do not reliably keep the PyTorch module path. `map_conv_nodes` therefore converts each NPU layer's
weight to float32 bytes and hashes it with SHA-1 together with its shape. It then hashes every ONNX Conv initializer
the same way, and pairs layers and nodes on equal hashes. If any NPU layer has no matching node, the script stops
with an error.

---

## 4. Command-line options

| Option | Default | Meaning |
|---|---|---|
| `--model` | required | FP32 `.pt` weights |
| `--data` | required | Folder of calibration images |
| `--calib` | 68 | Number of calibration images |
| `--seed` | none | Random sample with this seed; without it, the first `--calib` files sorted by name |
| `--imgsz` | 320 | Input size (must match `npu_candidate.yml`) |
| `--npu` | `./Drone/npu_candidate.yml` | NPU layer list |
| `--regen-npu` | off | Rebuild `--npu` from the model first |
| `--out` | `./Drone/drone_scale.json` | Output scale file (ignored in the current version, see §1) |
| `--onnx` | next to `--out`, `<model>_fp32.onnx` | Where to write the exported ONNX model |
| `--stats` | `ort` | `ort`: ONNX Runtime FP32. `npu`: hvai_sim with the NPU on |
| `--bins` | 2048 | Initial histogram bins |
| `--pct` | 99.99 | Percentile of `backbone_neck` |
| `--pct-attn` | 99.99 | Percentile of `attention` |
| `--pct-cls` | 99.9 | Percentile of `cls_output` |
| `--margin` | 1.0 | Multiplier on every range |
| `--out-scale-mode` | `single` | `single` or `per_channel`, recorded in the file |
| `--dataset-name`, `--model-name`, `--variant` | `VisDrone2019-DET-val`, `yolo26n`, `drone` | Metadata only |

---

## 5. Output: `fuse_scale_v1`

```jsonc
{
  "format": "fuse_scale_v1",
  "model": "yolo26n", "variant": "drone", "imgsz": 320,
  "weights": { "file": "yolo26_2026-07-06_tiling.pt", "sha256": "…" },
  "calib": {
    "tool": "onnxruntime.quantization.calibrate (HistogramCollector percentile / symmetric MinMax)",
    "tool_version": "1.32.0",
    "dataset": "VisDrone2019-DET-val", "n_images": 68, "images_sha256": "…",
    "preprocess": "letterbox 320x320 pad 114, BGR->RGB, /255, NCHW float32",
    "out_method": "per-group: minmax | percentile (per channel)",
    "out_method_args": { "stats": "onnxruntime FP32", "margin": 1.0, "num_bins": 2048,
                         "groups": [ … ], "layer_group": { "model.0.conv": "first_conv", … } },
    "in_method": "per-group: minmax | percentile (per tensor)",
    "in_method_args": { "margin": 1.0, "num_bins": 2048 },
    "out_granularity": "channel"
  },
  "act_scheme": "symmetric",
  "out_scale_mode": "single",
  "fp_keep": [],
  "layers": {
    "model.0.conv": { "op": "conv2d", "in": { "max": 1.0 }, "out": { "max": [ /* one per output channel */ ] } }
    // … 102 layers
  },
  "created": "2026-12-18T…"
}
```

| Field | Granularity | NPU meaning |
|---|---|---|
| `in.max` | one per tensor | Input activation scale = `in.max / 127` |
| `out.max` | one per output channel | Output scale. With `out_scale_mode: single` the NPU uses one value per layer; with `per_channel` it uses each one. |
| `act_scheme` | file | Symmetric INT8, zero point 0 |

---

## 6. Performance and memory

| Item | Value |
|---|---|
| Passes over the images | 1 |
| Activations in memory | One image at a time (generator) |
| Histogram state | One histogram per Percentile tensor input and per output channel, starting at 2048 bins |
| Run time, 68 images (CPU) | About 49 s, including the ONNX export |
| Extra file | `<model>_fp32.onnx` (about 9.6 MB) |

---

## 7. Results

mAP50 on VisDrone val with hvai_sim INT8 for different numbers of calibration images
(`calibration_scale/result_with_inmax.txt`):

| Images | 2 | 4 | 8 | 17 | 34 | 68 | 137 | 274 | 548 |
|---|---|---|---|---|---|---|---|---|---|
| mAP50 | 0.1673 | 0.1675 | 0.1679 | 0.1690 | 0.1685 | **0.1692** | 0.1680 | 0.1678 | 0.1688 |

mAP50 hardly changes above about 17 images. The calibration images come from the evaluation split (val), so these
numbers are slightly optimistic; calibrate on train for a clean measurement.

---

## 8. Known issues and limitations

| Issue | Effect | Fix |
|---|---|---|
| Output path hard-coded, `folder = 548` | `--out` is ignored, and a run with another `--calib` overwrites the 548 folder unless `folder` is edited | Use `args.out` again, or derive `folder` from `args.calib` |
| Docstring says "run from Percentile_Scale/" | The script now lives in `Percentile_Scale_ONNX/` | Update the docstring |
| `torch.onnx.export(dynamo=False)` | Deprecated in recent torch; may be removed later | Keep a pinned torch, or switch to the dynamo exporter and re-check `map_conv_nodes` |
| Calibration on val | Optimistic mAP | Point `--data` at `VisDrone/images/train/` |
| Identical weights in two convs | Both map to the first matching node (`setdefault`) | Not seen in YOLO26n; `map_conv_nodes` would need node-order matching |
| Inputs are per tensor only | Follows the NPU constraint | — |
