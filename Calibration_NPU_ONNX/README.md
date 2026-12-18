# YOLO26n (VisDrone) PTQ calibration: `Percentile_MinMax_ONNX_Calibration_YOLO26n.py` vs `Percentile_Calibration_YOLO26n_ori.py`

Both scripts calibrate the INT8 activation ranges of YOLO26n for the HVAI NPU. Each one covers the conv layers listed in
`npu_candidate.yml` and writes a `fuse_scale_v1` scale file (`drone_scale.json`). `hvai_sim.to_flint(calib=...)`
reads that file.

| File | Role |
|---|---|
| `Percentile_Calibration_YOLO26n_ori.py` | **Original.** One percentile (99.99) for every layer. Statistics come from the hvai_sim NPU simulation with the NPU on. |
| `Percentile_MinMax_ONNX_Calibration_YOLO26n.py` | **New.** A calibration method per layer group (MinMax or Percentile). Statistics and ranges come from ONNX Runtime quantization (MIT). |
| `npu_candidate.yml` | NPU conv layer list (102 layers, in call order) |
| `yolo26n_hvai_sim_int8_for_list.py` | Runs VisDrone val with each `calibration_scale/<N>/drone_scale.json` and appends mAP50 to `calibration_scale/result_with_inmax.txt` |
| `calibration_scale/<N>/drone_scale.json` | Scale files from the new script, calibrated on N = 2 … 548 images |
| `yolo26_2026-07-06_tiling_fp32.onnx` | FP32 ONNX model that the new script exports (`--stats ort`) |

---

## 1. How to run

Run both from the folder that contains `Drone/`.

```powershell
python ./Drone/Percentile_Calibration_YOLO26n_ori.py --model ./Drone/yolo26_2026-07-06_tiling.pt --data E:/Indonisiya/train_model/datasets/VisDrone/images/val/ --calib 68
```

```powershell
python ./Drone/Percentile_MinMax_ONNX_Calibration_YOLO26n.py --model ./Drone/yolo26_2026-07-06_tiling.pt --data E:/Indonisiya/train_model/datasets/VisDrone/images/val/ --calib 68
```

For the original script, `--data` must end with `/`, because it builds the file paths as `image_dir + filename`.

> **Output path of the new script.** In the current version, the file is written to the hard-coded path
> `Drone/calibration_scale/<folder>/drone_scale.json`, with `folder = 548` set in `main()` (lines 455–464).
> `--out` is ignored for the scale file; it is still used to place the ONNX model when `--onnx` is not given. To run
> the sweep, edit `folder` so it matches `--calib`. To restore normal behaviour, put back the commented-out
> `with open(args.out, "w")` block.

### Options of the new script

| Option | Default | Meaning |
|---|---|---|
| `--model` | required | FP32 `.pt` weights |
| `--data` | required | Folder of calibration images |
| `--calib` | 68 | Number of images |
| `--seed` | none | Random sample with this seed. Without it, the script takes the first `--calib` files sorted by name. |
| `--imgsz` | 320 | Input size |
| `--npu` | `./Drone/npu_candidate.yml` | NPU layer list to read |
| `--regen-npu` | off | Rebuild `--npu` from the model first |
| `--stats` | `ort` | `ort`: FP32 activations from ONNX Runtime. `npu`: activations from the hvai_sim NPU simulation. |
| `--bins` | 2048 | Initial histogram bins (ORT `CalibNumBins`) |
| `--pct` / `--pct-attn` / `--pct-cls` | 99.99 / 99.99 / 99.9 | Percentile overrides for backbone_neck / attention / cls_output |
| `--margin` | 1.0 | Multiplier applied to every range |
| `--out-scale-mode` | `single` | `single` or `per_channel`; recorded in the file |
| `--out`, `--onnx` | `./Drone/drone_scale.json`, next to `--out` | Output paths (see the note above) |
| `--dataset-name`, `--model-name`, `--variant` | `VisDrone2019-DET-val`, `yolo26n`, `drone` | Metadata |

The original script has only `--model`, `--data` and `--calib` (default 1).

---

## 2. Workflow of the original script (`Percentile_Calibration_YOLO26n_ori.py`)

```
load .pt ─► fuse Conv+BN
   │
   ├─ Step 1: build the NPU layer list (always runs)
   │     hook every nn.Conv2d ─► predict on the 1st file of os.listdir(--data)
   │     ─► record the conv layers that ran ─► overwrite ./Drone/npu_candidate.yml
   │
   ├─ hvai_sim.to_flint(model, npu=npu_candidate.yml)      ◄── NPU simulation ON (no calib file)
   │
   ├─ Step 2 (pass 1, NPU on, --calib images): HVAIConv2d_observe
   │     out.max[c] = running max over images of |out| per channel
   │     in.max     = _inp[0].max()   (signed max, overwritten on every image)
   │
   ├─ Step 3 (pass 2, NPU on, same images): new_observe
   │     per-channel histogram of |out|, 2048 bins over [0, out.max[c]] (torch.bincount)
   │
   ├─ Step 4: 99.99th percentile per channel from the CDF ─► out.max[c] = min(absmax, p99.99)
   │          in.max is kept from pass 1
   │
   └─ write ./Drone/drone_scale.json (fuse_scale_v1, metadata mostly placeholders)
```

Main points:
- **One method for all layers:** Percentile 99.99 on outputs, per channel. The input range is a raw maximum.
- **Statistics with the NPU on.** Each layer sees the quantization error of the layers before it, but there is no
  calib file yet. hvai_sim therefore uses its fallback output scale, which clips some outputs. Measured on 8 images,
  the NPU-on abs-max divided by the FP32 abs-max was 0.878 for `model.0.conv` and 0.756 for a box output.
- **Two full passes** over the images: abs-max first, then the histograms.

## 3. Workflow of the new script (`Percentile_MinMax_ONNX_Calibration_YOLO26n.py`)

```
load .pt ─► fuse Conv+BN ─► pick images (sorted, or --seed sample) ─► sha256 of names+bytes
   │
   ├─ (--regen-npu only) rebuild npu_candidate.yml, warn on non-NPU-eligible convs
   ├─ read npu_candidate.yml (check imgsz) ─► assign each layer to a group (first regex match wins)
   │
   ├─ activation source (one pass, one image at a time)
   │     --stats ort (default):
   │        export fused FP32 model to ONNX (opset 17, legacy exporter)
   │        map each NPU layer to its ONNX Conv node (sha1 of the weight bytes)
   │        add every conv input/output as a graph output ─► onnxruntime.InferenceSession (ORT_DISABLE_ALL)
   │        preprocess = LetterBox 320 pad 114, BGR->RGB, /255, NCHW
   │     --stats npu:
   │        hvai_sim.to_flint ─► forward hooks on the NPU layers
   │
   ├─ GroupCalibrator.collect (per image)
   │     always: running abs-max of the input (per tensor) and of the output (per channel)
   │     Percentile groups: feed ORT HistogramCollector(method="percentile", symmetric=True)
   │        key "<layer>|in" for the input, "<layer>|out|<c>" for each output channel
   │        one collector per percentile value (99.9, 99.99)
   │
   ├─ GroupCalibrator.ranges
   │     MinMax groups:     in.max = abs-max,  out.max[c] = abs-max[c]
   │     Percentile groups: min(percentile, abs-max) for the input and for each output channel
   │     × margin, floor 1e-6
   │
   ├─ print "range / MinMax" per group
   ├─ build fuse_scale_v1 with full metadata ─► validate_scale() (extension_cpp.scale, if importable)
   └─ write calibration_scale/<folder>/drone_scale.json
```

Layer groups:

| Group | Layers (regex) | Count | Method |
|---|---|---|---|
| first_conv | `model.0.conv` | 1 | MinMax |
| box_output | `model.<n>.(one2one_)cv2.<i>.2` | 3 | MinMax |
| cls_output | `model.<n>.(one2one_)cv3.<i>.2` | 3 | Percentile 99.9 |
| attention | `*.attn.*` | 6 | Percentile 99.99 |
| backbone_neck | everything else | 89 | Percentile 99.99 |

---

## 4. Differences

### 4.1 Calibration algorithm

| Item | Original | New |
|---|---|---|
| Method | Percentile 99.99 for every layer | Per group: MinMax (first_conv, box_output), Percentile 99.9 (cls_output), Percentile 99.99 (attention, backbone_neck) |
| `out.max` | Percentile per channel, capped at abs-max | Same idea, computed by ORT `HistogramCollector`. MinMax groups use the abs-max. |
| `in.max` | `_inp[0].max()`: **signed** max, from the **last image only** (overwritten in every call) | Abs-max over **all** images, then the percentile for Percentile groups |
| Histogram | Fixed range `[0, abs-max]` from pass 1, 2048 bins, `torch.bincount` | ORT histogram, starting at 2048 bins; widens with the same bin width when a new max arrives, so one pass is enough |
| Percentile cap | `min(absmax, p)` on outputs | `min(absmax, p)` on inputs and outputs |
| Margin | 1.1 written in the metadata but **never applied** | `--margin` (default 1.0), applied and recorded |
| Zero ranges | Possible (channel never active ⇒ 0) | Floor at 1e-6 (fuse_scale_v1 requires > 0) |

### 4.2 Statistics source

| Item | Original | New |
|---|---|---|
| Engine | PyTorch + hvai_sim, NPU on | ONNX Runtime FP32 (`--stats ort`), or hvai_sim NPU on (`--stats npu`) |
| Effect | Statistics include the clipping of the fallback scale | FP32 statistics, no clipping, the usual PTQ practice (ORT, TensorRT, OpenVINO) |
| Passes | 2 (abs-max, then histogram) | 1 |
| Input pipeline | `model.predict` (ultralytics preprocessing, NMS off) | Same letterbox preprocessing, run directly. With `--stats npu`, `model.predict`. |

### 4.3 Workflow and implementation

| Item | Original | New |
|---|---|---|
| Structure | Top-level script, global state | `main()` with functions and a `GroupCalibrator` class |
| `npu_candidate.yml` | **Overwritten on every run** from one image; eligibility computed but ignored | Read only. Rebuilt only with `--regen-npu`, with a warning on ineligible convs. `imgsz` checked. |
| Image list | `os.listdir` order (depends on the file system), no extension filter, `dir + name` | Sorted, image extensions only, `os.path.join`, optional `--seed` |
| Defaults | `--calib 1` | `--calib 68` |
| Checks | None | Every NPU layer must map to an ONNX Conv and must produce data. Percentile in (0, 100]. Margin > 0. Warning if `--data` looks like a val split. |
| Validation | None | `validate_scale()` before writing |
| Diagnostics | None | Layers per group, progress every 10 images, range / MinMax per group |
| Dependencies | ultralytics, torch, hvai_sim | ultralytics, torch, onnx, onnxruntime; hvai_sim only for `--stats npu` |
| Output path | `./Drone/drone_scale.json` | Currently hard-coded to `calibration_scale/548/drone_scale.json` (see §1) |

### 4.4 Scale-file metadata

| Field | Original | New |
|---|---|---|
| `model`, `variant` | `" "` | `yolo26n`, `drone` (options) |
| `weights.file` | Hard-coded `yolo26_2026-07-06_tiling.pt` | Basename of `--model` |
| `calib.tool`, `tool_version` | `" "` | ORT calibrate, ORT version |
| `images_sha256` | Placeholder `abcd…` | Real hash over the image names and bytes |
| `preprocess`, `out_method`, `in_method` | `" "` | Filled in |
| `out_method_args` | `{margin: 1.1}` (not applied) | stats source, margin, bins, group table, layer → group map |
| `out_scale_mode` | `single` | `--out-scale-mode` |
| `created` | — | Timestamp |

---

## 5. Why the new script is built this way

- **Calibration accuracy.** The first conv sees normalized pixels in [0, 1], and box outputs are regression values
  where large values are real signal, so clipping them costs localization. MinMax keeps them whole. cls logits have
  long tails that matter only after a sigmoid, so Percentile 99.9 clips more there. The rest keep 99.99.
  The signed, last-image-only `in.max` of the original can understate the input range, which the new script fixes.
- **No clipping in the statistics.** NPU-on statistics without a calib file include the fallback-scale clipping
  (0.76–0.88 of the FP32 max on the affected layers), and those clipped ranges were then frozen into the file.
- **Speed and memory.** One pass instead of two; ORT runs the FP32 graph without the simulator. It keeps histograms,
  not activations. Even so, the 68-image run took about 49 s including the ONNX export, against about 23 s for the
  original, so the new script is slower on a first run because of the export.
- **NPU compatibility.** The output format is unchanged: symmetric, per-tensor `in.max`, per-channel `out.max`,
  `fuse_scale_v1`. The file is validated before it is written and was loaded by `to_flint` for 102 of 102 layers.
- **Reproducibility.** Sorted or seeded image choice, an image hash, the ORT version, and the method per layer are
  recorded, so a scale file can be traced back to how it was made.

---

## 6. Measured results (new script)

mAP50 on VisDrone val with `hvai_sim` INT8, from `calibration_scale/result_with_inmax.txt`
(written by `yolo26n_hvai_sim_int8_for_list.py`):

| Calibration images | 2 | 4 | 8 | 17 | 34 | 68 | 137 | 274 | 548 |
|---|---|---|---|---|---|---|---|---|---|
| mAP50 | 0.1673 | 0.1675 | 0.1679 | 0.1690 | 0.1685 | **0.1692** | 0.1680 | 0.1678 | 0.1688 |

- The spread is 0.0019 (0.167–0.169), so more than about 17 images does not change mAP50 here; 68 was the best.
- The calibration images come from VisDrone **val**, the same split used for evaluation. Calibrate on train for a
  clean number.
- The table does not include an mAP for the original script or an FP32 baseline; run both with the same evaluation
  script to compare.
