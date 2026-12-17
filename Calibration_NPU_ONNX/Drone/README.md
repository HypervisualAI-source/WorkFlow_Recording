# YOLO26n INT8 calibration for the HVAI NPU: v1 vs v2

This folder has two calibration scripts for YOLO26n (VisDrone) on the HVAI NPU. Both write a `fuse_scale_v1` scale
file (`drone_scale.json`) that `hvai_sim.to_flint(..., calib=...)` reads.

| File | Version | What it does |
|---|---|---|
| `Percentile_Calibration_YOLO26n_v1.py` | **v1** (original) | Percentile 99.99 on every layer's **output**; signed max on the input |
| `Percentile_Calibration_YOLO26n.py` | **v2** (improved) | A **calibration method per layer group** (MinMax or Percentile), applied to **input and output** |
| `npu_candidate.yml` | — | The 102 conv layers that run on the NPU |
| `drone_scale.json` | — | Current scale file. Produced by **v2** (VisDrone train, 256 images, `per_channel`) |
| `yolo26_2026-07-06_tiling.pt` | — | FP32 weights |

> **Status:** v2 has been checked offline: it compiles, its layer rules match `npu_candidate.yml`, its percentile
> maths matches `torch.quantile`, and its output passes `validate_scale`. The mAP gain over v1 on VisDrone-val has
> **not been measured yet** (see [How to compare](#how-to-compare-v1-and-v2)).

---

## 1. Summary of differences

| # | Area | v1 | v2 | Improvement |
|---|---|---|---|---|
| 1 | Calibration method | Percentile 99.99 for every layer | Per layer group: MinMax / Percentile 99.99 / Percentile 99.9 (§2) | Layers whose range must not be clipped keep their full range |
| 2 | Input range `in.max` | `_inp[0].max()`: **signed** max, **overwritten on every image** (the last image wins) | Absolute max accumulated over **all** images, then Percentile for Percentile layers | Correct, stable input scale `Sx` |
| 3 | Percentile on the input | No | Yes (one value per tensor) | Input outliers no longer set `Sx` |
| 4 | Requant grid (`out_scale_mode`) | `single`: the per-channel percentile ranges collapse to one value | `per_channel` by default (`--out-scale-mode single` to compare) | The per-channel work is actually used |
| 5 | Margin | `margin: 1.1` written but **never applied** (the runtime does not apply it either) | `--margin` (default 1.0) is applied **and** recorded | The file describes what was really done |
| 6 | Calibration data | `os.listdir` order (not sorted), `--calib 1` default, val split in the example | Sorted, seeded sample (`--seed`), `--calib 256`, image files only, warning if the path contains `val` | Repeatable runs; calibration kept apart from evaluation |
| 7 | Image paths | `image_dir + file` (breaks without a trailing slash) | `os.path.join` | Robust |
| 8 | `npu_candidate.yml` | **Regenerated (overwritten) on every run** from one image | Read from disk; `--regen-npu` rebuilds it | A hand-edited layer list is not lost |
| 9 | Hard-coded values | `imgsz=320`, output paths, weight file name, dataset name | `--imgsz`, `--npu`, `--out`, `--dataset-name`, `--model-name`; weight name taken from `--model` | Usable for other models and sizes |
| 10 | Metadata | `model`, `variant`, `tool`, `out_method`, `in_method`, `preprocess` = `" "`; `images_sha256` = `abcd…` placeholder | Real values, including `images_sha256` over every chosen image and `tool_version: 2.0` | Scale files can be traced and reproduced |
| 11 | Per-layer record | None | `calib.*_method_args.rules` and `layer_rule` (layer → group), `bins`, `stats` | You can see how each layer was calibrated |
| 12 | Validity checks | None. A dead channel (max 0) or a negative input max gives an invalid file that fails only later, inside `to_flint` | Ranges raised to at least `1e-6`; `validate_scale` runs before writing; error if a listed layer never ran or if `imgsz` differs from the yml | Fails early, with a clear message |
| 13 | Histograms | float64, built for **every** layer, outputs only | int64 counts, only for Percentile layers, for inputs and outputs | Less memory; no work for MinMax layers |
| 14 | Feedback | None | Layer count per group; progress every 50 images; final tightening ratio per group (range / absmax) | Easy to sanity-check |
| 15 | Code hygiene | Unused imports (`Tensor`, `SymInt`); `conv_eligibility` computed but unused | Removed; candidate generation moved into a function | Easier to maintain |

Unchanged in both versions:
- The `fuse_scale_v1` format and the `fp_keep: []` list.
- `model.fuse()` before calibration.
- A 2048-bin histogram percentile.
- Statistics collected with the **NPU on** (sequential: each layer sees upstream quantization error). v2 records
  this in the file (`stats`).

---

## 2. Calibration method per layer (v2)

Rules are checked in order and the first match wins (`LAYER_RULES` at the top of the v2 script).

| Group | Layers | v1 | v2 | Count | Why |
|---|---|---|---|---|---|
| `first_conv` | `model.0.conv` | Percentile 99.99 | **MinMax** | 1 | The input is pixels in a fixed [0, 1] range, so there are no outliers to remove |
| `box_output` | `model.23.one2one_cv2.{0,1,2}.2` | Percentile 99.99 | **MinMax** | 3 | YOLO26 predicts box distances directly; clipping them cuts off large boxes and lowers mAP50-95 |
| `cls_output` | `model.23.one2one_cv3.{0,1,2}.2` | Percentile 99.99 | **Percentile 99.9** | 3 | Clipping very large class scores barely changes ranking; a tighter range gives finer steps |
| `attention` | `model.10.m.0.attn.*`, `model.22.m.0.1.attn.*` | Percentile 99.99 | Percentile 99.99 (own option) | 6 | Heaviest outliers; tune separately with `--pct-attn` |
| `backbone_neck` | everything else | Percentile 99.99 (output only) | Percentile 99.99 (**input and output**) | 89 | Robust and cheap, and keeps the rare strong responses of small objects |

Why Percentile is the default rather than MinMax, Entropy (KL) or Distribution:
- **MinMax** lets one outlier set the scale, which leaves coarse steps for every other value.
- **KL** tends to clip the rare, strong activations of small VisDrone objects and the box outputs.
- ONNX Runtime's **Distribution** method is built for FP8, not symmetric INT8.

---

## 3. Code comparison of the key fixes

**Input range (difference #2):**

```python
# v1: signed max, overwritten on every image
int_p = _inp[0].max().item()
ranges[path] = {"in": {"max": int_p}, ...}

# v2: absolute max, accumulated over all images (then percentile on a histogram)
a_in = inp[0].detach().abs().max().double().cpu()
in_absmax[path] = a_in if path not in in_absmax else torch.maximum(in_absmax[path], a_in)
```

**Method per layer (difference #1):**

```python
# v2
LAYER_RULES = [
    ("first_conv",    r"^model\.0\.conv$",          "minmax",     None),
    ("box_output",    r"\.(one2one_)?cv2\.\d+\.2$", "minmax",     None),
    ("cls_output",    r"\.(one2one_)?cv3\.\d+\.2$", "percentile", args.pct_cls),   # 99.9
    ("attention",     r"\.attn\.",                  "percentile", args.pct_attn),  # 99.99
    ("backbone_neck", r".*",                        "percentile", args.pct),       # 99.99
]
```

**Calibration images (differences #6 and #7):**

```python
# v1
files = os.listdir(image_dir)
files_list.append(image_dir + files[i])          # first --calib files, unsorted order

# v2
all_files = sorted(f for f in os.listdir(args.data) if f.lower().endswith(IMG_EXTS))
chosen = sorted(random.Random(args.seed).sample(all_files, args.calib))
files_list = [os.path.join(args.data, f) for f in chosen]
```

---

## 4. Usage

Both scripts are run **from this `Drone/` folder**.

**v2.** Its defaults (`./Drone/...`) assume you run it from the parent folder, so from here pass `--npu` and
`--out` explicitly:

```powershell
python Percentile_Calibration_YOLO26n.py --model yolo26_2026-07-06_tiling.pt --data E:/Indonisiya/train_model/datasets/VisDrone/images/train/ --calib 256 --npu npu_candidate.yml --out drone_scale.json
```

**v1.** It always writes `npu_candidate.yml` and `drone_scale.json` into the current folder, which **overwrites
v2's output**. Use a different folder, or copy the v2 files first:

```powershell
python Percentile_Calibration_YOLO26n_v1.py --model yolo26_2026-07-06_tiling.pt --data E:/Indonisiya/train_model/datasets/VisDrone/images/train/ --calib 256
```

### v2 options

| Option | Default | Meaning |
|---|---|---|
| `--model` / `--data` | (required) | FP32 weights / calibration image folder (use the train split) |
| `--calib` / `--seed` | `256` / `0` | Number of images / sampling seed |
| `--imgsz` | `320` | Must match `npu_candidate.yml` |
| `--npu` / `--regen-npu` | `./Drone/npu_candidate.yml` / off | Layer list to read / rebuild it from the model |
| `--out` | `./Drone/drone_scale.json` | Output scale file |
| `--pct` / `--pct-attn` / `--pct-cls` | `99.99` / `99.99` / `99.9` | Percentiles per group |
| `--bins` | `2048` | Histogram bins |
| `--margin` | `1.0` | Applied to every range |
| `--out-scale-mode` | `per_channel` | `single` reproduces the v1 grid |
| `--dataset-name` / `--model-name` | `VisDrone2019-DET-train` / `yolo26n` | Recorded in the file |

---

## 5. How to compare v1 and v2

Calibrate both on the **same** train images. Then evaluate FP32, v1 and v2 on **VisDrone-val** with the NPU
simulator on, at `imgsz=320`, and fill in this table:

| Setup | Calibration | mAP50 | mAP50-95 | Δ mAP50-95 vs FP32 |
|---|---|---|---|---|
| FP32 | — | | | 0 |
| v1 | Percentile 99.99 on outputs, `single` | | | |
| v2 | Per-layer rules, `per_channel` | | | |
| v2 | Per-layer rules, `--out-scale-mode single` | | | |

Accept v2 if its drop against FP32 is ≤ 0.02 mAP50-95 and smaller than v1's. The `single` row shows how much of
the gain comes from the per-channel grid and how much from the per-layer methods.

**If accuracy is still short:**
- Try `--pct 99.999`.
- Keep the box-output layers in FP32 (`fp_keep`).
- See `../extension_cpp/PTQ_improvement_prompt_v2.md` for the next steps (CLE, bias correction, AdaRound,
  SmoothQuant, automatic `fp_keep`).
