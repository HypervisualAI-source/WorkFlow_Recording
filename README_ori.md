# YOLO26n INT8 calibration for the HVAI NPU

`Percentile_Calibration_YOLO26n.py` calibrates the INT8 activation ranges of a YOLO26n model for the HVAI NPU.
It writes a `fuse_scale_v1` scale file, which `to_flint(calib=...)` reads at runtime.

Each layer group gets its own calibration method, because one method does not suit every layer.
MinMax is used where clipping would hurt. Percentile is used where outliers would waste INT8 resolution.

> **Status:** the script compiles. Its layer rules, percentile maths and output format have been checked
> (see [Verification](#verification)). It has **not** been run end to end on the model yet, and the mAP
> gain over the old script has not been measured.

## Files

| File | Purpose |
|---|---|
| `Percentile_Calibration_YOLO26n.py` | Calibration script, v2 (per-layer methods) |
| `Percentile_Calibration_YOLO26n_v1.py` | The original script (percentile on outputs only), kept for comparison |
| `npu_candidate.yml` | The 102 conv layers that run on the NPU, in call order. The script reads this file |
| `hvai_sim.py`, `extension_cpp/` | HVAI NPU library (Eager runtime, PC simulator, `fuse_scale_v1` validator) |
| `extension_cpp/fuse_scale_v1.schema.json` | Schema of the output scale file |
| `extension_cpp/PTQ_improvement_prompt_v2.md` | Agent prompt for wider PTQ improvements, with a survey of open-source PTQ toolkits |

## Quick start

Run from the folder that contains `Drone/` (the default paths are relative to it). Calibrate on the **train**
split and keep **val** for evaluation:

```powershell
python ./Drone/Percentile_Calibration_YOLO26n.py --model ./Drone/yolo26_2026-07-06_tiling.pt --data E:/Indonisiya/train_model/datasets/VisDrone/images/train/ --calib 256
```

Use the result:

```python
import hvai_sim
hvai_sim.to_flint(model.model, npu="./Drone/npu_candidate.yml", calib="./Drone/drone_scale.json")
```

## Calibration method per layer

Rules are checked in order and the first match wins (`LAYER_RULES` at the top of the script).

| Group | Matching layers | Method | Layers in `npu_candidate.yml` | Why |
|---|---|---|---|---|
| `first_conv` | `model.0.conv` | MinMax | 1 | The input is image pixels in a fixed [0, 1] range, so there are no outliers to remove |
| `box_output` | `*.cv2.<i>.2` in the Detect head | MinMax | 3 | YOLO26 predicts box distances directly; clipping them cuts off large boxes and costs mAP50-95 |
| `cls_output` | `*.cv3.<i>.2` in the Detect head | Percentile 99.9 | 3 | Clipping very large class scores barely changes how detections are ranked |
| `attention` | `*.attn.*` | Percentile 99.99 | 6 | Attention has the heaviest outliers |
| `backbone_neck` | everything else | Percentile 99.99 | 89 | Robust and cheap, and keeps the rare strong responses of small objects (VisDrone) |

How the two methods are applied:
- **MinMax** uses the largest absolute value seen across all calibration images.
- **Percentile** cuts at the p-th percentile of a 2048-bin absolute-value histogram. It is applied to the layer
  **input** (one value per tensor) and to the **output** (one value per channel). The result is never larger than
  the MinMax value.

### Why Percentile was chosen

The four methods offered by ONNX Runtime were compared for YOLO26n on VisDrone. The comparison is reasoned, not measured:

| | MinMax | Entropy (KL) | Percentile | Distribution |
|---|---|---|---|---|
| How the range is set | Largest absolute value | Minimizes the KL divergence between the FP32 and INT8 histograms | p-th percentile of the absolute values | Mean, standard deviation and histogram (built for FP8 in ORT) |
| Effect of outliers | One spike sets the scale | Clips heavily | Controlled by p | Gaussian assumption |
| Small-object signals | Kept, but with coarse steps | At risk of being clipped | Kept when p ≥ 99.99 | — |
| Box-regression head | Safe | Dangerous | Medium risk when p < 99.99 | — |
| Calibration cost | Lowest | Highest | Low | Medium |
| Fits this NPU (symmetric INT8) | ✅ | ✅ | ✅ | ❌ |
| Verdict | Where clipping must be avoided | Optional for the backbone, after measuring | **Default** | Not used |

## Command-line options

| Option | Default | Meaning |
|---|---|---|
| `--model` | (required) | FP32 `.pt` weights. Their sha256 is written to the scale file |
| `--data` | (required) | Calibration image folder. A warning is printed if the path contains a `val` folder |
| `--calib` | `256` | Number of calibration images |
| `--seed` | `0` | Seed for choosing the images (the files are sorted first, so runs repeat exactly) |
| `--imgsz` | `320` | Input size. It must match `npu_candidate.yml` |
| `--npu` | `./Drone/npu_candidate.yml` | NPU layer list, read rather than overwritten |
| `--regen-npu` | off | Rebuild `--npu` from the model, using one forward pass |
| `--out` | `./Drone/drone_scale.json` | Output scale file |
| `--dataset-name` | `VisDrone2019-DET-train` | Dataset name recorded in the file |
| `--model-name` | `yolo26n` | Model name recorded in the file |
| `--bins` | `2048` | Histogram bins |
| `--pct` / `--pct-attn` / `--pct-cls` | `99.99` / `99.99` / `99.9` | Percentiles for backbone/neck, attention and class outputs |
| `--margin` | `1.0` | Multiplier applied to every range. The runtime uses the file values as they are |
| `--out-scale-mode` | `per_channel` | Requantization grid on the NPU. `single` restores the v1 behaviour |

## How it works

1. Choose the calibration images: sorted, sampled with a seed, and hashed into `images_sha256`.
2. Load the model and fold BatchNorm (`model.fuse()`). Read `npu_candidate.yml` and assign each layer to a group.
3. `hvai_sim.to_flint(...)` switches the NPU layers on.
4. **Pass 1:** record the largest absolute value of each layer's input (per tensor) and output (per channel).
5. **Pass 2:** for Percentile layers only, build absolute-value histograms over [0, the pass-1 maximum].
6. Compute the ranges. Apply `--margin`. Raise any channel that never activates to a minimum of `1e-6`, because
   the format requires ranges greater than 0.
7. Check the file with `extension_cpp.scale.validate_scale`, write it, and print how much each group's ranges shrank
   compared with MinMax.

Statistics are collected with the NPU **on** (sequential calibration). Each layer's ranges therefore include the
quantization error of the layers before it. The file records this in `calib.*_method_args.stats`.

## Output file (`fuse_scale_v1`)

The format and the layer entries (`op`, `in.max` as a scalar, `out.max` with one value per channel) are unchanged
from v1. The calibration record is now complete:

- `calib.tool`, `tool_version`, `dataset`, `n_images`, `images_sha256` and `preprocess` hold real values instead of placeholders.
- `calib.out_method_args` / `in_method_args` hold the margin, the bin count, the rule table and a map from each layer to its group.

## Changes from v1

| v1 | v2 |
|---|---|
| `in.max` was the signed max of the **last image only** | The largest absolute value across all images, then Percentile for Percentile layers |
| Percentile applied only to outputs | Applied to inputs and outputs, per layer group |
| One method for every layer | MinMax for the first conv and box outputs, Percentile 99.9 for class outputs |
| `--calib 1` by default, unsorted `os.listdir`, paths joined as strings | 256 images, sorted and seeded, `os.path.join`, image extensions only |
| `npu_candidate.yml` regenerated on every run | Read from disk. `--regen-npu` rebuilds it |
| `margin: 1.1` recorded but never applied | `--margin` is applied and recorded |
| Placeholder metadata (`" "`, `abcd…` hashes) | Real tool, dataset, preprocessing and image hash |
| `out_scale_mode: single` (per-channel ranges collapsed to one value) | `per_channel` by default |
| Ranges of 0 for dead channels could fail validation | Minimum of `1e-6`, and the file is validated before writing |
| float64 histograms built for every layer | Histograms only for Percentile layers |

## Verification

What has been checked:
- The script compiles with `py_compile`.
- The layer rules match `npu_candidate.yml` as shown in the table above (1 / 3 / 3 / 6 / 89).
- The percentile function returns the same values as `torch.quantile` on synthetic data with outliers.
- A scale file built the way the script builds it passes `validate_scale`.

Still to do: an end-to-end run, and a comparison of mAP50-95 on VisDrone-val for FP32, the v1 scale file and the
v2 scale file. Accept v2 only if the drop against FP32 is ≤ 0.02.

## Tuning tips

- If mAP is still low, first try `--pct 99.999`, then compare `--out-scale-mode single`.
- If some per-channel requant multipliers hit the `0x7FFFFFFF` limit, compare against `single`.
- KL calibration of backbone layers, AdaRound, SmoothQuant for attention, and automatic `fp_keep` selection are
  described in `extension_cpp/PTQ_improvement_prompt_v2.md`.
