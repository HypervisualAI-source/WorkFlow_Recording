# Per-layer calibration for YOLO26n on the HVAI NPU (writes fuse_scale_v1).
#
# Calibration method per layer (first matching rule wins, see LAYER_RULES):
#   first conv (model.0.conv, input = pixels in [0,1])  -> MinMax
#   box-regression output convs (Detect cv2.*.2)        -> MinMax          (clipping cuts large boxes)
#   class-score output convs   (Detect cv3.*.2)         -> Percentile 99.9
#   attention convs            (*.attn.*)               -> Percentile 99.99
#   everything else (backbone / neck / head stems)      -> Percentile 99.99
# Percentile is applied to BOTH the layer input (per tensor) and the output (per channel).
#
# Example (use the TRAIN split for calibration, keep val for evaluation):
# python ./Drone/Percentile_Calibration_YOLO26n.py --model ./Drone/yolo26_2026-07-06_tiling.pt \
#        --data E:/Indonisiya/train_model/datasets/VisDrone/images/train/ --calib 256

from ultralytics import YOLO
from importlib.metadata import version
import torch
import torch.nn as nn
import os
import re
import random
import argparse
import json
import hashlib
import datetime
import numpy as np
import yaml
import hvai_sim
from extension_cpp.scale import validate_scale

TOOL_NAME = "Percentile_Calibration_YOLO26n.py"
TOOL_VERSION = "2.0"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
MIN_RANGE = 1e-6  # fuse_scale_v1 requires every range > 0 (dead channels would be 0)

print("ultralytics:", version("ultralytics"))
print("torch:", version("torch"))

# ----------------------------------------------------------------------------- arguments
p = argparse.ArgumentParser()
p.add_argument("--model", type=str, required=True, help="FP32 .pt weights to calibrate")
p.add_argument("--data", type=str, required=True, help="calibration image folder (use the train split)")
p.add_argument("--calib", type=int, default=256, help="number of calibration images")
p.add_argument("--seed", type=int, default=0, help="seed for choosing the calibration images")
p.add_argument("--imgsz", type=int, default=320)
p.add_argument("--npu", type=str, default="./Drone/npu_candidate.yml", help="NPU candidate layer list")
p.add_argument("--regen-npu", action="store_true", help="regenerate --npu from the model instead of reading it")
p.add_argument("--out", type=str, default="./Drone/drone_scale.json", help="output fuse_scale_v1 file")
p.add_argument("--dataset-name", type=str, default="VisDrone2019-DET-train")
p.add_argument("--model-name", type=str, default="yolo26n")
p.add_argument("--bins", type=int, default=2048, help="histogram bins for percentile")
p.add_argument("--pct", type=float, default=99.99, help="percentile for backbone / neck layers")
p.add_argument("--pct-attn", type=float, default=99.99, help="percentile for attention layers")
p.add_argument("--pct-cls", type=float, default=99.9, help="percentile for class-score output layers")
p.add_argument("--margin", type=float, default=1.0,
               help="multiplier applied to every range (the runtime uses the file value as is)")
p.add_argument("--out-scale-mode", choices=("per_channel", "single"), default="per_channel",
               help="requant grid on the NPU; per_channel keeps the per-channel ranges")
args = p.parse_args()

# ----------------------------------------------------------------------------- per-layer rules
# (name, regex on the layer path, method, percentile or None)
LAYER_RULES = [
    ("first_conv",    r"^model\.0\.conv$",                  "minmax",     None),
    ("box_output",    r"\.(one2one_)?cv2\.\d+\.2$",         "minmax",     None),
    ("cls_output",    r"\.(one2one_)?cv3\.\d+\.2$",         "percentile", args.pct_cls),
    ("attention",     r"\.attn\.",                          "percentile", args.pct_attn),
    ("backbone_neck", r".*",                                "percentile", args.pct),
]


def layer_rule(path: str):
    for name, pattern, method, pct in LAYER_RULES:
        if re.search(pattern, path):
            return name, method, pct
    raise RuntimeError(f"no calibration rule matches {path}")


# ----------------------------------------------------------------------------- calibration images
if "val" in os.path.normpath(args.data).lower().split(os.sep):
    print("[WARN] --data looks like a validation split; calibrate on train images to keep evaluation clean")

all_files = sorted(f for f in os.listdir(args.data) if f.lower().endswith(IMG_EXTS))
if not all_files:
    raise RuntimeError(f"no images found in {args.data}")
if args.calib > len(all_files):
    raise RuntimeError(f"--calib {args.calib} > {len(all_files)} images in {args.data}")
chosen = sorted(random.Random(args.seed).sample(all_files, args.calib))
files_list = [os.path.join(args.data, f) for f in chosen]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# images_sha256 = sha256 over "<name>:<sha256>\n" of every chosen image, in order
_h = hashlib.sha256()
for name, path in zip(chosen, files_list):
    _h.update(f"{name}:{sha256_file(path)}\n".encode())
images_sha256 = _h.hexdigest()
weights_sha256 = sha256_file(args.model)
print(f"[CALIB] {len(files_list)} images from {args.data} (seed {args.seed}), images_sha256 {images_sha256[:12]}…")

# ----------------------------------------------------------------------------- model
model = YOLO(args.model)
model.fuse()  # fold Conv + BatchNorm


def model_run(image_path):
    model.predict(source=image_path, imgsz=args.imgsz, conf=0.001, save=False, show=False,
                  verbose=False, nms=False, rect=False)


def run_all(desc: str):
    for i, f in enumerate(files_list):
        model_run(f)
        if (i + 1) % 50 == 0 or i + 1 == len(files_list):
            print(f"[{desc}] {i + 1}/{len(files_list)}")


# ----------------------------------------------------------------------------- NPU candidate layers
def conv_eligibility(m: nn.Conv2d):
    k = m.kernel_size
    kh, kw = (k, k) if isinstance(k, int) else k
    if kh != kw:
        return False, f"Non-square kernel {(kh, kw)} — unsupported on NPU (square & odd kernels only)"
    if m.groups == 1:
        if kh in (1, 3, 5, 7):
            return True, f"standard conv K={kh}, groups=1"
        return False, f"K={kh} — unsupported on NPU (K∈{{1,3,5,7}})"
    if m.groups == m.in_channels == m.out_channels:
        if kh in (3, 5, 7):
            return True, f"depthwise K={kh}"
        return False, f"depthwise K={kh} — unsupported on NPU (K∈{{3,5,7}})"
    return False, f"grouped conv groups={m.groups} — unsupported on NPU (groups∈{{1,Cin}})"


def generate_npu_candidates(path_out: str):
    """Run one image through the FP32 model and list the Conv2d layers that fire, in call order."""
    infer_path = []
    mods = dict(model.named_modules())
    handles = []
    for path, m in mods.items():
        if isinstance(m, nn.Conv2d):
            def hook(_m, _inp, _out, path=path):
                short = path.replace("model.model.", "model.", 1)
                if short not in infer_path:
                    infer_path.append(short)
            handles.append(m.register_forward_hook(hook))
    try:
        model_run(files_list[0])
    finally:
        for h in handles:
            h.remove()
    config = {"bitstream": {"dt": " ", "boot_md5": "abcdabcdabcdabcdabcdabcdabcdabcd"},
              "imgsz": args.imgsz, "layers": infer_path}
    with open(path_out, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False, indent=2)
    print(f"[NPU] wrote {len(infer_path)} candidate layers to {path_out}")


if args.regen_npu or not os.path.exists(args.npu):
    generate_npu_candidates(args.npu)
with open(args.npu, encoding="utf-8") as f:
    npu_cfg = yaml.safe_load(f)
infer_path = list(npu_cfg["layers"])
if int(npu_cfg.get("imgsz", args.imgsz)) != args.imgsz:
    raise RuntimeError(f"{args.npu} is for imgsz {npu_cfg['imgsz']}, but --imgsz is {args.imgsz}")

rules = {path: layer_rule(path) for path in infer_path}
for name, *_ in LAYER_RULES:
    members = [p for p, r in rules.items() if r[0] == name]
    print(f"[RULE] {name:14s} {len(members):3d} layers" + (f"  e.g. {members[0]}" if members else ""))

# ----------------------------------------------------------------------------- NPU on
hvai_sim.to_flint(model.model, npu=args.npu)
modules = {path: model.get_submodule("model." + path) for path in infer_path}


def abs_channels_first(t: torch.Tensor, channel_dim: int = 1) -> torch.Tensor:
    """|t| reshaped to (C, -1); NCHW conv output -> channel dim 1."""
    o = t.detach().abs().float()
    if o.dim() < 2:
        return o.reshape(1, -1)
    cd = channel_dim % o.dim()
    return o.movedim(cd, 0).reshape(o.shape[cd], -1)


# ----------------------------------------------------------------------------- pass 1: abs-max (in per tensor, out per channel)
in_absmax: dict = {}
out_absmax: dict = {}


def absmax_hook(path):
    def hook(_m, inp, out):
        a_in = inp[0].detach().abs().max().double().cpu()      # abs(), accumulated over all images
        a_out = abs_channels_first(out).amax(dim=1).double().cpu()
        in_absmax[path] = a_in if path not in in_absmax else torch.maximum(in_absmax[path], a_in)
        out_absmax[path] = a_out if path not in out_absmax else torch.maximum(out_absmax[path], a_out)
    return hook


handles = [modules[p].register_forward_hook(absmax_hook(p)) for p in infer_path]
try:
    run_all("absmax")
finally:
    for h in handles:
        h.remove()

missing = [p for p in infer_path if p not in out_absmax]
if missing:
    raise RuntimeError(f"{len(missing)} NPU layers never ran during calibration, e.g. {missing[:3]}")

# ----------------------------------------------------------------------------- pass 2: histograms (percentile layers only)
NB = args.bins
in_hist: dict = {}   # (NB,)   int64 — input, per tensor
out_hist: dict = {}  # (C, NB) int64 — output, per channel


def histogram(x: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
    """Row-wise histogram of non-negative x (C, N) over [0, top[c]] with NB bins."""
    C = x.shape[0]
    x = x.cpu().double()
    inv = torch.where(top > 0, NB / top, torch.zeros_like(top))
    idx = (x * inv[:, None]).long().clamp_(0, NB - 1)
    idx += torch.arange(C)[:, None] * NB
    return torch.bincount(idx.reshape(-1), minlength=C * NB).view(C, NB)


def hist_hook(path):
    def hook(_m, inp, out):
        h_in = histogram(inp[0].detach().abs().float().reshape(1, -1), in_absmax[path].reshape(1))[0]
        h_out = histogram(abs_channels_first(out), out_absmax[path])
        in_hist[path] = h_in if path not in in_hist else in_hist[path] + h_in
        out_hist[path] = h_out if path not in out_hist else out_hist[path] + h_out
    return hook


pct_layers = [p for p in infer_path if rules[p][1] == "percentile"]
handles = [modules[p].register_forward_hook(hist_hook(p)) for p in pct_layers]
try:
    if pct_layers:
        run_all("histogram")
finally:
    for h in handles:
        h.remove()


def threshold_percentile(hist: torch.Tensor, top: torch.Tensor, pct: float) -> torch.Tensor:
    """Upper edge of the bin where the CDF first reaches pct, per row; falls back to top for empty rows."""
    hist = hist.double()
    n = hist.shape[1]
    total = hist.sum(1, keepdim=True)
    cdf = hist.cumsum(1) / total.clamp(min=1)
    k = (cdf < pct / 100.0).sum(1).clamp(max=n - 1)
    t = (k + 1).double() * (top / n)
    return torch.where((total[:, 0] > 0) & (top > 0), torch.minimum(t, top), top)


# ----------------------------------------------------------------------------- ranges
new_range = {}
for path in infer_path:
    _, method, pct = rules[path]
    in_max = in_absmax[path].reshape(1)
    out_max = out_absmax[path]
    if method == "percentile":
        in_max = threshold_percentile(in_hist[path].reshape(1, -1), in_max, pct)
        out_max = threshold_percentile(out_hist[path], out_max, pct)
    new_range[path] = {
        "op": "conv2d",
        "in": {"max": max(float(in_max[0]) * args.margin, MIN_RANGE)},
        "out": {"max": (out_max * args.margin).clamp(min=MIN_RANGE).tolist()},
    }

# ----------------------------------------------------------------------------- write fuse_scale_v1
rule_args = {name: ({"method": method} if pct is None else {"method": method, "percentile": pct})
             for name, _, method, pct in LAYER_RULES}
method_args = {
    "margin": args.margin,
    "bins": NB,
    "rules": rule_args,
    "layer_rule": {p: rules[p][0] for p in infer_path},
    "stats": "sequential (NPU on, upstream layers already quantized)",
}
doc = {
    "format": "fuse_scale_v1",
    "model": args.model_name,
    "variant": os.path.splitext(os.path.basename(args.model))[0],
    "imgsz": args.imgsz,
    "weights": {"file": os.path.basename(args.model), "sha256": weights_sha256},
    "calib": {
        "tool": TOOL_NAME,
        "tool_version": TOOL_VERSION,
        "dataset": args.dataset_name,
        "n_images": len(files_list),
        "images_sha256": images_sha256,
        "preprocess": f"ultralytics predict letterbox imgsz={args.imgsz}, /255, RGB",
        "out_method": "per_layer(minmax|percentile)",
        "out_method_args": method_args,
        "in_method": "per_layer(minmax|percentile)",
        "in_method_args": method_args,
        "out_granularity": "channel",
    },
    "act_scheme": "symmetric",
    "out_scale_mode": args.out_scale_mode,
    "fp_keep": [],
    "layers": new_range,
    "created": datetime.datetime.now().isoformat(timespec="seconds"),
}
validate_scale(doc)  # fail here rather than at to_flint(calib=) time

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, "w", encoding="utf-8") as f:
    json.dump(doc, f, indent=2)

# summary: how much each rule tightened the ranges vs plain abs-max
print(f"[DONE] wrote {args.out} ({len(new_range)} layers, out_scale_mode={args.out_scale_mode})")
for name, *_ in LAYER_RULES:
    members = [p for p in infer_path if rules[p][0] == name]
    if not members:
        continue
    r_in = np.median([new_range[p]["in"]["max"] / max(float(in_absmax[p]), MIN_RANGE) for p in members])
    r_out = np.median([np.median(np.array(new_range[p]["out"]["max"])
                                 / out_absmax[p].clamp(min=MIN_RANGE).numpy()) for p in members])
    print(f"[SUMMARY] {name:14s} median range / absmax: in {r_in:.3f}, out {r_out:.3f}")
