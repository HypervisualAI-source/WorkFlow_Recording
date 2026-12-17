                                                     
                  
# python Percentile_Calibration_YOLO26n_v1.py --model yolo26_2026-07-06_tiling.pt --data E:/Indonisiya/train_model/datasets/VisDrone/images/val/ --calib 68
                                                                                                                                                     
from ultralytics import YOLO                
from importlib.metadata import version                                             
import torch                                              
import torch.nn as nn                                                                         
import os                                                                    
import argparse                                
import json
import numpy as np   
import yaml                 
import hashlib                                                                                                                                                     
import hvai_sim                                                                                                    
                                                      
from torch import Tensor, SymInt
                                                                                       
# package version                                                      
print("ultralytics:", version('ultralytics'))
print("torch:", version('torch'))                
                                                          
# arguments
p = argparse.ArgumentParser()       
p.add_argument("--model", type=str, required=True, help="calibration model") 
p.add_argument("--data", type=str, required=True, help="calibration dataset")                                                                 
p.add_argument("--calib", type=int, default=1, help="the number of calibration data")

                                                                             
args = p.parse_args()                                                                        
calib_model = args.model  
calib_data = args.data                                                                         
calib_num = args.calib                                                                          


weights_sha256 = hashlib.sha256(open(calib_model, "rb").read()).hexdigest()
                                                                                                  
# Loading model
model = YOLO(calib_model)
                                                
                                       
# Fusing Conv + BatchNorm
model.fuse()   
infer_path = []  


# checking convoluiotn eligibility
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


# getting a list of convolution layers                                                                          
def list_conv_layers(model: nn.Module) -> list:
    out = []
    for path, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            elig, reason = conv_eligibility(m)
            out.append(path)
    return out

# calculating per channel absmax
def per_channel_absmax(out: torch.Tensor) -> torch.Tensor:
    o = out.detach().abs()
    dims = [0,2,3]

    return o.amax(dim=dims)                     

# running model
def model_run(image_path=None):
    results = model.predict(
        source=image_path,
        imgsz=320,
        conf=0.001,
        save=False,
        show=False,
        verbose=False,
        nms=False,
        rect=False                    
    )                                                                                   
                                                                                           
# observing the calibraiton layers, input max of tensor , output max of perchannel                                                                              
def observe(path, module):               
    path = path.replace("model.model.", "model.", 1)
                                 
    if path in infer_path:                                                            
        pass
    else:
        infer_path.append(path)
                                                            
                                                                                   
# serializing the obsevation                                                             
def to_serializable(obj):                            
    if isinstance(obj, torch.Tensor):
        return obj.item() if obj.numel() == 1 else obj.tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
                   
    return obj
                                      
                                                                                                       
layer_paths = list_conv_layers(model)

image_dir = calib_data
files_list = []
files = os.listdir(image_dir)

for i in range(len(files)):
    files_list.append(image_dir + files[i])
    
    
mods = dict(model.named_modules())

# checking a number of calibration layers of Conv2d
requested = list(layer_paths)
not_found = [p for p in requested if p not in mods]
targets = {p: mods[p] for p in requested if p in mods}
                                                             
                                                                      
## generating npu_candidate.yml file                                                                                                        
handles = []                                                                                      
for path, m in targets.items():
    handles.append(m.register_forward_hook(lambda _m, _inp, out, path=path: observe(path, _m)))                                                                              

# runing model                              
try:                             
    for i in range(len(files_list[:1])):
        model_run(files_list[i])                    
finally:                                                       
    # remove hook
    for h in handles:                
        h.remove()                    
                                                                               
                            
# npu candidates                                        
config = {                          
    "bitstream": {                                                                                         
        "dt": " ",
        "boot_md5": "abcdabcdabcdabcdabcdabcdabcdabcd"
    },
    "imgsz": 320,
    "layers": infer_path
                                                              
}                                                                                                                                                                                                                                                                                                                     
                                                                                  
                                                                                  
# npu_candidates.yml file                                                                                                         
with open("npu_candidate.yml", "w") as f:
    yaml.dump(
        config,
        f,
        default_flow_style=False,
        sort_keys=False,
        indent=2
    )     

                                                            
## executing AbsMax calibration in simulator (to_flint())                                                                                 
def HVAIConv2d_observe(path, _inp, out):   
    cur = per_channel_absmax(out)                                              
    int_p = _inp[0].max().item()                                                   
    prev = ranges.get(path, {}).get("out", {}).get("max")
    path = path.replace("model.model.", "model.", 1)
                      
    ranges[path] = {                                                    
        "op": "conv2d",                                                                               
        "in": {"max": int_p},                        
        "out": {"max": cur if prev is None else torch.maximum(prev, cur)}
    }      

# Building the histogram for channels
def _histogram(x: torch.Tensor, top: torch.Tensor, num_bins: int) -> torch.Tensor:
    C = x.shape[0]
    x = x.cpu().double()
    inv = torch.where(top > 0, num_bins / top, torch.zeros_like(top))
    idx = (x * inv[:, None]).long().clamp_(0, num_bins - 1)
    idx += torch.arange(C)[:, None] * num_bins
    return torch.bincount(idx.reshape(-1), minlength=C * num_bins) \
        .view(C, num_bins).double() 

# permuting NCHW to channel first                                                                
def _abs_channels_first(out: torch.Tensor, channel_dim: int) -> torch.Tensor:
    o = out.detach().abs().float()
    if o.dim() < 2:
        return o.reshape(-1, 1)                
    cd = channel_dim % o.dim()
    return o.movedim(cd, 0).reshape(o.shape[cd], -1)

# calculating the percentile of each chanel
def _threshold_percentile(hist, width, pct):
    n = hist.shape[1]
    cdf = hist.cumsum(1) / hist.sum(1, keepdim=True).clamp(min=1)
    k = (cdf < pct / 100.0).sum(1).clamp(max=n - 1)
    return (k + 1).double() * width
    
                                          
                                                                                               
ranges: dict = {}                                                                   
hvai_sim.to_flint(model.model, npu="npu_candidate.yml")  #  NPU on  
        
        
# registering calibration layer of HVAIConv2d                                                        
handles = []     
for path in infer_path:
    module = model.get_submodule("model." + path)
    # generating AbsMax calibration range
    handles.append(module.register_forward_hook(lambda _m, _inp, out, path=path: HVAIConv2d_observe(path, _inp, out)))                                                                              

# runing model
try:
    for i in range(len(files_list[:calib_num])):
        model_run(files_list[i])                    
finally:                                                       
    # remove hook                                                   
    for h in handles:                
        h.remove()                             


batches = 1
num_bins = 2048
percentile = 99.99
                                                                                             
handles = []
hists: dict = {}
top: dict = {}                                                      
top = {p: a["out"]["max"].double().cpu()for p, a in ranges.items()}
                                                                                                   
# default NCHW for conv2d                                                  
def new_observe(path, out, channel_dim=1):
    x = _abs_channels_first(out, channel_dim)
    h = _histogram(x, top[path], num_bins)
    hists[path] = h if path not in hists else hists[path] + h
                           
for path in infer_path:
    module = model.get_submodule("model." + path)
    # Distributing the input to the histogram
    handles.append(module.register_forward_hook(lambda _m, _inp, out, path=path: new_observe(path, out))) 

                                                                                                                       
# run model                                        
try:
    for i in range(len(files_list[:calib_num])):
        model_run(files_list[i])                    
finally:                                                       
    # remove hook
    for h in handles:                
        h.remove()  

# Measuring the value from percentile
new_range = {}                         
for path, am in ranges.items():
    hist = hists.get(path)
    if hist is None:         
        new_range[path] = ranges[path]
        continue
    width = top[path] / num_bins
    t = _threshold_percentile(hist, width, percentile)
    t = torch.where((hist.sum(1) > 0) & (top[path] > 0), t, top[path])
    new_range[path] = {                                                    
        "op": "conv2d",                                                                               
        "in": {"max": ranges[path]["in"]["max"]},                        
        "out": {"max": torch.minimum(am["out"]["max"], t.to(device=am["out"]["max"].device, dtype=am["out"]["max"].dtype))}
    } 
                    
# scale value                                                                                           
with open("drone_scale.json", "w") as f:
    json.dump(                                                                                                                                                               
        to_serializable({             
            "format": "fuse_scale_v1",                                           
            "model": " ",                                    
            "variant": " ",                                                                                                                  
            "imgsz": 320,                                                                                                             
            "weights": {                                                                                                           
                "file": "yolo26_2026-07-06_tiling.pt",                                                                                                  
                "sha256": weights_sha256              
              },                                                                                                                                                           
            "calib": {                                                                                      
                "tool": " ",
                "tool_version": " ",
                "dataset": "VisDrone2019-DET-val",                                                                            
                "n_images": calib_num,
                "images_sha256": "abcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcd",
                "preprocess": " ",                                       
                "out_method": " ",
                "out_method_args": {                                         
                  "margin": 1.1
                },                                                       
                "in_method": " ",
                "in_method_args": {
                  "margin": 1.1
                },
                "out_granularity": "channel",
                "converted_from": {
                  "file": " ",
                  "sha256": "abcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcd",
                  "converter": " "
                }                                                   
            },                             

            "act_scheme": "symmetric",
            "out_scale_mode": "single",
            "fp_keep": [],                                             
            "layers": new_range                                        
        }),                                                             
        f,                                                            
        indent=2
    )                                  
    
    
                         