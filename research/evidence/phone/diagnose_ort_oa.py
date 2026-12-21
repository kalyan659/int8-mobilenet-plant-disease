"""Why does outlier-aware INT8 still collapse in ONNX Runtime? (diagnostic only: 179 re-encoded asset images, not paper numbers)

1. Per-channel range spread of EVERY activation tensor of the FP32 ONNX graph (the paper's rho), on the asset images.
2. Agreement with FP32 for outlier-aware INT8 under different ORT calibration methods.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

sys.path.insert(0, str(Path(__file__).parent))
import onnx_models as om  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs" / "mobilenet_v3_small_seed0"
FP32 = ROOT / "runs" / "_kaggle" / "plantvillage-int8-onnx-phone-models" / "models" / "mobilenet_v3_small_seed0_fp32.onnx"
OUT = Path(__file__).with_name("diag")
OUT.mkdir(exist_ok=True)

man = pd.read_csv(RUN / "figure_assets" / "manifest.csv")
files = sorted({RUN / "figure_assets" / a for a in man.asset if str(a).lower().endswith((".jpg", ".png", ".jpeg"))})
imgs = om.Images.from_paths(files, [0] * len(files))
calib = om.Images(imgs.x[::2], imgs.y[::2])

# 1. per-channel spread of every 4-D activation tensor
m = onnx.load(str(FP32))
inferred = onnx.shape_inference.infer_shapes(m)
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in inferred.graph.value_info}
names = [n for n, s in shapes.items() if len(s) == 4 and s[2] * s[3] > 1]
for n in names:
    m.graph.output.append(onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None))
tmp = OUT / "all_outputs.onnx"
onnx.save(m, str(tmp))
s = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
outs = [o.name for o in s.get_outputs()]
mx, mn = {}, {}
for b in calib.batches(16):
    for name, val in zip(outs, s.run(None, {"input": b})):
        if name in names:
            ch = val.transpose(1, 0, 2, 3).reshape(val.shape[1], -1)
            mx[name] = np.maximum(mx.get(name, -np.inf), ch.max(1))
            mn[name] = np.minimum(mn.get(name, np.inf), ch.min(1))
rows = []
for n in names:
    r = mx[n] - mn[n]
    rows.append((float(r.max() / max(np.median(r), 1e-8)), float(r.max()), n))
rows.sort(reverse=True)
print("Top activation tensors by rho = max/median channel range (FP32 ONNX, asset images):")
for rho, rmax, n in rows[:12]:
    print(f"  rho {rho:8.1f} | max range {rmax:8.2f} | {n}")

# 2. calibration methods for the outlier-aware variant
pre = OUT / "pre.onnx"
quant_pre_process(str(FP32), str(pre))
om.name_unnamed_nodes(pre)
excl = om.nodes_in_blocks(pre, ["features.0", "features.1"])
ref = om.accuracy(FP32, imgs).argmax(1)
print(f"\nexcluded nodes ({len(excl)}): {excl}")
for label, method, extra in [("MinMax", CalibrationMethod.MinMax, {})]:
    for tag, ex in (("full INT8", []), ("outlier-aware", excl)):
        path = OUT / f"q_{label.split()[0]}_{tag.split()[0]}.onnx"
        quantize_static(str(pre), str(path), om.Reader(calib, "input"), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, calibrate_method=method,
                        nodes_to_exclude=ex, extra_options=extra)
        agree = float((om.accuracy(path, imgs).argmax(1) == ref).mean())
        print(f"  {label:<17} {tag:<14} agreement with FP32 {agree:.3f}")
