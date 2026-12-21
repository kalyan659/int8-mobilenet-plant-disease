import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnx==1.24.0", "onnxruntime==1.32.0", "onnxscript"])
sys.argv = [sys.argv[0], "--calibs", "percentile,entropy"]   # calibration study (amendment 2026-12-21)
"""Revision step 4a: build the phone models in ONNX Runtime and measure their accuracy (plan in experiment_log.md, 2026-12-20).

    python onnx_models.py --arch mobilenet_v3_small --seed 0            # on Kaggle (datasets + run outputs attached)
    python onnx_models.py --arch mobilenet_v3_small --seed 0 --smoke    # local code check (random calibration images)

FP32 export (opset 17, dynamic batch) -> ORT static INT8: QDQ, per-channel symmetric int8 weights, per-tensor uint8
activations, MinMax calibration on the SAME 1,024 training images. Outlier-aware INT8 leaves the paper's float blocks
(MobileNetV3-Small: features.0 + features.1; MobileNetV2: the rule's blocks of that seed) unquantized.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v3_small
from torchvision.models.quantization import mobilenet_v2 as quantizable_mobilenet_v2

sys.stdout.reconfigure(line_buffering=True)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
EVAL_TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])


def find_dirs(root, name, max_depth=6):
    hits, stack = [], [(Path(root), 0)]
    while stack:
        d, depth = stack.pop()
        try:
            subs = [e for e in os.scandir(d) if e.is_dir()]
        except OSError:
            continue
        for e in subs:
            if e.name == name:
                hits.append(Path(e.path))
            elif depth < max_depth:
                stack.append((Path(e.path), depth + 1))
    return sorted(hits)


class Images:
    """uint8 images (N, 3, 224, 224) decoded once; batches are normalized float32 arrays."""

    def __init__(self, x, y):
        self.x, self.y = x, np.asarray(y)

    @classmethod
    def from_paths(cls, paths, labels):
        t0 = time.time()
        x = np.empty((len(paths), 3, 224, 224), dtype=np.uint8)
        for i, p in enumerate(paths):
            x[i] = np.asarray(EVAL_TF(Image.open(p).convert("RGB")), dtype=np.uint8).transpose(2, 0, 1)
        print(f"  decoded {len(paths):,} images in {time.time() - t0:.0f} s")
        return cls(x, labels)

    @classmethod
    def random(cls, n, seed):
        rs = np.random.RandomState(seed)
        return cls(rs.randint(0, 256, (n, 3, 224, 224), dtype=np.uint8), rs.randint(0, 38, n))

    def batches(self, bs):
        for i in range(0, len(self.x), bs):
            yield (self.x[i:i + bs].astype(np.float32) / 255 - MEAN) / STD


class Reader(CalibrationDataReader):
    def __init__(self, images, input_name):
        self.it = ({input_name: b} for b in images.batches(32))

    def get_next(self):
        return next(self.it, None)


def build(arch, ck_path):
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    m = quantizable_mobilenet_v2(weights=None, quantize=False) if arch == "mobilenet_v2" else mobilenet_v3_small(weights=None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(ck["class_names"]))
    m.load_state_dict(ck["model_state"])
    return m.eval()


def float_blocks(arch, run_dir):
    txt = (run_dir / "reports" / "benchmark_results.json").read_text(encoding="utf-8")
    hit = re.search(r"float blocks: \[([^\]]*)\]", txt)
    return [b.strip(" '\"") for b in hit.group(1).split(",")] if hit else []


def name_unnamed_nodes(model_path):
    """quant_pre_process splits HardSwish into HardSigmoid + Mul with EMPTY node names, so name-based exclusion would miss
    them. Give each unnamed node the name of the node producing its first input plus its op type, so it stays in its block."""
    m = onnx.load(str(model_path))
    producer = {}
    for i, n in enumerate(m.graph.node):
        if not n.name:
            src = producer.get(n.input[0], "")
            n.name = f"{src}/{n.op_type}_{i}" if src else f"{n.op_type}_{i}"
        for o in n.output:
            producer[o] = n.name
    onnx.save(m, str(model_path))


def nodes_in_blocks(model_path, blocks):
    names = [n.name for n in onnx.load(str(model_path)).graph.node]
    pat = re.compile("|".join(rf"/{re.escape(b)}/" for b in blocks)) if blocks else None
    return [n for n in names if pat and pat.search(n)]


def accuracy(model_path, images, threads=4):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    logits = np.concatenate([s.run(None, {name: b})[0] for b in images.batches(64)])
    return logits


def load_images(run, smoke):
    if smoke:
        return Images.random(64, 1), {"pv_test": Images.random(96, 2)}
    root = Path("/kaggle/input")
    pv = min(find_dirs(root, "plantvillage-dataset"), key=lambda p: len(p.parts))
    pdoc = min(find_dirs(root, "plantdoc-dataset"), key=lambda p: len(p.parts))
    color = find_dirs(pv, "color")[0]
    cal = pd.read_csv(run / "reports" / "calibration_manifest.csv")
    calib = Images.from_paths([color / r for r in cal.rel_path], cal.label)
    sets = {}
    for s in ("pv_test", "pv_segmented", "plantdoc_all"):
        idx = pd.read_csv(run / "predictions" / f"index__{s}.csv")
        base, droot = ("plantdoc-dataset", pdoc) if s == "plantdoc_all" else ("plantvillage-dataset", pv)
        sets[s] = Images.from_paths([droot / p.split(base + "/", 1)[1] for p in idx.path], idx.label)
    return calib, sets


def same_inputs(run_a, run_b):
    """All six runs share the fixed split (SPLIT_SEED 42): identical calibration manifest, and test indexes with the same
    images, labels and order. Paths are compared relative to the dataset folder, because Kaggle's mount prefix changed
    between runs (/kaggle/input/datasets/<owner>/<name>/... vs /kaggle/input/<name>/...)."""
    if (run_a / "reports/calibration_manifest.csv").read_bytes() != (run_b / "reports/calibration_manifest.csv").read_bytes():
        return False
    rel = lambda p: p.split("plantvillage-dataset/", 1)[-1].split("plantdoc-dataset/", 1)[-1]
    for s in ("pv_test", "pv_segmented", "plantdoc_all"):
        a, b = (pd.read_csv(r / "predictions" / f"index__{s}.csv") for r in (run_a, run_b))
        if list(a.label) != list(b.label) or [rel(p) for p in a.path] != [rel(p) for p in b.path]:
            return False
    return True


CALIB = {"minmax": (CalibrationMethod.MinMax, {}), "percentile": (CalibrationMethod.Percentile, {"CalibPercentile": 99.999}),
         "entropy": (CalibrationMethod.Entropy, {})}


def process(arch, seed, run, calib, sets, out, smoke, calibs=("minmax",)):
    tag = f"{arch}_seed{seed}"
    model = build(arch, run / "checkpoints" / "best_fp32.pt")
    blocks = float_blocks(arch, run)
    print(f"== {tag} | float blocks (paper rule): {blocks}")
    fp32 = out / "models" / f"{tag}_fp32.onnx"
    torch.onnx.export(model, torch.randn(1, 3, 224, 224), str(fp32), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
    pre = out / f"{tag}_pre.onnx"
    quant_pre_process(str(fp32), str(pre))
    name_unnamed_nodes(pre)
    excl = nodes_in_blocks(pre, blocks)
    variants = {"fp32": fp32}
    for cal in calibs:
        method, extra = CALIB[cal]
        for v, ex in (("int8", []), ("int8_outlier_aware", excl)):
            name = v if cal == "minmax" else f"{v}@{cal}"
            path = out / "models" / f"{tag}_{name}.onnx"
            quantize_static(str(pre), str(path), Reader(calib, "input"), quant_format=QuantFormat.QDQ, per_channel=True,
                            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                            calibrate_method=method, nodes_to_exclude=ex, extra_options=extra)
            variants[name] = path
    pre.unlink()
    rows, ref = [], {}
    for v, path in variants.items():
        row = {"arch": arch, "seed": seed, "variant": v, "size_mb": round(path.stat().st_size / 1e6, 3),
               "excluded_nodes": len(excl) if "outlier_aware" in v else 0}
        for s, imgs in sets.items():
            lg = accuracy(path, imgs)
            pred = lg.argmax(1)
            if v == "fp32":
                ref[s] = pred
            row[f"acc_{s}"] = float((pred == imgs.y).mean())
            row[f"agree_fp32_{s}"] = float((pred == ref[s]).mean())
            np.savez_compressed(out / "logits" / f"{tag}_{v}__{s}.npz", logits=lg.astype(np.float16), y_true=imgs.y)
        rows.append(row)
        print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items()})
    if not smoke:
        saved = np.load(run / "predictions" / "fp32__pv_test.npz")["logits"].argmax(1)
        agree = float((ref["pv_test"] == saved).mean())
        print(f"sanity {tag}: ONNX FP32 agreement with saved PyTorch logits on pv_test: {agree:.5f}")
        for r in rows:
            r["sanity_fp32_agreement"] = agree
    for v, path in variants.items():                  # only seed 0 MinMax/FP32 models go to the phone
        if seed != 0 or "@" in v:
            path.unlink()
    return rows, {"float_blocks": blocks, "excluded_nodes": excl}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--calibs", default="minmax", help="comma list of minmax, percentile, entropy")
    a = ap.parse_args()
    calibs = tuple(a.calibs.split(","))
    print(f"torch {torch.__version__} | onnx {onnx.__version__} | onnxruntime {ort.__version__}")
    out = Path(__file__).with_name("smoke") if a.smoke else Path("/kaggle/working")
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "logits").mkdir(parents=True, exist_ok=True)
    jobs = [(arch, seed) for arch in ("mobilenet_v3_small", "mobilenet_v2") for seed in ((0,) if a.smoke else (0, 1, 2))]
    if a.smoke:
        runs = {j: Path(__file__).resolve().parents[2] / "runs" / f"{j[0]}_seed{j[1]}" for j in jobs}
    else:
        root = Path("/kaggle/input")
        runs = {}
        for arch, seed in jobs:
            hits = [d for d in find_dirs(root, f"{arch}_seed{seed}") if (d / "checkpoints" / "best_fp32.pt").exists()]
            assert len(hits) == 1, (arch, seed, hits)
            runs[(arch, seed)] = hits[0]
        first = runs[jobs[0]]
        assert all(same_inputs(first, r) for r in runs.values()), "runs do not share the split"
    calib, sets = load_images(runs[jobs[0]], a.smoke)
    rows, meta = [], {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__}
    for job in jobs:
        r, m = process(*job, runs[job], calib, sets, out, a.smoke, calibs)
        rows += r
        meta[f"{job[0]}_seed{job[1]}"] = m
        pd.DataFrame(rows).to_csv(out / "onnx_accuracy.csv", index=False)
    (out / "onnx_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
