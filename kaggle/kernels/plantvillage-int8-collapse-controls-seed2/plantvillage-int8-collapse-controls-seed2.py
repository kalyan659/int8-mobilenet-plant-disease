"""Revision step 3: controlled tests of the MobileNetV3-Small static-INT8 collapse and of the outlier-aware fix.

Plan and decision rules fixed in research/experiment_log.md (2026-12-20) before any run. One seed per Kaggle CPU kernel:

    python collapse_controls.py --seed 0             # on Kaggle (datasets + original run outputs attached)
    python collapse_controls.py --seed 0 --smoke     # local code check with random images (numbers meaningless)

Reproduces the paper's PTQ exactly (FX graph mode, default x86 qconfig mapping, the same 1,024 calibration images in
manifest order, Resize 256 -> CenterCrop 224 -> ImageNet normalization) and varies one thing per configuration.
"""
import argparse
import copy
import io
import json
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v3_small

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)
THRESHOLD = 16.0                                  # the paper's a-priori outlier threshold
RANDOM_PAIRS_SEED = 2026
N_RANDOM_PAIRS = 5
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
EVAL_TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])


# ------------------------------------------------------------------ data
class ImageCache:
    """Decodes each image set once into uint8 tensors (N, 3, 224, 224); normalization happens per batch."""

    def __init__(self, paths, labels):
        self.labels = torch.as_tensor(np.asarray(labels), dtype=torch.long)
        t0 = time.time()
        self.x = torch.empty((len(paths), 3, 224, 224), dtype=torch.uint8)
        for i, p in enumerate(paths):
            im = EVAL_TF(Image.open(p).convert("RGB"))
            self.x[i] = torch.from_numpy(np.asarray(im, dtype=np.uint8)).permute(2, 0, 1)
        print(f"  cached {len(paths):,} images in {time.time() - t0:.0f} s")

    @classmethod
    def random(cls, n, seed):
        obj = cls.__new__(cls)
        g = torch.Generator().manual_seed(seed)
        obj.x = torch.randint(0, 256, (n, 3, 224, 224), dtype=torch.uint8, generator=g)
        obj.labels = torch.randint(0, 38, (n,), generator=g)
        return obj

    def batches(self, bs=128):
        mean = torch.tensor(MEAN).view(1, 3, 1, 1)
        std = torch.tensor(STD).view(1, 3, 1, 1)
        for i in range(0, len(self.x), bs):
            yield (self.x[i:i + bs].float() / 255 - mean) / std


class Inputs:
    """Locates the original run outputs and the datasets under /kaggle/input and builds the image caches."""

    def __init__(self, seed, smoke):
        self.seed, self.smoke = seed, smoke
        if smoke:
            local = Path(__file__).resolve().parents[2] / "runs" / f"mobilenet_v3_small_seed{seed}"
            self.run = local
            self.calib = ImageCache.random(64, 1)
            self.sets = {"pv_test": ImageCache.random(96, 2), "pv_segmented": ImageCache.random(64, 3),
                         "plantdoc_all": ImageCache.random(48, 4)}
            return
        root = Path("/kaggle/input")
        runs = [d for d in find_dirs(root, f"mobilenet_v3_small_seed{seed}") if (d / "checkpoints" / "best_fp32.pt").exists()]
        assert len(runs) == 1, runs
        self.run = runs[0]
        print("run outputs:", self.run)
        pv = self._dataset_root(root, "plantvillage-dataset")
        pdoc = self._dataset_root(root, "plantdoc-dataset")
        cal = pd.read_csv(self.run / "reports" / "calibration_manifest.csv")
        color = find_dirs(pv, "color")[0]
        print("calibration", len(cal))
        self.calib = ImageCache([color / r for r in cal.rel_path], cal.label)
        self.sets = {}
        for s in ("pv_test", "pv_segmented", "plantdoc_all"):
            idx = pd.read_csv(self.run / "predictions" / f"index__{s}.csv")
            base, ds_root = ("plantdoc-dataset", pdoc) if s == "plantdoc_all" else ("plantvillage-dataset", pv)
            paths = [ds_root / p.split(base + "/", 1)[1] for p in idx.path]
            print(s, len(paths))
            self.sets[s] = ImageCache(paths, idx.label)

    @staticmethod
    def _dataset_root(root, name):
        hits = find_dirs(root, name)
        assert hits, name
        return min(hits, key=lambda p: len(p.parts))


def find_dirs(root, name, max_depth=6):
    """Directories called `name` below root, searching directories only (never listing the image files' folders twice)."""
    import os
    hits, stack = [], [(Path(root), 0)]
    while stack:
        d, depth = stack.pop()
        try:
            subs = [e for e in os.scandir(d) if e.is_dir()]
        except OSError:
            continue
        for e in subs:
            p = Path(e.path)
            if e.name == name:
                hits.append(p)
            elif depth < max_depth:
                stack.append((p, depth + 1))
    return sorted(hits)


# ------------------------------------------------------------------ models and quantization
def load_fp32(run_dir):
    ck = torch.load(run_dir / "checkpoints" / "best_fp32.pt", map_location="cpu", weights_only=True)
    m = mobilenet_v3_small(weights=None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(ck["class_names"]))
    m.load_state_dict(ck["model_state"])
    return m.eval()


@torch.inference_mode()
def logits_of(model, cache):
    return torch.cat([model(x) for x in cache.batches()]).float()


def qmapping(float_blocks=(), observer=None):
    from torch.ao.quantization import QConfig, get_default_qconfig_mapping
    qmap = get_default_qconfig_mapping(torch.backends.quantized.engine)
    if observer == "minmax":
        from torch.ao.quantization.observer import MinMaxObserver
        base = qmap.global_qconfig
        qmap.set_global(QConfig(activation=MinMaxObserver.with_args(reduce_range=True), weight=base.weight))
    for n in float_blocks:
        qmap.set_module_name(n, None)
    return qmap


@torch.inference_mode()
def ptq(float_model, calib, float_blocks=(), observer=None):
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    m = copy.deepcopy(float_model).eval()
    prepared = prepare_fx(m, qmapping(float_blocks, observer), (torch.randn(1, 3, 224, 224),))
    for x in calib.batches(32):
        prepared(x)
    return convert_fx(prepared)


def int8_convs(qm):
    n_q = sum(1 for _, mod in qm.named_modules() if "quantized" in type(mod).__module__ and "Conv" in type(mod).__name__)
    n_f = sum(1 for _, mod in qm.named_modules() if isinstance(mod, nn.Conv2d) and "quantized" not in type(mod).__module__)
    return n_q, n_f


def size_mb(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return buf.tell() / 1e6


@torch.inference_mode()
def latency_ms(m, warmup=10, runs=50):
    torch.set_num_threads(1)
    x = torch.randn(1, 3, 224, 224)
    for _ in range(warmup):
        m(x)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        m(x)
        ts.append((time.perf_counter() - t0) * 1000)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    return statistics.median(ts)


# ------------------------------------------------------------------ the equalization intervention
@torch.inference_mode()
def stem_channel_ranges(model, calib):
    """Per-channel range (max - min) of the stem output on the calibration images (the tensor the rule flags)."""
    mx = mn = None
    for x in calib.batches(32):
        y = model.features[0](x)
        ch = y.transpose(0, 1).reshape(y.shape[1], -1)
        a, b = ch.max(1).values, ch.min(1).values
        mx = a if mx is None else torch.maximum(mx, a)
        mn = b if mn is None else torch.minimum(mn, b)
    return mx - mn


@torch.inference_mode()
def equalize_stem(model, ranges):
    """Scale each outlier stem channel down to the largest non-outlier range (BN gamma/beta), and scale the next depthwise
    filter up by the inverse. Exact where the hard-swish input stays in its linear region (x >= 3 before and after)."""
    m = copy.deepcopy(model)
    med = ranges.median()
    out = (ranges / med > THRESHOLD).nonzero().flatten().tolist()
    if not out:
        return m, {"outlier_channels": [], "scales": []}
    target = ranges[ranges / med <= THRESHOLD].max()
    bn = m.features[0][1]
    dw = m.features[1].block[0][0]
    assert isinstance(bn, nn.BatchNorm2d) and dw.groups == dw.in_channels == ranges.numel()
    scales = []
    for c in out:
        s = float(target / ranges[c])
        bn.weight[c] *= s
        bn.bias[c] *= s
        dw.weight[c] /= s
        scales.append(round(s, 5))
    return m, {"outlier_channels": out, "scales": scales, "ratio_before": round(float(ranges.max() / med), 1),
               "target_range": round(float(target), 3)}


# ------------------------------------------------------------------ single-tensor causal test (amendment, logged)
class StemFakeQuant(nn.Module):
    """FP32 network in which ONLY the stem output tensor is fake-quantized (7-bit range, as x86 activations).

    mode 'per_tensor'  : one scale for all channels, default HistogramObserver (what full INT8 does to this tensor)
    mode 'per_channel' : one scale per channel, min/max per channel (same bit width, finer granularity)
    mode 'skip_outlier': one scale computed from the non-outlier channels; the outlier channel(s) stay in float
    """

    def __init__(self, model, calib, mode, outliers):
        super().__init__()
        from torch.ao.quantization.observer import HistogramObserver, PerChannelMinMaxObserver
        self.model, self.mode, self.outliers = copy.deepcopy(model).eval(), mode, list(outliers)
        keep = [c for c in range(model.features[0][0].out_channels) if c not in self.outliers]
        self.keep = torch.tensor(keep)
        obs = (PerChannelMinMaxObserver(ch_axis=1, dtype=torch.quint8, qscheme=torch.per_channel_affine, reduce_range=True)
               if mode == "per_channel" else HistogramObserver(dtype=torch.quint8, reduce_range=True))
        with torch.inference_mode():
            for x in calib.batches(32):
                y = self.model.features[0](x)
                obs(y[:, self.keep] if mode == "skip_outlier" else y)
        self.scale, self.zp = obs.calculate_qparams()

    @torch.inference_mode()
    def forward(self, x):
        y = self.model.features[0](x)
        if self.mode == "per_channel":
            y = torch.fake_quantize_per_channel_affine(y, self.scale, self.zp.int(), 1, 0, 127)
        elif self.mode == "per_tensor":
            y = torch.fake_quantize_per_tensor_affine(y, float(self.scale), int(self.zp), 0, 127)
        else:
            q = y.clone()
            q[:, self.keep] = torch.fake_quantize_per_tensor_affine(y[:, self.keep], float(self.scale), int(self.zp), 0, 127)
            y = q
        for blk in self.model.features[1:]:
            y = blk(y)
        y = self.model.avgpool(y).flatten(1)
        return self.model.classifier(y)


# ------------------------------------------------------------------ experiment
def random_pairs():
    rs = np.random.RandomState(RANDOM_PAIRS_SEED)
    blocks = [f"features.{i}" for i in range(2, 13)]
    pairs, seen = [], set()
    while len(pairs) < N_RANDOM_PAIRS:
        p = tuple(sorted(rs.choice(blocks, 2, replace=False).tolist(), key=lambda b: int(b.split(".")[1])))
        if p not in seen:
            seen.add(p)
            pairs.append(p)
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    engines = torch.backends.quantized.supported_engines
    torch.backends.quantized.engine = "x86" if "x86" in engines else ("fbgemm" if "fbgemm" in engines else "onednn")
    print(f"torch {torch.__version__} | engine {torch.backends.quantized.engine} | seed {args.seed} | smoke {args.smoke}")
    out = Path("/kaggle/working" if not args.smoke else Path(__file__).with_name(f"smoke_seed{args.seed}"))
    (out / "logits").mkdir(parents=True, exist_ok=True)

    data = Inputs(args.seed, args.smoke)
    fp32 = load_fp32(data.run)
    ranges = stem_channel_ranges(fp32, data.calib)
    eq_model, eq_info = equalize_stem(fp32, ranges)
    print("equalization:", eq_info)

    configs = [("F0", "FP32 (CPU)", lambda: fp32, False),
               ("Q0", "full INT8", lambda: ptq(fp32, data.calib), True),
               ("Q1", "stem in float", lambda: ptq(fp32, data.calib, ["features.0"]), True),
               ("Q2", "block 1 in float", lambda: ptq(fp32, data.calib, ["features.1"]), True),
               ("Q3", "stem + block 1 in float (outlier-aware rule)",
                lambda: ptq(fp32, data.calib, ["features.0", "features.1"]), True)]
    for k, pair in enumerate(random_pairs(), 1):
        configs.append((f"R{k}", f"random pair in float: {', '.join(pair)}",
                        (lambda p=pair: ptq(fp32, data.calib, list(p))), True))
    outliers = eq_info["outlier_channels"]
    configs += [("S1", "FP32, stem output fake-quant per-tensor",
                 lambda: StemFakeQuant(fp32, data.calib, "per_tensor", outliers), False),
                ("S2", "FP32, stem output fake-quant per-channel",
                 lambda: StemFakeQuant(fp32, data.calib, "per_channel", outliers), False),
                ("S3", "FP32, stem output per-tensor, outlier channel float",
                 lambda: StemFakeQuant(fp32, data.calib, "skip_outlier", outliers), False)]
    configs += [("E0", "FP32 after outlier-channel equalization", lambda: eq_model, False),
                ("E1", "full INT8 after equalization", lambda: ptq(eq_model, data.calib), True),
                ("M0", "full INT8, MinMax activation observers", lambda: ptq(fp32, data.calib, observer="minmax"), True)]

    rows, fp32_pred = [], {}
    for cid, desc, build, is_q in configs:
        t0 = time.time()
        model = build()
        row = {"seed": args.seed, "config": cid, "description": desc}
        for s, cache in data.sets.items():
            lg = logits_of(model, cache)
            pred = lg.argmax(1)
            if cid == "F0":
                fp32_pred[s] = pred
            row[f"acc_{s}"] = float((pred == cache.labels).float().mean())
            row[f"agree_fp32_{s}"] = float((pred == fp32_pred[s]).float().mean())
            np.savez_compressed(out / "logits" / f"{cid}__{s}.npz", logits=lg.numpy().astype(np.float16),
                                y_true=cache.labels.numpy())
        n_q, n_f = int8_convs(model) if is_q else (0, sum(isinstance(m, nn.Conv2d) for m in model.modules()))
        row.update({"int8_convs": n_q, "float_convs": n_f, "size_mb": round(size_mb(model), 3),
                    "latency_ms_1thr": round(latency_ms(model), 2), "time_s": round(time.time() - t0, 1)})
        rows.append(row)
        print(f"{cid:<3} {desc:<52} pv_test {row['acc_pv_test']:.4f} | segmented {row['acc_pv_segmented']:.4f} | "
              f"plantdoc {row['acc_plantdoc_all']:.4f} | int8 conv {n_q} float conv {n_f} | {row['size_mb']} MB | "
              f"{row['latency_ms_1thr']} ms | {row['time_s']} s")

    # sanity against the original run (skipped in smoke mode)
    sanity = {}
    if not args.smoke:
        saved = np.load(data.run / "predictions" / "fp32__pv_test.npz")["logits"].argmax(1)
        sanity["fp32_agreement_with_saved_logits"] = float((fp32_pred["pv_test"].numpy() == saved).mean())
        ref = pd.read_csv(data.run / "reports" / "shift_results.csv")
        get = lambda e: float(ref[(ref.experiment == e) & (ref.test_set == "pv_test")].accuracy.iloc[0])
        acc = {r["config"]: r["acc_pv_test"] for r in rows}
        sanity["Q0_minus_paper_ptq_pp"] = 100 * (acc["Q0"] - get("INT8 PTQ"))
        sanity["Q3_minus_paper_oa_ptq_pp"] = 100 * (acc["Q3"] - get("INT8 PTQ outlier-aware"))
        sanity["pass"] = (sanity["fp32_agreement_with_saved_logits"] >= 0.999 and abs(sanity["Q0_minus_paper_ptq_pp"]) <= 0.5
                          and abs(sanity["Q3_minus_paper_oa_ptq_pp"]) <= 0.5)
    pd.DataFrame(rows).to_csv(out / f"collapse_controls_seed{args.seed}.csv", index=False)
    (out / f"collapse_controls_seed{args.seed}.json").write_text(json.dumps(
        {"torch": torch.__version__, "engine": torch.backends.quantized.engine, "equalization": eq_info,
         "stem_ranges": [round(float(v), 4) for v in ranges], "random_pairs": random_pairs(), "sanity": sanity}, indent=2))
    print("sanity:", sanity)


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--seed", "2"]   # Kaggle kernel: fixed seed
    main()
