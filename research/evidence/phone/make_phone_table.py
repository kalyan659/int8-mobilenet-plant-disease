"""Table for the paper (revision step 4): on-device latency and size on a Samsung Galaxy F14 5G, and ONNX Runtime accuracy.

    python evidence/phone/make_phone_table.py

Inputs: device/bench_results_galaxy_f14.csv (android-bench app, seed-0 models, 5 rounds) and the ONNX Runtime accuracy runs
runs/_kaggle/plantvillage-int8-onnx-phone-models (MinMax, 3 seeds) and runs/_kaggle/plantvillage-int8-onnx-calibration
(Percentile / Entropy, MobileNetV3-Small, 3 seeds). Writes paper_figures/tables/tab08_phone.csv.
"""
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
bench = pd.read_csv(Path(__file__).with_name("device") / "bench_results_galaxy_f14.csv")
bench["model"] = bench.model.str.replace("_seed0", "").str.replace(".onnx", "")
acc = pd.concat([pd.read_csv(ROOT / "runs" / "_kaggle" / k / "onnx_accuracy.csv") for k in
                 ("plantvillage-int8-onnx-phone-models", "plantvillage-int8-onnx-calibration")])
acc = acc.drop_duplicates(subset=["arch", "seed", "variant"])

ARCH = {"mobilenet_v2": "MobileNetV2", "mobilenet_v3_small": "MobileNetV3-Small"}
VAR = {"fp32": "FP32", "int8": "INT8", "int8_outlier_aware": "INT8 outlier-aware (ours)"}


def lat(arch, v, t):
    g = bench[(bench.model == f"{arch}_{v}") & (bench.threads == t)].set_index("round").median_ms
    return g


def accuracy(arch, variant):
    g = acc[(acc.arch == arch) & (acc.variant == variant)].sort_values("seed")
    assert len(g) == 3, (arch, variant, len(g))
    return f"{100 * g.acc_pv_test.mean():.2f}", " / ".join(f"{100 * a:.1f}" for a in g.acc_pv_test)


rows = []
for arch in ("mobilenet_v2", "mobilenet_v3_small"):
    for v in ("fp32", "int8", "int8_outlier_aware"):
        f1, f4 = lat(arch, "fp32", 1), lat(arch, "fp32", 4)
        l1, l4 = lat(arch, v, 1), lat(arch, v, 4)
        size = bench[bench.model == f"{arch}_{v}"].file_mb.iloc[0]
        cals = [("MinMax", v)] if v == "fp32" else [("MinMax", v)] + (
            [("Percentile", f"{v}@percentile")] if arch == "mobilenet_v3_small" else [])
        for k, (cal, key) in enumerate(cals):
            mean, per_seed = accuracy(arch, key)
            first = k == 0
            rows.append({
                "Model": ARCH[arch], "Variant": VAR[v], "Calibration": "–" if v == "fp32" else cal,
                "Size (MB)": f"{size:.2f}" if first else "",
                "Latency 1 thread (ms)": f"{l1.median():.1f}" if first else "",
                "Latency 4 threads (ms)": f"{l4.median():.1f}" if first else "",
                "Speed-up 1 / 4 threads": ("–" if v == "fp32" else f"{(f1 / l1).median():.2f}× / {(f4 / l4).median():.2f}×") if first else "",
                "Accuracy (%)": mean, "Per seed (%)": per_seed})
out = ROOT / "paper_figures" / "tables" / "tab08_phone.csv"
pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8")
print(pd.DataFrame(rows).to_string(index=False))
print(f"\nwrote {out.relative_to(ROOT)}")
