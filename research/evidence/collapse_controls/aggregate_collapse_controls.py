"""Aggregate the three Kaggle runs of collapse_controls.py into the paper table (revision step 3).

    python evidence/collapse_controls/aggregate_collapse_controls.py

Verdicts use the rules fixed in experiment_log.md (2026-12-20) before the runs: collapsed = pv_test accuracy < 50% in 3/3 seeds;
restored = within 1.0 pp of the same seed's FP32 in 3/3; otherwise partial (or mixed if the seeds disagree).
Writes paper_figures/tables/tab07_collapse_controls.csv and prints the per-seed table.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
RUNS = [ROOT / "runs" / "_kaggle" / f"plantvillage-int8-collapse-controls-seed{s}" for s in (0, 1, 2)]

GROUPS = [
    ("Locating the cause (static INT8, x86)", [("Q0", "none (full INT8)"), ("Q1", "stem"), ("Q2", "block 1"),
                                               ("Q3", "stem + block 1 (outlier-aware rule)")]),
    ("Control: two random blocks in floating point", [("R1", None), ("R2", None), ("R3", None), ("R4", None), ("R5", None)]),
    ("Single-tensor test: FP32 network, only the stem output quantized (7-bit)",
     [("S1", "per-tensor scale (as in INT8)"), ("S2", "per-channel scales"), ("S3", "per-tensor, outlier channel in float")]),
    ("Standard remedies, full INT8", [("E1", "outlier-channel equalization"), ("M0", "min/max calibration")]),
]


def verdict(acc, fp32):
    if all(a < 0.5 for a in acc):
        return "collapsed (3/3)"
    if all(f - a <= 0.01 for a, f in zip(acc, fp32)):
        return "restored (3/3)"
    if all(a >= 0.5 for a in acc):
        return "partial (3/3)"
    return "mixed"


def main():
    d = pd.concat([pd.read_csv(r / f"collapse_controls_seed{s}.csv") for s, r in enumerate(RUNS)])
    meta = [json.loads((r / f"collapse_controls_seed{s}.json").read_text()) for s, r in enumerate(RUNS)]
    pairs = meta[0]["random_pairs"]
    assert all(m["random_pairs"] == pairs for m in meta)
    fp32 = d[d.config == "F0"].sort_values("seed").acc_pv_test.tolist()
    rows = []
    for group, items in GROUPS:
        for cid, label in items:
            g = d[d.config == cid].sort_values("seed")
            acc = g.acc_pv_test.tolist()
            if label is None:
                label = " + ".join(b.replace("features.", "block ") for b in pairs[int(cid[1]) - 1])
            convs = g.int8_convs.iloc[0]
            rows.append({"Group": group, "Configuration": label,
                         "INT8 conv": f"{convs}/52" if convs else "0/52 (FP32)",
                         "Accuracy (%)": f"{100 * sum(acc) / 3:.2f}",
                         "Per seed (%)": " / ".join(f"{100 * a:.1f}" for a in acc),
                         "Background removed (%)": f"{100 * g.acc_pv_segmented.mean():.1f}",
                         "Verdict": verdict(acc, fp32)})
    out = ROOT / "paper_figures" / "tables" / "tab07_collapse_controls.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8")
    print(pd.DataFrame(rows).drop(columns="Group").to_string(index=False))
    print("\nFP32 pv_test per seed:", [round(100 * f, 2) for f in fp32],
          "| FP32 background removed mean:", round(100 * d[d.config == "F0"].acc_pv_segmented.mean(), 1))
    print("equalization:", [m["equalization"] for m in meta])
    print("sanity:", [m["sanity"] for m in meta])
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
