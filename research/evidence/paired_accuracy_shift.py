"""Paired accuracy change FP32 -> INT8 per test set, and shift amplification on the same leaves (revision step 2).

Answers the COMPAG editor's point that prediction flips alone do not show reduced diagnostic accuracy. Plan fixed in
experiment_log.md (2026-12-20) before this script was run. Uses only the saved logits of the six v2.3.0 runs.

    python evidence/paired_accuracy_shift.py

Bootstrap note: an image's paired outcome d = correct(INT8) - correct(FP32) takes one of three values (-1, 0, +1), so a
bootstrap resample of n images is a multinomial draw over those three outcome counts; resampling counts is exactly
equivalent to resampling images and much faster. The paired-leaf bootstrap for the shift amplification uses the 3 x 3 = 9
joint outcomes (clean view, background-removed view) of each leaf in the same way.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
RUNS = sorted(p for p in (ROOT / "runs").glob("mobilenet_*_seed[0-2]") if p.is_dir())
OUT = Path(__file__).with_suffix("")
N_BOOT, SEED, TOL = 10_000, 0, 1e-9

VARIANTS = {"INT8 PTQ": "int8_ptq", "INT8 QAT": "int8_qat", "INT8 PTQ outlier-aware": "int8_ptq_outlier_aware",
            "INT8 QAT outlier-aware": "int8_qat_outlier_aware", "INT8 dynamic (Khan2023 protocol)": "int8_dynamic_khan2023_protocol"}
COLLAPSED = {("mobilenet_v3_small", "INT8 PTQ"), ("mobilenet_v3_small", "INT8 QAT")}   # reported, not interpreted


@dataclass(frozen=True)
class Outcome:
    """Paired correctness of FP32 and one variant on the same images."""
    fp32_ok: np.ndarray
    int8_ok: np.ndarray
    flipped: np.ndarray

    @property
    def d(self):
        return self.int8_ok.astype(int) - self.fp32_ok.astype(int)


class RunOutputs:
    """Predictions of one run, with the test-set views needed by the plan."""

    def __init__(self, run: Path):
        self.run, self.name = run, run.name
        self.arch = run.name.rsplit("_seed", 1)[0]
        self.seed = int(run.name.rsplit("_seed", 1)[1])
        pairs = pd.read_csv(run / "reports" / "segmented_pairs.csv")
        self.matched_pos = pairs["test_position"].to_numpy()
        cmap = pd.read_csv(run / "reports" / "plantdoc_class_map.csv")
        names = __import__("json").loads((run / "experiment_config.json").read_text())["derived"]["class_names"]
        mapped = sorted(set(cmap["plantvillage_class"]))
        self.restricted = np.array([names.index(c) for c in mapped])
        assert len(self.restricted) == 28, len(self.restricted)

    def _load(self, variant_file, split):
        z = np.load(self.run / "predictions" / f"{variant_file}__{split}.npz")
        return z["logits"], z["y_true"]

    def predictions(self, variant_file, test_set):
        """Predicted class and true label for a test-set key used in shift_results.csv (plus its protocol)."""
        if test_set == "pv_test_matched":
            lg, y = self._load(variant_file, "pv_test")
            return lg[self.matched_pos].argmax(1), y[self.matched_pos]
        if test_set.startswith("plantdoc_all"):
            lg, y = self._load(variant_file, "plantdoc_all")
            if test_set.endswith("restricted"):
                masked = np.full_like(lg, -np.inf)
                masked[:, self.restricted] = lg[:, self.restricted]
                return masked.argmax(1), y
            return lg.argmax(1), y
        lg, y = self._load(variant_file, test_set)
        return lg.argmax(1), y

    def outcome(self, variant_file, test_set):
        pf, y = self.predictions("fp32", test_set)
        pq, y2 = self.predictions(variant_file, test_set)
        assert np.array_equal(y, y2)
        return Outcome(pf == y, pq == y, pf != pq), y


def boot_ci(d, rng):
    """95% percentile CI of mean(d) for d in {-1,0,1}, by multinomial resampling of the outcome counts."""
    n = len(d)
    p = np.array([(d == -1).sum(), (d == 0).sum(), (d == 1).sum()]) / n
    draws = rng.multinomial(n, p, size=N_BOOT)
    means = (draws[:, 2] - draws[:, 0]) / n
    return np.percentile(means, [2.5, 97.5])


def boot_ci_diffdiff(d_shift, d_clean, rng):
    """95% CI of mean(d_shift) - mean(d_clean) over leaves, resampling leaves (both views together)."""
    n = len(d_shift)
    joint = (d_shift + 1) * 3 + (d_clean + 1)                  # 9 joint outcomes
    counts = np.bincount(joint, minlength=9)
    draws = rng.multinomial(n, counts / n, size=N_BOOT)
    ds = np.repeat(np.array([-1, 0, 1]), 3)
    dc = np.tile(np.array([-1, 0, 1]), 3)
    vals = (draws * (ds - dc)).sum(1) / n
    return np.percentile(vals, [2.5, 97.5])


def verdict(los, his, word_neg="reduces", word_pos="improves"):
    if all(h < 0 for h in his):
        return word_neg
    if all(lo > 0 for lo in los):
        return word_pos
    if all(lo <= 0 <= h for lo, h in zip(los, his)):
        return "no detectable change"
    return "inconsistent across seeds"


PAPER_ROWS = [("mobilenet_v2", "INT8 PTQ"), ("mobilenet_v2", "INT8 QAT"),
              ("mobilenet_v3_small", "INT8 PTQ outlier-aware"), ("mobilenet_v3_small", "INT8 QAT outlier-aware")]
PAPER_SETS = {"pv_test_matched": "Color", "pv_segmented": "Background removed", "plantdoc_all_strict": "PlantDoc"}
ARCH_LABEL = {"mobilenet_v2": "MobileNetV2", "mobilenet_v3_small": "MobileNetV3-Small"}
VAR_LABEL = {"INT8 PTQ": "PTQ", "INT8 QAT": "QAT", "INT8 PTQ outlier-aware": "Outlier-aware PTQ",
             "INT8 QAT outlier-aware": "Outlier-aware QAT"}


def write_paper_table(d, dd):
    """Table 6 of the paper: paired accuracy change per working INT8 variant and test set, over three seeds."""
    rows = []
    word = {"reduces": "lower (3/3)", "improves": "higher (3/3)", "no detectable change": "no change (3/3)",
            "inconsistent across seeds": "inconsistent"}
    for arch, var in PAPER_ROWS:
        for key, name in PAPER_SETS.items():
            g = d[(d.arch == arch) & (d.variant == var) & (d.test_set == key)].sort_values("seed")
            fl = g[["flips", "right_to_wrong", "wrong_to_right", "wrong_to_other_wrong"]].sum()
            share = lambda v: f"{100 * v / max(fl.flips, 1):.0f}%"
            rows.append({"Model": ARCH_LABEL[arch], "Variant": VAR_LABEL[var], "Test set": name,
                         "Accuracy change (pp)": f"{100 * g.delta.mean():+.2f}",
                         "Per seed": " / ".join(f"{100 * v:+.1f}" for v in g.delta),
                         "95% CI": word[verdict(g.ci_lo, g.ci_hi)],
                         "R→W": share(fl.right_to_wrong), "W→R": share(fl.wrong_to_right),
                         "W→W′": share(fl.wrong_to_other_wrong)})
        g = dd[(dd.arch == arch) & (dd.variant == var)].sort_values("seed")
        rows.append({"Model": ARCH_LABEL[arch], "Variant": VAR_LABEL[var], "Test set": "Shift effect",
                     "Accuracy change (pp)": f"{100 * g.diffdiff.mean():+.2f}",
                     "Per seed": " / ".join(f"{100 * v:+.1f}" for v in g.diffdiff),
                     "95% CI": word[verdict(g.ci_lo, g.ci_hi)],
                     "R→W": "", "W→R": "", "W→W′": ""})
    out = ROOT / "paper_figures" / "tables" / "tab06_paired_shift.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")


def main():
    sets = {"pv_test": ("pv_test", "all_classes"), "pv_test_matched": ("pv_test_matched", "all_classes"),
            "pv_segmented": ("pv_segmented", "all_classes"), "plantdoc_all_strict": ("plantdoc_all", "strict"),
            "plantdoc_all_restricted": ("plantdoc_all", "restricted")}
    rows, dd_rows = [], []
    for run_dir in RUNS:
        run = RunOutputs(run_dir)
        ref = pd.read_csv(run_dir / "reports" / "shift_results.csv")
        for label, vfile in VARIANTS.items():
            outs = {}
            for key, (ts, proto) in sets.items():
                o, y = run.outcome(vfile, key)
                outs[key] = o
                r = ref[(ref.experiment == label) & (ref.test_set == ts) & (ref.protocol == proto)]
                rf = ref[(ref.experiment == "FP32") & (ref.test_set == ts) & (ref.protocol == proto)]
                assert len(r) == 1 and len(rf) == 1, (run.name, label, key)
                assert abs(o.int8_ok.mean() - r.accuracy.iloc[0]) < TOL, (run.name, label, key, "int8 acc mismatch")
                assert abs(o.fp32_ok.mean() - rf.accuracy.iloc[0]) < TOL, (run.name, key, "fp32 acc mismatch")
                b = int((o.fp32_ok & ~o.int8_ok).sum())
                c = int((~o.fp32_ok & o.int8_ok).sum())
                wrong_wrong = int((~o.fp32_ok & ~o.int8_ok & o.flipped).sum())
                assert b + c + wrong_wrong == int(o.flipped.sum())
                p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
                if not np.isnan(r.mcnemar_p.iloc[0]):
                    assert abs(p - r.mcnemar_p.iloc[0]) < 1e-6, (run.name, label, key, "mcnemar mismatch")
                lo, hi = boot_ci(o.d, np.random.default_rng(SEED))
                rows.append({"arch": run.arch, "seed": run.seed, "variant": label, "test_set": key, "n": len(y),
                             "acc_fp32": o.fp32_ok.mean(), "acc_int8": o.int8_ok.mean(), "delta": o.d.mean(),
                             "ci_lo": lo, "ci_hi": hi, "mcnemar_p": p, "flips": int(o.flipped.sum()),
                             "right_to_wrong": b, "wrong_to_right": c, "wrong_to_other_wrong": wrong_wrong,
                             "collapsed": (run.arch, label) in COLLAPSED})
            ds, dc = outs["pv_segmented"].d, outs["pv_test_matched"].d
            lo, hi = boot_ci_diffdiff(ds, dc, np.random.default_rng(SEED))
            dd_rows.append({"arch": run.arch, "seed": run.seed, "variant": label, "delta_clean": dc.mean(),
                            "delta_segmented": ds.mean(), "diffdiff": ds.mean() - dc.mean(), "ci_lo": lo, "ci_hi": hi,
                            "collapsed": (run.arch, label) in COLLAPSED})
    d, dd = pd.DataFrame(rows), pd.DataFrame(dd_rows)
    d.to_csv(OUT.with_suffix(".csv"), index=False)
    dd.to_csv(OUT.with_name(OUT.name + "_diffdiff.csv"), index=False)
    print("Sanity checks passed: all FP32/INT8 accuracies match shift_results.csv; McNemar p values match.\n")

    pp = lambda v: f"{100 * v:+.2f}"
    print("A1. Paired accuracy change INT8 - FP32 (pp), 95% bootstrap CI per seed; verdict by the pre-set rule")
    for (arch, var, ts), g in d.groupby(["arch", "variant", "test_set"], sort=False):
        g = g.sort_values("seed")
        tag = " [collapsed: not interpreted]" if g.collapsed.iloc[0] else ""
        cis = "; ".join(f"{pp(r.delta)} [{pp(r.ci_lo)}, {pp(r.ci_hi)}]" for r in g.itertuples())
        flips = g[["flips", "right_to_wrong", "wrong_to_right", "wrong_to_other_wrong"]].sum()
        ww = flips.wrong_to_other_wrong / max(flips.flips, 1)
        print(f"{arch:<19}{var:<34}{ts:<24} {cis}  -> {verdict(g.ci_lo, g.ci_hi)}{tag}"
              f" | flips R->W {flips.right_to_wrong}, W->R {flips.wrong_to_right}, W->W' {flips.wrong_to_other_wrong} ({100 * ww:.0f}% W->W')")
    write_paper_table(d, dd)
    print("\nA2. Shift amplification on the same 7,964 leaves: (INT8-FP32 on background-removed) - (INT8-FP32 on color), pp")
    for (arch, var), g in dd.groupby(["arch", "variant"], sort=False):
        g = g.sort_values("seed")
        tag = " [collapsed: not interpreted]" if g.collapsed.iloc[0] else ""
        cis = "; ".join(f"{pp(r.diffdiff)} [{pp(r.ci_lo)}, {pp(r.ci_hi)}]" for r in g.itertuples())
        print(f"{arch:<19}{var:<34} {cis}  -> {verdict(g.ci_lo, g.ci_hi, 'shift amplifies the INT8 loss', 'INT8 gains under shift')}{tag}")


if __name__ == "__main__":
    main()
