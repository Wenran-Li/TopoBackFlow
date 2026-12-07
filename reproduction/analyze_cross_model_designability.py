from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import wilcoxon, binomtest

PROJECT = Path(__file__).resolve().parent.parent

BASE = (
    PROJECT
    / "results/02_rfdiffusion_comparison/metrics"
)

df = pd.read_csv(
    BASE / "cross_model_complete_per_backbone.csv"
)

assert len(df) == 120

assert not df.duplicated(
    ["experiment", "val_idx"]
).any()

COMPARISONS = [
    ("TB_B_correct", "RF_A_shared_T50"),
    ("TB_A_unknown", "RF_A_shared_T50"),
    ("TB_B_correct", "TB_A_unknown"),
]

METRICS = [
    "designable",
    "max_sctm",
    "joint_pass_standard",
    "joint_pass_relaxed",
    "joint_pass_strict",
]

rng = np.random.default_rng(42)

bootstrap_idx = rng.integers(
    0, 40, size=(10000, 40)
)

records = []

for a, b in COMPARISONS:

    aa = (
        df[df.experiment == a]
        .set_index("val_idx")
        .sort_index()
    )

    bb = (
        df[df.experiment == b]
        .set_index("val_idx")
        .sort_index()
    )

    assert len(aa) == len(bb) == 40

    assert aa.index.equals(bb.index)

    for col in ["pdb_id", "length", "profile_hash"]:
        assert (aa[col] == bb[col]).all()

    for metric in METRICS:

        x = aa[metric].to_numpy(dtype=float)
        y = bb[metric].to_numpy(dtype=float)

        assert np.isfinite(x).all()
        assert np.isfinite(y).all()

        diff = x - y

        ci = np.percentile(
            diff[bootstrap_idx].mean(axis=1),
            [2.5, 97.5],
        )

        wins = int((diff > 0).sum())
        losses = int((diff < 0).sum())

        if metric == "max_sctm":

            p = (
                wilcoxon(
                    diff,
                    method="approx",
                ).pvalue
                if np.any(diff != 0)
                else 1.0
            )

            test = "Wilcoxon approximation"

        else:

            p = (
                binomtest(
                    wins,
                    wins + losses,
                    0.5,
                ).pvalue
                if wins + losses
                else 1.0
            )

            test = "Exact McNemar"

        records.append({
            "method_a": a,
            "method_b": b,
            "metric": metric,
            "mean_a": x.mean(),
            "mean_b": y.mean(),
            "difference": diff.mean(),
            "ci_low": ci[0],
            "ci_high": ci[1],
            "wins": wins,
            "losses": losses,
            "ties": 40 - wins - losses,
            "test": test,
            "p_value": p,
        })

out = pd.DataFrame(records)


def holm(p):

    p = np.asarray(p, dtype=float)

    order = np.argsort(p)

    adjusted = np.empty(len(p))

    adjusted[order] = np.minimum(
        1,
        np.maximum.accumulate(
            p[order] * (
                len(p) - np.arange(len(p))
            )
        )
    )

    return adjusted


# Treat all cross-model downstream tests
# as an exploratory family.

out["p_holm"] = np.nan

cross = out.method_b == "RF_A_shared_T50"

for mask in [cross, ~cross]:

    out.loc[mask, "p_holm"] = holm(
        out.loc[mask, "p_value"]
    )

out.to_csv(
    BASE / "cross_model_designability_statistics.csv",
    index=False,
)

print("\n===== Cross-model downstream statistics =====")

print(out.round(6).to_string(index=False))

print("\n===== Standard JSR =====")

print(
    out[
        out.metric == "joint_pass_standard"
    ].round(6).to_string(index=False)
)

print("\nCROSS-MODEL DOWNSTREAM STATISTICS: PASS")

