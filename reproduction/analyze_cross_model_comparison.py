from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import wilcoxon, binomtest


PROJECT = Path(__file__).resolve().parent.parent

BASE = (
    PROJECT
    / "results/02_rfdiffusion_comparison/metrics"
)

INDEPENDENT = (
    PROJECT
    / "results/05_independent_confirmation/metrics"
)

correct = pd.read_csv(
    INDEPENDENT / "topology_per_backbone.csv"
)

correct = correct[
    correct.experiment == "B0_constant_100"
].copy()

correct["experiment"] = "TB_B_correct"

unknown = pd.read_csv(
    BASE / "TB_A_unknown_topology.csv"
)

rf = pd.read_csv(
    BASE / "RF_A_shared_T50_topology.csv"
)

methods = {
    "TB_B_correct": correct,
    "TB_A_unknown": unknown,
    "RF_A_shared_T50": rf,
}

METRICS = [
    "dssp_accuracy",
    "contact_f1",
    "orientation_accuracy",
    "topology_pass_standard",
]

for name, df in methods.items():

    df = df.set_index("val_idx").sort_index()

    assert len(df) == 40
    assert df.index.is_unique
    assert list(df.index) == list(range(40))

    assert np.isfinite(
        df[METRICS].to_numpy(dtype=float)
    ).all()

    methods[name] = df

reference = methods["TB_B_correct"]

for name, df in methods.items():

    assert df.index.equals(reference.index)

    for col in [
        "profile_hash",
        "pdb_id",
        "length",
    ]:

        assert (
            df[col] == reference[col]
        ).all(), (name, col)


# ============================================================
# Summary table
# ============================================================

summary = []

for name, df in methods.items():

    row = {
        "experiment": name,
        "n_backbones": len(df),
    }

    for metric in METRICS:

        row[metric] = df[metric].mean()

    summary.append(row)

summary = pd.DataFrame(summary)

summary.to_csv(
    BASE / "cross_model_topology_summary.csv",
    index=False,
)

print("\n===== Cross-model comparison =====")

print(summary.round(6).to_string(index=False))


# ============================================================
# Paired statistics
# ============================================================

COMPARISONS = [
    ("TB_B_correct", "RF_A_shared_T50"),
    ("TB_A_unknown", "RF_A_shared_T50"),
    ("TB_B_correct", "TB_A_unknown"),
]

rng = np.random.default_rng(42)

bootstrap = rng.integers(
    0, 40, size=(10000, 40)
)

records = []

for a, b in COMPARISONS:

    aa = methods[a]
    bb = methods[b]

    for metric in METRICS:

        x = aa[metric].to_numpy(dtype=float)
        y = bb[metric].to_numpy(dtype=float)

        diff = x - y

        ci = np.percentile(
            diff[bootstrap].mean(axis=1),
            [2.5, 97.5],
        )

        wins = int((diff > 0).sum())
        losses = int((diff < 0).sum())

        if metric == "topology_pass_standard":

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

        else:

            p = (
                wilcoxon(
                    diff,
                    method="approx",
                ).pvalue
                if np.any(diff != 0)
                else 1.0
            )

            test = "Wilcoxon approximation"

        # Exact sign test as sensitivity analysis.

        sign_p = (
            binomtest(
                wins,
                wins + losses,
                0.5,
            ).pvalue
            if wins + losses
            else 1.0
        )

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
            "sign_test_p": sign_p,
        })


out = pd.DataFrame(records)


def holm(p):

    p = np.asarray(p)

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


# Separate cross-model contrasts from the
# previously analyzed within-model ablation.

out["p_holm"] = np.nan
out["sign_test_p_holm"] = np.nan

cross = (
    out.method_b == "RF_A_shared_T50"
)

for mask in [cross, ~cross]:

    out.loc[mask, "p_holm"] = holm(
        out.loc[mask, "p_value"]
    )

    out.loc[mask, "sign_test_p_holm"] = holm(
        out.loc[mask, "sign_test_p"]
    )

out.to_csv(
    BASE / "cross_model_topology_statistics.csv",
    index=False,
)

print("\n===== Paired statistical comparison =====")

print(out.round(6).to_string(index=False))

print("\n===== Significant cross-model results =====")

print(
    out[
        cross & (out.p_holm < 0.05)
    ].round(6).to_string(index=False)
)

print("\nCROSS-MODEL STATISTICS: PASS")

