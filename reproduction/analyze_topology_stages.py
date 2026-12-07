from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import wilcoxon

BASE = (
    Path.cwd().parent
    / "results/01_model_improvement/metrics"
)

df = pd.read_csv(
    BASE / "topology_dynamics_per_frame.csv"
)

# Exclude the extra terminal prediction.
df = df[~df.terminal_prediction].copy()

df["stage"] = pd.cut(
    df["time"],
    bins=[0, 0.3, 0.7, 1.00001],
    labels=["early", "middle", "late"],
    right=False,
)

metrics = [
    "contact_f1",
    "orientation_accuracy",
    "dssp_accuracy",
    "ca_clashes_per_residue",
    "mean_adjacent_ca_distance_A",
]

stage = (
    df.groupby(
        [
            "experiment",
            "trajectory",
            "val_idx",
            "stage",
        ],
        observed=True,
    )[metrics]
    .mean()
    .reset_index()
)

stage.to_csv(
    BASE / "topology_stage_per_profile.csv",
    index=False,
)

comparisons = [
    ("D1_linear_decay", "D3_linear_increase"),
    ("D2_cosine_decay", "D4_cosine_increase"),
    ("D2_cosine_decay", "B0_constant_100"),
    ("D2_cosine_decay", "B2_constant_065"),
]

rng = np.random.default_rng(42)

rows = []

for trajectory in stage.trajectory.unique():

    for phase in ["early", "middle", "late"]:

        subset = stage[
            (stage.trajectory == trajectory)
            & (stage.stage == phase)
        ]

        for a, b in comparisons:

            aa = subset[
                subset.experiment == a
            ].set_index("val_idx")

            bb = subset[
                subset.experiment == b
            ].set_index("val_idx")

            assert set(aa.index) == set(bb.index)

            aa = aa.sort_index()
            bb = bb.loc[aa.index]

            for metric in metrics:

                x = aa[metric].to_numpy()
                y = bb[metric].to_numpy()

                valid = (
                    np.isfinite(x)
                    & np.isfinite(y)
                )

                diff = x[valid] - y[valid]

                if len(diff) == 0:
                    continue

                ids = rng.integers(
                    0, len(diff),
                    size=(10000, len(diff)),
                )

                ci = np.percentile(
                    diff[ids].mean(axis=1),
                    [2.5, 97.5],
                )

                p = (
                    wilcoxon(diff).pvalue
                    if np.any(diff != 0)
                    else 1.0
                )

                rows.append({
                    "trajectory": trajectory,
                    "stage": phase,
                    "method_a": a,
                    "method_b": b,
                    "metric": metric,
                    "n_profiles": len(diff),
                    "mean_difference": diff.mean(),
                    "ci_low": ci[0],
                    "ci_high": ci[1],
                    "p_value": p,
                })

out = pd.DataFrame(rows)

# Conservative Holm correction across
# all exploratory stage comparisons.
p = out["p_value"].to_numpy()
order = np.argsort(p)
adjusted = np.empty(len(p))

adjusted[order] = np.minimum(
    1,
    np.maximum.accumulate(
        p[order] * (len(p) - np.arange(len(p)))
    )
)

out["p_holm"] = adjusted

out.to_csv(
    BASE / "topology_stage_statistics.csv",
    index=False,
)

selected = out[
    (out.method_a == "D2_cosine_decay")
    & (out.method_b == "D4_cosine_increase")
    & out.metric.isin([
        "contact_f1",
        "orientation_accuracy",
        "dssp_accuracy",
    ])
]

print(selected.to_string(index=False))

print("\nSaved:", BASE)
