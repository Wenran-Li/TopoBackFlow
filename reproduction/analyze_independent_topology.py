from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import wilcoxon, binomtest

BASE = (
    Path.cwd().parent
    / "results/05_independent_confirmation/metrics"
)

df = pd.read_csv(
    BASE / "topology_per_backbone.csv"
)

assert len(df) == 200

comparisons = [
    ("D2_cosine_decay", "D4_cosine_increase"),
    ("D2_cosine_decay", "B0_constant_100"),
    ("D2_cosine_decay", "B2_constant_065"),
]

metrics = [
    "dssp_accuracy",
    "contact_f1",
    "orientation_accuracy",
    "topology_pass_standard",
]

rng = np.random.default_rng(42)

indices = rng.integers(
    0, 40, size=(10000, 40)
)

rows = []

for a, b in comparisons:

    aa = (
        df[df.experiment == a]
        .set_index("val_idx")
        .sort_index()
    )

    bb = (
        df[df.experiment == b]
        .set_index("val_idx")
        .loc[aa.index]
    )

    assert len(aa) == len(bb) == 40
    assert aa.index.is_unique
    assert bb.index.is_unique

    assert (
        aa.profile_hash == bb.profile_hash
    ).all()

    for metric in metrics:

        x = aa[metric].to_numpy(dtype=float)
        y = bb[metric].to_numpy(dtype=float)

        assert np.isfinite(x).all()
        assert np.isfinite(y).all()

        diff = x - y

        ci = np.percentile(
            diff[indices].mean(axis=1),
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

            test = "McNemar"

        else:

            p = (
                wilcoxon(diff).pvalue
                if np.any(diff != 0)
                else 1.0
            )

            test = "Wilcoxon"

        rows.append({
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
            "test": test,
            "p_value": p,
        })

out = pd.DataFrame(rows)

p = out.p_value.to_numpy()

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

out["p_holm"] = adjusted

out.to_csv(
    BASE / "independent_topology_statistics.csv",
    index=False,
)

print(out.round(6).to_string(index=False))
