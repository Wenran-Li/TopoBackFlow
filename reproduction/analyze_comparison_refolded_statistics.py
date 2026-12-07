from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import binomtest

BASE = (
    Path(__file__).resolve().parent.parent
    / "results/02_rfdiffusion_comparison/metrics"
)

df = pd.read_csv(
    BASE / "cross_model_refolded_per_backbone.csv"
)

df = df[df.threshold == "standard"].copy()

assert len(df) == 120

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
    assert aa.index.is_unique
    assert bb.index.is_unique
    assert aa.index.equals(bb.index)

    assert (
        aa.profile_hash == bb.profile_hash
    ).all()

    for metric in ["tpd", "full_pipeline_pass"]:

        x = aa[metric].to_numpy(dtype=float)
        y = bb[metric].to_numpy(dtype=float)

        diff = x - y

        ci = np.percentile(
            diff[bootstrap].mean(axis=1),
            [2.5, 97.5],
        )

        wins = int((diff > 0).sum())
        losses = int((diff < 0).sum())

        p = (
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
            "p_value": p,
        })

out = pd.DataFrame(records)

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
    BASE / "cross_model_refolded_statistics.csv",
    index=False,
)

print(out.round(6).to_string(index=False))

