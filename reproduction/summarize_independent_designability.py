from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import binomtest, wilcoxon


PROJECT = Path(__file__).resolve().parent.parent

BASE = (
    PROJECT
    / "results/05_independent_confirmation"
)

METRICS = BASE / "metrics"
DESIGN = BASE / "designability"

RUNS = [
    "B0_constant_100",
    "B2_constant_065",
    "D1_linear_decay",
    "D2_cosine_decay",
    "D4_cosine_increase",
]

topology = pd.read_csv(
    METRICS / "topology_per_backbone.csv"
)

assert len(topology) == 200

assert not topology.duplicated(
    ["experiment", "backbone_id"]
).any()

records = []

# ============================================================
# 1. Validate all 2,000 refolding results
# ============================================================

for row in topology.itertuples():

    path = (
        DESIGN
        / row.experiment
        / row.backbone_id
        / "self_consistency"
        / "esm_eval_results.csv"
    )

    assert path.is_file(), path

    df = pd.read_csv(path)

    assert len(df) == 10, (
        path, len(df)
    )

    assert df.sample_idx.nunique() == 10

    scores = df.tm_score.to_numpy(
        dtype=float
    )

    assert np.isfinite(scores).all()

    assert (
        (scores >= 0)
        & (scores <= 1)
    ).all()

    assert (
        df.length == row.length
    ).all()

    max_score = float(scores.max())

    designable = bool(
        max_score > 0.5
    )

    records.append({
        "experiment": row.experiment,
        "backbone_id": row.backbone_id,
        "n_sequences": len(df),
        "max_sctm": max_score,
        "mean_sequence_sctm": float(
            scores.mean()
        ),
        "n_designable_sequences": int(
            (scores > 0.5).sum()
        ),
        "n_sequences_at_threshold": int(
            (scores == 0.5).sum()
        ),
        "designable": designable,
        "refolding_csv": str(path),
    })


design = pd.DataFrame(records)

assert len(design) == 200

assert design.n_sequences.sum() == 2000

design.to_csv(
    METRICS / "designability_per_backbone.csv",
    index=False,
)

print("2000 refolding records: PASS")


# ============================================================
# 2. Merge with topology fidelity
# ============================================================

df = topology.merge(
    design,
    on=["experiment", "backbone_id"],
    validate="one_to_one",
)

assert len(df) == 200

THRESHOLDS = {
    "relaxed": (0.75, 0.40, 0.50),
    "standard": (0.80, 0.50, 0.60),
    "strict": (0.85, 0.60, 0.70),
}

for name, (ss, contact, orientation) in (
    THRESHOLDS.items()
):

    df[f"topology_pass_{name}"] = (
        df.dssp_accuracy.ge(ss)
        & df.contact_f1.ge(contact)
        & df.orientation_accuracy.ge(
            orientation
        )
    )

    df[f"joint_pass_{name}"] = (
        df[f"topology_pass_{name}"]
        & df.designable
    )


df.to_csv(
    METRICS / "independent_complete_per_backbone.csv",
    index=False,
)


# ============================================================
# 3. Summarize all five schedules
# ============================================================

summary = (
    df.groupby("experiment")
    .agg(
        n_backbones=("backbone_id", "size"),
        n_sequences=("n_sequences", "sum"),
        mean_dssp=("dssp_accuracy", "mean"),
        mean_contact_f1=("contact_f1", "mean"),
        mean_orientation=(
            "orientation_accuracy", "mean"
        ),
        designability=("designable", "mean"),
        mean_sctm=("max_sctm", "mean"),
        topology_success=(
            "topology_pass_standard", "mean"
        ),
        jsr_relaxed=("joint_pass_relaxed", "mean"),
        jsr_standard=("joint_pass_standard", "mean"),
        jsr_strict=("joint_pass_strict", "mean"),
        n_designable=("designable", "sum"),
        n_joint_standard=(
            "joint_pass_standard", "sum"
        ),
    )
    .reindex(RUNS)
    .reset_index()
)

assert (summary.n_backbones == 40).all()

summary.to_csv(
    METRICS / "independent_complete_summary.csv",
    index=False,
)

print("\n===== Independent complete results =====")

print(summary.round(4).to_string(index=False))


# ============================================================
# 4. Paired statistical analysis
# ============================================================

COMPARISONS = [
    (
        "D2_cosine_decay",
        "D4_cosine_increase",
    ),
    (
        "D2_cosine_decay",
        "B0_constant_100",
    ),
    (
        "D2_cosine_decay",
        "B2_constant_065",
    ),
]

rng = np.random.default_rng(42)

bootstrap_idx = rng.integers(
    0, 40,
    size=(10000, 40),
)

stats = []

for a, b in COMPARISONS:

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

    for metric in [
        "designable",
        "max_sctm",
        "joint_pass_standard",
    ]:

        x = aa[metric].to_numpy(
            dtype=float
        )

        y = bb[metric].to_numpy(
            dtype=float
        )

        diff = x - y

        ci = np.percentile(
            diff[bootstrap_idx].mean(axis=1),
            [2.5, 97.5],
        )

        wins = int((diff > 0).sum())
        losses = int((diff < 0).sum())

        if metric != "max_sctm":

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
                wilcoxon(diff).pvalue
                if np.any(diff != 0)
                else 1.0
            )

            test = "Wilcoxon"

        stats.append({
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


out = pd.DataFrame(stats)

# Apply Holm correction separately within each metric.
# The JSR family contains the three predefined contrasts.

out["p_holm"] = np.nan

for metric, group in out.groupby("metric"):

    p = group.p_value.to_numpy()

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

    out.loc[
        group.index, "p_holm"
    ] = adjusted


out.to_csv(
    METRICS / "independent_paired_statistics.csv",
    index=False,
)

print("\n===== Paired statistics =====")

print(
    out.round(6).to_string(index=False)
)

print("\n===== Confirmatory endpoint: Standard JSR =====")

print(
    out[
        out.metric == "joint_pass_standard"
    ].round(6).to_string(index=False)
)

print("\n===== Threshold-boundary audit =====")

print(
    df.groupby("experiment")[
        "n_sequences_at_threshold"
    ].sum()
)

print("\nINDEPENDENT DESIGNABILITY ANALYSIS: PASS")

