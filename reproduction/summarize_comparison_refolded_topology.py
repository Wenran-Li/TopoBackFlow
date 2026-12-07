from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent

BASE = (
    PROJECT
    / "results/02_rfdiffusion_comparison/metrics"
)

INDEPENDENT = (
    PROJECT
    / "results/05_independent_confirmation/metrics"
)

seq = pd.read_csv(
    BASE / "refolded_topology_per_sequence.csv"
)

bb = pd.read_csv(
    BASE / "comparison_new_complete_per_backbone.csv"
)

KEYS = ["experiment", "backbone_id"]

assert len(seq) == 800
assert len(bb) == 80

assert not seq.duplicated(
    KEYS + ["sample_idx"]
).any()

assert (
    seq.groupby(KEYS).size() == 10
).all()

THRESHOLDS = {
    "relaxed": (0.75, 0.40, 0.50),
    "standard": (0.80, 0.50, 0.60),
    "strict": (0.85, 0.60, 0.70),
}

records = []

for name, (ss, contact, orient) in (
    THRESHOLDS.items()
):

    x = seq.copy()

    x["designable_sequence"] = (
        x.tm_score > 0.5
    )

    x["refold_topology_pass"] = (
        x.dssp_accuracy.ge(ss)
        & x.contact_f1.ge(contact)
        & x.orientation_accuracy.ge(orient)
    )

    x["successful_sequence"] = (
        x.designable_sequence
        & x.refold_topology_pass
    )

    per_backbone = (
        x.groupby(KEYS)
        .agg(
            tpd=("successful_sequence", "any"),
            n_successful_sequences=(
                "successful_sequence", "sum"
            ),
            recovered_designability=(
                "designable_sequence", "any"
            ),
        )
        .reset_index()
    )

    merged = bb.merge(
        per_backbone,
        on=KEYS,
        validate="one_to_one",
    )

    assert len(merged) == 80

    assert (
        merged.designable
        == merged.recovered_designability
    ).all()

    merged["threshold"] = name

    merged["jsr"] = merged[
        f"joint_pass_{name}"
    ]

    merged["full_pipeline_pass"] = (
        merged.tpd
        & merged[f"topology_pass_{name}"]
    )

    assert not (
        merged.full_pipeline_pass
        & ~merged.jsr
    ).any()

    assert not (
        merged.full_pipeline_pass
        & ~merged.tpd
    ).any()

    records.append(merged)

new = pd.concat(
    records,
    ignore_index=True,
)

assert len(new) == 240

correct = pd.read_csv(
    INDEPENDENT
    / "refolded_topology_per_backbone.csv"
)

correct = correct[
    correct.experiment == "B0_constant_100"
].copy()

correct["experiment"] = "TB_B_correct"

assert len(correct) == 120

combined = pd.concat(
    [new, correct],
    ignore_index=True,
)

assert len(combined) == 360

assert not combined.duplicated([
    "threshold",
    "experiment",
    "val_idx",
]).any()

assert (
    combined.groupby([
        "threshold", "experiment"
    ]).size() == 40
).all()

combined.to_csv(
    BASE / "cross_model_refolded_per_backbone.csv",
    index=False,
)

summary = (
    combined.groupby(
        ["threshold", "experiment"]
    )
    .agg(
        n_backbones=("backbone_id", "size"),
        designability=("designable", "mean"),
        mean_sctm=("max_sctm", "mean"),
        jsr=("jsr", "mean"),
        tpd=("tpd", "mean"),
        fpsr=("full_pipeline_pass", "mean"),
        mean_successful_sequences=(
            "n_successful_sequences", "mean"
        ),
    )
    .reset_index()
)

summary.to_csv(
    BASE / "cross_model_refolded_summary.csv",
    index=False,
)

print("\n===== Standard threshold results =====")

print(
    summary[
        summary.threshold == "standard"
    ].round(6).to_string(index=False)
)

print("\n===== Threshold sensitivity =====")

print(
    summary.round(6).to_string(index=False)
)

print("\nCROSS-MODEL TPD/FPSR: PASS")

