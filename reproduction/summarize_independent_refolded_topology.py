from pathlib import Path

import numpy as np
import pandas as pd


BASE = (
    Path.cwd().parent
    / "results/05_independent_confirmation/metrics"
)

seq = pd.read_csv(
    BASE / "refolded_topology_per_sequence.csv"
)

bb = pd.read_csv(
    BASE / "independent_complete_per_backbone.csv"
)

KEYS = ["experiment", "backbone_id"]

assert len(seq) == 2000
assert len(bb) == 200

assert (
    seq.groupby(KEYS).size() == 10
).all()

THRESHOLDS = {
    "relaxed": (0.75, 0.40, 0.50),
    "standard": (0.80, 0.50, 0.60),
    "strict": (0.85, 0.60, 0.70),
}

all_results = []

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

    # The same designed sequence must satisfy
    # both self-consistency and topology recovery.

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

    assert len(merged) == 200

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
        & merged[
            f"topology_pass_{name}"
        ]
    )

    assert not (
        merged.full_pipeline_pass
        & ~merged.jsr
    ).any()

    assert not (
        merged.full_pipeline_pass
        & ~merged.tpd
    ).any()

    all_results.append(merged)


out = pd.concat(
    all_results,
    ignore_index=True,
)

assert len(out) == 600

out.to_csv(
    BASE / "refolded_topology_per_backbone.csv",
    index=False,
)

summary = (
    out.groupby(
        ["threshold", "experiment"]
    )
    .agg(
        n_backbones=("backbone_id", "size"),
        designability=("designable", "mean"),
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
    BASE / "refolded_topology_summary.csv",
    index=False,
)

print("\n===== Independent standard results =====")

print(
    summary[
        summary.threshold == "standard"
    ].round(4).to_string(index=False)
)

print("\n===== All thresholds =====")

print(summary.round(4).to_string(index=False))

print("\nINDEPENDENT TPD/FPSR: PASS")

