from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parent.parent

BASE = (
    PROJECT / "results/02_rfdiffusion_comparison"
)

METRICS = BASE / "metrics"
DESIGN = BASE / "designability"

INDEPENDENT = (
    PROJECT
    / "results/05_independent_confirmation/metrics"
)

RUNS = [
    "TB_A_unknown",
    "RF_A_shared_T50",
]

records = []

for run in RUNS:

    topology = pd.read_csv(
        METRICS / f"{run}_topology.csv"
    )

    assert len(topology) == 40

    assert topology.val_idx.nunique() == 40

    for row in topology.itertuples():

        path = (
            DESIGN
            / run
            / row.backbone_id
            / "self_consistency"
            / "esm_eval_results.csv"
        )

        assert path.is_file(), path

        seq = pd.read_csv(path)

        assert len(seq) == 10

        assert seq.sample_idx.nunique() == 10

        assert (seq.length == row.length).all()

        scores = seq.tm_score.to_numpy(
            dtype=float
        )

        assert np.isfinite(scores).all()

        assert (
            (scores >= 0)
            & (scores <= 1)
        ).all()

        record = row._asdict()

        record.pop("Index", None)

        record.update({
            "n_sequences": len(seq),
            "max_sctm": float(scores.max()),
            "mean_sequence_sctm": float(
                scores.mean()
            ),
            "designable": bool(
                scores.max() > 0.5
            ),
            "n_designable_sequences": int(
                (scores > 0.5).sum()
            ),
            "n_sequences_at_threshold": int(
                (scores == 0.5).sum()
            ),
            "refolding_csv": str(path),
        })

        records.append(record)


out = pd.DataFrame(records)

assert len(out) == 80

assert out.n_sequences.sum() == 800

assert not out.duplicated([
    "experiment",
    "val_idx",
]).any()

THRESHOLDS = {
    "relaxed": (0.75, 0.40, 0.50),
    "standard": (0.80, 0.50, 0.60),
    "strict": (0.85, 0.60, 0.70),
}

for name, (ss, contact, orient) in (
    THRESHOLDS.items()
):

    out[f"topology_pass_{name}"] = (
        out.dssp_accuracy.ge(ss)
        & out.contact_f1.ge(contact)
        & out.orientation_accuracy.ge(orient)
    )

    out[f"joint_pass_{name}"] = (
        out[f"topology_pass_{name}"]
        & out.designable
    )

out.to_csv(
    METRICS / "comparison_new_complete_per_backbone.csv",
    index=False,
)


# Reuse the previously evaluated correct-orientation
# constant-conditioning results.

correct = pd.read_csv(
    INDEPENDENT
    / "independent_complete_per_backbone.csv"
)

correct = correct[
    correct.experiment == "B0_constant_100"
].copy()

correct["experiment"] = "TB_B_correct"

assert len(correct) == 40

combined = pd.concat(
    [out, correct],
    ignore_index=True,
)

assert len(combined) == 120

reference = (
    correct
    .set_index("val_idx")
    .sort_index()
)

for run, df in combined.groupby("experiment"):

    df = df.set_index("val_idx").sort_index()

    assert len(df) == 40

    assert df.index.equals(reference.index)

    assert (
        df.profile_hash
        == reference.profile_hash
    ).all()

combined.to_csv(
    METRICS / "cross_model_complete_per_backbone.csv",
    index=False,
)


summary = (
    combined.groupby("experiment")
    .agg(
        n_backbones=("backbone_id", "size"),
        n_sequences=("n_sequences", "sum"),
        dssp=("dssp_accuracy", "mean"),
        contact_f1=("contact_f1", "mean"),
        orientation=("orientation_accuracy", "mean"),
        designability=("designable", "mean"),
        mean_sctm=("max_sctm", "mean"),
        topology_success=(
            "topology_pass_standard", "mean"
        ),
        jsr_relaxed=("joint_pass_relaxed", "mean"),
        jsr_standard=("joint_pass_standard", "mean"),
        jsr_strict=("joint_pass_strict", "mean"),
    )
    .reset_index()
)

summary.to_csv(
    METRICS / "cross_model_complete_summary.csv",
    index=False,
)

print("\n===== Full cross-model results =====")

print(summary.round(6).to_string(index=False))

print("\n800 NEW REFOLDING RECORDS: PASS")

print("CROSS-MODEL DESIGNABILITY: PASS")

