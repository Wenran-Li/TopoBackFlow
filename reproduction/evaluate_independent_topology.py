from pathlib import Path

import numpy as np
import pandas as pd
import mdtraj as md

from data.frozen_conditions import FrozenConditionDataset

from topology_metrics_common import evaluate_frame

PROJECT = Path.cwd().parent

BASE = (
    PROJECT / "results/05_independent_confirmation"
)

METRICS = BASE / "metrics"

FROZEN = (
    PROJECT / "experiments/05_independent_confirmation"
)

dataset = FrozenConditionDataset(FROZEN)

records = pd.read_csv(
    METRICS / "generation_manifest.csv"
)

assert len(records) == 200

assert not records.duplicated(
    ["experiment", "val_idx"]
).any()

manifest = dataset.csv.set_index("val_idx")

rows = []

for count, (_, row) in enumerate(
    records.iterrows(), 1
):

    val_idx = int(row.val_idx)

    target = dataset[val_idx]

    assert row.profile_hash == (
        manifest.loc[val_idx, "profile_hash"]
    )

    path = Path(row.pdb_path)

    traj = md.load(str(path))

    assert traj.n_frames == 1
    assert traj.n_residues == int(row.length)

    dssp = md.compute_dssp(
        traj,
        simplified=True,
    )[0]

    values = evaluate_frame(
        traj,
        target,
        dssp,
    )

    result = row.to_dict()
    result.update(values)

    rows.append(result)

    print(
        f"{count}/200: "
        f"{row.experiment} "
        f"{row.backbone_id}",
        flush=True,
    )

out = pd.DataFrame(rows)

assert len(out) == 200

required = [
    "dssp_accuracy",
    "contact_f1",
    "orientation_accuracy",
]

assert np.isfinite(
    out[required].to_numpy()
).all()

out["topology_pass_standard"] = (
    out.dssp_accuracy.ge(0.80)
    & out.contact_f1.ge(0.50)
    & out.orientation_accuracy.ge(0.60)
)

out.to_csv(
    METRICS / "topology_per_backbone.csv",
    index=False,
)

summary = (
    out.groupby("experiment")
    .agg(
        n_backbones=("backbone_id", "size"),
        mean_dssp=("dssp_accuracy", "mean"),
        mean_contact_f1=("contact_f1", "mean"),
        mean_orientation=(
            "orientation_accuracy", "mean"
        ),
        topology_success=(
            "topology_pass_standard", "mean"
        ),
    )
    .reset_index()
)

summary.to_csv(
    METRICS / "topology_summary.csv",
    index=False,
)

print("\n===== Independent topology results =====")

print(
    summary.round(4).to_string(index=False)
)
