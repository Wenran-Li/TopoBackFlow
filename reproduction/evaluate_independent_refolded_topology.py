from pathlib import Path

import numpy as np
import pandas as pd
import mdtraj as md

from data.frozen_conditions import (
    FrozenConditionDataset,
)

from topology_metrics_common import (
    evaluate_frame,
)


PROJECT = Path(__file__).resolve().parent.parent

BASE = (
    PROJECT
    / "results/05_independent_confirmation"
)

METRICS = BASE / "metrics"

FROZEN = (
    PROJECT
    / "experiments/05_independent_confirmation"
)

dataset = FrozenConditionDataset(FROZEN)

backbones = pd.read_csv(
    METRICS / "independent_complete_per_backbone.csv"
)

assert len(backbones) == 200

records = []
errors = []

for count, row in enumerate(
    backbones.itertuples(), 1
):

    target = dataset[int(row.val_idx)]

    target_meta = dataset.csv.iloc[
        int(row.val_idx)
    ]

    assert row.profile_hash == (
        target_meta.profile_hash
    )

    csv_path = Path(row.refolding_csv)

    refolds = pd.read_csv(csv_path)

    assert len(refolds) == 10

    for seq_row in refolds.itertuples():

        sample_idx = int(seq_row.sample_idx)

        path = (
            csv_path.parent
            / "esmf"
            / f"sample_{sample_idx}.pdb"
        )

        try:

            assert path.is_file(), path

            traj = md.load(str(path))

            assert traj.n_frames == 1

            assert traj.n_residues == int(
                row.length
            )

            assert np.isfinite(
                traj.xyz
            ).all()

            sequence = traj.topology.to_fasta()

            if isinstance(sequence, list):

                assert len(sequence) == 1

                sequence = sequence[0]

            assert sequence == str(
                seq_row.sequence
            )

            dssp = md.compute_dssp(
                traj,
                simplified=True,
            )[0]

            values = evaluate_frame(
                traj,
                target,
                dssp,
            )

            record = {
                "experiment": row.experiment,
                "backbone_id": row.backbone_id,
                "val_idx": row.val_idx,
                "pdb_id": row.pdb_id,
                "length": row.length,
                "profile_hash": row.profile_hash,
                "sample_idx": sample_idx,
                "tm_score": float(
                    seq_row.tm_score
                ),
                "refolded_pdb_path": str(path),
            }

            record.update(values)

            records.append(record)

        except Exception as exc:

            errors.append({
                "experiment": row.experiment,
                "backbone_id": row.backbone_id,
                "sample_idx": sample_idx,
                "path": str(path),
                "error": repr(exc),
            })

    print(
        f"{count}/200",
        row.experiment,
        row.backbone_id,
        "Valid refolds:", len(records),
        "Errors:", len(errors),
        flush=True,
    )


out = pd.DataFrame(records)

out.to_csv(
    METRICS / "refolded_topology_per_sequence.csv",
    index=False,
)

pd.DataFrame(
    errors,
    columns=[
        "experiment",
        "backbone_id",
        "sample_idx",
        "path",
        "error",
    ],
).to_csv(
    METRICS / "refolded_topology_errors.csv",
    index=False,
)

assert len(errors) == 0

assert len(out) == 2000

assert not out.duplicated([
    "experiment",
    "backbone_id",
    "sample_idx",
]).any()

assert np.isfinite(
    out[[
        "tm_score",
        "dssp_accuracy",
        "contact_f1",
        "orientation_accuracy",
    ]].to_numpy()
).all()

print("2000 REFOLDED STRUCTURES: PASS")

