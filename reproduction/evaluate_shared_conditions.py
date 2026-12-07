from pathlib import Path
import re

import numpy as np
import pandas as pd
import mdtraj as md

from data.frozen_conditions import FrozenConditionDataset
from topology_metrics_common import evaluate_frame


PROJECT = Path(__file__).resolve().parent.parent

BASE = PROJECT / "results/02_rfdiffusion_comparison"

GENERATION = BASE / "topobackflow_generation"

OUTPUT = BASE / "metrics"
OUTPUT.mkdir(parents=True, exist_ok=True)

DESIGN_INPUT = (
    PROJECT
    / "evaluation/rfdiffusion_comparison_designability_inputs"
    / "TB_A_unknown"
)

DESIGN_INPUT.mkdir(parents=True, exist_ok=True)

FROZEN = (
    PROJECT
    / "experiments/05_independent_confirmation"
)

dataset = FrozenConditionDataset(FROZEN)

reference = pd.read_csv(
    PROJECT
    / "results/05_independent_confirmation"
    / "metrics/topology_per_backbone.csv"
)

reference = (
    reference[
        reference.experiment == "B0_constant_100"
    ]
    .set_index("val_idx")
    .sort_index()
)

assert len(reference) == 40
assert reference.index.is_unique

files = sorted(
    p for p in GENERATION.rglob("sample.pdb")
    if "TB_A_unknown" in p.parts
)

assert len(files) == 40, (
    "Expected 40 generated backbones",
    len(files),
)

records = []
seen = set()

for p in files:

    match = re.search(
        r"val_(\d+)",
        str(p.relative_to(GENERATION)),
    )

    assert match is not None, p

    idx = int(match.group(1))

    assert idx not in seen
    seen.add(idx)

    target = dataset[idx]
    meta = dataset.csv.iloc[idx]

    assert meta.profile_hash == (
        reference.loc[idx, "profile_hash"]
    )

    traj = md.load(str(p))

    assert traj.n_frames == 1
    assert traj.n_residues == int(meta.length)
    assert np.isfinite(traj.xyz).all()

    dssp = md.compute_dssp(
        traj,
        simplified=True,
    )[0]

    values = evaluate_frame(
        traj,
        target,
        dssp,
    )

    # Verify paired initial states against B0.

    new_traj = p.parent / "bb_traj.pdb"

    ref_traj = (
        Path(reference.loc[idx, "pdb_path"]).parent
        / "bb_traj.pdb"
    )

    a = md.load_frame(str(new_traj), 0)
    b = md.load_frame(str(ref_traj), 0)

    a_atoms = a.topology.select(
        "name N or name CA or name C"
    )

    b_atoms = b.topology.select(
        "name N or name CA or name C"
    )

    a_xyz = a.xyz[0, a_atoms] * 10.0
    b_xyz = b.xyz[0, b_atoms] * 10.0

    assert a_xyz.shape == b_xyz.shape

    initial_error = float(
        np.abs(a_xyz - b_xyz).max()
    )

    assert initial_error < 0.002, (
        idx,
        initial_error,
    )

    backbone_id = (
        f"val_{idx:03d}_"
        f"length_{int(meta.length)}_sample_0"
    )

    dst = DESIGN_INPUT / f"{backbone_id}.pdb"

    import shutil
    shutil.copy2(p, dst)

    row = {
        "experiment": "TB_A_unknown",
        "val_idx": idx,
        "pdb_id": meta.pdb_id,
        "profile_hash": meta.profile_hash,
        "backbone_id": backbone_id,
        "length": int(meta.length),
        "pdb_path": str(p),
        "initial_max_error_A": initial_error,
    }

    row.update(values)
    records.append(row)

    print(
        idx,
        meta.pdb_id,
        "DSSP:", round(values["dssp_accuracy"], 4),
        "Contact:", round(values["contact_f1"], 4),
        "Orientation:",
        round(values["orientation_accuracy"], 4),
        flush=True,
    )

assert seen == set(range(40))

out = pd.DataFrame(records).sort_values("val_idx")

METRICS = [
    "dssp_accuracy",
    "contact_f1",
    "orientation_accuracy",
]

assert np.isfinite(
    out[METRICS].to_numpy()
).all()

out["topology_pass_standard"] = (
    out.dssp_accuracy.ge(0.80)
    & out.contact_f1.ge(0.50)
    & out.orientation_accuracy.ge(0.60)
)

out.to_csv(
    OUTPUT / "TB_A_unknown_topology.csv",
    index=False,
)

print("\n===== Mean topology fidelity =====")

print(out[METRICS].mean())

print(
    "Topology success:",
    out.topology_pass_standard.mean(),
)

print(
    "Maximum initial-state error:",
    out.initial_max_error_A.max(),
)

print("\nSHARED CONDITION EVALUATION: PASS")

