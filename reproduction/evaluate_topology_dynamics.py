from pathlib import Path

import mdtraj as md
import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from sklearn.metrics import accuracy_score

from data.datasets import PdbDataset

from experiments.evaluate_hierarchical_conditions import (
    SS_TO_INT,
    extract_generated_graph_on_target_segments,
    safe_prf,
)

project = Path.cwd().parent

results = project / "results/01_model_improvement"

base = (
    results
    / "hallucination_pdb/2026-10-06_09-38-54"
    / "last/validation_hierarchical"
)

runs = [
    "B0_constant_100",
    "B1_constant_050",
    "B2_constant_065",
    "D1_linear_decay",
    "D2_cosine_decay",
    "D3_linear_increase",
    "D4_cosine_increase",
]

cfg = OmegaConf.load(
    base / runs[0] / "config.yaml"
)

dataset = PdbDataset(
    dataset_cfg=cfg.pdb_dataset,
    task=cfg.data.task,
    is_training=False,
)

targets = {
    i: dataset[i] for i in range(40)
}

def evaluate_frame(frame, target, dssp):

    ss = target["ss"].cpu().numpy()

    ss_mask = (
        target["ss_mask"].cpu().numpy().astype(bool)
    )

    mapping = target[
        "residue_to_sse"
    ].cpu().numpy()

    mask = (
        target["sse_mask"].cpu().numpy().astype(bool)
    )

    edge = target["sse_edge_type"].cpu().numpy()

    orient = target["sse_orientation"].cpu().numpy()

    ca_ids = frame.topology.select("name CA")
    ca = frame.xyz[0, ca_ids] * 10.0

    assert len(ss) == len(ca) == len(dssp)

    pred_ss = np.array([
        SS_TO_INT.get(s, -1) for s in dssp
    ])

    valid_ss = (
        ss_mask
        & (ss >= 0)
        & (pred_ss >= 0)
    )

    ss_acc = (
        accuracy_score(
            ss[valid_ss], pred_ss[valid_ss]
        )
        if valid_ss.any() else np.nan
    )

    pred_contact, pred_orient, valid_axis = (
        extract_generated_graph_on_target_segments(
            ca,
            mapping,
            mask,
            contact_cutoff=8.0,
        )
    )

    ct, cp, ot, op = [], [], [], []

    for i in range(len(mask)):

        if not mask[i]:
            continue

        for j in range(i + 2, len(mask)):

            if not mask[j]:
                continue

            target_contact = edge[i, j] == 2

            ct.append(int(target_contact))
            cp.append(int(pred_contact[i, j]))

            # Orientation on target contact pairs.
            if (
                target_contact
                and orient[i, j] in [0, 1, 2]
                and valid_axis[i]
                and valid_axis[j]
            ):
                ot.append(int(orient[i, j]))
                op.append(int(pred_orient[i, j]))

    _, _, contact_f1 = safe_prf(ct, cp)

    orientation_acc = (
        accuracy_score(ot, op)
        if len(ot) else np.nan
    )

    centered = ca - ca.mean(axis=0)

    rg = np.sqrt(
        np.mean(np.sum(centered**2, axis=-1))
    )

    # Nonlocal C-alpha clashes; illustrative threshold.
    i, j = np.triu_indices(len(ca), k=2)

    distances = np.linalg.norm(
        ca[i] - ca[j], axis=-1
    )

    clash_count = int((distances < 3.0).sum())

    adjacent = np.linalg.norm(
        np.diff(ca, axis=0),
        axis=-1,
    )

    return {
        "dssp_accuracy": ss_acc,
        "contact_f1": contact_f1,
        "orientation_accuracy": orientation_acc,
        "n_orientation_pairs": len(ot),
        "rg_A": rg,
        "ca_clashes": clash_count,
        "ca_clashes_per_residue":
            clash_count / len(ca),
        "mean_adjacent_ca_distance_A":
            adjacent.mean(),
    }

rows = []

for run in runs:

    paths = sorted(
        (base / run).rglob("bb_traj.pdb")
    )

    assert len(paths) == 40

    for index, path in enumerate(paths):

        val_idx = int(
            path.relative_to(base / run)
            .parts[0].split("_")[1]
        )

        target = targets[val_idx]

        for trajectory_name in [
            "bb_traj.pdb",
            "x0_traj.pdb",
        ]:

            traj = md.load(
                str(path.parent / trajectory_name)
            )

            if trajectory_name == "x0_traj.pdb":

                traj = traj[
                    np.arange(traj.n_frames - 1, -1, -1)
                ]

                assert traj.n_frames == 100

                times = np.linspace(0.01, 1.0, 100)

            else:

                assert traj.n_frames == 101

                times = np.concatenate([
                    np.linspace(0.01, 1.0, 100),
                    [1.0],
                ])

            frames = sorted(set(
                np.linspace(0, 99, 11)
                .round().astype(int).tolist()
                + [traj.n_frames - 1]
            ))

            selected = traj[frames]

            dssp = md.compute_dssp(
                selected,
                simplified=True,
            )

            for k, frame_idx in enumerate(frames):

                metrics = evaluate_frame(
                    selected[k],
                    target,
                    dssp[k],
                )

                rows.append({
                    "experiment": run,
                    "val_idx": val_idx,
                    "trajectory": trajectory_name,
                    "frame": frame_idx,
                    "time": times[frame_idx],
                    "terminal_prediction": (
                        trajectory_name == "bb_traj.pdb"
                        and frame_idx == 100
                    ),
                    **metrics,
                })

        print(
            f"{run}: {index+1}/40 profiles"
        )

df = pd.DataFrame(rows)

output = results / "metrics"

df.to_csv(
    output / "topology_dynamics_per_frame.csv",
    index=False,
)

summary = (
    df.groupby([
        "experiment",
        "trajectory",
        "frame",
        "time",
        "terminal_prediction",
    ])
    .agg(
        contact_mean=("contact_f1", "mean"),
        contact_std=("contact_f1", "std"),
        orientation_mean=("orientation_accuracy", "mean"),
        orientation_std=("orientation_accuracy", "std"),
        dssp_mean=("dssp_accuracy", "mean"),
        dssp_std=("dssp_accuracy", "std"),
        rg_mean=("rg_A", "mean"),
        clash_mean=("ca_clashes_per_residue", "mean"),
        adjacent_ca_mean=(
            "mean_adjacent_ca_distance_A", "mean"
        ),
        n_profiles=("val_idx", "nunique"),
    )
    .reset_index()
)

summary.to_csv(
    output / "topology_dynamics_summary.csv",
    index=False,
)

print("Saved:", output)
print("Total frame evaluations:", len(df))
