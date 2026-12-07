from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from data.frozen_conditions import FrozenConditionDataset


PROJECT = Path(__file__).resolve().parent.parent

FROZEN = (
    PROJECT
    / "experiments/05_independent_confirmation"
)

BASE = (
    PROJECT
    / "experiments/02_rfdiffusion_comparison"
)

OUTPUT = BASE / "shared_conditions"

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)

dataset = FrozenConditionDataset(FROZEN)

assert len(dataset) == 40

records = []


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def convert_condition(x):

    ss = x["ss"].clone().long()
    ss_mask = x["ss_mask"].bool()

    mapping = x["residue_to_sse"].long()

    sse_mask = x["sse_mask"].bool()

    edge = x["sse_edge_type"].long()

    length = len(ss)

    assert ss.shape == ss_mask.shape
    assert mapping.shape == ss.shape

    assert edge.shape == (
        len(sse_mask),
        len(sse_mask),
    )

    # RFdiffusion:
    # H=0, E=1, Loop=2, Unknown=3

    assert torch.isin(
        ss[ss_mask],
        torch.tensor([0, 1, 2]),
    ).all()

    rf_ss = torch.full(
        (length,),
        3,
        dtype=torch.long,
    )

    rf_ss[ss_mask] = ss[ss_mask]

    # Residue-level adjacency:
    # 0 = no contact
    # 1 = spatial contact
    # 2 = unknown

    adj = torch.zeros(
        (length, length),
        dtype=torch.long,
    )

    valid_residue = (
        ss_mask
        & (mapping >= 0)
        & (mapping < len(sse_mask))
        & ((ss == 0) | (ss == 1))
    )

    valid_indices = torch.where(
        valid_residue
    )[0]

    mapped = mapping[valid_indices]

    assert sse_mask[mapped].all()

    # Only spatial contact edges (type 2).
    # Sequential graph edges are not converted
    # into RFdiffusion spatial contact labels.

    spatial = (
        edge[mapped[:, None], mapped[None, :]]
        == 2
    )

    adj[
        valid_indices[:, None],
        valid_indices[None, :],
    ] = spatial.long()

    # Unknown SS positions remain unknown
    # in the adjacency input.

    adj[~ss_mask, :] = 2
    adj[:, ~ss_mask] = 2

    adj.fill_diagonal_(0)

    assert torch.equal(adj, adj.T)

    assert torch.isin(
        rf_ss,
        torch.tensor([0, 1, 2, 3]),
    ).all()

    assert torch.isin(
        adj,
        torch.tensor([0, 1, 2]),
    ).all()

    # Check recovery of all valid SSE blocks.

    active = torch.where(sse_mask)[0]

    recovered_contacts = 0
    target_contacts = 0

    for pos, i in enumerate(active):

        ri = torch.where(
            valid_residue & (mapping == i)
        )[0]

        for j in active[pos + 1:]:

            rj = torch.where(
                valid_residue & (mapping == j)
            )[0]

            if len(ri) == 0 or len(rj) == 0:
                continue

            expected = int(edge[i, j] == 2)

            block = adj[
                ri[:, None],
                rj[None, :],
            ]

            assert (block == expected).all()

            target_contacts += expected

            recovered_contacts += int(
                (block == 1).any()
            )

    assert (
        recovered_contacts == target_contacts
    )

    return (
        rf_ss.float(),
        adj.float(),
        target_contacts,
        recovered_contacts,
    )


for idx in range(len(dataset)):

    row = dataset.csv.iloc[idx]

    x = dataset[idx]

    name = (
        f"val_{idx:03d}_{row.pdb_id}"
    )

    target_dir = OUTPUT / name

    target_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        ss,
        adj,
        n_target,
        n_recovered,
    ) = convert_condition(x)

    assert len(ss) == int(row.length)

    ss_path = target_dir / f"{name}_ss.pt"

    adj_path = target_dir / f"{name}_adj.pt"

    torch.save(ss, ss_path)
    torch.save(adj, adj_path)

    records.append({
        "val_idx": idx,
        "pdb_id": row.pdb_id,
        "length": int(row.length),
        "profile_hash": row.profile_hash,
        "n_helix_residues": int((ss == 0).sum()),
        "n_strand_residues": int((ss == 1).sum()),
        "n_loop_residues": int((ss == 2).sum()),
        "n_unknown_residues": int((ss == 3).sum()),
        "n_contact_entries": int((adj == 1).sum()),
        "n_unknown_entries": int((adj == 2).sum()),
        "n_target_sse_contacts": n_target,
        "n_recovered_sse_contacts": n_recovered,
        "scaffold_dir": str(target_dir),
        "ss_path": str(ss_path),
        "adj_path": str(adj_path),
        "ss_sha256": sha256(ss_path),
        "adj_sha256": sha256(adj_path),
    })

    print(
        name,
        "Length:", len(ss),
        "SSE contacts:", n_target,
        "Recovered:", n_recovered,
        flush=True,
    )


manifest = pd.DataFrame(records)

assert len(manifest) == 40

assert (
    manifest.n_target_sse_contacts
    == manifest.n_recovered_sse_contacts
).all()

manifest_path = BASE / "shared_conditions_manifest.csv"

manifest.to_csv(
    manifest_path,
    index=False,
)

provenance = {
    "source": str(FROZEN),
    "source_manifest_sha256": sha256(
        FROZEN / "manifest.csv"
    ),
    "source_conditions_sha256": sha256(
        FROZEN / "conditions.pt"
    ),
    "n_profiles": len(manifest),
    "contact_definition": "TopoBackFlow CA 8A",
    "orientation_provided": False,
    "atomic_coordinates_provided": False,
    "manifest_sha256": sha256(manifest_path),
}

(BASE / "shared_conditions_provenance.json").write_text(
    json.dumps(provenance, indent=2)
)

print("\n===== Conversion summary =====")

print(
    manifest[
        [
            "val_idx",
            "pdb_id",
            "length",
            "n_target_sse_contacts",
            "n_recovered_sse_contacts",
        ]
    ].to_string(index=False)
)

print("\nSHARED CONDITION CONVERSION: PASS")

