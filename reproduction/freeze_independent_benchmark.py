from pathlib import Path
from collections import Counter
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from omegaconf import OmegaConf
from data.datasets import PdbDataset

PROJECT = Path.cwd().parent

OUTPUT = (
    PROJECT
    / "results/05_independent_confirmation/metrics"
)

FROZEN = (
    PROJECT
    / "experiments/05_independent_confirmation"
)

FROZEN.mkdir(parents=True, exist_ok=True)

MANIFEST = FROZEN / "manifest.csv"
CONDITIONS = FROZEN / "conditions.pt"

if MANIFEST.exists() or CONDITIONS.exists():
    raise RuntimeError(
        "Frozen benchmark already exists. "
        "Do not overwrite it."
    )

cfg = OmegaConf.load(
    "ckpt/se3-fm/hallucination_pdb/"
    "2026-10-06_09-38-54/config.yaml"
)

dataset = PdbDataset(
    dataset_cfg=cfg.pdb_dataset,
    is_training=True,
    task=cfg.data.task,
)

assert len(dataset.csv) == 18684

candidate = pd.read_csv(
    OUTPUT / "independent_candidate_pool.csv"
)

assert len(candidate) == 247
assert candidate.pdb_id.is_unique

excluded_pdb = set(
    pd.read_csv(
        OUTPUT / "excluded_training_pdbs.csv"
    ).pdb_id
)

excluded_clusters = set(
    pd.read_csv(
        OUTPUT / "excluded_training_clusters.csv"
    ).cluster_id.astype(int)
)

KEYS = [
    "ss",
    "ss_mask",
    "sse_type",
    "sse_length",
    "linker_before",
    "sse_mask",
    "sse_edge_type",
    "sse_orientation",
    "residue_to_sse",
]

BINS = [
    59, 79, 99, 119, 149,
    179, 209, 239, 256
]

LABELS = [
    "60-79",
    "80-99",
    "100-119",
    "120-149",
    "150-179",
    "180-209",
    "210-239",
    "240-256",
]

candidate["length_group"] = pd.cut(
    candidate.modeled_seq_len,
    bins=BINS,
    labels=LABELS,
)

def tensor_hash(condition):

    h = hashlib.sha256()

    for key in KEYS:

        value = (
            condition[key]
            .cpu()
            .contiguous()
            .numpy()
        )

        h.update(key.encode())
        h.update(str(value.shape).encode())
        h.update(str(value.dtype).encode())
        h.update(value.tobytes())

    return h.hexdigest()


def get_clusters(row):

    return set(
        map(
            int,
            str(row.cluster_ids).split(";")
        )
    )


eligible = []
rejected = []

for _, row in candidate.iterrows():

    try:

        feats = dataset.process_csv_row(row)

        condition = {
            key: feats[key]
            .detach()
            .cpu()
            .clone()
            .long()
            for key in KEYS
        }

        ss = condition["ss"]
        ss_mask = condition["ss_mask"].bool()

        mapping = condition["residue_to_sse"]

        mask = condition["sse_mask"].bool()

        edge = condition["sse_edge_type"]
        ori = condition["sse_orientation"]

        length = int(ss.shape[0])

        assert length == int(row.modeled_seq_len)
        assert ss.shape == ss_mask.shape
        assert mapping.shape == ss.shape

        assert edge.shape == (
            len(mask), len(mask)
        )

        assert ori.shape == edge.shape

        assert ss_mask.any()

        assert int(mask.sum()) >= 3

        valid_ss = ss[ss_mask]

        assert torch.isin(
            valid_ss,
            torch.tensor([0, 1, 2])
        ).all()

        # Nonadjacent target spatial-contact pairs.
        valid_pairs = (
            mask[:, None]
            & mask[None, :]
            & torch.triu(
                torch.ones_like(edge).bool(),
                diagonal=2,
            )
        )

        contacts = (
            valid_pairs
            & (edge == 2)
        )

        orientations = (
            contacts
            & torch.isin(
                ori,
                torch.tensor([0, 1, 2])
            )
        )

        n_contacts = int(contacts.sum())

        n_orientations = int(
            orientations.sum()
        )

        assert n_contacts > 0
        assert n_orientations > 0

        clusters = get_clusters(row)

        assert row.pdb_id not in excluded_pdb
        assert not clusters & excluded_clusters

        eligible.append({
            "metadata": row.to_dict(),
            "condition": condition,
            "clusters": clusters,
            "profile_hash": tensor_hash(condition),
            "length": length,
            "n_sse": int(mask.sum()),
            "n_target_contacts": n_contacts,
            "n_orientation_pairs": n_orientations,
        })

    except Exception as exc:

        rejected.append({
            "pdb_id": row.pdb_id,
            "processed_path": row.processed_path,
            "reason": repr(exc),
        })

pd.DataFrame(
    rejected,
    columns=[
        "pdb_id",
        "processed_path",
        "reason",
    ],
).to_csv(
    OUTPUT / "independent_rejected_candidates.csv",
    index=False,
)

print("Eligible candidates:", len(eligible))
print("Rejected candidates:", len(rejected))

availability = Counter(
    item["metadata"]["length_group"]
    for item in eligible
)

print("\nEligible candidates by length:")

for group in LABELS:
    print(group, availability[group])

# Deterministic selection, without replacement.
# No model-generation results enter selection.
rng = np.random.default_rng(42)

eligible = sorted(
    eligible,
    key=lambda item: item["metadata"]["pdb_id"],
)

order = rng.permutation(len(eligible))

shuffled = [eligible[i] for i in order]

selected = []

used_pdb = set()
used_clusters = set()
used_hashes = set()

def can_select(item):

    return (
        item["metadata"]["pdb_id"] not in used_pdb
        and not item["clusters"] & used_clusters
        and item["profile_hash"] not in used_hashes
    )


def select(item):

    selected.append(item)

    used_pdb.add(item["metadata"]["pdb_id"])

    used_clusters.update(item["clusters"])

    used_hashes.add(item["profile_hash"])


# Prioritize scarce length groups.
group_order = sorted(
    LABELS,
    key=lambda group: (
        availability[group],
        LABELS.index(group),
    )
)

for group in group_order:

    count = 0

    for item in shuffled:

        if count == 5:
            break

        if item["metadata"]["length_group"] != group:
            continue

        if can_select(item):

            select(item)
            count += 1

    print("Selected:", group, count)


# Fill deficits by choosing the least represented
# available length group first.
while len(selected) < 40:

    counts = Counter(
        item["metadata"]["length_group"]
        for item in selected
    )

    remaining = [
        item for item in shuffled
        if can_select(item)
    ]

    if not remaining:

        raise RuntimeError(
            f"Only {len(selected)} profiles selected. "
            "Do not relax cluster exclusion automatically."
        )

    remaining.sort(
        key=lambda item: counts[
            item["metadata"]["length_group"]
        ]
    )

    select(remaining[0])

assert len(selected) == 40

selected.sort(
    key=lambda item: (
        -item["length"],
        item["metadata"]["pdb_id"],
    )
)

manifest = []
frozen_conditions = []

for val_idx, item in enumerate(selected):

    row = item["metadata"].copy()

    row.update({
        "val_idx": val_idx,
        "condition_name": f"val_{val_idx:03d}",
        "profile_hash": item["profile_hash"],
        "length": item["length"],
        "n_sse": item["n_sse"],
        "n_target_contacts":
            item["n_target_contacts"],
        "n_orientation_pairs":
            item["n_orientation_pairs"],
    })

    manifest.append(row)

    condition = item["condition"].copy()

    condition["csv_idx"] = torch.tensor(
        [val_idx], dtype=torch.long
    )

    frozen_conditions.append(condition)

manifest = pd.DataFrame(manifest)

assert manifest.pdb_id.is_unique
assert manifest.profile_hash.is_unique
assert len(used_pdb) == 40

assert not used_pdb & excluded_pdb
assert not used_clusters & excluded_clusters

manifest.to_csv(MANIFEST, index=False)

torch.save(
    frozen_conditions,
    CONDITIONS,
)

provenance = {
    "selection_seed": 42,
    "candidate_count": len(candidate),
    "eligible_count": len(eligible),
    "selected_count": len(selected),
    "training_pdb_overlap": 0,
    "known_training_cluster_overlap": 0,
    "manifest_sha256": hashlib.sha256(
        MANIFEST.read_bytes()
    ).hexdigest(),
    "conditions_sha256": hashlib.sha256(
        CONDITIONS.read_bytes()
    ).hexdigest(),
    "length_distribution": {
        str(k): int(v)
        for k, v in Counter(
            manifest.length_group
        ).items()
    },
}

(FROZEN / "provenance.json").write_text(
    json.dumps(provenance, indent=2)
)

print("\n===== Frozen benchmark =====")

print(
    manifest[
        [
            "val_idx",
            "pdb_id",
            "length",
            "cluster_ids",
            "n_sse",
            "n_target_contacts",
            "n_orientation_pairs",
        ]
    ].to_string(index=False)
)

print("\nFinal length distribution:")

print(
    manifest.length_group.value_counts()
    .sort_index()
)

print("\nProvenance:")
print(json.dumps(provenance, indent=2))

print("\nBENCHMARK FROZEN")
