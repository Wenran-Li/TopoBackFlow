from pathlib import Path
from collections import defaultdict

import hashlib
import numpy as np
import pandas as pd

from omegaconf import OmegaConf
from data.datasets import PdbDataset

PROJECT = Path.cwd().parent

OUTPUT = (
    PROJECT
    / "results/05_independent_confirmation/metrics"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

CONFIG = Path(
    "ckpt/se3-fm/hallucination_pdb/"
    "2026-10-06_09-38-54/config.yaml"
)

cfg = OmegaConf.load(CONFIG)

# Resolve only the dataset configuration.
# Unrelated Hydra runtime interpolations are not needed.
dataset_config = OmegaConf.to_container(
    cfg.pdb_dataset,
    resolve=True,
)

raw = pd.read_csv(cfg.pdb_dataset.csv_path)

raw["metadata_row"] = np.arange(len(raw))
raw["pdb_id"] = raw["pdb_name"].str.upper()

print("Raw metadata rows:", len(raw))

# Reconstruct the filtered pool using the checkpoint
# configuration rather than reimplementing its filters.
def reconstruct_pool(max_length):

    local_cfg = OmegaConf.create(
        OmegaConf.to_container(
            cfg.pdb_dataset,
            resolve=True,
        )
    )

    local_cfg.filter.max_num_res = max_length

    ds = PdbDataset(
        dataset_cfg=local_cfg,
        is_training=True,
        task=cfg.data.task,
    )

    pool = ds._filter_metadata(raw.copy()).copy()
    actual = ds.csv.copy()

    print(f"\nMaximum length: {max_length}")
    print("Filtered pool:", len(pool))
    print("Training dataset CSV:", len(actual))
    print("Training dataset length:", len(ds))

    pool.to_csv(
        OUTPUT / f"reconstructed_pool_L{max_length}.csv",
        index=False,
    )

    actual.to_csv(
        OUTPUT / f"training_dataset_L{max_length}.csv",
        index=False,
    )

    return pool


pool384 = reconstruct_pool(384)
pool512 = reconstruct_pool(512)

excluded_pdb = (
    set(pool384.pdb_id)
    | set(pool512.pdb_id)
)

print("\nExcluded PDB identifiers:", len(excluded_pdb))

# Preserve all entity-level cluster memberships.
# Do not collapse a PDB to a single cluster.
pdb_to_clusters = defaultdict(set)

cluster_path = Path(cfg.pdb_dataset.cluster_path)

with cluster_path.open() as handle:

    for cluster_id, line in enumerate(handle):

        for member in line.split():

            pdb_id = member.split("_", 1)[0].upper()

            if (
                len(pdb_id) == 4
                and pdb_id[0].isdigit()
                and pdb_id.isalnum()
            ):
                pdb_to_clusters[pdb_id].add(cluster_id)

excluded_clusters = set()

for pdb_id in excluded_pdb:
    excluded_clusters.update(
        pdb_to_clusters.get(pdb_id, set())
    )

unknown_training = {
    p for p in excluded_pdb
    if not pdb_to_clusters.get(p)
}

print("Excluded known clusters:", len(excluded_clusters))
print("Training PDBs without cluster:", len(unknown_training))

# Match the original temporal experiment length range.
# Keep the other basic quality filters unchanged.
candidate = raw[
    raw.oligomeric_detail.isin(["monomeric"])
    & raw.num_chains.eq(1)
    & raw.modeled_seq_len.between(60, 256)
    & raw.coil_percent.le(0.5)
].copy()

print("\nBasic candidate pool:", len(candidate))

candidate = candidate[
    ~candidate.pdb_id.isin(excluded_pdb)
].copy()

print("After PDB exclusion:", len(candidate))

candidate["known_cluster"] = candidate.pdb_id.map(
    lambda p: bool(pdb_to_clusters.get(p))
)

candidate = candidate[
    candidate.known_cluster
].copy()

print("After known-cluster requirement:", len(candidate))

candidate["cluster_overlap"] = candidate.pdb_id.map(
    lambda p: bool(
        pdb_to_clusters[p] & excluded_clusters
    )
)

candidate = candidate[
    ~candidate.cluster_overlap
].copy()

print("After cluster exclusion:", len(candidate))

candidate["cluster_ids"] = candidate.pdb_id.map(
    lambda p: ";".join(
        map(str, sorted(pdb_to_clusters[p]))
    )
)

candidate["processed_exists"] = (
    candidate.processed_path.map(
        lambda p: Path(p).is_file()
    )
)

candidate = candidate[
    candidate.processed_exists
].copy()

candidate = candidate.sort_values(
    ["pdb_id", "processed_path"]
)

assert not (
    set(candidate.pdb_id) & excluded_pdb
)

assert not any(
    pdb_to_clusters[p] & excluded_clusters
    for p in candidate.pdb_id
)

candidate.to_csv(
    OUTPUT / "independent_candidate_pool.csv",
    index=False,
)

pd.DataFrame({
    "pdb_id": sorted(excluded_pdb)
}).to_csv(
    OUTPUT / "excluded_training_pdbs.csv",
    index=False,
)

pd.DataFrame({
    "cluster_id": sorted(excluded_clusters)
}).to_csv(
    OUTPUT / "excluded_training_clusters.csv",
    index=False,
)

print("\n===== Candidate pool =====")

print("Final candidate rows:", len(candidate))
print("Unique candidate PDBs:", candidate.pdb_id.nunique())

print(
    candidate[
        [
            "pdb_name",
            "modeled_seq_len",
            "coil_percent",
            "radius_gyration",
            "cluster_ids",
        ]
    ].head(15).to_string(index=False)
)

print("\n===== File provenance =====")

for path in [
    CONFIG,
    Path(cfg.pdb_dataset.csv_path),
    cluster_path,
]:
    digest = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    print(path, digest.hexdigest())

print("\n===== Radius-of-gyration distribution =====")

for name, data in [
    ("Training L384", pool384),
    ("Training L512", pool512),
    ("Candidate", candidate),
]:

    print(name)

    print(
        data.radius_gyration.describe().to_string()
    )

print("\nSaved:", OUTPUT)
