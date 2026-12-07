from pathlib import Path
import pickle
import hashlib
import json

import numpy as np
import pandas as pd

from openfold.np import residue_constants as rc

PROJECT = Path.cwd().parent

BASE = (
    PROJECT / "results/05_independent_confirmation"
)

METRICS = BASE / "metrics"
OUT = BASE / "sequence_audit"

OUT.mkdir(parents=True, exist_ok=True)

FROZEN = (
    PROJECT / "experiments/05_independent_confirmation"
)

query = pd.read_csv(FROZEN / "manifest.csv")

train384 = pd.read_csv(
    METRICS / "reconstructed_pool_L384.csv"
)

train512 = pd.read_csv(
    METRICS / "reconstructed_pool_L512.csv"
)

train = (
    pd.concat(
        [train384, train512],
        ignore_index=True,
    )
    .drop_duplicates("processed_path")
    .sort_values("processed_path")
    .reset_index(drop=True)
)

assert len(query) == 40

alphabet = list(rc.restypes) + ["X"]

print("Amino-acid alphabet:", "".join(alphabet))

assert len(alphabet) == 21

def extract_sequences(path):

    with Path(path).open("rb") as handle:
        data = pickle.load(handle)

    aatype = np.asarray(
        data["aatype"]
    ).reshape(-1)

    modeled_idx = np.asarray(
        data["modeled_idx"]
    )

    chain_idx = np.asarray(
        data["chain_index"]
    ).reshape(-1)

    assert len(chain_idx) == len(aatype)

    assert len(np.unique(chain_idx)) == 1

    if modeled_idx.dtype == bool:
        modeled_idx = np.flatnonzero(modeled_idx)

    modeled_idx = modeled_idx.astype(int).reshape(-1)

    assert len(modeled_idx) > 0
    assert modeled_idx.min() >= 0
    assert modeled_idx.max() < len(aatype)

    assert len(np.unique(modeled_idx)) == len(modeled_idx)

    assert np.all(np.diff(modeled_idx) > 0)

    def convert(values):

        return "".join(
            alphabet[int(i)]
            if 0 <= int(i) < len(alphabet)
            else "X"
            for i in values
        )

    full = convert(aatype)

    modeled = convert(aatype[modeled_idx])

    return full, modeled


def write_dataset(df, prefix):

    records = []
    failures = []

    with (
        (OUT / f"{prefix}_full.fasta").open("w") as full_out,
        (OUT / f"{prefix}_modeled.fasta").open("w") as model_out,
    ):

        for idx, row in df.iterrows():

            pdb_id = str(row.pdb_id).upper()

            identifier = (
                f"val_{int(row.val_idx):03d}_{pdb_id}"
                if prefix == "test"
                else f"train_{idx:06d}_{pdb_id}"
            )

            try:

                full, modeled = extract_sequences(
                    row.processed_path
                )

                assert len(full) > 0

                expected = int(row.modeled_seq_len)

                assert len(modeled) > 0

                full_out.write(
                    f">{identifier}\n{full}\n"
                )

                model_out.write(
                    f">{identifier}\n{modeled}\n"
                )

                records.append({
                    "sequence_id": identifier,
                    "pdb_id": pdb_id,
                    "processed_path": row.processed_path,
                    "full_length": len(full),
                    "modeled_length": len(modeled),
                    "metadata_modeled_length": expected,
                    "modeled_length_match":
                        len(modeled) == expected,
                    "full_unknown_fraction":
                        full.count("X") / len(full),
                    "modeled_unknown_fraction":
                        modeled.count("X") / len(modeled),
                    "full_sha256":
                        hashlib.sha256(
                            full.encode()
                        ).hexdigest(),
                    "modeled_sha256":
                        hashlib.sha256(
                            modeled.encode()
                        ).hexdigest(),
                })

            except Exception as exc:

                failures.append({
                    "pdb_id": pdb_id,
                    "processed_path": row.processed_path,
                    "error": repr(exc),
                })

            if (idx + 1) % 1000 == 0:

                print(
                    prefix,
                    idx + 1,
                    "/",
                    len(df),
                    flush=True,
                )

    pd.DataFrame(records).to_csv(
        OUT / f"{prefix}_sequence_manifest.csv",
        index=False,
    )

    pd.DataFrame(
        failures,
        columns=[
            "pdb_id",
            "processed_path",
            "error",
        ],
    ).to_csv(
        OUT / f"{prefix}_sequence_errors.csv",
        index=False,
    )

    print(prefix, "sequences:", len(records))
    print(prefix, "errors:", len(failures))

    return records, failures


test_records, test_errors = write_dataset(
    query, "test"
)

train_records, train_errors = write_dataset(
    train, "train"
)

assert len(test_records) == 40

test_ids = {
    r["pdb_id"] for r in test_records
}

train_ids = {
    r["pdb_id"] for r in train_records
}

assert not test_ids & train_ids

print("\n===== Exact sequence overlap =====")

for field in ["full_sha256", "modeled_sha256"]:

    train_hashes = {
        r[field] for r in train_records
    }

    overlaps = [
        r["sequence_id"]
        for r in test_records
        if r[field] in train_hashes
    ]

    print(field, overlaps)

provenance = {
    "test_expected": len(query),
    "test_extracted": len(test_records),
    "train_expected": len(train),
    "train_extracted": len(train_records),
    "test_errors": len(test_errors),
    "train_errors": len(train_errors),
}

(OUT / "extraction_provenance.json").write_text(
    json.dumps(provenance, indent=2)
)

print(json.dumps(provenance, indent=2))

print("Saved:", OUT)

if train_errors or test_errors:

    raise RuntimeError(
        "Incomplete sequence extraction. "
        "Review errors before claiming full coverage."
    )

