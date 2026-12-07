from pathlib import Path

import numpy as np
import pandas as pd

OUT = (
    Path.cwd().parent
    / "results/05_independent_confirmation"
    / "sequence_audit"
)

query = pd.read_csv(
    OUT / "test_sequence_manifest.csv"
)

COLUMNS = [
    "query",
    "target",
    "fident",
    "alnlen",
    "qstart",
    "qend",
    "qlen",
    "tstart",
    "tend",
    "tlen",
    "qcov",
    "tcov",
    "evalue",
    "bits",
]

summary = []
profile_rows = []

for mode in ["full", "modeled"]:

    hits_path = OUT / f"hits_{mode}.tsv"

    hits = pd.read_csv(
        hits_path,
        sep="\t",
        names=COLUMNS,
    )

    print("\nMODE:", mode)
    print("Detected alignments:", len(hits))

    for col in ["fident", "qcov", "tcov"]:

        assert hits[col].between(0, 1).all(), (
            "Unexpected fraction format",
            col,
        )

    for q in query.itertuples():

        h = hits[
            hits["query"] == q.sequence_id
        ].copy()

        symmetric = h[
            h.qcov.ge(0.8)
            & h.tcov.ge(0.8)
        ]

        query_covered = h[
            h.qcov.ge(0.8)
        ]

        row = {
            "mode": mode,
            "query": q.sequence_id,
            "pdb_id": q.pdb_id,
            "n_hits": len(h),
            "n_hits_both_cov80": len(symmetric),
            "max_identity_both_cov80": (
                symmetric.fident.max()
                if len(symmetric)
                else np.nan
            ),
            "max_identity_query_cov80": (
                query_covered.fident.max()
                if len(query_covered)
                else np.nan
            ),
        }

        if len(h):

            best = h.sort_values(
                ["bits", "evalue"],
                ascending=[False, True],
            ).iloc[0]

            for col in [
                "target",
                "fident",
                "qcov",
                "tcov",
                "evalue",
                "bits",
            ]:

                row[f"best_{col}"] = best[col]

        for threshold in [0.3, 0.5, 0.7, 0.9]:

            name = int(threshold * 100)

            row[f"flag_both_cov80_id{name}"] = bool(
                symmetric.fident.ge(threshold).any()
            )

            row[f"flag_query_cov80_id{name}"] = bool(
                query_covered.fident.ge(threshold).any()
            )

        profile_rows.append(row)

profiles = pd.DataFrame(profile_rows)

assert len(profiles) == 80

profiles.to_csv(
    OUT / "sequence_audit_per_profile.csv",
    index=False,
)

for mode, group in profiles.groupby("mode"):

    assert len(group) == 40

    for coverage in [
        "both_cov80",
        "query_cov80",
    ]:

        for threshold in [30, 50, 70, 90]:

            col = (
                f"flag_{coverage}_id{threshold}"
            )

            n = int(group[col].sum())

            summary.append({
                "mode": mode,
                "coverage_rule": coverage,
                "identity_threshold": threshold,
                "flagged_profiles": n,
                "total_profiles": 40,
                "flagged_fraction": n / 40,
            })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "sequence_audit_summary.csv",
    index=False,
)

print("\n===== Sequence similarity audit =====")

print(summary.to_string(index=False))

print("\n===== Per-profile best matches =====")

print(profiles[
    [
        "mode",
        "pdb_id",
        "n_hits",
        "max_identity_both_cov80",
        "max_identity_query_cov80",
    ]
].to_string(index=False))

