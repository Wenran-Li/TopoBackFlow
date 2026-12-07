from pathlib import Path
import hashlib
import json

import torch
import pandas as pd


class FrozenConditionDataset(
    torch.utils.data.Dataset
):

    def __init__(self, frozen_dir):

        self.root = Path(frozen_dir)

        manifest_path = self.root / "manifest.csv"
        conditions_path = self.root / "conditions.pt"

        provenance = json.loads(
            (self.root / "provenance.json")
            .read_text()
        )

        assert hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest() == provenance[
            "manifest_sha256"
        ]

        assert hashlib.sha256(
            conditions_path.read_bytes()
        ).hexdigest() == provenance[
            "conditions_sha256"
        ]

        self.csv = pd.read_csv(manifest_path)

        # Load only the locally generated,
        # trusted frozen condition file.
        self.conditions = torch.load(
            conditions_path,
            map_location="cpu",
        )

        assert len(self.csv) == 40
        assert len(self.conditions) == 40

        assert self.csv.val_idx.tolist() == list(
            range(40)
        )

        for i, condition in enumerate(
            self.conditions
        ):

            assert len(condition["ss"]) == int(
                self.csv.iloc[i].length
            )

            assert int(
                condition["csv_idx"].item()
            ) == i

    def __len__(self):

        return len(self.conditions)

    def __getitem__(self, idx):

        return {
            key: value.clone()
            for key, value
            in self.conditions[idx].items()
        }
