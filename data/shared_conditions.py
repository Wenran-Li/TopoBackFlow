import torch

from data.frozen_conditions import (
    FrozenConditionDataset,
)


class SharedConditionDataset(
    FrozenConditionDataset
):
    """
    Frozen structural conditioning without
    explicit SSE orientation information.

    All secondary-structure labels, SSE identities,
    linker lengths and graph edges are preserved.
    """

    def __getitem__(self, idx):

        x = super().__getitem__(idx)

        original = x[
            "sse_orientation"
        ].clone()

        edge = x["sse_edge_type"]

        mask = x["sse_mask"].bool()

        valid_pairs = (
            mask[:, None]
            & mask[None, :]
        )

        valid_edges = (
            valid_pairs
            & (edge > 0)
        )

        orientation = torch.full_like(
            original,
            4,
        )

        orientation[valid_edges] = 3

        x["sse_orientation"] = orientation

        assert (
            orientation[valid_edges] == 3
        ).all()

        assert (
            orientation[~valid_edges] == 4
        ).all()

        assert not torch.isin(
            orientation,
            torch.tensor([0, 1, 2]),
        ).any()

        return x

