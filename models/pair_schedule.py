"""Time-dependent SSE pair conditioning schedules."""

import math
import torch


def compute_pair_scale(
    t,
    schedule="constant",
    scale_min=0.3,
    scale_max=1.0,
):
    """
    Compute time-dependent SSE pair conditioning strength.

    Parameters
    ----------
    t : torch.Tensor
        Flow matching time, ranging from noise (0)
        to clean structure (1).

    schedule : str
        constant, linear_decay, cosine_decay,
        linear_increase, cosine_increase.

    scale_min : float
        Minimum conditioning strength.

    scale_max : float
        Maximum conditioning strength.

    Returns
    -------
    torch.Tensor
        Conditioning strength with the same shape as t.
    """

    if not 0 <= scale_min <= scale_max:
        raise ValueError("Invalid conditioning scale range.")

    t = torch.as_tensor(t)
    if not t.is_floating_point():
        t = t.float()
    t = t.clamp(0.0, 1.0)

    amplitude = scale_max - scale_min

    if schedule == "constant":
        return torch.ones_like(t) * scale_max

    elif schedule == "linear_decay":
        return scale_max - amplitude * t

    elif schedule == "cosine_decay":
        return scale_min + 0.5 * amplitude * (
            1.0 + torch.cos(math.pi * t)
        )

    elif schedule == "linear_increase":
        return scale_min + amplitude * t

    elif schedule == "cosine_increase":
        return scale_min + 0.5 * amplitude * (
            1.0 - torch.cos(math.pi * t)
        )

    raise ValueError(
        f"Unknown pair conditioning schedule: {schedule}"
    )
