from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

PROJECT = Path.cwd().parent

METRICS = (
    PROJECT
    / "results/01_model_improvement/metrics"
)

OUTPUT = PROJECT / "figures/topology_dynamics"

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    METRICS / "topology_dynamics_per_frame.csv"
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

METHODS = {
    "B0_constant_100": {
        "label": "Constant 1.0",
        "color": "#303030",
        "ls": "--",
    },
    "B1_constant_050": {
        "label": "Constant 0.5",
        "color": "#999999",
        "ls": ":",
    },
    "B2_constant_065": {
        "label": "Constant 0.65",
        "color": "#777777",
        "ls": "-.",
    },
    "D1_linear_decay": {
        "label": "Linear decay",
        "color": "#2878B5",
        "ls": "-",
    },
    "D2_cosine_decay": {
        "label": "Cosine decay",
        "color": "#159D82",
        "ls": "-",
    },
    "D3_linear_increase": {
        "label": "Linear increase",
        "color": "#E18D38",
        "ls": "-",
    },
    "D4_cosine_increase": {
        "label": "Cosine increase",
        "color": "#C44E52",
        "ls": "-",
    },
}

PANELS = [
    ("contact_f1", "SSE contact F1"),
    ("orientation_accuracy", "SSE orientation accuracy"),
    ("dssp_accuracy", "DSSP accuracy"),
    ("rg_A", r"C$\alpha$ radius of gyration ($\AA$)"),
    ("ca_clashes_per_residue", r"C$\alpha$ clashes per residue"),
    ("mean_adjacent_ca_distance_A",
     r"Adjacent C$\alpha$ distance ($\AA$)"),
]

rng = np.random.default_rng(42)

# Use the same profile resampling indices
# across methods and time points.
bootstrap_ids = rng.integers(
    0, 40, size=(2000, 40)
)


def bootstrap_curve(group, metric):

    pivot = group.pivot(
        index="val_idx",
        columns="frame",
        values=metric,
    ).sort_index()

    assert len(pivot) == 40
    assert pivot.index.tolist() == list(range(40))

    values = pivot.to_numpy()

    means = np.nanmean(values, axis=0)

    boot = np.nanmean(
        values[bootstrap_ids],
        axis=1,
    )

    low, high = np.nanpercentile(
        boot, [2.5, 97.5], axis=0
    )

    times = (
        group[["frame", "time"]]
        .drop_duplicates()
        .set_index("frame")
        .loc[pivot.columns, "time"]
        .to_numpy()
    )

    return times, means, low, high


def plot_trajectory(trajectory):

    data = df[df.trajectory == trajectory].copy()

    # The final endpoint prediction is separate
    # from the numerical integration states.
    terminal = data[data.terminal_prediction]

    data = data[~data.terminal_prediction]

    fig, axes = plt.subplots(
        2, 3, figsize=(12, 7.2)
    )

    for idx, (metric, label) in enumerate(PANELS):

        ax = axes.flat[idx]

        for method, style in METHODS.items():

            group = data[data.experiment == method]

            t, mean, low, high = bootstrap_curve(
                group, metric
            )

            ax.plot(
                t, mean,
                label=style["label"],
                color=style["color"],
                linestyle=style["ls"],
                linewidth=1.8,
            )

            if method in [
                "B0_constant_100",
                "D2_cosine_decay",
                "D4_cosine_increase",
            ]:

                ax.fill_between(
                    t, low, high,
                    color=style["color"],
                    alpha=0.12,
                    linewidth=0,
                )

            # Show the terminal model prediction
            # as a separate hollow marker.
            endpoint = terminal[
                terminal.experiment == method
            ]

            if not endpoint.empty:

                ax.scatter(
                    [1.0],
                    [endpoint[metric].mean()],
                    facecolors="none",
                    edgecolors=style["color"],
                    s=35,
                    zorder=5,
                )

        ax.set_title(
            f"({chr(97 + idx)}) {label}",
            loc="left",
            fontweight="bold",
        )

        ax.set_xlabel("Flow matching time")
        ax.set_xlim(0, 1.025)

        if metric in [
            "contact_f1",
            "orientation_accuracy",
            "dssp_accuracy",
        ]:
            ax.set_ylim(0, 1.02)

        if metric == "mean_adjacent_ca_distance_A":

            ax.axhline(
                3.8,
                color="gray",
                linestyle=":",
                linewidth=1,
            )

        ax.grid(alpha=0.15)

    handles, labels = axes.flat[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.99),
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.90]
    )

    stem = (
        "actual_sampling_dynamics"
        if trajectory == "bb_traj.pdb"
        else "predicted_endpoint_dynamics"
    )

    for ext in ["pdf", "png", "svg"]:

        fig.savefig(
            OUTPUT / f"{stem}.{ext}",
            bbox_inches="tight",
        )

    plt.close(fig)

    print("Saved:", stem)


plot_trajectory("bb_traj.pdb")
plot_trajectory("x0_traj.pdb")
