"""Generate the conceptual parameter/function-space diagram for the docs."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs" / "_static" / "space_objects.png"


def add_box(ax, xy, width, height, title, body, color):
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.025,rounding_size=0.04",
        linewidth=1.6,
        edgecolor=color,
        facecolor="white",
    )
    ax.add_patch(box)
    x, y = xy
    ax.text(
        x + width / 2,
        y + height - 0.13,
        title,
        ha="center",
        va="top",
        fontsize=12,
        fontweight="bold",
        color=color,
    )
    ax.text(
        x + width / 2,
        y + height / 2 - 0.03,
        body,
        ha="center",
        va="center",
        fontsize=9.5,
        linespacing=1.35,
        color="#263238",
    )


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15, 8.5), layout="constrained")
    fig.patch.set_facecolor("#f6f8fa")
    ax.set_facecolor("#f6f8fa")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    p_color = "#176b87"
    f_color = "#a34f24"
    map_color = "#684a9b"

    ax.text(
        8,
        8.5,
        "A typed linear-algebra view of a neural network",
        ha="center",
        va="center",
        fontsize=19,
        fontweight="bold",
        color="#17252a",
    )
    ax.text(
        8,
        8.12,
        "Fix model parameters, selected layers, output function, and examples",
        ha="center",
        va="center",
        fontsize=10.5,
        color="#52636b",
    )

    # Separate space regions keep the object domains visually explicit.
    ax.add_patch(
        FancyBboxPatch(
            (0.35, 1.2),
            4.55,
            6.15,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor="#eaf4f7",
            edgecolor="#b4d2dc",
            linewidth=1.2,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (11.1, 1.2),
            4.55,
            6.15,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor="#fbf1eb",
            edgecolor="#e4c7b4",
            linewidth=1.2,
        )
    )
    ax.text(
        2.625,
        7.05,
        "PARAMETER SPACE  P",
        ha="center",
        fontsize=12,
        fontweight="bold",
        color=p_color,
    )
    ax.text(
        13.375,
        7.05,
        "SAMPLED FUNCTION SPACE  F",
        ha="center",
        fontsize=12,
        fontweight="bold",
        color=f_color,
    )
    ax.text(
        2.625,
        6.72,
        "d selected parameter coordinates",
        ha="center",
        fontsize=9,
        color="#52636b",
    )
    ax.text(
        13.375,
        6.72,
        "output coordinates across selected examples",
        ha="center",
        fontsize=9,
        color="#52636b",
    )

    add_box(
        ax,
        (0.75, 4.65),
        3.75,
        1.25,
        "PVector",
        r"parameter direction  $v \in P$",
        p_color,
    )
    add_box(
        ax,
        (0.75, 2.55),
        3.75,
        1.25,
        "PMat",
        r"operator on parameters  $A: P \to P$",
        p_color,
    )
    ax.text(
        2.625,
        2.18,
        r"PMat may have the form $J^* J$",
        ha="center",
        fontsize=10,
        fontweight="bold",
        color=p_color,
    )
    ax.text(
        2.625,
        1.86,
        r"Examples: FIM, Hessian; $J^*J$ for suitable J",
        ha="center",
        fontsize=8.5,
        color="#52636b",
    )
    ax.text(
        2.625,
        1.48,
        "LayerCollection: shared layer schema and coordinate order",
        ha="center",
        fontsize=7.6,
        color="#52636b",
        wrap=True,
    )

    add_box(
        ax,
        (11.55, 4.65),
        3.65,
        1.25,
        "FVector",
        r"output direction  $u \in F$",
        f_color,
    )
    add_box(
        ax,
        (11.55, 2.55),
        3.65,
        1.25,
        "FMat",
        r"operator on outputs  $K: F \to F$",
        f_color,
    )
    ax.text(
        13.375,
        2.18,
        r"$J J^*$: function Gram / NTK",
        ha="center",
        fontsize=10,
        fontweight="bold",
        color=f_color,
    )
    ax.text(
        13.375,
        1.86,
        "J @ J.adjoint() -> FMat",
        ha="center",
        fontsize=8.5,
        color="#52636b",
    )
    ax.text(
        13.375,
        1.48,
        "Fixed model function and selected examples",
        ha="center",
        fontsize=8,
        color="#52636b",
    )

    add_box(
        ax,
        (6.15, 4.65),
        3.7,
        1.25,
        "PFMap (Jacobian J)",
        r"parameter-to-output map  $J: P \to F$",
        map_color,
    )
    ax.text(
        8,
        4.18,
        "PFMapDense  |  PFMapBlocks  |  PFMapImplicit",
        ha="center",
        fontsize=8.4,
        color=map_color,
    )

    ax.text(
        8,
        0.72,
        "Concrete representations trade storage, approximation, and supported operations; the space types stay explicit.",
        ha="center",
        va="center",
        fontsize=10,
        color="#394a51",
    )

    fig.savefig(OUTPUT, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
