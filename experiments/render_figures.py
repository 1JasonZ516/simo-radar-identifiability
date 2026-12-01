"""Regenerate the synthetic figures from the package's CPU experiments."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from simo_radar.synthetic import clock_experiment, fidelity_experiment, synthetic_image

INK = "#182A39"
BLUE = "#185D88"
GOLD = "#BB6321"
TEAL = "#177E72"


def draw_image(fig, ax, image):
    field = abs(image["field"])
    db = 20.0 * np.log10(np.maximum(field / field.max(), 10.0**(-22 / 20)))
    px = ax.pcolormesh(image["x"], image["depth"], db, shading="auto", cmap="cividis", vmin=-22, vmax=0)
    xy = image["truth"]
    ax.scatter(xy[:, 0], xy[:, 1], marker="+", s=105, color="#FFFFFF", linewidths=1.7)
    ax.set(xlabel="Cross-range (m)", ylabel="Depth (m)", title="Bistatic backprojection")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    fig.colorbar(px, ax=ax, shrink=0.81, pad=0.03, label="Relative amplitude (dB)")



def draw_clock(bx, clock):
    bx.fill_between(clock["distance"], clock["lower"], clock["upper"], color=BLUE, alpha=0.18,
                    label="Finite-distance bounds")
    bx.loglog(clock["distance"], clock["retained"], color=BLUE, linewidth=2.2, label="Profiled / known")
    bx.loglog(clock["distance"], clock["asymptote"], "--", color=GOLD, linewidth=1.65, label=r"$d^{-4}$ asymptote")
    bx.set(xlabel="Reflector distance (m)", ylabel="Retained sensitivity", title="Effect of one common clock")
    bx.grid(alpha=0.19, which="major")
    bx.legend(loc="lower left", fontsize=8.7, frameon=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "path", "svg.hashsalt": "simo-radar", "axes.titleweight": "bold",
    })
    _, image = synthetic_image()
    _, clock = clock_experiment()
    _, fidelity = fidelity_experiment()
    for name, shape, size in [
        ("synthetic-overview.png", (1, 2), (10.2, 4.25)),
        ("synthetic-overview-mobile.png", (2, 1), (5.3, 8.4)),
    ]:
        fig, (ax, bx) = plt.subplots(*shape, figsize=size, layout="constrained")
        if shape == (1, 2):
            fig.get_layout_engine().set(wspace=0.10)
        draw_image(fig, ax, image)
        draw_clock(bx, clock)
        fig.savefig(args.output_dir / name, dpi=168, facecolor="white", metadata={"Software": "simo-radar"})
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.1), layout="constrained")
    for key, title, color, style in [
        ("baseline_error", "Scatterer-only ridge bias", GOLD, "--"),
        ("background_increment", "Joint background increment", TEAL, "-"),
        ("total_error", "Total held-response error", BLUE, "-"),
    ]:
        ax.semilogx(fidelity["penalty"], fidelity[key], style, color=color, linewidth=2.2, label=title)
    ax.axvline(0.2, color="#677886", alpha=0.75, linewidth=1, label=r"$\lambda=0.2$ reference")
    ax.set(xlabel=r"Scatterer penalty $\lambda$ (background penalty $\mu=0.3$)",
           ylabel=r"Error norm / $\|A_Hx\|$",
           title="Same-direction error in a two-column synthetic model")
    ax.grid(alpha=0.19)
    ax.legend(frameon=False, loc="upper left")
    svg = args.output_dir / "synthetic-fidelity.svg"
    fig.savefig(svg, facecolor="white", metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
