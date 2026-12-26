"""One visual identity for every figure: navy text, blue = retained, orange = churned."""

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from telco_churn.data import PROJECT_ROOT

FIGURE_DIR = PROJECT_ROOT / "visualizations"

NAVY = "#12304F"  # titles and text
INK = "#33475B"  # labels
MUTED = "#6B7C8D"  # notes and reference lines
GRID = "#E3E8ED"
LIGHT = "#C5CFD9"  # context marks

# Checked for colour-vision deficiency and contrast on white.
RETAINED = "#1D6FB8"
CHURNED = "#D9532C"
TEAL = "#0A9A8F"
VIOLET = "#8A5BC7"

BLUES = LinearSegmentedColormap.from_list("navy_blues", ["#EEF4FA", "#9CC2E3", RETAINED, NAVY])
ORANGES = LinearSegmentedColormap.from_list("churn", ["#FDF3EF", "#F3B9A4", CHURNED, "#8E2F14"])

FONTS = ("Inter", "Segoe UI", "Arial", "Liberation Sans", "DejaVu Sans")
PERCENT = PercentFormatter(1, decimals=0)


def use_style() -> None:
    """Apply the project style. Call it once at the top of a notebook."""
    installed = set(font_manager.get_font_names())
    font = next(name for name in FONTS if name in installed)  # DejaVu comes with matplotlib
    plt.rcParams.update(
        {
            "font.family": font,
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": LIGHT,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": NAVY,
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "figure.dpi": 90,
            "text.parse_math": False,  # "$" is a dollar sign
            "svg.hashsalt": "telco",
        }
    )


def headline(fig, title: str, subtitle: str = "", note: str = "") -> None:
    """Add the finding as a title, what is plotted as a subtitle, and an optional note.

    Heights are in inches, so the spacing is the same for every figure size.
    """
    height = fig.get_figheight()
    used = 0.42 + (0.24 if subtitle else 0) + 0.10
    bottom = 0.30 if note else 0.02
    fig.set_layout_engine(
        "constrained", rect=(0.005, bottom / height, 0.99, 1 - (used + bottom) / height)
    )
    fig.text(0.012, 1 - 0.12 / height, title, fontsize=13.5, weight="bold", color=NAVY, va="top")
    if subtitle:
        fig.text(0.012, 1 - 0.42 / height, subtitle, fontsize=9.5, color=MUTED, va="top")
    if note:
        fig.text(0.012, 0.08 / height, note, fontsize=8, color=MUTED, va="bottom")


def save(fig, name: str) -> None:
    """Save a figure to ``visualizations/`` without machine-specific metadata."""
    FIGURE_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{name}.png", dpi=200, metadata={"Software": None})


def rate_bars(ax, table, *, color=CHURNED, reference: float | None = None, label_n=True) -> None:
    """Horizontal churn-rate bars with 95% intervals.

    ``table`` comes from ``inference.churn_rates`` and is drawn top to bottom.
    """
    labels = [
        f"{name}  (n = {n:,})" if label_n else str(name)
        for name, n in zip(table.index, table["customers"])
    ]
    colors = color if isinstance(color, str) else list(color)
    positions = range(len(table))
    error = [table["rate"] - table["low"], table["high"] - table["rate"]]
    ax.barh(positions, table["rate"], height=0.62, color=colors)
    ax.errorbar(
        table["rate"], positions, xerr=error, fmt="none", ecolor=NAVY, elinewidth=1.1, capsize=2.5
    )
    for position, (rate, high) in enumerate(zip(table["rate"], table["high"])):
        ax.annotate(
            f"{rate:.1%}", (high, position), (5, 0), textcoords="offset points", va="center",
            color=NAVY, weight="bold", fontsize=9.5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
        )
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(PERCENT)
    ax.set_xlim(0, table["high"].max() * 1.18)
    if reference is not None:
        ax.axvline(reference, color=MUTED, linewidth=1.3, linestyle=(0, (6, 4)), zorder=0.9)
