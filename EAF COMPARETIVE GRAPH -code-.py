from typing import Protocol, cast

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.lines import Line2D
from matplotlib.path import Path
from scipy.optimize import minimize_scalar
from scipy.special import erf


class _ScalarMinimumResult(Protocol):
    x: float
    fun: float


# ==============================================================================
# 1. MATHEMATICAL DEFINITIONS (EAF FAMILY & BASELINE ACTIVATIONS)
# ==============================================================================
def gaussian_cdf(z: np.ndarray) -> np.ndarray:
    r"""Standard normal cumulative distribution function \Phi(z)."""
    return 0.5 * (1.0 + erf(z / np.sqrt(2.0)))


def relu(x: np.ndarray) -> np.ndarray:
    """Rectified Linear Unit: max(0, x)."""
    return np.maximum(0.0, x)


def gelu(x: np.ndarray) -> np.ndarray:
    r"""Gaussian Error Linear Unit: x * \Phi(x)."""
    return x * gaussian_cdf(x)


def eaf_family(x: np.ndarray, gamma: float, kappa: float = 0.0625) -> np.ndarray:
    r"""
    Endalk Activation Function (EAF) family with algebraic compression:
        F(x) = \frac{x \cdot \Phi(\gamma x)}{\sqrt{1 + \kappa x^2}}
    \kappa = 0.0625 gives an upper asymptote of 4; \kappa = 0 removes compression.
    With \gamma = 1 and \kappa = 0, EAF is exactly GELU.
    """
    return (x * gaussian_cdf(gamma * x)) / np.sqrt(1.0 + kappa * (x ** 2))


# ==============================================================================
# 2. COMPLETE HIGH-RESOLUTION FIGURE 1 PLOTTER
# ==============================================================================
def plot_eaf_family_vs_baselines(
    save_path: str = "figure1_eaf_family_vs_baselines.png",
    show: bool = True,
):
    x = np.linspace(-6.0, 10.0, 3201)

    # Evaluate all curves across [-6, 10].
    y_relu = relu(x)
    y_gelu = gelu(x)
    y_eaf_05 = eaf_family(x, gamma=0.5, kappa=0.0625)
    y_eaf_10 = eaf_family(x, gamma=1.0, kappa=0.0625)
    y_eaf_18 = eaf_family(x, gamma=1.8, kappa=0.0625)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#111111",
        "axes.linewidth": 1.0,
    })

    fig, ax = plt.subplots(figsize=(10.15, 7.68), dpi=300, facecolor="white")
    ax.set_facecolor("white")

    # ==========================================================================
    # REFERENCE LINES (y = 0 ZERO AXIS & y = 4 UPPER ASYMPTOTE)
    # ==========================================================================
    ax.axhline(0.0, color="#222222", linestyle="-", linewidth=0.9, zorder=1)
    ax.axhline(4.0, color="#E60000", linestyle=":", linewidth=1.3, zorder=2)

    # ==========================================================================
    # PLOT BASELINES, THE GELU LIMIT, AND THE BOUNDED EAF CURVES
    # ==========================================================================
    ax.plot(
        x,
        y_relu,
        color="#000000",
        linestyle="--",
        linewidth=1.8,
        label="ReLU",
        zorder=3,
    )
    ax.plot(
        x,
        y_gelu,
        color="#2E7D32",
        linestyle="--",
        linewidth=2.0,
        label="GELU = EAF (γ=1, κ=0)",
        zorder=4,
    )
    ax.plot(
        x,
        y_eaf_05,
        color="#1F77B4",
        linestyle="-",
        linewidth=1.9,
        label="EAF γ=0.5",
        zorder=6,
    )
    ax.plot(
        x,
        y_eaf_10,
        color="#FF7F0E",
        linestyle="-",
        linewidth=1.9,
        label="EAF γ=1.0",
        zorder=7,
    )
    ax.plot(
        x,
        y_eaf_18,
        color="#FF0000",
        linestyle="-",
        linewidth=3.0,
        label="EAF γ=1.8 (original)",
        zorder=8,
    )

    # ==========================================================================
    # TITLE, AXES LIMITS, TICKS, GRID & LEGEND
    # ==========================================================================
    ax.set_title(
        "Figure 1. EAF family versus baseline activations",
        fontsize=12.5,
        pad=10,
        color="#111111",
    )
    ax.set_xlabel("x", fontsize=10.5, labelpad=5, color="#111111")
    ax.set_ylabel("F(x)", fontsize=10.5, labelpad=5, color="#111111")

    ax.set_xlim(-6.8, 10.8)
    ax.set_ylim(-1.5, 10.5)
    ax.set_xticks(np.arange(-6, 11, 2))
    ax.set_yticks(np.arange(-1, 11, 1))
    ax.tick_params(axis="both", labelsize=9.5, colors="#111111")

    ax.grid(True, linestyle="-", linewidth=0.55, color="#E0E0E0", zorder=0)

    legend = ax.legend(
        loc="center left",
        bbox_to_anchor=(0.01, 0.54),
        fontsize=9.5,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        borderpad=0.55,
        labelspacing=0.45,
        handlelength=2.1,
    )
    legend.get_frame().set_linewidth(0.9)
    legend.set_zorder(10)

    formula_box = FancyBboxPatch(
        (0.025, 0.75),
        0.40,
        0.22,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        transform=ax.transAxes,
        facecolor="white",
        edgecolor="#888888",
        linewidth=1.0,
        alpha=0.97,
        zorder=9,
    )
    ax.add_patch(formula_box)
    ax.text(
        0.045,
        0.945,
        "Endalk Activation Function (EAF):",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        color="#111111",
        zorder=10,
    )
    ax.text(
        0.045,
        0.895,
        "$F(x;\\gamma(t))=\\frac{x\\Phi(\\gamma(t)x)}{\\sqrt{1+x^2/16}}$\n"
        "$=\\frac{x\\Phi(\\gamma(t)x)}{(1+x^2/16)^{1/2}}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11.5,
        fontweight="bold",
        color="#111111",
        linespacing=1.25,
        zorder=10,
    )
    ax.annotate(
        "Exact GELU Coincidence\n(EAF = GELU: γ=1, κ=0)",
        xy=(8.0, float(gelu(np.array([8.0]))[0])),
        xytext=(3.3, 8.9),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.2),
        fontsize=9.5,
        fontweight="bold",
        ha="left",
    )
    ax.annotate(
        "Upper Asymptotic\nBound (y = 4)",
        xy=(-2.0, 4.0),
        xytext=(-1.4, 5.25),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.2),
        fontsize=9.5,
        fontweight="bold",
        ha="left",
    )
    ax.scatter([0.0], [0.0], color="#111111", s=18, zorder=10)
    ax.annotate(
        "Origin (0, 0)",
        xy=(0.0, 0.0),
        xytext=(0.6, -0.9),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.0),
        fontsize=9.5,
        fontweight="bold",
    )
    ax.annotate(
        "Smooth Non-Monotonic\nNegative Lobe ($C^{\\infty}$)",
        xy=(-1.5, float(eaf_family(np.array([-1.5]), gamma=0.5)[0])),
        xytext=(-5.7, -0.85),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.0),
        fontsize=9.5,
        fontweight="bold",
    )
    saturation_brace = Path(
        [
            (4.0, 2.55),
            (4.0, 2.85),
            (4.8, 2.82),
            (5.25, 2.82),
            (5.42, 2.82),
            (5.50, 2.57),
            (5.58, 2.82),
            (5.82, 2.82),
            (6.75, 3.15),
            (7.40, 3.35),
        ],
        [
            Path.MOVETO,
            Path.CURVE4,
            Path.CURVE4,
            Path.CURVE4,
            Path.LINETO,
            Path.LINETO,
            Path.LINETO,
            Path.CURVE4,
            Path.CURVE4,
            Path.CURVE4,
        ],
    )
    ax.add_patch(
        PathPatch(
            saturation_brace,
            fill=False,
            color="#222222",
            linewidth=1.0,
            zorder=9,
        )
    )
    ax.text(
        5.0,
        2.15,
        "Rational-Gaussian\nBounded Saturation\nRegime",
        fontsize=9.5,
        fontweight="bold",
        ha="left",
        va="top",
        color="#111111",
        zorder=10,
    )

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, facecolor="white")
    print(f"Saved Figure 1 plot to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_normal_cdf_modulated_scaled_analysis(
    save_path: str = "normal_cdf_modulated_scaled_analysis.png",
    show: bool = True,
) -> None:
    """Render the asymptotic-analysis plot as a separate figure."""
    alpha = 1.8
    kappa = 0.0625
    x = np.linspace(-30.0, 30.0, 6001)
    uncompressed = x * gaussian_cdf(alpha * x)
    compressed = eaf_family(x, gamma=alpha, kappa=kappa)
    uncompressed_visible = np.where(uncompressed <= 5.02, uncompressed, np.nan)

    minimum = cast(
        _ScalarMinimumResult,
        minimize_scalar(
            lambda value: float(
                eaf_family(np.array([value]), gamma=alpha, kappa=kappa)[0]
            ),
            bounds=(-2.0, 0.0),
            method="bounded",
        ),
    )
    x_min = float(minimum.x)
    f_min = float(minimum.fun)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    })

    fig = plt.figure(figsize=(10.0, 7.5), dpi=300, facecolor="white")
    canvas = fig.add_axes((0.0, 0.0, 1.0, 1.0), facecolor="none")
    canvas.set_zorder(2)
    canvas.patch.set_alpha(0.0)
    canvas.set_xlim(0.0, 1.0)
    canvas.set_ylim(0.0, 1.0)
    canvas.axis("off")

    def add_card(
        x_pos: float,
        y_pos: float,
        width: float,
        height: float,
        text: str,
        *,
        fontsize: float = 9.5,
        fontweight: str = "normal",
        ha: str = "center",
        rounding: float = 0.004,
    ) -> None:
        card = FancyBboxPatch(
            (x_pos, y_pos),
            width,
            height,
            boxstyle=f"round,pad=0.0,rounding_size={rounding}",
            facecolor="#F4F6F6",
            edgecolor="#2C3E50",
            linewidth=1.0,
            zorder=3,
        )
        canvas.add_patch(card)
        text_x = x_pos + width / 2.0 if ha == "center" else x_pos + 0.012
        canvas.text(
            text_x,
            y_pos + height / 2.0,
            text,
            ha=ha,
            va="center",
            fontsize=fontsize,
            fontweight=fontweight,
            color="#111111",
            linespacing=1.3,
            zorder=4,
        )

    add_card(
        0.022,
        0.900,
        0.335,
        0.078,
        "FUNCTION ANALYSIS\nNORMAL CDF MODULATED AND SCALED",
        fontsize=9.5,
        fontweight="bold",
    )
    add_card(
        0.372,
        0.875,
        0.245,
        0.110,
        "$F(x) = \\frac{x\\Phi(1.8x)}{\\sqrt{1 + 0.0625x^2}}$",
        fontsize=13.0,
        fontweight="bold",
    )
    add_card(
        0.632,
        0.900,
        0.345,
        0.078,
        "$\\Phi(\\cdot)$ is the standard normal CDF\n"
        "Denominator $= \\sqrt{1 + 0.0625x^2}$",
        fontsize=9.5,
        fontweight="bold",
    )

    ax = fig.add_axes((0.035, 0.390, 0.925, 0.450), facecolor="white")
    ax.set_zorder(1)
    ax.set_xlim(-30.0, 30.0)
    ax.set_ylim(-1.05, 5.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_position(("data", 0.0))
    ax.spines["bottom"].set_position(("data", 0.0))
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(1.2)
        ax.spines[spine].set_color("#222222")

    ax.set_yticks(np.arange(-1.0, 6.0, 1.0))
    ax.set_xticks(np.arange(-30.0, 31.0, 10.0))
    ax.tick_params(axis="both", labelsize=9.5, colors="#111111", length=4, width=1.0)
    ax.grid(False)

    uncompressed_line, = ax.plot(
        x,
        uncompressed_visible,
        color="#8E2424",
        linewidth=2.0,
        label="Uncompressed",
        zorder=4,
    )
    compressed_line, = ax.plot(
        x,
        compressed,
        color="#133844",
        linewidth=2.2,
        label="Compressed",
        zorder=5,
    )
    ax.hlines(
        4.0,
        0.0,
        30.0,
        color="#8E2424",
        linestyle=(0, (4, 4)),
        linewidth=1.5,
        zorder=3,
    )
    asymptote_handle = Line2D(
        [],
        [],
        color="#8E2424",
        linestyle=(0, (4, 4)),
        linewidth=1.5,
        label="Compressed Asymptotes (y=0, y=4)",
    )
    ax.text(
        15.0,
        4.16,
        "Horizontal asymptote: y = 4",
        ha="center",
        va="bottom",
        fontsize=9.5,
        color="#8E2424",
    )

    add_card(
        0.015,
        0.618,
        0.245,
        0.195,
        "As $x \\rightarrow -\\infty$\n"
        "$\\Phi(1.8x) \\rightarrow 0$\n"
        "$F(x) \\rightarrow 0^-$\n"
        "(approaches 0 from below)",
        fontsize=9.3,
        ha="left",
    )
    legend = ax.legend(
        handles=[uncompressed_line, compressed_line, asymptote_handle],
        loc="upper left",
        bbox_to_anchor=(-0.022, 0.470),
        frameon=True,
        facecolor="#F4F6F6",
        edgecolor="#2C3E50",
        fontsize=9.1,
        handlelength=1.8,
        borderpad=0.45,
        labelspacing=0.30,
    )
    legend.get_frame().set_linewidth(1.0)

    add_card(
        0.715,
        0.490,
        0.265,
        0.165,
        "As $x \\rightarrow +\\infty$,\n"
        "$\\Phi(1.8x) \\rightarrow 1$,\n"
        "$F(x) \\rightarrow 4$\n"
        "(approaches 4 from below)",
        fontsize=9.3,
        ha="left",
    )

    ax.scatter([0.0], [0.0], color="#111111", s=18, zorder=7)
    ax.text(
        0.5,
        0.10,
        "$(0,0), F(0)=0$",
        ha="left",
        va="center",
        fontsize=9.2,
        color="#111111",
    )
    ax.annotate(
        "",
        xy=(0.12, -0.82),
        xytext=(0.04, -0.08),
        arrowprops=dict(
            arrowstyle="-",
            connectionstyle="arc3,rad=-0.25",
            color="#222222",
            lw=1.0,
        ),
    )
    ax.text(0.16, -0.68, "slope", ha="left", va="center", fontsize=9.0)
    ax.scatter([x_min], [f_min], color="#1E8449", edgecolor="#111111", s=24, zorder=8)
    ax.annotate(
        "",
        xy=(x_min, f_min),
        xytext=(-6.0, -1.75),
        annotation_clip=False,
        arrowprops=dict(arrowstyle="-", color="#1E8449", lw=1.6),
        zorder=8,
    )

    add_card(
        0.022,
        0.105,
        0.220,
        0.132,
        "KEY POINTS\n$\\lim_{x \\to -\\infty} F(x) = 0^-$",
        fontsize=9.5,
    )
    canvas.text(
        0.320,
        0.280,
        f"$\\mathrm{{d}}F/\\mathrm{{d}}x = 0$\n"
        f"$x_{{\\min}} = {x_min:.5f}$\n"
        f"$F(x_{{\\min}}) = {f_min:.5f}$",
        ha="left",
        va="center",
        fontsize=9.5,
        color="#111111",
        linespacing=1.25,
    )
    add_card(
        0.510,
        0.105,
        0.250,
        0.132,
        "ASYMPTOTIC BEHAVIOUR\n"
        "$x \\rightarrow -\\infty; F(x) \\rightarrow 0^-$\n"
        "Horizontal asymptote: $y = 0$",
        fontsize=9.0,
    )
    add_card(
        0.778,
        0.105,
        0.198,
        0.132,
        f"PROPERTIES\nRange: $[{f_min:.4f}, 4)$",
        fontsize=9.2,
    )
    add_card(
        0.145,
        0.018,
        0.700,
        0.062,
        "A SMOOTH TRANSITION FROM $0^-$ TO 4, WITH HORIZONTAL SATURATION",
        fontsize=10.0,
        fontweight="bold",
    )

    fig.savefig(save_path, dpi=300, facecolor="white")
    print(f"Saved normal-CDF EAF analysis plot to: {save_path}")
    print(f"Minimum: x_min = {x_min:.5f}, F(x_min) = {f_min:.5f}")

    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    plot_eaf_family_vs_baselines(
        save_path="figure1_eaf_family_vs_baselines.png",
        show=True,
    )
    plot_normal_cdf_modulated_scaled_analysis(
        save_path="normal_cdf_modulated_scaled_analysis.png",
        show=True,
    )