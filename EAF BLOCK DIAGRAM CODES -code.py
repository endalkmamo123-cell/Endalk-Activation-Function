import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


# ==============================================================================
# 1. MATHEMATICAL FUNCTION & STEP-BY-STEP COMPUTATIONAL GRAPH
# ==============================================================================
def gaussian_cdf(z: float | np.ndarray) -> float | np.ndarray:
    r"""Standard Normal Cumulative Distribution Function \Phi(z)."""
    if isinstance(z, np.ndarray):
        from scipy.special import erf
        return 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def evaluate_gated_algebraic_compression(x: float = 2.0) -> dict[str, float]:
    r"""
    Evaluates every intermediate signal along both branches of:
        F(x) = (x * \Phi(1.8x)) / \sqrt{1 + 0.0625x^2}
    """
    # Numerator Path (Gating Branch)
    linear_gain = 1.8 * x
    gating_value = float(gaussian_cdf(linear_gain))
    numerator_term = x * gating_value

    # Denominator Path (Algebraic Compression Branch)
    x_squared = x ** 2
    scaled_sq = 0.0625 * x_squared
    added_one = 1.0 + scaled_sq
    denominator_term = math.sqrt(added_one)

    # Final Division Unit
    output_fx = numerator_term / denominator_term

    return {
        "x": x,
        "1.8x": linear_gain,
        "Phi(1.8x)": gating_value,
        "numerator": numerator_term,
        "x^2": x_squared,
        "0.0625x^2": scaled_sq,
        "1+0.0625x^2": added_one,
        "denominator": denominator_term,
        "F(x)": output_fx,
    }


# ==============================================================================
# 2. COMPLETE HIGH-RESOLUTION BLOCK DIAGRAM RENDERER
# ==============================================================================
def draw_block(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str = "#4D5656",
    lw: float = 1.3,
    rounding: float = 0.008,
    zorder: int = 3,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#1C2833",
    lw: float = 1.5,
    zorder: int = 4,
):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.55,head_width=0.35",
            color=color,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=zorder,
    )


def draw_curly_brace(ax, x_left: float, x_right: float, y_top: float, depth: float = 0.022, lw: float = 1.4):
    """Draws a smooth horizontal downward-pointing curly brace under the denominator path."""
    mid = 0.5 * (x_left + x_right)
    y_mid = y_top - depth
    t1 = np.linspace(0, 1, 80)
    # Left half of brace
    xl = x_left + (mid - x_left) * t1
    yl = y_top - depth * (0.5 - 0.5 * np.cos(np.pi * t1))
    # Right half of brace
    xr = mid + (x_right - mid) * t1
    yr = y_mid + depth * (0.5 - 0.5 * np.cos(np.pi * t1))
    ax.plot(xl, yl, color="#1C2833", lw=lw, zorder=4)
    ax.plot(xr, yr, color="#1C2833", lw=lw, zorder=4)


def plot_gated_algebraic_compression_diagram(
    save_path: str = "gated_linear_unit_algebraic_compression_diagram.png",
    show: bool = True,
):
    # Verify exact numerical walkthrough for x = 2
    vals = evaluate_gated_algebraic_compression(x=2.0)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    })

    fig, ax = plt.subplots(figsize=(16.5, 9.5), dpi=300, facecolor="white")
    ax.set_facecolor("white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ==========================================================================
    # HEADER: TITLE & MASTER EQUATION
    # ==========================================================================
    ax.text(
        0.50,
        0.955,
        "$F(\\mathbf{x})$: GATED LINEAR UNIT WITH ALGEBRAIC COMPRESSION (BLOCK DIAGRAM)",
        ha="center",
        va="center",
        fontsize=15.0,
        fontweight="bold",
        color="#111111",
    )
    ax.text(
        0.50,
        0.875,
        "$F(x) = \\frac{x \\cdot \\Phi(1.8x)}{\\sqrt{1 + 0.0625x^2}}$",
        ha="center",
        va="center",
        fontsize=19.0,
        fontweight="bold",
        color="#111111",
    )

    # ==========================================================================
    # INPUT NODE & SIGNAL SPLITTER
    # ==========================================================================
    ax.text(0.045, 0.455, "Input: $x$", ha="center", va="center", fontsize=12.0, fontweight="bold", color="#111111")
    ax.plot([0.082, 0.095], [0.455, 0.455], color="#1C2833", lw=1.6, zorder=4)
    # Vertical bus splitting input x to upper (numerator) and lower (denominator) paths
    ax.plot([0.095, 0.095], [0.225, 0.760], color="#1C2833", lw=1.6, zorder=4)

    # ==========================================================================
    # UPPER BRANCH: NUMERATOR (GATING PATH)
    # ==========================================================================
    y_top_center = 0.655
    box_h_top = 0.145
    y_top_bot = y_top_center - box_h_top / 2.0

    # Input arrow -> Block 1 (Linear Gain)
    draw_arrow(ax, (0.095, y_top_center), (0.142, y_top_center))
    ax.text(0.118, y_top_center + 0.022, "$x$", ha="center", va="center", fontsize=11.0, fontweight="bold")

    # Block 1: Linear Gain
    ax.text(0.188, y_top_bot + box_h_top + 0.025, "Linear Gain", ha="center", va="center", fontsize=11.5, fontweight="bold")
    draw_block(ax, 0.142, y_top_bot, 0.092, box_h_top, facecolor="#D6E4F5", edgecolor="#5D6D7E")
    ax.text(0.188, y_top_center, "Multiply by\n1.8", ha="center", va="center", fontsize=11.0, color="#111111")

    # Arrow: Linear Gain -> Normal CDF
    draw_arrow(ax, (0.234, y_top_center), (0.312, y_top_center))
    ax.text(0.273, y_top_center + 0.025, "$1.8x$", ha="center", va="center", fontsize=11.0, fontweight="bold")

    # Block 2: Normal CDF
    ax.text(0.365, y_top_bot + box_h_top + 0.025, "Normal CDF", ha="center", va="center", fontsize=11.5, fontweight="bold")
    draw_block(ax, 0.312, y_top_bot, 0.106, box_h_top, facecolor="#D5E8D4", edgecolor="#5D6D7E")
    ax.text(0.365, y_top_center + 0.025, "Standard\nNormal CDF", ha="center", va="center", fontsize=10.5, color="#111111")
    ax.text(0.365, y_top_center - 0.032, "$\\Phi(\\cdot)$", ha="center", va="center", fontsize=16.5, fontweight="bold", color="#111111")

    # Arrow: Normal CDF -> Element-wise Multiplier
    draw_arrow(ax, (0.418, y_top_center), (0.535, y_top_center))
    ax.text(0.476, y_top_center + 0.026, "$\\Phi(1.8x)$", ha="center", va="center", fontsize=11.5, fontweight="bold")
    ax.text(0.476, y_top_center - 0.028, "(gating value)", ha="center", va="center", fontsize=10.0, color="#222222")

    # Route a copy of the input around the CDF to the multiplier.
    ax.plot([0.095, 0.500], [0.760, 0.760], color="#1C2833", lw=1.6, zorder=4)
    ax.plot([0.500, 0.500], [0.760, y_top_center + 0.042], color="#1C2833", lw=1.6, zorder=4)
    draw_arrow(ax, (0.500, y_top_center + 0.042), (0.535, y_top_center + 0.042))
    ax.text(0.518, y_top_center + 0.062, "$x$", ha="center", va="center", fontsize=11.0, fontweight="bold")

    # Block 3: Element-wise Multiplier
    ax.text(
        0.583,
        y_top_bot + box_h_top + 0.038,
        "Element-wise\nMultiplier",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        linespacing=1.15,
    )
    draw_block(ax, 0.535, y_top_bot, 0.096, box_h_top, facecolor="#D5E8D4", edgecolor="#5D6D7E")
    ax.text(0.583, y_top_center + 0.046, "Multiply", ha="center", va="center", fontsize=10.2, color="#111111")
    ax.text(0.583, y_top_center - 0.002, "$\\Pi$", ha="center", va="center", fontsize=22.0, fontweight="bold", color="#111111")
    ax.text(0.583, y_top_center - 0.052, "by x", ha="center", va="center", fontsize=10.2, color="#111111")

    # Arrow: Element-wise Multiplier -> Division Unit (Numerator Term)
    draw_arrow(ax, (0.631, y_top_center), (0.768, y_top_center))
    ax.text(0.700, y_top_center + 0.026, "$x \\cdot \\Phi(1.8x)$", ha="center", va="center", fontsize=11.5, fontweight="bold")
    ax.text(0.700, y_top_center - 0.028, "(Numerator term)", ha="center", va="center", fontsize=10.0, color="#222222")

    # ==========================================================================
    # LOWER BRANCH: DENOMINATOR (ALGEBRAIC COMPRESSION PATH)
    # ==========================================================================
    y_bot_center = 0.225
    box_h_bot = 0.145
    y_bot_bot = y_bot_center - box_h_bot / 2.0

    # Input arrow -> Block 1 (Squaring Operator)
    draw_arrow(ax, (0.095, y_bot_center), (0.142, y_bot_center))
    ax.text(0.118, y_bot_center + 0.022, "$x$", ha="center", va="center", fontsize=11.0, fontweight="bold")

    # Block 1: Squaring Operator
    ax.text(
        0.188,
        y_bot_bot + box_h_bot + 0.036,
        "Squaring\nOperator",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        linespacing=1.15,
    )
    draw_block(ax, 0.142, y_bot_bot, 0.092, box_h_bot, facecolor="#D6E4F5", edgecolor="#5D6D7E")
    ax.text(0.188, y_bot_center, "$x^2$", ha="center", va="center", fontsize=18.5, fontweight="bold", color="#111111")
    ax.text(0.188, y_bot_bot - 0.026, "Square x", ha="center", va="center", fontsize=10.5, color="#111111")

    # Arrow: Squaring Operator -> Scalar Multiplication
    draw_arrow(ax, (0.234, y_bot_center), (0.296, y_bot_center))
    ax.text(0.265, y_bot_center + 0.026, "$x^2$", ha="center", va="center", fontsize=11.0, fontweight="bold")

    # Block 2: Scalar Multiplication
    ax.text(
        0.344,
        y_bot_bot + box_h_bot + 0.036,
        "Scalar\nMultiplication",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        linespacing=1.15,
    )
    draw_block(ax, 0.296, y_bot_bot, 0.096, box_h_bot, facecolor="#F9E7C2", edgecolor="#5D6D7E")
    ax.text(0.344, y_bot_center, "Multiply by\n0.0625", ha="center", va="center", fontsize=10.5, color="#111111")

    # Arrow: Scalar Multiplication -> Addition Unit
    draw_arrow(ax, (0.392, y_bot_center), (0.456, y_bot_center))
    ax.text(0.424, y_bot_center - 0.028, "$0.0625x^2$", ha="center", va="center", fontsize=10.8, fontweight="bold")

    # Block 3: Addition Unit
    ax.text(0.502, y_bot_bot + box_h_bot + 0.025, "Addition Unit", ha="center", va="center", fontsize=11.5, fontweight="bold")
    draw_block(ax, 0.456, y_bot_bot, 0.092, box_h_bot, facecolor="#F9E7C2", edgecolor="#5D6D7E")
    ax.text(0.502, y_bot_center, "Add 1", ha="center", va="center", fontsize=11.0, color="#111111")

    # Arrow: Addition Unit -> Square Root
    draw_arrow(ax, (0.548, y_bot_center), (0.618, y_bot_center))
    ax.text(0.583, y_bot_center + 0.024, "$1 +$", ha="center", va="center", fontsize=10.8, fontweight="bold")
    ax.text(0.583, y_bot_center - 0.026, "$0.0625x^2$", ha="center", va="center", fontsize=10.8, fontweight="bold")

    # Block 4: Square Root
    ax.text(0.664, y_bot_bot + box_h_bot + 0.025, "Square Root", ha="center", va="center", fontsize=11.5, fontweight="bold")
    draw_block(ax, 0.618, y_bot_bot, 0.092, box_h_bot, facecolor="#F9E7C2", edgecolor="#5D6D7E")
    ax.text(0.664, y_bot_center, "√", ha="center", va="center", fontsize=22.0, fontweight="bold", color="#111111")
    ax.text(0.664, y_bot_bot - 0.028, "$\\sqrt{1 + 0.0625x^2}$", ha="center", va="center", fontsize=11.2, fontweight="bold")

    # Routing line from Square Root output up & into Division Unit bottom input
    ax.plot([0.710, 0.735, 0.735], [y_bot_center, y_bot_center, 0.455], color="#1C2833", lw=1.6, zorder=4)
    draw_arrow(ax, (0.735, 0.455), (0.768, 0.455))
    ax.text(0.805, 0.455, "$\\sqrt{1 + 0.0625x^2}$", ha="center", va="center", fontsize=10.5, fontweight="bold", zorder=5)

    # Curly Brace under Denominator (Compression Path)
    draw_curly_brace(ax, x_left=0.142, x_right=0.710, y_top=0.092, depth=0.024)
    ax.text(
        0.426,
        0.042,
        "Denominator (Compression Path)",
        ha="center",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color="#111111",
    )

    # ==========================================================================
    # FINAL DIVISION UNIT & OUTPUT NODE
    # ==========================================================================
    div_x, div_y, div_w, div_h = 0.768, 0.422, 0.102, 0.275
    ax.text(
        div_x + div_w / 2.0,
        div_y + div_h + 0.052,
        "Division Unit\nDivide\nNumerator\nby Denominator",
        ha="center",
        va="center",
        fontsize=11.2,
        fontweight="bold",
        linespacing=1.18,
    )
    draw_block(ax, div_x, div_y, div_w, div_h, facecolor="#F4CCCC", edgecolor="#5D6D7E")
    ax.text(div_x + div_w / 2.0, 0.565, "$/$", ha="center", va="center", fontsize=26.0, fontweight="bold", color="#111111")

    # Final Output Arrow & Label
    draw_arrow(ax, (div_x + div_w, 0.560), (0.905, 0.560))
    ax.text(0.950, 0.560, "Output: $F(x)$", ha="center", va="center", fontsize=12.0, fontweight="bold", color="#111111")

    # ==========================================================================
    # WORKED NUMERICAL EXAMPLE CALLOUT BOX (BOTTOM RIGHT: x = 2)
    # ==========================================================================
    ex_x, ex_y, ex_w, ex_h = 0.762, 0.022, 0.228, 0.355
    draw_block(ax, ex_x, ex_y, ex_w, ex_h, facecolor="#F8F9F9", edgecolor="#4D5656", lw=1.2, rounding=0.006, zorder=3)

    example_text = (
        f"Example Input x = {int(vals['x'])}\n"
        f"Numerator Path:\n"
        f"x=2 → 1.8*2={vals['1.8x']:.1f} → Φ({vals['1.8x']:.1f})≈{vals['Phi(1.8x)']:.4f}\n"
        f"            → 2*{vals['Phi(1.8x)']:.4f}≈{vals['numerator']:.4f}\n"
        f"Denominator Path:\n"
        f"x=2 → 2²={int(vals['x^2'])} → 0.0625*4={vals['0.0625x^2']:.2f} →\n"
        f"1+0.25={vals['1+0.0625x^2']:.2f} → √{vals['1+0.0625x^2']:.2f}≈{vals['denominator']:.3f}\n"
        f"Final Output:\n"
        f"   F(2) = {vals['numerator']:.4f} / {vals['denominator']:.3f} ≈ {vals['F(x)']:.3f}"
    )

    ax.text(
        ex_x + 0.010,
        ex_y + ex_h - 0.016,
        example_text,
        ha="left",
        va="top",
        fontsize=9.2,
        fontweight="bold",
        color="#111111",
        linespacing=1.42,
        zorder=4,
    )

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(save_path, dpi=300, facecolor="white")
    print(f"Saved Gated Linear Unit with Algebraic Compression Block Diagram to: {save_path}")
    print(f"Numerical verification at x = {vals['x']}: F(2) = {vals['F(x)']:.6f} (Diagram: ~1.788)")

    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    plot_gated_algebraic_compression_diagram(
        save_path="gated_linear_unit_algebraic_compression_diagram.png",
        show=True,
    )