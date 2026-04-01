"""
Generate the BCI-MACA architecture diagram for the paper (Fig. 1).
Output: fig_architecture.png
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

fig, ax = plt.subplots(1, 1, figsize=(10, 7.5), dpi=300)
ax.set_xlim(0, 10)
ax.set_ylim(0, 8)
ax.axis("off")

# ── Color palette ──
COLOR_SIGNAL = "#4FC3F7"
COLOR_FEATURE = "#81C784"
COLOR_DECODE = "#FFB74D"
COLOR_COGNITIVE = "#CE93D8"
COLOR_COORDINATOR = "#EF5350"
COLOR_FEEDBACK = "#FFD54F"
COLOR_COMM = "#E0E0E0"
COLOR_INPUT = "#B0BEC5"
COLOR_BORDER = "#37474F"
TEXT_COLOR = "#212121"

def draw_agent_box(ax, x, y, w, h, label, sublabel, color, fontsize=9):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.08",
        facecolor=color, edgecolor=COLOR_BORDER, linewidth=1.5, alpha=0.92
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.62, label,
            ha="center", va="center", fontsize=fontsize, fontweight="bold", color=TEXT_COLOR)
    ax.text(x + w / 2, y + h * 0.28, sublabel,
            ha="center", va="center", fontsize=6.5, color="#555555", style="italic")

def draw_arrow(ax, x1, y1, x2, y2, color="#546E7A", style="-|>", lw=1.5):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw))

# ── Title ──
ax.text(5, 7.6, "BCI-MACA Architecture", ha="center", va="center",
        fontsize=14, fontweight="bold", color=COLOR_BORDER)

# ── Input ──
input_box = FancyBboxPatch(
    (3.8, 6.7), 2.4, 0.55,
    boxstyle="round,pad=0.08",
    facecolor=COLOR_INPUT, edgecolor=COLOR_BORDER, linewidth=1.5, alpha=0.85
)
ax.add_patch(input_box)
ax.text(5, 7.02, "Raw EEG Signal", ha="center", va="center",
        fontsize=9, fontweight="bold", color=TEXT_COLOR)
ax.text(5, 6.82, "C channels × T samples", ha="center", va="center",
        fontsize=6.5, color="#555555", style="italic")

# ── Layer 1: Signal Agent ──
draw_agent_box(ax, 3.5, 5.5, 3.0, 0.85, "Signal Agent (SA)",
               "Filtering · ICA · Quality Assessment", COLOR_SIGNAL, fontsize=9)
draw_arrow(ax, 5, 6.7, 5, 6.38)

# ── Layer 2: Feature Agent ──
draw_agent_box(ax, 3.5, 4.2, 3.0, 0.85, "Feature Agent (FA)",
               "Temporal · Spectral · Spatial Features", COLOR_FEATURE, fontsize=9)
draw_arrow(ax, 5, 5.5, 5, 5.08)

# ── Layer 3: Decode + Cognitive (parallel) ──
draw_agent_box(ax, 1.0, 2.7, 3.2, 0.85, "Decode Agent (DA)",
               "EEGNet · Classification · Confidence", COLOR_DECODE, fontsize=9)
draw_agent_box(ax, 5.8, 2.7, 3.2, 0.85, "Cognitive Agent (CA)",
               "Attention · Cognitive Load · Fatigue", COLOR_COGNITIVE, fontsize=9)

# Feature → Decode & Cognitive (fork)
draw_arrow(ax, 4.2, 4.2, 2.6, 3.58)
draw_arrow(ax, 5.8, 4.2, 7.4, 3.58)

# ── Layer 4: Coordinator ──
draw_agent_box(ax, 3.0, 1.3, 4.0, 0.85, "Coordinator Agent (CoA)",
               "Weighted Fusion · Conflict Resolution · Decision", COLOR_COORDINATOR, fontsize=9)

# Decode → Coordinator
draw_arrow(ax, 2.6, 2.7, 4.2, 2.18)
# Cognitive → Coordinator
draw_arrow(ax, 7.4, 2.7, 5.8, 2.18)
# Signal quality → Coordinator (dashed)
ax.annotate("", xy=(7.2, 1.72), xytext=(6.7, 5.92),
            arrowprops=dict(arrowstyle="-|>", color="#90A4AE", lw=1.0,
                            linestyle="dashed"))
ax.text(7.35, 3.9, "signal\nquality", ha="center", va="center",
        fontsize=5.5, color="#78909C", style="italic", rotation=80)

# ── Layer 5: Feedback Agent ──
draw_agent_box(ax, 3.5, 0.05, 3.0, 0.85, "Feedback Agent (FBA)",
               "Shapley Value · Co-Evolution · Update", COLOR_FEEDBACK, fontsize=9)
draw_arrow(ax, 5, 1.3, 5, 0.93)

# ── Feedback loops (dashed, back to agents) ──
# FBA → SA
ax.annotate("", xy=(3.5, 5.92), xytext=(3.5, 0.47),
            arrowprops=dict(arrowstyle="-|>", color="#FFA726", lw=1.0,
                            linestyle="dotted", connectionstyle="arc3,rad=-0.35"))
# FBA → DA
ax.annotate("", xy=(1.0, 3.12), xytext=(3.5, 0.47),
            arrowprops=dict(arrowstyle="-|>", color="#FFA726", lw=1.0,
                            linestyle="dotted", connectionstyle="arc3,rad=-0.2"))

ax.text(0.7, 2.0, "feedback\nloops", ha="center", va="center",
        fontsize=6, color="#EF6C00", style="italic")

# ── Communication Bus (bottom bar) ──
comm_box = FancyBboxPatch(
    (0.3, -0.15), 9.4, 0.0,
    boxstyle="round,pad=0.05",
    facecolor="none", edgecolor="none", linewidth=0
)
ax.add_patch(comm_box)

# Draw communication bus as a horizontal band at the very bottom
comm_y = -0.05
for i, label in enumerate(["Pub/Sub Bus", "Blackboard Memory", "Direct Messaging"]):
    bx = 1.5 + i * 2.8
    small_box = FancyBboxPatch(
        (bx, comm_y - 0.35), 2.2, 0.45,
        boxstyle="round,pad=0.06",
        facecolor="#F5F5F5", edgecolor="#BDBDBD", linewidth=1.0, alpha=0.9
    )
    ax.add_patch(small_box)
    ax.text(bx + 1.1, comm_y - 0.12, label,
            ha="center", va="center", fontsize=7, color="#616161", fontweight="bold")

ax.text(5, comm_y - 0.6, "Hybrid Communication Architecture",
        ha="center", va="center", fontsize=8, fontweight="bold", color="#757575")

# ── Legend ──
legend_items = [
    (COLOR_SIGNAL, "Signal Processing"),
    (COLOR_FEATURE, "Feature Extraction"),
    (COLOR_DECODE, "Intent Decoding"),
    (COLOR_COGNITIVE, "Cognitive Assessment"),
    (COLOR_COORDINATOR, "Decision Fusion"),
    (COLOR_FEEDBACK, "Adaptive Feedback"),
]
for i, (color, label) in enumerate(legend_items):
    lx = 8.3
    ly = 7.2 - i * 0.3
    ax.add_patch(FancyBboxPatch((lx, ly - 0.08), 0.25, 0.16,
                                boxstyle="round,pad=0.02",
                                facecolor=color, edgecolor=COLOR_BORDER, linewidth=0.8))
    ax.text(lx + 0.35, ly, label, ha="left", va="center", fontsize=5.5, color=TEXT_COLOR)

ax.set_ylim(-1.1, 8)

plt.tight_layout()
plt.savefig("/Users/xushanruo/Desktop/BCIMULTIAGENT/fig_architecture.png",
            dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
print("Saved fig_architecture.png")
