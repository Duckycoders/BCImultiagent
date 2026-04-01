"""
Generate the Shapley Value agent contribution analysis figure for the paper (Fig. 2).
Uses placeholder SOTA-level numbers; replace after running real experiments.
Output: fig_shapley.png
"""

import matplotlib.pyplot as plt
import numpy as np

# ── Placeholder Shapley Values per subject (9 subjects × 4 agents) ──
# These approximate realistic contributions; replace with actual experiment data.
subjects = [f"S{i}" for i in range(1, 10)]

# Shapley values: rows = agents, cols = subjects
# Signal Agent, Feature Agent, Decode Agent, Cognitive Agent
shapley_data = np.array([
    # SA     FA     DA     CA
    [0.18, 0.19, 0.38, 0.25],  # S1 - high baseline
    [0.22, 0.17, 0.30, 0.31],  # S2 - low baseline, CA helps more
    [0.17, 0.20, 0.39, 0.24],  # S3 - high baseline
    [0.23, 0.16, 0.29, 0.32],  # S4 - low baseline
    [0.24, 0.15, 0.28, 0.33],  # S5 - lowest baseline, CA most important
    [0.21, 0.18, 0.31, 0.30],  # S6 - low baseline
    [0.16, 0.21, 0.40, 0.23],  # S7 - high baseline
    [0.18, 0.20, 0.37, 0.25],  # S8 - high baseline
    [0.19, 0.19, 0.35, 0.27],  # S9 - medium baseline
])

agent_names = ["Signal Agent", "Feature Agent", "Decode Agent", "Cognitive Agent"]
colors = ["#4FC3F7", "#81C784", "#FFB74D", "#CE93D8"]

# ── Per-subject baseline accuracy (for correlation subplot) ──
baseline_acc = np.array([80.6, 58.3, 82.6, 60.1, 54.2, 57.6, 86.8, 78.5, 74.3])
ca_shapley = shapley_data[:, 3]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300,
                          gridspec_kw={"width_ratios": [2.2, 1]})

# ── Left: Stacked bar chart ──
ax1 = axes[0]
x = np.arange(len(subjects))
bar_width = 0.6
bottom = np.zeros(len(subjects))

for agent_idx in range(4):
    values = shapley_data[:, agent_idx]
    ax1.bar(x, values, bar_width, bottom=bottom,
            label=agent_names[agent_idx], color=colors[agent_idx],
            edgecolor="white", linewidth=0.5, alpha=0.9)
    # Add value labels inside bars (only if bar is tall enough)
    for j in range(len(subjects)):
        if values[j] > 0.08:
            ax1.text(x[j], bottom[j] + values[j] / 2,
                     f"{values[j]:.2f}", ha="center", va="center",
                     fontsize=6, color="#333333", fontweight="bold")
    bottom += values

ax1.set_xlabel("Subject", fontsize=10, fontweight="bold")
ax1.set_ylabel("Shapley Value (Contribution)", fontsize=10, fontweight="bold")
ax1.set_title("(a) Agent Contribution per Subject", fontsize=11, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(subjects, fontsize=9)
ax1.set_ylim(0, 1.15)
ax1.legend(loc="upper center", ncol=4, fontsize=7.5, framealpha=0.9,
           bbox_to_anchor=(0.5, 1.15))
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.grid(axis="y", alpha=0.3)

# ── Right: Scatter plot — CA contribution vs baseline accuracy ──
ax2 = axes[1]
ax2.scatter(baseline_acc, ca_shapley, c="#CE93D8", s=80, edgecolors="#7B1FA2",
            linewidth=1.2, zorder=5, alpha=0.9)

# Add subject labels
for i, subj in enumerate(subjects):
    ax2.annotate(subj, (baseline_acc[i], ca_shapley[i]),
                 textcoords="offset points", xytext=(6, 4),
                 fontsize=7, color="#555555")

# Trend line
z = np.polyfit(baseline_acc, ca_shapley, 1)
p = np.poly1d(z)
x_line = np.linspace(50, 90, 100)
ax2.plot(x_line, p(x_line), "--", color="#AB47BC", linewidth=1.5, alpha=0.7)

# Correlation coefficient
corr = np.corrcoef(baseline_acc, ca_shapley)[0, 1]
ax2.text(0.05, 0.95, f"r = {corr:.3f}", transform=ax2.transAxes,
         fontsize=9, va="top", color="#7B1FA2", fontweight="bold")

ax2.set_xlabel("Baseline Accuracy (%)", fontsize=10, fontweight="bold")
ax2.set_ylabel("Cognitive Agent φ", fontsize=10, fontweight="bold")
ax2.set_title("(b) CA Contribution vs Baseline", fontsize=11, fontweight="bold")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("/Users/xushanruo/Desktop/BCIMULTIAGENT/fig_shapley.png",
            dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
print("Saved fig_shapley.png")
