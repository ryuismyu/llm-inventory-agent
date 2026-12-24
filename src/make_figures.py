"""Draw figures/cost_vs_optimal.png from results/summary.csv (run summarize.py first)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = ["plain", "+ inventory position", "+ reflection", "+ OR target"]
COLORS = {"plain": "#c0392b", "+ inventory position": "#e67e22",
          "+ reflection": "#8e44ad", "+ OR target": "#2471a3"}

s = pd.read_csv(os.path.join(ROOT, "results", "summary.csv"))
s = s[(s.setting == "stationary") & (s["round"] == 1)]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, model in zip(axes, ["3B", "7B"]):
    for agent in ORDER:
        d = s[(s.model == model) & (s.agent == agent)].sort_values("L")
        ax.plot(d.L, d.cost_vs_optimal, marker="o", lw=2, color=COLORS[agent], label=agent)
    ax.axhline(1, color="#555", lw=1, ls="--")
    ax.text(4.1, 1, "optimal", va="center", fontsize=9, color="#555")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20])
    ax.set_yticklabels(["1x", "2x", "5x", "10x", "20x"])
    ax.set_xticks([0, 2, 4])
    ax.set_xlabel("Lead time (periods until an order arrives)")
    ax.set_title(f"Qwen2.5 {model}", loc="left", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#eee")
axes[0].set_ylabel("Cost vs optimal policy")
axes[1].legend(frameon=False, fontsize=9, loc="upper right")
fig.suptitle("Only the OR target brings the agents close to optimal", x=0.06, ha="left", fontsize=13)
fig.text(0.06, 0.005, "Stationary demand, 10 demand sequences per point, first round for reflection.",
         fontsize=8, color="#666")
fig.tight_layout(rect=(0, 0.03, 1, 1))
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "figures", "cost_vs_optimal.png"), dpi=160)
print("saved figures/cost_vs_optimal.png")
