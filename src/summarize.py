"""Summarize the decision logs in results/decisions/ into one table.

For each model, agent and (demand setting, lead time) cell it reports the average cost per
period, the optimal policy's cost on the same demand sequences, and their ratio.

    python src/summarize.py            # writes results/summary.csv and prints the stationary table
"""
import glob
import os

import numpy as np
import pandas as pd

import invsim as sim

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGENT_NAMES = {"llm_plain": "plain", "llm_ip": "+ inventory position",
               "llm_tool": "+ OR target", "llm_reflect": "+ reflection"}


def optimal_cost(L, setting, seed):
    recs = sim.run_episode(sim.policy_oracle, L, setting, seed)
    return float(np.mean([r["cost"] for r in recs]))


def summarize(path):
    d = pd.read_csv(path)
    d = d[d.t >= 0]
    model = "7B" if "7B" in d.model.iloc[0] else "3B"
    rows = []
    for (setting, L, rnd), g in d.groupby(["setting", "L", "round"]):
        per_seed = g.groupby("seed").cost.mean()
        opt = np.mean([optimal_cost(int(L), setting, int(s)) for s in per_seed.index])
        rows.append(dict(model=model, agent=AGENT_NAMES[d.method.iloc[0]], setting=setting, L=int(L),
                         round=int(rnd), episodes=len(per_seed), cost=per_seed.mean(), optimal_cost=opt,
                         cost_vs_optimal=per_seed.mean() / opt))
    return rows


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "decisions", "*.csv"))):
        rows += summarize(p)
    out = pd.DataFrame(rows).round(3)
    out.to_csv(os.path.join(ROOT, "results", "summary.csv"), index=False)
    first = out[(out.setting == "stationary") & (out["round"] == 1)]
    print(first.pivot_table(index=["agent", "model"], columns="L", values="cost_vs_optimal").round(2))


if __name__ == "__main__":
    main()
