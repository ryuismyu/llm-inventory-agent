# Do LLM agents forget orders in transit?

Small LLM agents are bad at inventory ordering, and not for the reason we expected. We graded 27,000 ordering decisions by Qwen2.5 3B and 7B against the optimal policy. Plain agents cost 6 to 27x optimal, even when orders arrive instantly, because they ignore their stock entirely. Handing them the target stock level from an operations research (OR) formula brings both models within 30% of optimal, but then they just copy the formula.

**Bottom line:** let a proven ordering rule set the quantity. The LLM is better used to explain decisions and flag unusual demand.

Built with Tam Dang, December 2026.

![Cost vs optimal policy by lead time](figures/cost_vs_optimal.png)

## The question

People who manage inventory often forget orders they've already placed but haven't received yet (the "supply line"), so they over-order. If LLM agents made the same mistake, we'd expect two things:

1. They do fine when orders arrive instantly and get worse as deliveries take longer.
2. They react to stock on the shelf but not to stock on the truck.

Neither showed up. The agents were already far off with instant delivery, and they didn't react to stock on the shelf or the truck.

## The setup

- One product, one order per period, 50 periods per run, 10 demand sequences per setting
- Orders of 0 to 40 units. Demand averages 10 a period (in a second setting it jumps to 15 at period 25)
- Orders arrive after 0, 2 or 4 periods. Unmet demand is backlogged
- Cost is $1 per unit held and $9 per unit short, per period

The optimal policy for this problem is known (order up to a target level minus inventory position), so every single decision can be graded, not just the final cost.

Four agents, each given a bit more help:

| Agent | What it sees each period |
|---|---|
| Plain | Stock, orders on the truck, recent demand |
| + Inventory position | Also the total: stock minus backlog plus truck |
| + OR target | Also the target level from the OR formula |
| + Reflection | The plain agent, writing itself lessons after each 50-period run |

They're compared against the optimal policy, Q-learning, the OR calculator on its own, and a rule that ignores the truck.

## Results

Cost divided by optimal cost, stationary demand:

| Agent | 3B, L=0 | 3B, L=2 | 3B, L=4 | 7B, L=0 | 7B, L=2 | 7B, L=4 |
|---|---|---|---|---|---|---|
| Plain | 9.9x | 14.3x | 15.3x | 27.3x | 6.3x | 7.4x |
| + Inventory position | 10.9x | 23.7x | 12.4x | 21.8x | 7.1x | 4.2x |
| + OR target | 1.14x | 1.18x | 1.29x | 1.09x | 1.19x | 1.28x |

For reference, the calculator alone scores 1.05x, 1.16x and 1.25x, and Q-learning stays within 3% of optimal.

Reflection, comparing an agent's first and third run: the 3B goes from 11.0x to 14.9x optimal (no significant change), and the 7B improves from 9.7x to 6.0x (p < 0.001), still far from the OR target agent.

What we learned:

1. **It's not a truck problem.** The plain agents order 11 to 20 units a period whatever they hold, even with instant delivery.
2. **They need the target, not the total.** Giving them the inventory position barely helps. The OR target fixes the cost, but the agent then costs about the same as the calculator alone.
3. **Size only helps with learning.** Only the 7B gets better with reflection.

## Repo layout

```
src/
  invsim.py          Simulator, optimal policy and the non-LLM baselines (Q-learning, calculator, truck-blind rule)
  llm_agent.py       The four LLM agents, prompts, and model backends (Hugging Face, OpenAI-compatible, mock)
  summarize.py       Turns the decision logs into results/summary.csv
  make_figures.py    Draws figures/cost_vs_optimal.png
notebooks/
  run_agents_colab.ipynb   Runs the agents on a free Colab GPU
results/
  decisions/         One row per decision: state, order, cost and the model's full reply (27,000 decisions)
  run_printouts/     Printed summaries from each Colab run
  summary.csv        Cost and cost vs optimal for every model, agent, setting and lead time
figures/
```

## How to run it

Rebuild the summary table and chart from the saved decision logs (no GPU needed):

```bash
pip install numpy pandas scipy matplotlib
cd src
python summarize.py
python make_figures.py
```

Rerun the agents: open `notebooks/run_agents_colab.ipynb` in Google Colab with a T4 GPU, pick 3B or 7B, and run all cells. To try the pipeline without a GPU, use the mock backend:

```python
import llm_agent as la
la.run_all(la.make_backend("mock"), n_seeds=1, out_dir="runs/mock")
```

## Limits

- Only small open models (Qwen2.5 3B, and 7B in 4-bit). Larger models are the next test
- One product with synthetic demand, and 10 demand sequences per setting, so some comparisons aren't significant
- Agents reason in up to three sentences before ordering
