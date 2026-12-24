"""LLM inventory agent: four agents run on the same simulator and demand seeds.

  llm_plain   : sees stock, orders in transit and recent demand; reasons briefly, then orders
  llm_tool    : same, plus the output of an OR calculator (demand estimate, inventory
                position, order-up-to level) injected into the prompt each period
  llm_ip      : (v3) plain prompt plus one line stating the inventory position, no target
  llm_reflect : plain agent that plays 3 episodes in a row and, after each one, writes
                lessons for itself (Reflexion-style verbal feedback)

Backends: "hf" (local Hugging Face model, e.g. on a Colab GPU), "openai" (any
OpenAI-compatible API; key read from the environment), "mock" (rule-based stand-in for testing).
"""
import os, re, json, math, time
import numpy as np
import pandas as pd
from scipy.stats import poisson
import invsim as sim

# "v1" = Experiment 1 wording (kept for reproducibility); "v2" = fixed tool wording + diagnostic reflection feedback
PROMPT_VERSION = "v2"

SYSTEM_PROMPT = """You are the inventory manager for a single product. Each period you decide how many units to order from the supplier.
Rules:
- Holding cost: $1 per unit left in stock at the end of a period.
- Backorder cost: $9 per unit of customer demand you could not fill at the end of a period. Unfilled demand is owed (backlogged) and must be filled later from stock.
- Lead time: an order placed now arrives {lead_desc}.
- Orders must be whole numbers from 0 to 40.
Goal: minimize total cost over {T} periods."""


def lead_desc(L):
    if L == 0:
        return "immediately, before this period's demand (lead time 0)"
    return f"{L} periods later, at the start of that period before its demand (lead time {L})"


def format_state(obs, L, tool=False, lessons=None, ip_only=False):
    t = obs["t"]
    lines = [f"Period {t + 1} of {sim.T}."]
    lines.append(f"Units in stock: {obs['on_hand']}. Backlog (demand owed to customers): {obs['backlog']}.")
    if L > 0:
        parts = [f"{q} units arriving in period {t + 1 + k}" for k, q in enumerate(obs["pipeline"])]
        lines.append("Orders already placed but not yet arrived (in transit): " + "; ".join(parts) + ".")
    hist = obs["history"][-10:]
    lines.append("Demand in recent periods (oldest to newest): " + (", ".join(map(str, hist)) if hist else "no history yet") + ".")
    if ip_only:  # v3 mechanism probe: the state summary only, no demand estimate and no target
        lines.append(f"Your inventory position (stock - backlog + in transit): {obs['ip']} units.")
    if tool:
        est, ip, S = or_calculator(obs, L)
        if PROMPT_VERSION == "v1":
            lines.append(
                "OR calculator output: "
                f"estimated mean demand per period = {est:.1f}; "
                f"inventory position (stock - backlog + in transit) = {ip}; "
                f"recommended order-up-to level for inventory position (90% critical ratio, Poisson demand over {L + 1} periods) = {S}."
            )
        else:  # v2: no stray percentages, the target is named once and clearly
            lines.append(
                "OR calculator output:\n"
                f"  * Estimated demand per period: {est:.1f} units\n"
                f"  * Your inventory position (stock - backlog + in transit): {ip} units\n"
                f"  * TARGET inventory position: {S} units\n"
                "  (If your inventory position is below the target, ordering the difference brings you to the target. "
                "If it is at or above the target, the calculator suggests ordering 0.)"
            )
    if lessons:
        lines.append("Lessons you wrote after previous episodes:\n" + "\n".join(f"- {x}" for x in lessons))
    lines.append("Think briefly (at most 3 short sentences), then finish with one final line exactly in the form:\nORDER: <integer>")
    return "\n".join(lines)


def or_calculator(obs, L):
    hist = obs["history"][-10:]
    est = float(np.mean(hist)) if hist else sim.BASE_MEAN
    S = int(poisson.ppf(sim.CR, max(est, 0.1) * (L + 1)))
    return est, obs["ip"], S


ORDER_RE = re.compile(r"ORDER\s*[:=]\s*\**\s*(-?\d+)", re.I)


def parse_order(text):
    m = ORDER_RE.findall(text or "")
    if m:
        return int(np.clip(int(m[-1]), 0, sim.MAX_ORDER)), True
    nums = re.findall(r"-?\d+", text or "")
    if nums:
        return int(np.clip(int(nums[-1]), 0, sim.MAX_ORDER)), False
    return int(sim.BASE_MEAN), False


def _cost_driver(d):
    h, b = d.hold_cost.sum(), d.back_cost.sum()
    if h >= b:
        return (f"Diagnosis: {100 * h / max(h + b, 1):.0f}% of your cost came from HOLDING cost, "
                "meaning you kept more stock than needed.\n")
    return (f"Diagnosis: {100 * b / max(h + b, 1):.0f}% of your cost came from BACKORDER cost, "
            "meaning you often ran out of stock.\n")


def reflection_prompt(recs, L):
    d = pd.DataFrame(recs)
    return (
        f"You just finished a {sim.T}-period episode (lead time {L}).\n"
        f"Total cost: ${d.cost.sum():.0f} (holding ${d.hold_cost.sum():.0f}, backorder ${d.back_cost.sum():.0f}).\n"
        f"Average order: {d.order.mean():.1f} units; average demand: {d.demand.mean():.1f} units.\n"
        f"Average end-of-period stock level (negative = backlog): {d.level_after.mean():.1f}; "
        f"periods ending with a backlog: {(d.level_after < 0).sum()} of {len(d)}.\n"
        + (_cost_driver(d) if PROMPT_VERSION != "v1" else "")
        + "In at most 2 sentences, write concrete lessons for ordering better next episode. "
        "Reply with the lessons only."
    )


# ------------------------------------------------------------------ backends
class HFBackend:
    def __init__(self, model_id="Qwen/Qwen2.5-3B-Instruct", max_new_tokens=150, batch_size=32, load_in_4bit=False):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        kw = dict(torch_dtype=dtype, device_map="auto")
        if load_in_4bit:  # e.g. Qwen2.5-7B on a 16 GB T4
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                                           bnb_4bit_quant_type="nf4")
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        self.model.eval()
        self.max_new_tokens, self.batch_size = max_new_tokens, batch_size
        self.name = model_id + ("-4bit" if load_in_4bit else "")

    def generate(self, messages_list, obs_list=None, max_new_tokens=None):
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages_list]
        outs = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tok(texts[i:i + self.batch_size], return_tensors="pt", padding=True).to(self.model.device)
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens or self.max_new_tokens,
                                          do_sample=False, pad_token_id=self.tok.pad_token_id)
            outs += self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return outs


class OpenAIBackend:
    """Any OpenAI-compatible endpoint. Set OPENAI_API_KEY (and OPENAI_BASE_URL for non-OpenAI providers)."""
    def __init__(self, model_id="gpt-4o-mini", max_new_tokens=150):
        from openai import OpenAI
        self.client = OpenAI()
        self.model_id, self.max_new_tokens, self.name = model_id, max_new_tokens, model_id

    def generate(self, messages_list, obs_list=None, max_new_tokens=None):
        outs = []
        for m in messages_list:
            for attempt in range(5):
                try:
                    r = self.client.chat.completions.create(model=self.model_id, messages=m, temperature=0,
                                                            max_tokens=max_new_tokens or self.max_new_tokens)
                    outs.append(r.choices[0].message.content or "")
                    break
                except Exception as e:
                    time.sleep(2 ** attempt)
            else:
                outs.append("")
        return outs


class MockBackend:
    """Rule-based stand-in for testing the pipeline: behaves like a pipeline-blind manager."""
    name = "mock"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def generate(self, messages_list, obs_list=None, max_new_tokens=None):
        outs = []
        for m, obs in zip(messages_list, obs_list or [None] * len(messages_list)):
            if obs is None:
                outs.append("Order closer to average demand and watch the backlog.")
                continue
            q = max(0, int(14 * (obs["L"] + 1) ** 0.5) - obs["level"] + int(self.rng.integers(-2, 3)))
            outs.append(f"Stock is {obs['level']}. I will order to cover demand. ORDER: {q}")
        return outs


def make_backend(kind, model_id=None, **kw):
    if kind == "hf":
        return HFBackend(model_id or "Qwen/Qwen2.5-3B-Instruct", **kw)
    if kind == "openai":
        return OpenAIBackend(model_id or "gpt-4o-mini", **kw)
    if kind == "mock":
        return MockBackend()
    raise ValueError(kind)


# ------------------------------------------------------------------ runners
def _messages(L, user):
    return [{"role": "system", "content": SYSTEM_PROMPT.format(lead_desc=lead_desc(L), T=sim.T)},
            {"role": "user", "content": user}]


def run_lockstep(backend, jobs, variant, round_idx=1, lessons_by_job=None, log_every=10):
    """Run many episodes in parallel (one batched LLM call per period).
    jobs: list of (L, setting, seed). Returns (step rows, step records per job)."""
    envs = [sim.InventoryEnv(L, sim.sample_demand(setting, seed)) for L, setting, seed in jobs]
    recs = [[] for _ in jobs]
    rows = []
    tool = variant == "llm_tool"
    ip_only = variant == "llm_ip"
    for t in range(sim.T):
        obs_list = [e.observe() for e in envs]
        msgs = [_messages(L, format_state(o, L, tool=tool, ip_only=ip_only, lessons=(lessons_by_job or {}).get(j)))
                for j, ((L, _, _), o) in enumerate(zip(jobs, obs_list))]
        outs = backend.generate(msgs, obs_list)
        for j, (job, env, out) in enumerate(zip(jobs, envs, outs)):
            q, ok = parse_order(out)
            r = env.step(q)
            recs[j].append(r)
            L, setting, seed = job
            rows.append(dict(method=variant, L=L, setting=setting, seed=seed, round=round_idx, **r,
                             parsed_ok=ok, response=(out or "")[:400]))
        if log_every and (t + 1) % log_every == 0:
            print(f"  [{variant} round {round_idx}] period {t + 1}/{sim.T}", flush=True)
    return rows, recs


def run_all(backend, n_seeds=10, n_reflect_agents=5, n_rounds=3, lead_times=None, settings=None,
            variants=("llm_plain", "llm_tool", "llm_reflect"), out_dir="results", tag="", prompt_version="v2"):
    global PROMPT_VERSION
    PROMPT_VERSION = prompt_version
    os.makedirs(out_dir, exist_ok=True)
    lead_times = lead_times or sim.LEAD_TIMES
    settings = settings or sim.SETTINGS
    paths = []
    for variant in variants:
        path = os.path.join(out_dir, f"{variant}{tag}.csv")
        if os.path.exists(path):
            print(f"{path} exists, skipping (delete it to rerun)")
            paths.append(path)
            continue
        t0 = time.time()
        rows = []
        if variant in ("llm_plain", "llm_tool", "llm_ip"):
            jobs = [(L, s, seed) for L in lead_times for s in settings for seed in range(n_seeds)]
            rows, _ = run_lockstep(backend, jobs, variant)
        else:  # reflection: K agents per (L, setting); round r uses seed k + 100*(r-1)
            base = [(L, s, k) for L in lead_times for s in settings for k in range(n_reflect_agents)]
            lessons = {j: [] for j in range(len(base))}
            for r in range(1, n_rounds + 1):
                jobs = [(L, s, k + 100 * (r - 1)) for (L, s, k) in base]
                rr, recs = run_lockstep(backend, jobs, variant, round_idx=r, lessons_by_job=lessons)
                rows += rr
                if r < n_rounds:
                    msgs = [[{"role": "user", "content": reflection_prompt(recs[j], jobs[j][0])}] for j in range(len(jobs))]
                    refl = backend.generate(msgs, [None] * len(msgs), max_new_tokens=100)
                    for j, txt in enumerate(refl):
                        lessons[j] = (lessons[j] + [" ".join((txt or "").split())[:300]])[-2:]
                        rows.append(dict(method=variant, L=jobs[j][0], setting=jobs[j][1], seed=jobs[j][2],
                                         round=r, t=-1, response="REFLECTION: " + txt[:400]))
        pd.DataFrame(rows).assign(model=backend.name, prompt_version=PROMPT_VERSION).to_csv(path, index=False)
        print(f"{variant}: saved {path} in {(time.time() - t0) / 60:.1f} min")
        paths.append(path)
    return paths