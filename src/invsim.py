"""Single-product periodic-review inventory simulator with lead time and backorders,
plus non-LLM baseline policies (oracle base-stock, pipeline-blind, naive, Q-learning).

Event order within period t:
  1. agent observes state (inventory level, orders in transit, demand history)
  2. agent places order q_t (0..MAX_ORDER); it arrives at the start of period t+L
     (L = 0 means it arrives immediately, before this period's demand)
  3. the order due this period arrives
  4. demand D_t is realised; unmet demand is backlogged
  5. cost = H * max(level, 0) + P * max(-level, 0)
"""
import numpy as np
from scipy.stats import poisson

H = 1.0          # holding cost per unit per period
P = 9.0          # backorder cost per unit per period
CR = P / (P + H) # critical ratio = 0.9
T = 50           # periods per episode
MAX_ORDER = 40
INIT_ON_HAND = 20
BASE_MEAN = 10.0
SHIFT_MEAN = 15.0

LEAD_TIMES = [0, 2, 4]
SETTINGS = ["stationary", "shift"]


def demand_means(setting, horizon=T):
    m = np.full(horizon, BASE_MEAN)
    if setting == "shift":
        m[T // 2:] = SHIFT_MEAN
    elif setting != "stationary":
        raise ValueError(setting)
    return m


def sample_demand(setting, seed):
    rng = np.random.default_rng(seed)
    return rng.poisson(demand_means(setting)).astype(int)


class InventoryEnv:
    def __init__(self, L, demand):
        self.L = L
        self.demand = np.asarray(demand)
        self.t = 0
        self.level = INIT_ON_HAND               # on-hand minus backlog
        self.pipeline = [int(BASE_MEAN)] * L    # pipeline[k] arrives in k periods (k=0: this period)

    def observe(self):
        return {
            "t": self.t,
            "L": self.L,
            "level": int(self.level),
            "on_hand": int(max(self.level, 0)),
            "backlog": int(max(-self.level, 0)),
            "pipeline": list(self.pipeline),
            "pipeline_sum": int(sum(self.pipeline)),
            "ip": int(self.level + sum(self.pipeline)),
            "history": [int(x) for x in self.demand[: self.t]],
        }

    def step(self, q):
        q = int(np.clip(int(round(q)), 0, MAX_ORDER))
        obs = self.observe()
        self.pipeline.append(q)
        arriving = self.pipeline.pop(0)
        self.level += arriving
        d = int(self.demand[self.t])
        self.level -= d
        hold = H * max(self.level, 0)
        back = P * max(-self.level, 0)
        rec = {
            "t": self.t, "demand": d, "level_before": obs["level"],
            "pipeline_sum": obs["pipeline_sum"], "ip": obs["ip"], "order": q,
            "level_after": int(self.level), "hold_cost": hold, "back_cost": back,
            "cost": hold + back,
        }
        self.t += 1
        return rec

    @property
    def done(self):
        return self.t >= len(self.demand)


# ---------------------------------------------------------------- policies
def oracle_S(setting, L, t):
    """Optimal order-up-to level: CR-quantile of demand over periods t..t+L (true means)."""
    m = demand_means(setting, horizon=T + L + 1)
    m[T:] = m[T - 1]
    return int(poisson.ppf(CR, m[t: t + L + 1].sum()))


def policy_oracle(obs, L, setting):
    return max(0, oracle_S(setting, L, obs["t"]) - obs["ip"])


def policy_pipeline_blind(obs, L, setting):
    """Same correct target S, but ignores orders already in transit (supply-line underweighting)."""
    return max(0, oracle_S(setting, L, obs["t"]) - obs["level"])


def policy_naive(obs, L, setting):
    """Demand chasing: order what was sold last period."""
    return obs["history"][-1] if obs["history"] else int(BASE_MEAN)


# ---------------------------------------------------------------- Q-learning
IP_MIN, IP_MAX = -40, 140


def train_q_learning(L, episodes=20000, gamma=0.5, seed=0, mean=BASE_MEAN):
    """Tabular Q-learning on the inventory-position MDP.

    Standard reformulation for backorder systems: state = inventory position (IP),
    and each order is charged the end-of-period cost it determines L periods later,
    cost(IP + q - D_t - ... - D_{t+L}). This makes IP a Markov state with rewards that
    depend only on (state, action). Trained on stationary demand (mean 10) only.
    Epsilon-greedy exploration (1.0 -> 0.02), step size 1 / N(s,a)^0.6.
    """
    rng = np.random.default_rng(seed)
    nS, nA = IP_MAX - IP_MIN + 1, MAX_ORDER + 1
    Q = np.zeros((nS, nA))
    N = np.zeros((nS, nA))
    eps_sched = np.linspace(1.0, 0.02, episodes)
    for ep in range(episodes):
        eps = eps_sched[ep]
        ip = int(rng.integers(0, 80))
        D = rng.poisson(mean, size=(T + L + 1))
        for t in range(T):
            s = np.clip(ip, IP_MIN, IP_MAX) - IP_MIN
            a = int(rng.integers(nA)) if rng.random() < eps else int(np.argmax(Q[s]))
            y = ip + a
            lvl = y - D[t: t + L + 1].sum()
            r = -(H * max(lvl, 0) + P * max(-lvl, 0))
            ip2 = y - D[t]
            s2 = np.clip(ip2, IP_MIN, IP_MAX) - IP_MIN
            N[s, a] += 1
            Q[s, a] += (r + gamma * Q[s2].max() - Q[s, a]) / N[s, a] ** 0.6
            ip = ip2
    return Q


def make_q_policy(Q):
    def pol(obs, L, setting):
        s = np.clip(obs["ip"], IP_MIN, IP_MAX) - IP_MIN
        return int(np.argmax(Q[s]))
    return pol


def run_episode(policy, L, setting, seed):
    env = InventoryEnv(L, sample_demand(setting, seed))
    recs = []
    while not env.done:
        q = policy(env.observe(), L, setting)
        recs.append(env.step(q))
    return recs


def policy_or_calculator(obs, L, setting):
    """The OR calculator alone (no LLM): base-stock target from the mean of the last 10 demands."""
    h = obs["history"][-10:]
    est = float(np.mean(h)) if h else BASE_MEAN
    S = int(poisson.ppf(CR, max(est, 0.1) * (L + 1)))
    return max(0, S - obs["ip"])