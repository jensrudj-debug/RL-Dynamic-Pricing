"""
train.py - Dynamic pricing with tabular Q-learning.

What this script does, in order:
  1. Loads the e-commerce sales CSV.
  2. Estimates price elasticity (how much demand falls when price rises).
  3. Builds a simulated store ("environment") using that elasticity,
     where customers' price sensitivity depends on the demand regime.
  4. Trains a Q-learning agent to pick prices that maximize profit.
  5. Compares the learned policy with a "never change the price" baseline.
  6. Saves the Q-table so we can deploy it later.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

# ------------------------------------------------------------------
# Constants that define the RL problem
# ------------------------------------------------------------------
# ACTIONS: price as a multiple of the product's typical price (7 choices)
PRICE_MULTIPLIERS = np.array([0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
N_PRICES = len(PRICE_MULTIPLIERS)
BASELINE_IDX = 3                      # index of 1.0x = "keep the normal price"

# Demand regimes: 0 = low, 1 = normal, 2 = high (e.g., off-season / normal / holiday)
REGIME_MULTIPLIERS = np.array([0.7, 1.0, 1.4])
N_REGIMES = len(REGIME_MULTIPLIERS)
# Row i = probabilities of moving from regime i to regimes 0, 1, 2 next period.
# Regimes are "sticky": high demand tends to stay high for a while.
REGIME_TRANSITIONS = np.array([
    [0.70, 0.25, 0.05],
    [0.20, 0.60, 0.20],
    [0.05, 0.25, 0.70],
])

# Price sensitivity also depends on the regime. These offsets are added to the
# elasticity estimated from the data:
#   low demand  -> customers are MORE price-sensitive (elasticity more negative)
#   high demand -> customers are LESS price-sensitive (elasticity closer to zero)
REGIME_ELASTICITY_OFFSETS = np.array([-0.8, 0.0, 0.9])

# STATE = (demand regime, previous price index) squeezed into one integer
N_STATES = N_REGIMES * N_PRICES


# ------------------------------------------------------------------
# Step A: learn how demand reacts to price from the real data
# ------------------------------------------------------------------
def estimate_elasticity(df):
    """
    Price elasticity = % change in quantity per 1% change in price.
    We fit: log(qty) = a + e * log(price), after removing each product's
    own average (so we compare a product to itself over time, not cheap
    products to expensive ones). Returns the slope e (normally negative).
    """
    d = df[["product_id", "unit_price", "qty"]].dropna()
    d = d[(d["unit_price"] > 0) & (d["qty"] > 0)].copy()
    d["lp"] = np.log(d["unit_price"])
    d["lq"] = np.log(d["qty"])
    d["lp_dm"] = d["lp"] - d.groupby("product_id")["lp"].transform("mean")
    d["lq_dm"] = d["lq"] - d.groupby("product_id")["lq"].transform("mean")
    slope = (d["lp_dm"] * d["lq_dm"]).sum() / (d["lp_dm"] ** 2).sum()
    return float(slope)


# ------------------------------------------------------------------
# Step B: the simulated store (a Gym-style environment)
# ------------------------------------------------------------------
class PricingEnvironment:
    """reset() starts a new episode; step(action) sets a price and returns
    (next_state, reward, done). One episode = `episode_len` pricing periods."""

    def __init__(self, base_price, base_qty, unit_cost, elasticity,
                 switch_penalty=0.0, episode_len=30, seed=0):
        self.base_price = base_price
        self.base_qty = base_qty
        self.unit_cost = unit_cost
        self.elasticity = elasticity
        self.switch_penalty = switch_penalty
        self.episode_len = episode_len
        self.rng = np.random.default_rng(seed)   # seeded = reproducible results

    def _state(self):
        return self.regime * N_PRICES + self.prev_idx

    def reset(self):
        self.t = 0
        self.regime = int(self.rng.integers(N_REGIMES))
        self.prev_idx = BASELINE_IDX
        return self._state()

    def step(self, action):
        mult = PRICE_MULTIPLIERS[action]
        price = self.base_price * mult

        # Average demand = base demand x regime effect x price effect.
        # The price effect uses the current regime's own elasticity.
        regime_elasticity = self.elasticity + REGIME_ELASTICITY_OFFSETS[self.regime]
        mean_demand = (self.base_qty * REGIME_MULTIPLIERS[self.regime]
                       * mult ** regime_elasticity)
        units_sold = self.rng.poisson(mean_demand)      # random noise around the mean

        profit = (price - self.unit_cost) * units_sold

        # Optional business rule: customers dislike constant price changes.
        # Penalty is a fraction of normal per-period profit, per price step moved.
        penalty = (self.switch_penalty * abs(action - self.prev_idx)
                   * (self.base_price - self.unit_cost) * self.base_qty)
        reward = profit - penalty

        # Move to the next demand regime and remember the price we just set
        self.regime = int(self.rng.choice(N_REGIMES, p=REGIME_TRANSITIONS[self.regime]))
        self.prev_idx = action
        self.t += 1
        done = self.t >= self.episode_len
        return self._state(), float(reward), done


def run_episodes(env, policy, n_episodes):
    """Average total reward per episode when following `policy(state)->action`."""
    totals = []
    for _ in range(n_episodes):
        s, done, total = env.reset(), False, 0.0
        while not done:
            s, r, done = env.step(policy(s))
            total += r
        totals.append(total)
    return float(np.mean(totals))


# ------------------------------------------------------------------
# Main: load data, build env, train, evaluate, save
# ------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    # SageMaker passes hyperparameters as command-line arguments like these
    p.add_argument("--episodes", type=int, default=5000)
    p.add_argument("--learning_rate", type=float, default=0.1)   # alpha: starting step size for Q-value updates
    p.add_argument("--gamma", type=float, default=0.5)           # discount: how much future profit matters
    p.add_argument("--epsilon_start", type=float, default=1.0)   # 1.0 = start by exploring randomly
    p.add_argument("--epsilon_min", type=float, default=0.05)    # never stop exploring completely
    p.add_argument("--epsilon_decay", type=float, default=0.999) # exploration shrinks each episode
    p.add_argument("--switch_penalty", type=float, default=0.0)  # reward-shaping knob
    p.add_argument("--cost_ratio", type=float, default=0.6)      # ASSUMPTION: unit cost = 60% of typical price
    # Where SageMaker puts data and expects the model (defaults work locally too)
    p.add_argument("--train_dir", default=os.environ.get("SM_CHANNEL_TRAIN", "."))
    p.add_argument("--model_dir", default=os.environ.get("SM_MODEL_DIR", "./model_local"))
    args = p.parse_args()

    # 1. Load data
    df = pd.read_csv(os.path.join(args.train_dir, "retail_price.csv"))

    # 2. Demand model. Clip so the simulation stays sensible: if elasticity is
    #    between -1 and 0, "raise the price forever" is always optimal.
    raw_e = estimate_elasticity(df)
    elasticity = float(np.clip(raw_e, -4.0, -1.2))
    print(f"estimated_elasticity={raw_e:.3f} used_elasticity={elasticity:.3f}")

    # 3. Pick the product with the most history as our simulated store's product
    product = df["product_id"].value_counts().idxmax()
    pdf = df[df["product_id"] == product]
    base_price = float(pdf["unit_price"].median())
    base_qty = float(pdf["qty"].mean())
    unit_cost = args.cost_ratio * base_price
    print(f"product={product} base_price={base_price:.2f} base_qty={base_qty:.2f} unit_cost={unit_cost:.2f}")

    env = PricingEnvironment(base_price, base_qty, unit_cost, elasticity,
                             switch_penalty=args.switch_penalty, seed=0)

    # Rewards are in the hundreds, which makes Q-values swing wildly.
    # We divide by a typical per-period profit so the learning math works
    # with numbers near 1. This does not change which price is best.
    reward_scale = (base_price - unit_cost) * base_qty

    # 4. Q-learning. Q[state, action] = expected future profit of that choice
    #    (in units of a typical period's profit).
    Q = np.zeros((N_STATES, N_PRICES))
    visits = np.zeros((N_STATES, N_PRICES))   # how often each (state, price) pair was tried
    rng = np.random.default_rng(1)
    epsilon = args.epsilon_start
    history = []

    for ep in range(1, args.episodes + 1):
        s, done, ep_reward = env.reset(), False, 0.0
        while not done:
            # Explore with probability epsilon, otherwise exploit the best known price
            if rng.random() < epsilon:
                a = int(rng.integers(N_PRICES))
            else:
                a = int(np.argmax(Q[s]))
            s2, r, done = env.step(a)
            # Bellman update: nudge Q toward (reward now + discounted best future value)
            target = r / reward_scale + (0.0 if done else args.gamma * np.max(Q[s2]))
            visits[s, a] += 1
            # Step size shrinks as a pair is tried more often, so estimates settle down
            alpha = args.learning_rate / (1.0 + visits[s, a] / 20.0)
            Q[s, a] += alpha * (target - Q[s, a])
            s, ep_reward = s2, ep_reward + r
        epsilon = max(args.epsilon_min, epsilon * args.epsilon_decay)
        history.append(ep_reward)
        if ep % 500 == 0:
            # These lines show up in CloudWatch; SageMaker turns avg_reward into a graph
            print(f"episode={ep} avg_reward={np.mean(history[-500:]):.2f} epsilon={epsilon:.3f}")

    # 5. Evaluate on fresh simulated episodes (different seed), no exploration
    eval_env = PricingEnvironment(base_price, base_qty, unit_cost, elasticity,
                                  switch_penalty=args.switch_penalty, seed=123)
    learned = run_episodes(eval_env, lambda s: int(np.argmax(Q[s])), 1000)
    eval_env = PricingEnvironment(base_price, base_qty, unit_cost, elasticity,
                                  switch_penalty=args.switch_penalty, seed=123)
    baseline = run_episodes(eval_env, lambda s: BASELINE_IDX, 1000)
    lift = 100.0 * (learned - baseline) / abs(baseline)
    print(f"eval_profit={learned:.2f}")
    print(f"baseline_profit={baseline:.2f}")
    print(f"profit_lift_pct={lift:.2f}")

    # 6. Save everything the endpoint needs. SageMaker zips /opt/ml/model into S3.
    os.makedirs(args.model_dir, exist_ok=True)
    np.save(os.path.join(args.model_dir, "q_table.npy"), Q)
    config = {"base_price": base_price, "price_multipliers": PRICE_MULTIPLIERS.tolist(),
              "n_prices": N_PRICES, "elasticity": elasticity, "product_id": str(product)}
    with open(os.path.join(args.model_dir, "config.json"), "w") as f:
        json.dump(config, f)


if __name__ == "__main__":
    main()
