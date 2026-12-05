"""
inference.py - tells the SageMaker endpoint how to answer a pricing request.
Input  (JSON): {"demand_regime": 0|1|2, "previous_price_index": 0..6}
Output (JSON): the recommended price and price level.
"""
import json
import os

import numpy as np


def model_fn(model_dir):
    """Called once when the endpoint starts: load the saved Q-table and settings."""
    q_table = np.load(os.path.join(model_dir, "q_table.npy"))
    with open(os.path.join(model_dir, "config.json")) as f:
        config = json.load(f)
    return {"q": q_table, "cfg": config}


def input_fn(request_body, content_type="application/json"):
    """Turn the raw request into a Python dict."""
    if content_type != "application/json":
        raise ValueError(f"Unsupported content type: {content_type}")
    return json.loads(request_body)


def predict_fn(data, model):
    """Look up the best price for the given state."""
    cfg, q = model["cfg"], model["q"]
    regime = int(data["demand_regime"])
    prev_idx = int(data["previous_price_index"])
    state = regime * cfg["n_prices"] + prev_idx      # same encoding used in training
    action = int(np.argmax(q[state]))                # pick the highest-value price
    mult = cfg["price_multipliers"][action]
    return {"recommended_price_index": action,
            "price_multiplier": mult,
            "recommended_price": round(cfg["base_price"] * mult, 2)}


def output_fn(prediction, accept="application/json"):
    """Turn the Python dict into a JSON response."""
    return json.dumps(prediction), "application/json"
