# RL Dynamic Pricing on AWS SageMaker

**Business problem:** Choosing prices for an online store to maximize profit as demand changes.

**Approach:** Q-learning agent trained in a simulated store built from real sales data.

**Dataset:** "Retail Price Optimization" by Suddharshan S on Kaggle (not included here; see Kaggle for the license): https://www.kaggle.com/datasets/suddharshan/retail-price-optimization?resource=download

**Assumption:** Unit cost = 60% of typical price (the dataset has no cost data).

## Files
- `rl_pricing.ipynb` - the full walkthrough
- `train.py` - environment and Q-learning training script
- `inference.py` - endpoint code
- `learning_curve_local.png` - training progress from the notebook runs
- `comparison_table.csv` - baseline vs tuned vs tuned + penalty
- `local_runs/` - models saved by the notebook runs

## Training and optimization
Training ran in the notebook with the same `train.py` that SageMaker would run, because the account's training instance quota was 0. Hyperparameters were tuned with Bayesian optimization (Gaussian process with expected improvement). The managed SageMaker training and tuning cells are included in the notebook but were not run.

## Deployment
- Endpoint name: `rl-pricing-endpoint`
- Endpoint ARN: `arn:aws:sagemaker:us-east-2:195452330960:endpoint/rl-pricing-endpoint`
- Region: us-east-2
- Deployed model: Tuned (learning rate 0.364, gamma 0.175, epsilon decay 0.9994, switch penalty 0.0)
- Type: SageMaker real-time endpoint (deleted after grading to avoid charges)
- Example request: `{"demand_regime": 2, "previous_price_index": 3}`
- Example response: `{"recommended_price_index": 6, "price_multiplier": 1.3, "recommended_price": <price>}`

## Results
Profit per episode (30 simulated pricing periods) compared with never changing the price:

| Run | Settings | Profit/episode | Fixed-price profit | Lift vs fixed price (%) |
| --- | --- | --- | --- | --- |
| Baseline | lr 0.1, gamma 0.5, decay 0.999 | 9083.12 | 8448.08 | 7.52 |
| Tuned | lr 0.364, gamma 0.175, decay 0.9994 | 9169.79 | 8448.08 | 8.54 |
| Tuned + penalty | tuned settings, switch_penalty 0.02 | 8969.26 | 8448.08 | 6.17 |
