# Hawkes order-flow research

Can the recent flow of limit orders and executions predict which way the mid-price moves in the next second? This project fits a 4-dimensional exponential Hawkes process to LOBSTER data and compares its intensities with a simple Order Book Imbalance (OBI) baseline.

## Data

One trading day of 10-level LOBSTER data: 400,391 book snapshots and 214,673 modelled events (buy/sell limit orders and buy/sell executions). The CSV files are not included. Sample files are available from [lobsterdata.com](https://lobsterdata.com).

## Method

1. Fit the Hawkes process on events in the training period only.
2. Compute the four event intensities at each snapshot, using only earlier events.
3. Predict the direction of the mid-price one second ahead with logistic regression. Snapshots where the price did not change are dropped.
4. Split by time: first 80% for training, last 20% for testing (62,102 snapshots).

## Results

| Features | Accuracy | ROC AUC |
|---|---|---|
| OBI | 51.49% | 0.516 |
| Hawkes | 55.92% | 0.600 |
| Hawkes + OBI | 56.20% | 0.597 |

Always guessing the more common direction gives 50.63%.

## Correction to earlier results

The original notebooks reported 59.41% for the Hawkes features. That figure was too high for two reasons:

- **Decay:** each new event was added after the decay step, so its own decay up to the snapshot was skipped.
- **Leakage:** the Hawkes parameters were fitted on the full day, including the test period.

`hawkes_no_leakage.py` fixes both and shows the effect of each:

| Setup | Hawkes accuracy | ROC AUC |
|---|---|---|
| Notebook method, rerun in the script | 59.18% | 0.642 |
| Decay fixed | 56.52% | 0.613 |
| Decay and leakage fixed | 55.92% | 0.600 |

## Limitations

- The data covers one day, so the result may not hold on other days or stocks.
- One-second windows overlap, so test snapshots are not independent.
- Accuracy is measured only where the price moved, which is not known in advance.
- Trading costs, queue position and latency are not modelled, so this is not evidence of a profitable strategy.

## Run it

```bash
pip install numpy pandas scikit-learn hawkes-engine
python hawkes_no_leakage.py message_10.csv orderbook_10.csv
```
