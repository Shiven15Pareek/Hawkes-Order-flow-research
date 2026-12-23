"""
Hawkes order-flow test with two fixes, shown one at a time.

1. Decay: the notebook decays the state and then adds the latest event at full
   weight, so that event's own decay up to the snapshot is skipped.
2. Leakage: the notebook fits the Hawkes parameters on the whole day, including
   the last 20% used for testing. Here they are fitted before the cutoff only.

Everything else matches the notebooks: 4 event types, 10-level OBI, 1-second
horizon, unchanged mid-prices dropped, logistic regression, 80/20 time split.

Setup:  pip install numpy pandas scikit-learn hawkes-engine
Run:    python hawkes_no_leakage.py message_10.csv orderbook_10.csv
"""
import sys
import time

import hawkes_engine as he
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZON = 1.0       # seconds ahead
TRAIN_SHARE = 0.8
LEVELS = 10
EVENTS = ["BuyLimit", "SellLimit", "BuyExecution", "SellExecution"]
# (EventType, Direction) -> index in EVENTS
EVENT_ID = {(1, 1): 0, (1, -1): 1, (4, -1): 2, (4, 1): 3}


def read_lobster(path):
    """Read a LOBSTER csv, with or without a header row."""
    first = open(path).readline().split(",")[0].strip()
    try:
        float(first)
        header = None
    except ValueError:
        header = 0
    return pd.read_csv(path, header=header)


def fit_hawkes(times, types, end):
    start = time.time()
    fit = he.fit(times, types, M=4, T=end, seed=42, n_starts=3)
    print(f"  fitted on {len(times):,} events in {time.time() - start:.0f}s | "
          f"converged: {fit.converged} | spectral radius: {fit.rho:.3f}")
    return np.asarray(fit.mu), np.asarray(fit.alpha), np.asarray(fit.beta)


def intensities_notebook(obs_times, times, types, mu, alpha, beta):
    """The notebook's loop, unchanged, so its result can be reproduced."""
    out = np.zeros((len(obs_times), 4))
    state = np.zeros((4, 4))
    i, prev = 0, 0.0
    for row, t in enumerate(obs_times):
        state *= np.exp(-beta * (t - prev))
        while i < len(times) and times[i] < t:
            state[:, types[i]] += 1.0   # added after the decay step
            i += 1
        out[row] = mu + (alpha * state).sum(axis=1)
        prev = t
    return out


def intensities(obs_times, times, types, mu, alpha, beta):
    """Intensity at each snapshot, using only events strictly before it."""
    out = np.zeros((len(obs_times), 4))
    state = np.zeros((4, 4))
    i, prev = 0, 0.0
    for row, t in enumerate(obs_times):
        # Decay each event from its own arrival time.
        while i < len(times) and times[i] < t:
            state *= np.exp(-beta * (times[i] - prev))
            state[:, types[i]] += 1.0
            prev = times[i]
            i += 1
        state *= np.exp(-beta * (t - prev))
        prev = t
        out[row] = mu + (alpha * state).sum(axis=1)
    return out


def evaluate(feature_sets, y, train, test):
    rows = []
    for name, X in feature_sets.items():
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"))
        model.fit(X[train], y[train])
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y[test], model.predict(X[test])),
            "ROC_AUC": roc_auc_score(y[test], model.predict_proba(X[test])[:, 1]),
        })
    return pd.DataFrame(rows).set_index("Model")


def main(message_path, orderbook_path):
    msg = read_lobster(message_path).iloc[:, :6]
    msg.columns = ["Time", "EventType", "OrderID", "Size", "Price", "Direction"]
    book = read_lobster(orderbook_path).to_numpy(dtype=float)
    assert len(msg) == len(book), "message and orderbook files have different lengths"
    assert book.shape[1] >= 4 * LEVELS, f"expected {LEVELS} book levels"

    # --- events ---
    ids = np.array([EVENT_ID.get(k, -1)
                    for k in zip(msg["EventType"], msg["Direction"])])
    keep = ids >= 0
    t0 = msg["Time"][keep].min()
    snap = msg["Time"].to_numpy() - t0
    times, types = snap[keep], ids[keep].astype(np.uint8)
    print(f"{len(msg):,} book snapshots, {len(times):,} Hawkes events")

    # --- OBI and target ---
    ask, ask_size, bid, bid_size = (book[:, k:4 * LEVELS:4] for k in range(4))
    total = bid_size.sum(1) + ask_size.sum(1)
    obi = (bid_size.sum(1) - ask_size.sum(1)) / np.where(total == 0, np.nan, total)
    mid = (ask[:, 0] + bid[:, 0]) / 2

    future = np.searchsorted(snap, snap + HORIZON, side="left")
    has_future = future < len(snap)
    move = np.zeros(len(snap))
    move[has_future] = mid[future[has_future]] - mid[has_future]
    usable = has_future & (move != 0) & np.isfinite(obi) & (snap >= 0)

    # --- split by time ---
    rows = np.flatnonzero(usable)
    cutoff = snap[rows[int(len(rows) * TRAIN_SHARE)]]
    y = (move[rows] > 0).astype(int)
    # A training label must be known before the cutoff.
    train = snap[future[rows]] < cutoff
    test = snap[rows] >= cutoff
    print(f"cutoff at {cutoff:,.0f}s | train {train.sum():,} | test {test.sum():,}")

    print("\nFitting on the full day (as in the notebook)")
    full = fit_hawkes(times, types, times[-1])
    print("Fitting on events before the cutoff only")
    before = times < cutoff
    honest = fit_hawkes(times[before], types[before], cutoff)

    results = {}
    for label, compute, params in [
            ("1. Notebook as it was", intensities_notebook, full),
            ("2. Decay fixed", intensities, full),
            ("3. Decay and leakage fixed", intensities, honest)]:
        H = compute(snap, times, types, *params)[rows]
        O = obi[rows, None]
        results[label] = evaluate(
            {"OBI": O, "Hawkes": H, "Combined": np.hstack([O, H])},
            y, train, test)
        print(f"\n{label}")
        print(results[label].round(4).to_string())

    majority = max(y[test].mean(), 1 - y[test].mean())
    print(f"\nAlways guessing the commoner direction in the test set: {majority:.4f}")
    pd.concat(results, names=["Setup"]).to_csv("results_no_leakage.csv")
    print("Saved results_no_leakage.csv")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
