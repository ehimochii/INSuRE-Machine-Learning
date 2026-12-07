"""
Walk-forward (sliding window) validation.

Mentor feedback: don't do one big static 80/20 split. Instead, train on the
first 1000 rows, predict the next chunk, then slide the window forward and
repeat across the whole timeline ("one day at a time").

This matters because a single 80/20 split only tells you how the model did
on ONE slice of time. Walk-forward instead asks the same question over and
over as time moves forward, so we can see whether the model's idea of
"normal" stays accurate later on, or drifts.

For each window:
- Train on TRAIN_WINDOW rows of Normal data.
- Test on the TEST_STEP rows immediately after (still Normal, so anything
  flagged here is a false positive - this checks for drift).
- Also check recall on the fixed Attacks set with that window's trained
  model, to see if detection quality holds steady over time too.
- Slide forward by TEST_STEP and repeat.

Saves a figure to expirements/figures/ plotting both rates across every
window, so drift (or stability) over time is visible at a glance.
"""

import numpy as np
import matplotlib.pyplot as plt

import _pathfix  # noqa: F401
from KABD import train_ml_models, ml_predict
from k8s_features import load_normal_and_attack_state, ML_FEATURE_COLS

TRAIN_WINDOW = 1000
TEST_STEP = 1000
AUTOENCODER_EPOCHS = 10


def run_walkforward(normal_state, attack_state, feature_cols=ML_FEATURE_COLS):
    normal_state = normal_state.sort_values('timestamp').reset_index(drop=True)
    n = len(normal_state)

    window_starts = []
    fpr_by_window = []
    recall_by_window = []

    start = 0
    while start + TRAIN_WINDOW + TEST_STEP <= n:
        train_chunk = normal_state.iloc[start:start + TRAIN_WINDOW]
        test_chunk = normal_state.iloc[start + TRAIN_WINDOW:start + TRAIN_WINDOW + TEST_STEP]

        ae, iforest, scaler, ae_threshold, _, _ = train_ml_models(
            train_chunk, epochs=AUTOENCODER_EPOCHS, feature_cols=feature_cols)

        # test_chunk is still Normal data, so any "anomaly" flagged here is a
        # false positive - this measures whether "normal" still holds a bit
        # later in time, instead of just on the one slice it trained on.
        test_pred = ml_predict(ae, iforest, scaler, ae_threshold, test_chunk, feature_cols)
        fpr = test_pred.mean()

        # Re-check the (fixed) Attacks set with THIS window's model, so we
        # can also see whether detection quality drifts over time.
        attack_pred = ml_predict(ae, iforest, scaler, ae_threshold, attack_state, feature_cols)
        recall = attack_pred.mean()

        window_starts.append(start)
        fpr_by_window.append(fpr)
        recall_by_window.append(recall)

        print(f"Window starting at row {start}: "
              f"FPR on next {TEST_STEP} normal rows = {fpr:.4f}, recall on attacks = {recall:.4f}")

        start += TEST_STEP

    return window_starts, fpr_by_window, recall_by_window


def plot_walkforward(window_starts, fpr_by_window, recall_by_window, save_path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(window_starts))
    ax.plot(x, fpr_by_window, color='#f47230', marker='o', markersize=3, linewidth=2,
            label='False positive rate (next normal chunk)')
    ax.plot(x, recall_by_window, color='#257de0', marker='o', markersize=3, linewidth=2,
            label='Recall on attacks (fixed set)')
    ax.set_xlabel('walk-forward window number (each = 1000 rows later in time)')
    ax.set_ylabel('rate')
    ax.set_ylim(-0.02, 1.05)
    ax.grid(color='#e7e7e7', linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.16), frameon=False, ncol=2)
    fig.suptitle('Walk-forward validation: stability over time')
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')
    print(f"Saved walk-forward validation figure to {save_path}")


if __name__ == '__main__':
    np.random.seed(42)

    normal_state, attack_state = load_normal_and_attack_state()
    window_starts, fpr_by_window, recall_by_window = run_walkforward(normal_state, attack_state)

    print(f"\nAverage FPR across all windows: {np.mean(fpr_by_window):.4f}")
    print(f"Average recall across all windows: {np.mean(recall_by_window):.4f}")

    plot_walkforward(window_starts, fpr_by_window, recall_by_window,
                      'expirements/figures/walkforward_validation.png')
