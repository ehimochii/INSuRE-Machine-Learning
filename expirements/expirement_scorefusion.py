"""
Trains the autoencoder and Isolation Forest separately, then combines their
scores into one fused decision. The fusion strategies below are kept as
small standalone functions so swapping which one FUSION_STRATEGY points to
is the only change needed to try a different combination approach.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score

import _pathfix  # noqa: F401
from autoencoder import Autoencoder
from isolationforest import IsolationForestDetector
from k8s_features import ML_FEATURE_COLS, load_normal_and_attack_state, split_normal_state, fit_scaler, to_ml_features
from evaluation import print_evaluation

# From the validated dataviz palette: slots 1/2/3 (blue/orange/aqua)
STRATEGY_COLORS = ['#257de0', '#f47230', '#00b894']


def fit_score_normalizers(ae_train_errors, if_train_scores):
    # The autoencoder's errors and Isolation Forest's scores are on totally
    # different scales, so we can't just add them together. This records
    # the mean/std of each so we can convert both to the same scale later.
    ae_mean, ae_std = ae_train_errors.mean(), ae_train_errors.std()
    if_mean, if_std = if_train_scores.mean(), if_train_scores.std()
    return ae_mean, ae_std, if_mean, if_std


def to_z_scores(ae_errors, if_scores, normalizers):
    # Converts both scores to z-scores (how many std devs from the normal
    # mean), which puts them on the same -ish scale so they can be combined
    ae_mean, ae_std, if_mean, if_std = normalizers
    ae_z = (ae_errors - ae_mean) / ae_std
    # Flip sign so higher = more anomalous, same as the autoencoder's score
    if_z = -(if_scores - if_mean) / if_std
    return ae_z, if_z


def average_fusion(ae_errors, if_scores, normalizers):
    # Simplest fusion: just split the difference between both models
    ae_z, if_z = to_z_scores(ae_errors, if_scores, normalizers)
    return (ae_z + if_z) / 2


def max_fusion(ae_errors, if_scores, normalizers):
    # Flags a sample if either model alone thinks it's unusually anomalous
    ae_z, if_z = to_z_scores(ae_errors, if_scores, normalizers)
    return np.maximum(ae_z, if_z)


def weighted_fusion(ae_errors, if_scores, normalizers, ae_weight=0.7):
    # Lets one model count for more than the other, e.g. ae_weight=0.7
    # means the autoencoder's opinion matters 70% and Isolation Forest 30%
    ae_z, if_z = to_z_scores(ae_errors, if_scores, normalizers)
    return ae_weight * ae_z + (1 - ae_weight) * if_z


# Swap this to try a different combination strategy. Also used by
# `make scorefusion` as the "main" one, but run_fusion_strategy() below
# runs ALL of them so we can compare.
FUSION_STRATEGY = average_fusion
FUSION_STRATEGIES = [average_fusion, max_fusion, weighted_fusion]


def run_fusion_strategy(fusion_fn, train_errors, train_if_scores, ae_errors, if_scores, y_true):
    # Same mean + 4*std thresholding idea as the autoencoder/Isolation Forest
    # on their own, but applied to the fused score instead.
    normalizers = fit_score_normalizers(train_errors, train_if_scores)
    train_fused_scores = fusion_fn(train_errors, train_if_scores, normalizers)
    fused_threshold = train_fused_scores.mean() + 4 * train_fused_scores.std()

    fused_scores = fusion_fn(ae_errors, if_scores, normalizers)
    fused_pred = (fused_scores > fused_threshold).astype(int)

    print_evaluation(f"Score Fusion ({fusion_fn.__name__})", y_true, fused_pred)
    return fused_scores, fused_pred


def plot_fusion_score_distributions(scores_by_strategy, y_true, save_path):
    # One panel per fusion strategy: Normal vs Attack fused-score histograms,
    # so you can see how each strategy spreads the two classes apart (or
    # doesn't) instead of just comparing a single precision/recall number.
    strategies = list(scores_by_strategy.keys())
    fig, axes = plt.subplots(1, len(strategies), figsize=(5.5 * len(strategies), 4), sharey=True)

    for ax, name in zip(axes, strategies):
        scores = scores_by_strategy[name]
        normal_scores = scores[y_true == 0]
        attack_scores = scores[y_true == 1]
        ax.hist(normal_scores, bins=40, density=True, alpha=0.6, color='#257de0', label='Normal')
        ax.hist(attack_scores, bins=40, density=True, alpha=0.6, color='#f47230', label='Attack')
        ax.set_title(name)
        ax.set_xlabel('fused anomaly score (z-score)')
        ax.grid(color='#e7e7e7', linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)

    axes[0].set_ylabel('density')
    axes[0].legend(loc='upper right', frameon=False)
    fig.suptitle('Fused anomaly score distributions by fusion strategy')
    fig.tight_layout()
    fig.savefig(save_path)
    print(f"Saved fusion score distribution figure to {save_path}")


def plot_fusion_metric_comparison(metrics_by_strategy, save_path):
    # Bar chart: precision/recall/F1 side by side for each fusion strategy,
    # so the metric differences between them are visible at a glance.
    strategies = list(metrics_by_strategy.keys())
    metric_names = ['Precision', 'Recall', 'F1']
    x = np.arange(len(metric_names))
    n = len(strategies)
    bar_width = 0.8 / n

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, name in enumerate(strategies):
        vals = metrics_by_strategy[name]
        offset = (i - (n - 1) / 2) * bar_width
        ax.bar(x + offset, vals, bar_width, color=STRATEGY_COLORS[i], label=name)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score')
    ax.grid(axis='y', color='#e7e7e7', linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), frameon=False, ncol=n)
    fig.suptitle('Score fusion strategy comparison')
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')
    print(f"Saved fusion metric comparison figure to {save_path}")


if __name__ == '__main__':
    np.random.seed(42)

    normal_state, attack_state = load_normal_and_attack_state()
    # Train on one slice of normal data, test on a different slice plus the
    # attacks - testing on the same rows it trained on would be leakage
    normal_train, normal_test = split_normal_state(normal_state)
    scaler = fit_scaler(normal_train)
    X_train = to_ml_features(normal_train, scaler)
    # Real labels: held-out normal rows are 0, every row in Attacks/ is 1
    y_true = np.array([0] * len(normal_test) + [1] * len(attack_state))
    X_test = np.vstack([to_ml_features(normal_test, scaler), to_ml_features(attack_state, scaler)])

    # Train the autoencoder on normal data only, so it only learns what "normal" looks like
    ae = Autoencoder(window_size=1, n_features=len(ML_FEATURE_COLS),
                      encoding_dims=(4, 2), epochs=20, batch_size=64)
    ae.train(X_train)

    # Train Isolation Forest on the same normal data
    iforest = IsolationForestDetector(contamination=0.05)
    iforest.train(X_train)

    # Pick the autoencoder's threshold from its own error on training data.
    # mean + 4*std means we only flag errors that are unusually large
    # compared to what the model normally produces.
    train_errors = ae.reconstruction_error(X_train)
    ae_threshold = train_errors.mean() + 4 * train_errors.std()
    print(f"Autoencoder threshold set to {ae_threshold:.4f} "
          f"(train error mean={train_errors.mean():.4f}, std={train_errors.std():.4f})")

    ae_anomalies, ae_errors = ae.detect_anomalies(X_test, ae_threshold)
    if_anomalies, if_scores = iforest.detect_anomalies(X_test)
    ae_pred = np.zeros(len(X_test), dtype=int)
    ae_pred[ae_anomalies] = 1
    if_pred = np.zeros(len(X_test), dtype=int)
    if_pred[if_anomalies] = 1

    print_evaluation("Autoencoder", y_true, ae_pred)
    print_evaluation("Isolation Forest", y_true, if_pred)

    # Run every fusion strategy on the SAME trained models, so the only
    # thing that changes between runs is how the two scores get combined
    train_if_scores = iforest.scores(X_train)
    scores_by_strategy = {}
    metrics_by_strategy = {}
    for fusion_fn in FUSION_STRATEGIES:
        fused_scores, fused_pred = run_fusion_strategy(
            fusion_fn, train_errors, train_if_scores, ae_errors, if_scores, y_true)
        scores_by_strategy[fusion_fn.__name__] = fused_scores
        metrics_by_strategy[fusion_fn.__name__] = (
            precision_score(y_true, fused_pred, zero_division=0),
            recall_score(y_true, fused_pred, zero_division=0),
            f1_score(y_true, fused_pred, zero_division=0),
        )

    plot_fusion_score_distributions(scores_by_strategy, y_true,
                                      'expirements/figures/fusion_score_distributions.png')
    plot_fusion_metric_comparison(metrics_by_strategy,
                                   'expirements/figures/fusion_metric_comparison.png')
