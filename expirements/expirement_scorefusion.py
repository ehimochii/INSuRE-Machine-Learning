"""
Trains the autoencoder and Isolation Forest separately, then combines their
scores into one fused decision. The fusion strategies below are kept as
small standalone functions so swapping which one FUSION_STRATEGY points to
is the only change needed to try a different combination approach.
"""

import numpy as np

import _pathfix  # noqa: F401
from autoencoder import Autoencoder
from isolationforest import IsolationForestDetector
from k8s_features import ML_FEATURE_COLS, load_normal_and_attack_state, fit_scaler, to_ml_features
from evaluation import print_evaluation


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


# Swap this to try a different combination strategy
FUSION_STRATEGY = average_fusion


if __name__ == '__main__':
    np.random.seed(42)

    normal_state, attack_state = load_normal_and_attack_state()
    scaler = fit_scaler(normal_state)
    X_train = to_ml_features(normal_state, scaler)
    # Real labels: every row in Normal/ is normal, every row in Attacks/ is an attack
    y_true = np.array([0] * len(normal_state) + [1] * len(attack_state))
    X_test = np.vstack([X_train, to_ml_features(attack_state, scaler)])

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

    # Combine both models into one fused score and threshold, same
    # mean + 4*std idea as above but applied to the fused score
    normalizers = fit_score_normalizers(train_errors, iforest.scores(X_train))
    train_fused_scores = FUSION_STRATEGY(train_errors, iforest.scores(X_train), normalizers)
    fused_threshold = train_fused_scores.mean() + 4 * train_fused_scores.std()

    fused_scores = FUSION_STRATEGY(ae_errors, if_scores, normalizers)
    fused_pred = (fused_scores > fused_threshold).astype(int)

    print_evaluation("Autoencoder", y_true, ae_pred)
    print_evaluation("Isolation Forest", y_true, if_pred)
    print_evaluation(f"Score Fusion ({FUSION_STRATEGY.__name__})", y_true, fused_pred)
