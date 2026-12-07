"""
KABD (Kubernetes Anomaly & Behavioral Detector): the "combined" detector
from the paper. The rule-based detector runs first; the ML models (the
autoencoder + Isolation Forest) only get a vote on rows the rules did NOT
already flag. The idea is to keep the rules' reliable catches while letting
the learned models catch what the rules miss.

This runs on the real data/Normal and data/Attacks k8s_state_metrics.csv
files - that's the one real data source that has both: numeric columns the
ML models can train on, and the pod/container context (privileged, image,
host_path, etc.) the rules need. It's also the only place we have real,
trustworthy labels (every row in Normal/ is normal, every row in Attacks/
is an attack).
"""

import numpy as np

from rulechecker import build_baseline, matches_any_rule
from autoencoder import Autoencoder
from isolationforest import IsolationForestDetector
from k8s_features import ML_FEATURE_COLS, load_normal_and_attack_state, split_normal_state, fit_scaler, to_ml_features


def train_ml_models(normal_train, epochs=20, feature_cols=ML_FEATURE_COLS):
    scaler = fit_scaler(normal_train, feature_cols)
    X_train = to_ml_features(normal_train, scaler, feature_cols)

    ae = Autoencoder(window_size=1, n_features=len(feature_cols),
                      encoding_dims=(4, 2), epochs=epochs, batch_size=64)
    ae.train(X_train)

    iforest = IsolationForestDetector(contamination=0.05)
    iforest.train(X_train)

    # Same "unusually high error for this model" idea used everywhere else
    train_errors = ae.reconstruction_error(X_train)
    ae_threshold = train_errors.mean() + 4 * train_errors.std()
    train_if_scores = iforest.scores(X_train)

    return ae, iforest, scaler, ae_threshold, train_errors, train_if_scores


def ml_predict(ae, iforest, scaler, ae_threshold, state_df, feature_cols=ML_FEATURE_COLS):
    X = to_ml_features(state_df, scaler, feature_cols)

    errors = ae.reconstruction_error(X)
    ae_pred = (errors > ae_threshold).astype(int)

    if_anomalies, _ = iforest.detect_anomalies(X)
    if_pred = np.zeros(len(X), dtype=int)
    if_pred[if_anomalies] = 1

    # Flag a row if either ML model thinks it's anomalous
    return np.maximum(ae_pred, if_pred)


def ml_score(ae, iforest, scaler, state_df, train_errors, train_if_scores, feature_cols=ML_FEATURE_COLS):
    # A single continuous anomaly score (for ROC/AUC), instead of the
    # already-thresholded 0/1 from ml_predict. Same z-score fusion idea as
    # expirement_scorefusion.py: put both models on the same scale, then average.
    X = to_ml_features(state_df, scaler, feature_cols)
    ae_errors = ae.reconstruction_error(X)
    if_scores = iforest.scores(X)

    ae_z = (ae_errors - train_errors.mean()) / train_errors.std()
    if_z = -(if_scores - train_if_scores.mean()) / train_if_scores.std()
    return (ae_z + if_z) / 2


def rules_predict(state_df, baseline, include_process_creation_rule=True):
    return np.array([int(matches_any_rule(row, baseline, include_process_creation_rule))
                      for row in state_df.to_dict('records')])


def combined_predict(rule_pred, ml_pred):
    # Rules run first and are trusted outright. ML only gets a say on rows
    # the rules left alone (rule_pred == 0).
    return np.where(rule_pred == 1, 1, ml_pred)


if __name__ == '__main__':
    from evaluation import print_evaluation

    np.random.seed(42)

    baseline = build_baseline('data/Normal')
    normal_state, attack_state = load_normal_and_attack_state()
    normal_train, normal_test = split_normal_state(normal_state)

    ae, iforest, scaler, ae_threshold, train_errors, train_if_scores = train_ml_models(normal_train)

    # Evaluate only on normal rows the ML models never trained on, plus
    # all of the attacks - never on normal_train itself
    y_true = np.array([0] * len(normal_test) + [1] * len(attack_state))
    rule_pred = np.concatenate([rules_predict(normal_test, baseline),
                                 rules_predict(attack_state, baseline)])
    ml_pred = np.concatenate([ml_predict(ae, iforest, scaler, ae_threshold, normal_test),
                               ml_predict(ae, iforest, scaler, ae_threshold, attack_state)])
    combined_pred = combined_predict(rule_pred, ml_pred)

    print_evaluation("Combined (KABD)", y_true, combined_pred)
