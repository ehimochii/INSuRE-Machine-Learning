"""
Runs all three detector configurations from the paper on the same real
data (data/Normal and data/Attacks k8s_state_metrics.csv) and prints them
side by side: rules only, ML only (autoencoder + Isolation Forest), and
combined (rules first, ML only weighs in on what rules didn't flag).
Also saves an ROC figure for the ML score.
"""

import numpy as np

import _pathfix  # noqa: F401
from rulechecker import build_baseline
from KABD import train_ml_models, rules_predict, ml_predict, ml_score, combined_predict
from k8s_features import load_normal_and_attack_state, split_normal_state
from evaluation import print_evaluation, plot_roc_curves

if __name__ == '__main__':
    np.random.seed(42)

    baseline = build_baseline('data/Normal')
    # Loads AND augments with delta/rolling features, so the ML models get
    # the same feature set (ML_FEATURE_COLS) everywhere in this project.
    normal_state, attack_state = load_normal_and_attack_state()
    # Train on one slice of normal data, evaluate on a different slice plus
    # the attacks - testing on the same rows it trained on would be leakage
    normal_train, normal_test = split_normal_state(normal_state)

    ae, iforest, scaler, ae_threshold, train_errors, train_if_scores = train_ml_models(normal_train)

    y_true = np.array([0] * len(normal_test) + [1] * len(attack_state))

    rule_pred = np.concatenate([rules_predict(normal_test, baseline),
                                 rules_predict(attack_state, baseline)])
    ml_pred = np.concatenate([ml_predict(ae, iforest, scaler, ae_threshold, normal_test),
                               ml_predict(ae, iforest, scaler, ae_threshold, attack_state)])
    combined_pred = combined_predict(rule_pred, ml_pred)

    print_evaluation("Rules only", y_true, rule_pred)
    print_evaluation("ML only", y_true, ml_pred)
    print_evaluation("Combined (KABD)", y_true, combined_pred)

    # Rules only produce a hard 0/1 decision, not a score, so there's no ROC
    # curve for them - only the ML side has a continuous score to rank by.
    ml_scores = np.concatenate([
        ml_score(ae, iforest, scaler, normal_test, train_errors, train_if_scores),
        ml_score(ae, iforest, scaler, attack_state, train_errors, train_if_scores),
    ])
    plot_roc_curves(y_true, {"ML (autoencoder + Isolation Forest)": ml_scores},
                     save_path='expirements/figures/frameworks_roc.png')
