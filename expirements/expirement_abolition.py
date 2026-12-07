"""
Ablation study: process_creation_rate separates normal from attack rows
almost perfectly on its own (see data/Normal and data/Attacks
k8s_state_metrics.csv - normal rarely clears 0.85, every attack row is
above 0.89), so a model that gets to use it will look great for a reason
that has nothing to do with it actually learning subtle behavior.

This runs KABD (rules, ML, and combined) under three conditions:
1. WITH process_creation_rate - what every other script in this project uses
2. WITHOUT it in the ML models only - the rule can still use it directly,
   so Combined's recall is still carried entirely by the rule here
3. WITHOUT it in BOTH the ML models and the rule - the honest "what if
   this signal didn't exist at all" case

Also saves two figures to expirements/figures/ that make the issue visual:
- feature_distributions.png: Normal vs Attack histograms for all 3 features,
  showing why process_creation_rate alone almost perfectly separates them
  while the other two don't.
- ablation_comparison.png: precision/recall for each detector across all
  three conditions, showing how much detection depends on it.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score

import _pathfix  # noqa: F401
from rulechecker import build_baseline
from KABD import train_ml_models, rules_predict, ml_predict, combined_predict
from k8s_features import load_normal_and_attack_state, split_normal_state
from evaluation import print_evaluation

FULL_FEATURE_COLS = ['process_creation_rate', 'running_processes', 'container_restarts']
WITHOUT_PROCESS_RATE_COLS = ['running_processes', 'container_restarts']

# From the validated dataviz palette: slots 1/2/3 (blue/orange/aqua) - an
# ordering that stays distinguishable under colorblindness
CONDITION_COLORS = ['#257de0', '#f47230', '#00b894']
NORMAL_COLOR = '#257de0'
ATTACK_COLOR = '#f47230'


def run_kabd(baseline, normal_train, normal_test, attack_state, feature_cols,
             include_process_creation_rule, label):
    ae, iforest, scaler, ae_threshold, _, _ = train_ml_models(normal_train, feature_cols=feature_cols)

    y_true = np.array([0] * len(normal_test) + [1] * len(attack_state))
    rule_pred = np.concatenate([rules_predict(normal_test, baseline, include_process_creation_rule),
                                 rules_predict(attack_state, baseline, include_process_creation_rule)])
    ml_pred = np.concatenate([
        ml_predict(ae, iforest, scaler, ae_threshold, normal_test, feature_cols),
        ml_predict(ae, iforest, scaler, ae_threshold, attack_state, feature_cols),
    ])
    combined_pred = combined_predict(rule_pred, ml_pred)

    print(f"\n--- {label} (ML features: {feature_cols}, "
          f"rule uses process_creation_rate: {include_process_creation_rule}) ---")
    print_evaluation("Rules only", y_true, rule_pred)
    print_evaluation("ML only", y_true, ml_pred)
    print_evaluation("Combined (KABD)", y_true, combined_pred)

    # Precision/recall per detector, for the comparison figure
    return {
        "Rules only": (precision_score(y_true, rule_pred, zero_division=0),
                       recall_score(y_true, rule_pred, zero_division=0)),
        "ML only": (precision_score(y_true, ml_pred, zero_division=0),
                    recall_score(y_true, ml_pred, zero_division=0)),
        "Combined (KABD)": (precision_score(y_true, combined_pred, zero_division=0),
                             recall_score(y_true, combined_pred, zero_division=0)),
    }


def plot_feature_distributions(normal_state, attack_state, save_path):
    # One panel per feature, Normal vs Attack overlaid, so it's visually
    # obvious which feature(s) actually separate the two classes and which
    # don't - this is the plain-language version of the ablation result.
    feature_cols = FULL_FEATURE_COLS
    fig, axes = plt.subplots(1, len(feature_cols), figsize=(5 * len(feature_cols), 4))

    for ax, col in zip(axes, feature_cols):
        ax.hist(normal_state[col], bins=40, density=True, alpha=0.6,
                color=NORMAL_COLOR, label='Normal')
        ax.hist(attack_state[col], bins=40, density=True, alpha=0.6,
                color=ATTACK_COLOR, label='Attack')
        ax.set_title(col)
        ax.set_xlabel('value')
        ax.set_ylabel('density')
        ax.grid(color='#e7e7e7', linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)

    axes[0].legend(loc='upper right', frameon=False)
    fig.suptitle('Normal vs Attack feature distributions (data/Normal, data/Attacks)')
    fig.tight_layout()
    fig.savefig(save_path)
    print(f"Saved feature distribution figure to {save_path}")


def plot_ablation_comparison(results_by_condition, save_path):
    # results_by_condition: {condition_label: {detector_label: (precision, recall)}}
    conditions = list(results_by_condition.keys())
    detectors = list(results_by_condition[conditions[0]].keys())
    metric_names = ['Precision', 'Recall']

    fig, axes = plt.subplots(1, len(detectors), figsize=(6 * len(detectors), 4.5), sharey=True)
    n = len(conditions)
    bar_width = 0.8 / n
    x = np.arange(len(metric_names))

    for ax, detector in zip(axes, detectors):
        for i, condition in enumerate(conditions):
            vals = results_by_condition[condition][detector]
            offset = (i - (n - 1) / 2) * bar_width
            ax.bar(x + offset, vals, bar_width, color=CONDITION_COLORS[i], label=condition)
        ax.set_title(detector)
        ax.set_xticks(x)
        ax.set_xticklabels(metric_names)
        ax.set_ylim(0, 1.05)
        ax.grid(axis='y', color='#e7e7e7', linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)

    axes[0].set_ylabel('Score')
    axes[0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), frameon=False, ncol=1)
    fig.suptitle('Detection performance across process_creation_rate conditions')
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')
    print(f"Saved ablation comparison figure to {save_path}")


if __name__ == '__main__':
    np.random.seed(42)

    baseline = build_baseline('data/Normal')
    normal_state, attack_state = load_normal_and_attack_state()
    normal_train, normal_test = split_normal_state(normal_state)

    results_by_condition = {
        "With process_creation_rate": run_kabd(
            baseline, normal_train, normal_test, attack_state,
            FULL_FEATURE_COLS, True, "WITH process_creation_rate"),
        "Without it (ML only)": run_kabd(
            baseline, normal_train, normal_test, attack_state,
            WITHOUT_PROCESS_RATE_COLS, True, "WITHOUT process_creation_rate (ML only)"),
        "Without it (ML + rule)": run_kabd(
            baseline, normal_train, normal_test, attack_state,
            WITHOUT_PROCESS_RATE_COLS, False, "WITHOUT process_creation_rate (ML + rule)"),
    }

    plot_feature_distributions(normal_state, attack_state,
                                'expirements/figures/feature_distributions.png')
    plot_ablation_comparison(results_by_condition,
                              'expirements/figures/ablation_comparison.png')
