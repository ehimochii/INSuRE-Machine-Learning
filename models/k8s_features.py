"""
Shared loading/scaling for the real k8s_state_metrics.csv data, used by the
autoencoder, Isolation Forest, and KABD so they all train on the exact same
features and don't each duplicate this logic.
"""

from sklearn.preprocessing import MinMaxScaler

from rulechecker import load_state, find_file

# The usable numeric, per-row columns in k8s_state_metrics.csv.
# (api_request_rate is in the file but empty on every row in both
# datasets, so it's left out - it would just be NaN for every sample.)
ML_FEATURE_COLS = ['process_creation_rate', 'running_processes', 'container_restarts']


def load_normal_and_attack_state(normal_dir='data/Normal', attack_dir='data/Attacks'):
    normal_state = load_state(find_file(normal_dir, 'k8s_state_metrics'))
    attack_state = load_state(find_file(attack_dir, 'k8s_state_metrics'))
    return normal_state, attack_state


def fit_scaler(normal_state):
    # Fit on normal data only, same reasoning as everywhere else: the
    # scaler shouldn't know anything about what attack data looks like
    scaler = MinMaxScaler()
    scaler.fit(normal_state[ML_FEATURE_COLS].to_numpy(dtype=float))
    return scaler


def to_ml_features(state_df, scaler):
    X = state_df[ML_FEATURE_COLS].to_numpy(dtype=float)
    X = scaler.transform(X)
    # The Autoencoder class expects a (timesteps, features) sequence. Each
    # row here has no time window, so we just treat it as a 1-timestep
    # sequence - same class, no windowing needed.
    return X.reshape(len(X), 1, len(ML_FEATURE_COLS))
