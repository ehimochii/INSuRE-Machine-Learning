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
BASE_FEATURE_COLS = ['process_creation_rate', 'running_processes', 'container_restarts']

# How far back to look for the delta/rolling features below
AUGMENT_LAG = 10
AUGMENT_WINDOW = 10

# The 3 raw columns, plus for each one: how much it changed over the last
# AUGMENT_LAG rows, and its rolling mean/variance over the last
# AUGMENT_WINDOW rows. This gives the model some sense of trend/recent
# behavior instead of just a single instant snapshot.
ML_FEATURE_COLS = (
    BASE_FEATURE_COLS
    + [f'{col}_delta' for col in BASE_FEATURE_COLS]
    + [f'{col}_rollmean' for col in BASE_FEATURE_COLS]
    + [f'{col}_rollvar' for col in BASE_FEATURE_COLS]
)


def augment_features(state_df, feature_cols=BASE_FEATURE_COLS, lag=AUGMENT_LAG, window=AUGMENT_WINDOW):
    # Must sort by time first - delta/rolling features only make sense in
    # time order, and this file's rows aren't guaranteed to already be sorted.
    state_df = state_df.sort_values('timestamp').reset_index(drop=True)
    for col in feature_cols:
        # "How different is this row from `lag` rows ago?"
        state_df[f'{col}_delta'] = state_df[col] - state_df[col].shift(lag)
        # "What's the average/spread over the last `window` rows?"
        state_df[f'{col}_rollmean'] = state_df[col].rolling(window).mean()
        state_df[f'{col}_rollvar'] = state_df[col].rolling(window).var()

    # The first few rows don't have `lag`/`window` rows of history yet, so
    # their delta/rolling columns are NaN - drop them rather than feed the
    # model garbage.
    augmented_cols = [c for c in state_df.columns if c not in feature_cols
                      and any(c.startswith(f'{base}_') for base in feature_cols)]
    return state_df.dropna(subset=augmented_cols).reset_index(drop=True)


def load_normal_and_attack_state(normal_dir='data/Normal', attack_dir='data/Attacks'):
    normal_state = load_state(find_file(normal_dir, 'k8s_state_metrics'))
    attack_state = load_state(find_file(attack_dir, 'k8s_state_metrics'))
    # Each dataset has its own separate timeline, so augment them separately
    normal_state = augment_features(normal_state)
    attack_state = augment_features(attack_state)
    return normal_state, attack_state


def split_normal_state(normal_state, train_frac=0.8):
    # The ML models must never be evaluated on the same rows they were
    # trained on - that's data leakage, and it's why earlier runs looked
    # too good (the model had already memorized the exact "normal" rows
    # it was being tested against). Split in time order, train on the
    # first train_frac%, and only ever evaluate on the rest.
    normal_state = normal_state.sort_values('timestamp')
    n_train = int(len(normal_state) * train_frac)
    return normal_state.iloc[:n_train], normal_state.iloc[n_train:]


def fit_scaler(normal_train, feature_cols=ML_FEATURE_COLS):
    # Fit on normal training data only, same reasoning as everywhere else:
    # the scaler shouldn't know anything about held-out or attack data
    scaler = MinMaxScaler()
    scaler.fit(normal_train[feature_cols].to_numpy(dtype=float))
    return scaler


def to_ml_features(state_df, scaler, feature_cols=ML_FEATURE_COLS):
    X = state_df[feature_cols].to_numpy(dtype=float)
    X = scaler.transform(X)
    # The Autoencoder class expects a (timesteps, features) sequence. Each
    # row here has no time window, so we just treat it as a 1-timestep
    # sequence - same class, no windowing needed.
    return X.reshape(len(X), 1, len(feature_cols))
