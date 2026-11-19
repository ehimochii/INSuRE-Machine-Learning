import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

FEATURE_COLS = ['cpu_usage_percent', 'cpu_user_percent', 'cpu_system_percent',
                'cpu_iowait_percent', 'load_1m', 'context_switches_per_sec',
                'ram_usage_percent', 'network_rx_bytes_per_sec',
                'network_tx_bytes_per_sec', 'network_total_bytes_per_sec',
                'disk_read_bytes_per_sec', 'disk_write_bytes_per_sec',
                'root_disk_usage_percent']

# Each row is 30 seconds apart, so a 10-row window covers 5 minutes
WINDOW_SIZE = 10


def load_telemetry(path='system_telemetry_4d.csv'):
    df = pd.read_csv(path)
    df = df.dropna(subset=FEATURE_COLS)

    # Windows need rows in time order, not shuffled
    df = df.sort_values('timestamp')

    # Avoid training on an unreasonably huge sample if the file ever grows
    if len(df) > 100_000:
        df = df.sample(n=100_000, random_state=42)

    return df


def split_and_scale(X_numeric_raw, train_frac=0.8):
    n_train = int(len(X_numeric_raw) * train_frac)

    # Fit the scaler on training data only, to avoid leaking test data into it
    scaler = MinMaxScaler()
    X_train_rows = scaler.fit_transform(X_numeric_raw[:n_train])
    X_test_rows = scaler.transform(X_numeric_raw[n_train:])
    return X_train_rows, X_test_rows, scaler


def make_windows(X, window_size=WINDOW_SIZE):
    # Slide a window over consecutive rows so the model sees a short
    # stretch of time instead of one isolated snapshot. Each window
    # becomes its own row: window_size timesteps x n_features.
    n_windows = len(X) - window_size + 1
    return np.array([X[i:i + window_size] for i in range(n_windows)])


def get_attack_profiles():
    # Groups of columns a real attack would actually affect together,
    # instead of randomly nudging every column at once
    def col(name):
        return FEATURE_COLS.index(name)

    # Cryptomining: pegs CPU and load, other metrics stay normal
    cpu_spike_cols = [col('cpu_usage_percent'), col('cpu_user_percent'),
                      col('load_1m'), col('context_switches_per_sec')]

    # Data exfiltration: outbound network traffic spikes, nothing else does
    network_spike_cols = [col('network_tx_bytes_per_sec'), col('network_total_bytes_per_sec')]

    # Ransomware/disk fill: heavy writes and disk usage climbing, rest stays normal
    disk_spike_cols = [col('disk_write_bytes_per_sec'), col('root_disk_usage_percent')]

    return [cpu_spike_cols, network_spike_cols, disk_spike_cols]


def inject_synthetic_attacks(X_test_windows, window_size=WINDOW_SIZE, rate=0.05,
                              magnitude_range=(0.55, 0.85)):
    # Copies normal test windows and spikes a handful of rows/columns in each
    # (ramping up/intermittent), like a real sustained-but-partial attack,
    # instead of an obvious full-window spike that any method would catch.
    attack_profiles = get_attack_profiles()

    n_anomalies = max(1, int(len(X_test_windows) * rate))
    anomaly_idx = np.random.choice(len(X_test_windows), size=n_anomalies, replace=False)
    X_anomaly_windows = X_test_windows[anomaly_idx].copy()

    for i in range(n_anomalies):
        spike_cols = attack_profiles[i % len(attack_profiles)]
        n_spike_rows = np.random.randint(3, window_size + 1)
        spike_rows = np.random.choice(window_size, size=n_spike_rows, replace=False)
        X_anomaly_windows[i][np.ix_(spike_rows, spike_cols)] = np.random.uniform(
            *magnitude_range, size=(n_spike_rows, len(spike_cols)))

    return X_anomaly_windows


def prepare_dataset(path='system_telemetry_4d.csv', window_size=WINDOW_SIZE,
                     train_frac=0.8, anomaly_rate=0.05):
    # One-call pipeline: raw CSV -> flattened, windowed, scaled train/test arrays
    df = load_telemetry(path)
    X_numeric_raw = df[FEATURE_COLS].to_numpy(dtype=float)

    X_train_rows, X_test_rows, scaler = split_and_scale(X_numeric_raw, train_frac)

    # Windowed separately so no window straddles the train/test boundary
    X_train_windows = make_windows(X_train_rows, window_size)
    X_test_windows = make_windows(X_test_rows, window_size)

    X_anomaly_windows = inject_synthetic_attacks(X_test_windows, window_size, anomaly_rate)

    # Flatten each window (timesteps x features) into one feature vector
    # so it can go into a Dense-layer autoencoder
    X_train = X_train_windows.reshape(len(X_train_windows), -1)
    X_test_normal = X_test_windows.reshape(len(X_test_windows), -1)
    X_anomaly = X_anomaly_windows.reshape(len(X_anomaly_windows), -1)

    X_test = np.vstack([X_test_normal, X_anomaly])
    # 0 = normal, 1 = fake anomaly
    y_test = np.zeros(len(X_test), dtype=int)
    y_test[len(X_test_normal):] = 1

    return X_train, X_test, y_test, scaler
