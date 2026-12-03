import numpy as np
from sklearn.ensemble import IsolationForest


class IsolationForestDetector:
    # Isolation Forest is a different kind of anomaly detector: it builds a
    # bunch of random decision trees, and anomalies tend to get isolated
    # (split into their own branch) faster than normal points do, since
    # they're rarer/more unusual. No neural network involved here.
    def __init__(self, contamination=0.05, random_state=42):
        # contamination is roughly "what % of the data do we expect to be anomalies"
        self.iforest = IsolationForest(contamination=contamination, random_state=random_state)

    @staticmethod
    def flatten(X):
        # Isolation Forest takes a flat feature vector per sample, not a
        # (timesteps, features) sequence like the autoencoder uses
        return X.reshape(len(X), -1)

    def train(self, X_train):
        self.iforest.fit(self.flatten(X_train))

    def scores(self, X):
        # Higher decision_function = more normal, so this is already
        # "normal-ness"; detect_anomalies flips sign where it needs to
        return self.iforest.decision_function(self.flatten(X))

    def detect_anomalies(self, X):
        # 1 for normal, -1 for anomaly
        predictions = self.iforest.predict(self.flatten(X))
        anomalies = np.where(predictions == -1)[0]
        return anomalies, self.scores(X)


if __name__ == '__main__':
    from k8s_features import load_normal_and_attack_state, fit_scaler, to_ml_features
    from evaluation import print_evaluation

    np.random.seed(42)
    normal_state, attack_state = load_normal_and_attack_state()
    scaler = fit_scaler(normal_state)

    X_train = to_ml_features(normal_state, scaler)
    iforest = IsolationForestDetector(contamination=0.05)
    iforest.train(X_train)

    # Real labels: every row in Normal/ is normal, every row in Attacks/ is an attack
    y_true = np.array([0] * len(normal_state) + [1] * len(attack_state))
    X_all = np.vstack([X_train, to_ml_features(attack_state, scaler)])
    anomalies, scores = iforest.detect_anomalies(X_all)
    pred = np.zeros(len(X_all), dtype=int)
    pred[anomalies] = 1

    print_evaluation("Isolation Forest", y_true, pred)
