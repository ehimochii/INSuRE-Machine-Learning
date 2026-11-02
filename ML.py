import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_curve, auc

class AnomalyDetector:
    def __init__(self, input_dim, encoding_dims=(16, 8, 4), epochs=50, batch_size=32):
        self.input_dim = input_dim
        # Layer sizes for the encoder, ending at the bottleneck
        self.encoding_dims = list(encoding_dims)
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = self.build_model()
        self.iforest = None  # set once train_isolation_forest() runs

    def build_model(self):
        input_layer = Input(shape=(self.input_dim,))

        # Encoder: shrink the input down to the bottleneck
        x = input_layer
        for dim in self.encoding_dims:
            x = Dense(dim, activation='relu')(x)
        encoded = x

        # Decoder: mirror the encoder back up to the original size
        for dim in reversed(self.encoding_dims[:-1]):
            x = Dense(dim, activation='relu')(x)
        decoded = Dense(self.input_dim, activation='sigmoid')(x)

        autoencoder = Model(inputs=input_layer, outputs=decoded)
        autoencoder.compile(optimizer=Adam(), loss='mse')
        return autoencoder

    def train(self, X_train, validation_data=None):
        history = self.model.fit(X_train, X_train,
                                 epochs=self.epochs,
                                 batch_size=self.batch_size,
                                 shuffle=True,
                                 validation_data=validation_data,
                                 verbose=1)
        return history
    def reconstruction_error(self, X):
        X_pred = self.model.predict(X)
        mse = np.mean(np.power(X - X_pred, 2), axis=1)
        return mse
    def detect_anomalies(self, X, threshold):
        errors = self.reconstruction_error(X)
        anomalies = np.where(errors > threshold)[0]
        return anomalies, errors
    def train_isolation_forest(self, X_train, contamination=0.05, random_state=42):
        self.iforest = IsolationForest(contamination=contamination, random_state=random_state)
        self.iforest.fit(X_train)
    def detect_anomalies_iforest(self, X):
        # 1 for normal, -1 for anomaly
        predictions = self.iforest.predict(X)
        anomalies = np.where(predictions == -1)[0]
        scores = self.iforest.decision_function(X)
        return anomalies, scores

    def fit_score_normalizers(self, X_train):
        # Learn each model's normal score range so we can put them on the same scale
        ae_train_errors = self.reconstruction_error(X_train)
        if_train_scores = self.iforest.decision_function(X_train)
        self.ae_mean, self.ae_std = ae_train_errors.mean(), ae_train_errors.std()
        self.if_mean, self.if_std = if_train_scores.mean(), if_train_scores.std()

    def fused_score(self, X):
        ae_errors = self.reconstruction_error(X)
        if_scores = self.iforest.decision_function(X)
        ae_z = (ae_errors - self.ae_mean) / self.ae_std
        # Flip sign so higher = more anomalous, same as the autoencoder's score
        if_z = -(if_scores - self.if_mean) / self.if_std
        return (ae_z + if_z) / 2

    def detect_anomalies_fused(self, X, threshold):
        scores = self.fused_score(X)
        anomalies = np.where(scores > threshold)[0]
        return anomalies, scores
    def plot_comparison(self, X, ae_threshold, iforest_threshold=0.0):
        # Autoencoder results
        ae_anomalies, ae_errors = self.detect_anomalies(X, ae_threshold)
        # Isolation forest results
        if_anomalies, if_scores = self.detect_anomalies_iforest(X)
        
        fig, axs = plt.subplots(1, 2, figsize=(14, 6))
        
        # Plot Autoencoder reconstruction error
        axs[0].plot(ae_errors, label="Reconstruction Error")
        axs[0].scatter(ae_anomalies, ae_errors[ae_anomalies], color='red', label="Anomalies Detected")
        axs[0].axhline(y=ae_threshold, color='green', linestyle='--', label="Threshold")
        axs[0].set_title("Autoencoder Reconstruction Error")
        axs[0].set_xlabel("Sample Index")
        axs[0].set_ylabel("MSE")
        axs[0].legend()
        
        # Plot Isolation Forest decision function values
        axs[1].plot(if_scores, label="Decision Function Scores")
        axs[1].scatter(if_anomalies, if_scores[if_anomalies], color='red', label="Anomalies Detected")
        axs[1].axhline(y=iforest_threshold, color='green', linestyle='--', label="Threshold")
        axs[1].set_title("Isolation Forest Decision Function")
        axs[1].set_xlabel("Sample Index")
        axs[1].set_ylabel("Decision Score")
        axs[1].legend()
        
        plt.tight_layout()
        plt.show()

def print_evaluation(model_name, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print(f"\n{model_name} evaluation")
    print(f"{'':12}{'Pred Normal':>14}{'Pred Anomaly':>14}")
    print(f"{'True Normal':12}{tn:>14}{fp:>14}")
    print(f"{'True Anomaly':12}{fn:>14}{tp:>14}")
    print(f"Precision: {precision:.4f}  Recall: {recall:.4f}  F1: {f1:.4f}")

def plot_roc_curves(y_true, scores_by_model):
    plt.figure(figsize=(7, 6))
    for model_name, scores in scores_by_model.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc = auc(fpr, tpr)
        fnr = 1 - tpr
        eer_idx = np.argmin(np.abs(fpr - fnr))
        eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
        print(f"{model_name}: AUC={roc_auc:.4f}  EER={eer:.4f}")
        plt.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    # Seed for reproducibility
    np.random.seed(42)

    FEATURE_COLS = ['cpu_usage', 'memory_usage', 'network_traffic',
                     'power_consumption', 'num_executed_instructions',
                     'execution_time', 'energy_efficiency']
    CATEGORICAL_COLS = ['task_type', 'task_priority', 'task_status']

    df = pd.read_csv('practicedata.csv')
    df = df.dropna(subset=FEATURE_COLS + CATEGORICAL_COLS)

    df = df.sample(n=100_000, random_state=42)

    # One-hot encode the categorical columns
    X_categorical = pd.get_dummies(df[CATEGORICAL_COLS], columns=CATEGORICAL_COLS).to_numpy(dtype=float)
    X_numeric_raw = df[FEATURE_COLS].to_numpy(dtype=float)
    n_numeric = X_numeric_raw.shape[1]

    # 80% train (normal data), 20% held out for testing
    n_train = int(len(df) * 0.8)

    # Fit the scaler on training data only, to avoid leaking test data into it
    scaler = MinMaxScaler()
    X_train_numeric = scaler.fit_transform(X_numeric_raw[:n_train])
    X_test_numeric = scaler.transform(X_numeric_raw[n_train:])

    X_train = np.hstack([X_train_numeric, X_categorical[:n_train]])
    X_test_normal = np.hstack([X_test_numeric, X_categorical[n_train:]])

    # Fake some anomalies: copy a few normal test rows and add random values to it
    n_anomalies = max(1, int(len(X_test_normal) * 0.05))
    anomaly_idx = np.random.choice(len(X_test_normal), size=n_anomalies, replace=False)
    X_anomaly = X_test_normal[anomaly_idx].copy()
    X_anomaly[:, :n_numeric] += np.random.uniform(0.3, 0.6, size=(n_anomalies, n_numeric))

    X_test = np.vstack([X_test_normal, X_anomaly])
    # 0 = normal, 1 = fake anomaly
    y_test = np.zeros(len(X_test), dtype=int)
    y_test[len(X_test_normal):] = 1

    # Train both models on normal data only
    detector = AnomalyDetector(input_dim=X_train.shape[1], encoding_dims=(16, 8, 4), epochs=20, batch_size=256)
    detector.train(X_train)
    detector.train_isolation_forest(X_train, contamination=0.05)

    # Pick the autoencoders threshold from its own error on training data
    train_errors = detector.reconstruction_error(X_train)
    ae_threshold = train_errors.mean() + 4 * train_errors.std()
    print(f"Autoencoder threshold set to {ae_threshold:.4f} "
          f"(train error mean={train_errors.mean():.4f}, std={train_errors.std():.4f})")

    detector.plot_comparison(X_test, ae_threshold=ae_threshold, iforest_threshold=0.0)

    ae_anomalies, ae_errors = detector.detect_anomalies(X_test, ae_threshold)
    if_anomalies, if_scores = detector.detect_anomalies_iforest(X_test)

    # Convert detected indices into 0/1 predictions
    ae_pred = np.zeros(len(X_test), dtype=int)
    ae_pred[ae_anomalies] = 1
    if_pred = np.zeros(len(X_test), dtype=int)
    if_pred[if_anomalies] = 1

    # Combine both models into one fused score and threshold
    detector.fit_score_normalizers(X_train)
    train_fused_scores = detector.fused_score(X_train)
    fused_threshold = train_fused_scores.mean() + 4 * train_fused_scores.std()
    fused_anomalies, fused_scores = detector.detect_anomalies_fused(X_test, fused_threshold)
    fused_pred = np.zeros(len(X_test), dtype=int)
    fused_pred[fused_anomalies] = 1

    print_evaluation("Autoencoder", y_test, ae_pred)
    print_evaluation("Isolation Forest", y_test, if_pred)
    print_evaluation("Score Fusion (AE + Isolation Forest)", y_test, fused_pred)

    # ROC needs raw scores, not the 0/1 predictions, higher = more anomalous
    plot_roc_curves(y_test, {
        "Autoencoder": ae_errors,
        "Isolation Forest": -if_scores,
        "Score Fusion": fused_scores,
    })