import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
from tensorflow.keras.optimizers import Adam


class Autoencoder:
    # An autoencoder is a model that learns to compress its input down small
    # (the "bottleneck") and then rebuild it back to the original. If it's
    # only ever trained on normal data, it gets good at rebuilding normal
    # data but bad at rebuilding anomalies, so a high rebuild error = anomaly.
    def __init__(self, window_size, n_features, encoding_dims=(16, 8, 4), epochs=50, batch_size=32):
        self.window_size = window_size
        self.n_features = n_features
        # Layer sizes for the encoder, ending at the bottleneck
        self.encoding_dims = list(encoding_dims)
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = self.build_model()

    def build_model(self):
        # Input is a real sequence: (timesteps, features), not a flattened
        # vector, so each row in the window stays distinct and the LSTMs
        # carry information forward from one timestep to the next.
        input_layer = Input(shape=(self.window_size, self.n_features))

        # Encoder: LSTM layers shrink down to the bottleneck, then
        # RepeatVector turns that single summary back into a sequence
        x = input_layer
        for dim in self.encoding_dims[:-1]:
            x = LSTM(dim, activation='relu', return_sequences=True)(x)
        bottleneck_dim = self.encoding_dims[-1]
        encoded = LSTM(bottleneck_dim, activation='relu', return_sequences=False)(x)

        x = RepeatVector(self.window_size)(encoded)
        for dim in reversed(self.encoding_dims[:-1]):
            x = LSTM(dim, activation='relu', return_sequences=True)(x)
        decoded = TimeDistributed(Dense(self.n_features, activation='sigmoid'))(x)

        autoencoder = Model(inputs=input_layer, outputs=decoded)
        autoencoder.compile(optimizer=Adam(), loss='mse')
        return autoencoder

    def train(self, X_train, validation_data=None):
        # The target output is the same as the input (X_train, X_train)
        # because the model's whole job is to reconstruct what it was given
        history = self.model.fit(X_train, X_train,
                                 epochs=self.epochs,
                                 batch_size=self.batch_size,
                                 shuffle=True,
                                 validation_data=validation_data,
                                 verbose=1)
        return history

    def reconstruction_error(self, X):
        # Ask the model to rebuild X, then measure how wrong it was (MSE)
        X_pred = self.model.predict(X)
        # Average the squared error over both timesteps and features, so
        # each window still ends up as a single anomaly score
        mse = np.mean(np.power(X - X_pred, 2), axis=(1, 2))
        return mse

    def detect_anomalies(self, X, threshold):
        # Anything with a reconstruction error above the threshold is flagged
        errors = self.reconstruction_error(X)
        anomalies = np.where(errors > threshold)[0]
        return anomalies, errors


if __name__ == '__main__':
    from k8s_features import (ML_FEATURE_COLS, load_normal_and_attack_state,
                               split_normal_state, fit_scaler, to_ml_features)
    from evaluation import print_evaluation

    np.random.seed(42)
    normal_state, attack_state = load_normal_and_attack_state()
    # Train on one slice of normal data, test on a different slice plus the
    # attacks - testing on the same rows it trained on would be leakage
    normal_train, normal_test = split_normal_state(normal_state)
    scaler = fit_scaler(normal_train)

    X_train = to_ml_features(normal_train, scaler)
    ae = Autoencoder(window_size=1, n_features=len(ML_FEATURE_COLS),
                      encoding_dims=(4, 2), epochs=20, batch_size=64)
    ae.train(X_train)

    train_errors = ae.reconstruction_error(X_train)
    threshold = train_errors.mean() + 4 * train_errors.std()
    print(f"Autoencoder threshold set to {threshold:.4f} "
          f"(train error mean={train_errors.mean():.4f}, std={train_errors.std():.4f})")

    # Real labels: held-out normal rows are 0, every row in Attacks/ is 1
    y_true = np.array([0] * len(normal_test) + [1] * len(attack_state))
    X_all = np.vstack([to_ml_features(normal_test, scaler), to_ml_features(attack_state, scaler)])
    anomalies, errors = ae.detect_anomalies(X_all, threshold)
    pred = np.zeros(len(X_all), dtype=int)
    pred[anomalies] = 1

    print_evaluation("Autoencoder", y_true, pred)
