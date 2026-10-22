import numpy as np


class FullyConnectedLayers:
    def __init__(self, alpha=0.01) -> None:
        self.weights = []
        self.input_size = None
        self.activations = []
        self.alpha = alpha
        pass

    def relu(self, x):
        return np.maximum(x, 0)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def predict(self, input_vec):
        if not self.weights:
            return input_vec
        current_input = input_vec
        for i in range(self.weights.__len__()):
            w = self.weights[i]
            if w.shape[1] != current_input.shape[0]:
                print("Couldn't do this operation: dimensions mismatch")
                return 0
            current_input = w @ current_input
            if i != self.weights.__len__() - 1:
                current_input = self.relu(current_input)
        return current_input

    def predict_matrix(self, input_mat):
        for i, x in enumerate(input_mat):
            res = self.predict(x)
            print(f"Seria: {i + 1}\n{res}")

    def fit(self, input_vec, expected_vec):
        activations = [input_vec]
        cur = input_vec
        last = len(self.weights) - 1

        for i, w in enumerate(self.weights):
            cur = w @ cur
            if i != last:
                cur = self.relu(cur)
            activations.append(cur)

        output = cur
        N = len(expected_vec)
        delta = 2 / N * (output - expected_vec)

        for k in reversed(range(len(self.weights))):
            weight_delta = np.outer(delta, activations[k])
            if k > 0:
                delta = (self.weights[k].T @ delta) * self.relu_derivative(
                    activations[k]
                )
            self.weights[k] = self.weights[k] - self.alpha * weight_delta

        return output

    def train(self, input_mat, expected_mat, epochs=50, show_epochs=(1, 50)):
        if len(input_mat) != len(expected_mat):
            print("Len mismatch x and y")
            return
        for epoch in range(1, epochs + 1):
            epoch_error = 0.0
            outputs = []
            for i in range(len(input_mat)):
                out = self.fit(input_mat[i], expected_mat[i])
                outputs.append(out)
                epoch_error += np.sum((out - expected_mat[i]) ** 2)
            if epoch in show_epochs:
                print(f"Epoch {epoch}, error: {epoch_error}")
                for i, out in enumerate(outputs):
                    print(f"  Seria {i + 1}: {out}")

    def load_weights(self, file_name):
        data = np.load(file_name)
        self.weights = [data[key] for key in data.files]
        self.input_size = self.weights[0].shape[1] if self.weights else None

    def save_weights(self, file_name):
        np.savez(file_name, *self.weights)

    def add_layer_not_random(self, w, activation_function=None):
        self.weights.append(w)
        self.activations.append(activation_function)

    def add_layer(self, n, weight_range=(-1.0, 1.0), activation_function=None):
        if n <= 0:
            raise ValueError("n must be positive")
        if self.input_size is None:
            self.input_size = n
            return

        n_prev = self.weights[-1].shape[0] if self.weights else self.input_size
        low, high = weight_range
        self.weights.append(np.random.uniform(low, high, size=(n, n_prev)))
        self.activations.append(activation_function)
