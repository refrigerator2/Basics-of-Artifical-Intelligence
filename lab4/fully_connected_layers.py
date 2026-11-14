import numpy as np


class FullyConnectedLayers:
    def __init__(self, alpha=0.01, dp=0.5) -> None:
        self.weights = []
        self.input_size = None
        self.activations = []
        self.alpha = alpha
        self.dropout_percent = dp
        self.mask = None
        pass

    def relu(self, x):
        return np.maximum(x, 0)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def sigmoid_derivative(self, x):
        return x * (1 - x)

    def tanh(self, x):
        return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))

    def tanh_derivative(self, x):
        return 1 - x**2

    def softmax(self, x):
        return np.exp(x) / sum(np.exp(x))

    def dropout(self, x):
        self.mask = (np.random.rand(*x.shape) < self.dropout_percent).astype(float)
        x = x * self.mask
        x = x / self.dropout_percent
        return x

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
                cur = self.dropout(cur)
            activations.append(cur)

        output = cur
        N = len(expected_vec)
        delta = 2 / N * (output - expected_vec)

        for k in reversed(range(len(self.weights))):
            weight_delta = np.outer(delta, activations[k])
            if k > 0:
                delta = (
                    (self.weights[k].T @ delta)
                    * self.relu_derivative(activations[k])
                    * self.mask
                )
            self.weights[k] = self.weights[k] - self.alpha * weight_delta

        return output

    def train(
        self, input_mat, expected_mat, epochs, x_test, labels_test, print_every=10
    ):
        if len(input_mat) != len(expected_mat):
            print("Len mismatch x and y")
            return
        n = len(input_mat)
        for epoch in range(epochs):
            epoch_error = 0.0
            train_correct = 0
            for i in range(n):
                out = self.fit(input_mat[i], expected_mat[i])
                epoch_error += np.sum((out - expected_mat[i]) ** 2)
                if np.argmax(out) == np.argmax(expected_mat[i]):
                    train_correct += 1

            if epoch % print_every == 0 or epoch == epochs - 1:
                test_correct = 0
                for i in range(len(x_test)):
                    if np.argmax(self.predict(x_test[i])) == labels_test[i]:
                        test_correct += 1
                print(
                    f"Iter: {epoch} Error: {epoch_error / n:.6g} "
                    f"Train Accuracy: {train_correct} - {train_correct / n * 100:.3g}% "
                    f"Test Accuracy: {test_correct / len(x_test) * 100:.4g}"
                )

    def fit_batch(self, input_vec, expected_vec):
        activations = [input_vec]
        cur = input_vec
        last = len(self.weights) - 1
        for i, w in enumerate(self.weights):
            cur = cur @ w.T
            if i != last:
                cur = self.relu(cur)
                cur = self.dropout(cur)
            activations.append(cur)

        output = cur
        N = expected_vec.shape[1]
        batch_size = len(input_vec)
        delta = 2 / N * (output - expected_vec) / batch_size

        for k in reversed(range(len(self.weights))):
            weight_delta = delta.T @ activations[k]
            if k > 0:
                delta = (
                    (delta @ self.weights[k])
                    * self.relu_derivative(activations[k])
                    * self.mask
                )
            self.weights[k] = self.weights[k] - self.alpha * weight_delta

        return output

    def train_batch(
        self,
        input_mat,
        expected_mat,
        epochs,
        x_test,
        labels_test,
        batch_size=100,
        print_every=10,
    ):
        if len(input_mat) != len(expected_mat):
            print("Len mismatch x and y")
            return
        n = len(input_mat)
        for epoch in range(epochs):
            epoch_error = 0.0
            train_correct = 0
            for i in range(0, n, batch_size):
                input_mat_batch_sized = input_mat[i : i + batch_size]
                expected_mat_batch_sized = expected_mat[i : i + batch_size]
                out = self.fit_batch(input_mat_batch_sized, expected_mat_batch_sized)
                epoch_error += np.sum((out - expected_mat[i]) ** 2)

                train_correct += np.sum(
                    np.argmax(out, axis=1)
                    == np.argmax(expected_mat_batch_sized, axis=1)
                )

            if epoch % print_every == 0 or epoch == epochs - 1:
                test_out = self.predict_batch(x_test)

                test_correct = np.sum(np.argmax(test_out, axis=1) == labels_test)
                print(
                    f"Iter: {epoch} Error: {epoch_error / n:.6g} "
                    f"Train Accuracy: {train_correct} - {train_correct / n * 100:.3g}% "
                    f"Test Accuracy: {test_correct / len(x_test) * 100:.4g}"
                )

    def predict_batch(self, input_mat):
        cur = input_mat
        for i, w in enumerate(self.weights):
            cur = cur @ w.T
            if i != len(self.weights) - 1:
                cur = self.relu(cur)
        return cur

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
