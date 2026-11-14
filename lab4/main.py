import numpy as np
import time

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
        e = np.exp(x - np.max(x, axis=1, keepdims=True))
        return e / np.sum(e, axis=1, keepdims=True)

    def dropout(self, x):
        self.mask = (np.random.rand(*x.shape) < self.dropout_percent).astype(float)
        x = x * self.mask
        x = x / self.dropout_percent
        return x

    def fit(self, input_vec, expected_vec):
        activations = [input_vec]
        cur = input_vec
        last = len(self.weights) - 1
        for i, w in enumerate(self.weights):
            cur = cur @ w.T
            if i != last:
                cur = self.tanh(cur)
                cur = self.dropout(cur)
            else:
                cur = self.softmax(cur)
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
                    * self.tanh_derivative(activations[k])
                    * self.mask
                )
            self.weights[k] = self.weights[k] - self.alpha * weight_delta

        return output

    def train(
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
                out = self.fit(input_mat_batch_sized, expected_mat_batch_sized)
                epoch_error += np.sum((out - expected_mat_batch_sized) ** 2)

                train_correct += np.sum(
                    np.argmax(out, axis=1)
                    == np.argmax(expected_mat_batch_sized, axis=1)
                )

            if epoch % print_every == 0 or epoch == epochs - 1:
                test_out = self.predict(x_test)

                test_correct = np.sum(np.argmax(test_out, axis=1) == labels_test)
                print(
                    f"Iter: {epoch} Error: {epoch_error / n:.6g} "
                    f"Train Accuracy: {train_correct} - {train_correct / n * 100:.3g}% "
                    f"Test Accuracy: {test_correct / len(x_test) * 100:.4g}"
                )

    def predict(self, input_mat):
        cur = input_mat
        for i, w in enumerate(self.weights):
            cur = cur @ w.T
            if i != len(self.weights) - 1:
                cur = self.tanh(cur)
            else:
                cur = self.softmax(cur)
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

def load_labels(path):
    with open(path, "rb") as f:
        magic_number, n = np.frombuffer(f.read(8), dtype=">i4")
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels


def load_imgs(path):
    with open(path, "rb") as f:
        magic_number, n, number_of_rows, number_of_cols = np.frombuffer(
            f.read(16), dtype=">i4"
        )
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n, number_of_rows * number_of_cols) / 255.0


def one_hot(labels, classes=10):
    y = np.zeros((len(labels), classes))
    y[np.arange(len(labels)), labels] = 1
    return y

def test3():
    alpha = 0.02
    n_train = [1000, 10000, 60000]
    epochs = 350
    neurons_in_hidden_layer = 100
    for i in range(len(n_train)):
        fcl = FullyConnectedLayers(alpha, dp=1.0)
        fcl.add_layer(784)
        fcl.add_layer(
            neurons_in_hidden_layer,
            weight_range=(-0.01, 0.01),
            activation_function=fcl.tanh,
        )
        fcl.add_layer(10, weight_range=(-0.01, 0.01))

        x_train = load_imgs("data/MNIST/raw/train-images-idx3-ubyte")[: n_train[i]]
        y_train = one_hot(load_labels("data/MNIST/raw/train-labels-idx1-ubyte"))[
            : n_train[i]
        ]
        x_test = load_imgs("data/MNIST/raw/t10k-images-idx3-ubyte")
        labels_test = load_labels("data/MNIST/raw/t10k-labels-idx1-ubyte")

        print(
            f"Alpha: {alpha}, {n_train[i]} training set, {len(x_test)} test set, "
            f"weights: <-0.1, 0.1>, {neurons_in_hidden_layer} hidden units, batch"
        )

        start = time.time()
        fcl.train(x_train, y_train, epochs, x_test, labels_test)
        print(f"Operation took {time.time() - start:.3f}seconds")

def test2():
    alpha = 0.1
    n_train = [1000, 10000, 60000]
    epochs = 350
    neurons_in_hidden_layer = [40, 100]
    for i in range(len(n_train)):
        fcl = FullyConnectedLayers(alpha)
        fcl.add_layer(784)
        fcl.add_layer(
            neurons_in_hidden_layer[i > 0],
            weight_range=(-0.1, 0.1),
            activation_function=fcl.relu,
        )
        fcl.add_layer(10, weight_range=(-0.1, 0.1))

        x_train = load_imgs("data/MNIST/raw/train-images-idx3-ubyte")[: n_train[i]]
        y_train = one_hot(load_labels("data/MNIST/raw/train-labels-idx1-ubyte"))[
            : n_train[i]
        ]
        x_test = load_imgs("data/MNIST/raw/t10k-images-idx3-ubyte")
        labels_test = load_labels("data/MNIST/raw/t10k-labels-idx1-ubyte")

        print(
            f"Alpha: {alpha}, {n_train[i]} training set, {len(x_test)} test set, "
            f"weights: <-0.1, 0.1>, {neurons_in_hidden_layer[i > 0]} hidden units, batch"
        )

        start = time.time()
        fcl.train(x_train, y_train, epochs, x_test, labels_test)
        print(f"Operation took {time.time() - start:.3f}seconds")

def main():
    test2()
    test3()

if __name__=="__main__":
    main()