import time

import numpy as np
from fully_connected_layers import FullyConnectedLayers


def load_labels(path):
    with open(path, "rb") as f:
        f.read(8)
        return np.frombuffer(f.read(), dtype=np.uint8)


def load_imgs(path):
    with open(path, "rb") as f:
        _, n, rows, cols = np.frombuffer(f.read(16), dtype=">i4")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(n, rows * cols) / 255.0


def one_hot(labels, classes):
    y = np.zeros((len(labels), classes))
    y[np.arange(len(labels)), labels] = 1
    return y


def task_1_2():
    Wh = np.array(
        [
            [0.1, 0.1, -0.3],
            [0.1, 0.2, 0.0],
            [0.0, 0.7, 0.1],
            [0.2, 0.4, 0.0],
            [-0.3, 0.5, 0.1],
        ]
    )
    Wy = np.array(
        [
            [0.7, 0.9, -0.4, 0.8, 0.1],
            [0.8, 0.5, 0.3, 0.1, 0.0],
            [-0.3, 0.9, 0.3, 0.1, -0.2],
        ]
    )
    x = np.array([[0.5, 0.75, 0.1], [0.1, 0.3, 0.7], [0.2, 0.1, 0.6], [0.8, 0.9, 0.2]])
    y = np.array([[0.1, 1.0, 0.1], [0.5, 0.2, -0.5], [0.1, 0.3, 0.2], [0.7, 0.6, 0.2]])

    fcl = FullyConnectedLayers(alpha=0.01)
    fcl.add_layer_not_random(Wh)
    fcl.add_layer_not_random(Wy)

    print("ZADANIE 1")
    fcl.predict_matrix(x)

    print("ZADANIE 2")
    fcl.train(x, y, epochs=50, print_every=49)
    fcl.predict_matrix(x)


def task_colors():
    print("COLORS")
    train = np.loadtxt("training_colors.txt")
    test = np.loadtxt("test_colors.txt")
    ids = train[:, 3].astype(int)

    fcl = FullyConnectedLayers(alpha=0.05)
    fcl.add_layer(3)
    fcl.add_layer(8, weight_range=(-0.5, 1.0))
    fcl.add_layer(4, weight_range=(-0.5, 1.0))
    fcl.train(train[:, :3], one_hot(ids - 1, 4), epochs=500, print_every=100)

    correct = 0
    for row in test:
        if np.argmax(fcl.predict(row[:3])) + 1 == int(row[3]):
            correct += 1
    print("Accuracy:", correct / len(test) * 100, "%")


def task_mnist():
    n_train = [1000, 10000, 60000]
    neurons = [40, 100]
    for i in range(len(n_train)):
        x_train = load_imgs("data/MNIST/raw/train-images-idx3-ubyte")[: n_train[i]]
        y_train = one_hot(load_labels("data/MNIST/raw/train-labels-idx1-ubyte"), 10)[
            : n_train[i]
        ]
        x_test = load_imgs("data/MNIST/raw/t10k-images-idx3-ubyte")
        labels_test = load_labels("data/MNIST/raw/t10k-labels-idx1-ubyte")

        fcl = FullyConnectedLayers(alpha=0.005, dp=0.5)
        fcl.add_layer(784)
        fcl.add_layer(neurons[i > 0], weight_range=(-0.1, 0.1))
        fcl.add_layer(10, weight_range=(-0.1, 0.1))

        print(
            f"Alpha: {fcl.alpha}, {n_train[i]} training set, {len(x_test)} test set, "
            f"weights: <-0.1, 0.1>, {neurons[i > 0]} hidden units, dropout"
        )
        start = time.time()
        fcl.train(x_train, y_train, 350, 10, x_test, labels_test)
        print(f"Operation took {time.time() - start:.3f} seconds")

        fcl.save_weights("mnist_weights.npz")


def main():
    np.random.seed(0)
    task_1_2()
    task_colors()
    task_mnist()


if __name__ == "__main__":
    main()
