from fully_connected_layers import FullyConnectedLayers
import numpy as np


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


def main():
    fcl = FullyConnectedLayers()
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

    print("ZADANIE 1")
    fcl.add_layer_not_random(Wh)
    fcl.add_layer_not_random(Wy)
    fcl.predict_matrix(x)

    y = np.array([[0.1, 1.0, 0.1], [0.5, 0.2, -0.5], [0.1, 0.3, 0.2], [0.7, 0.6, 0.2]])

    print("ZADANIE 2")
    fcl.train(x, y, 50)

    fcl = FullyConnectedLayers()
    x = np.loadtxt("training_colors.txt")
    x = x[:, :3]
    y = np.loadtxt("training_colors.txt")
    for i in y:
        id = int(i[3]) - 1
        i[::] = 0
        i[id] = 1
    print("ZADANIE 3")
    fcl.add_layer(3)
    fcl.add_layer(5)
    fcl.add_layer(4)
    fcl.train(x, y, 500)
    test = np.loadtxt("test_colors.txt")
    correct = 0
    for row in test:
        predicted = np.argmax(fcl.predict(row[:3])) + 1
        if predicted == row[3]:
            correct += 1

    print("Accuracy:", correct / len(test) * 100, "%")

    fcl = FullyConnectedLayers()
    fcl.add_layer(784)
    fcl.add_layer(40, weight_range=(-0.1, 0.1), activation_function=fcl.relu)
    fcl.add_layer(10, weight_range=(-0.1, 0.1))
    x_train = load_imgs("data/MNIST/raw/train-images-idx3-ubyte")
    y_train = one_hot(load_labels("data/MNIST/raw/train-labels-idx1-ubyte"))
    x_test = load_imgs("data/MNIST/raw/t10k-images-idx3-ubyte")
    labels_test = load_labels("data/MNIST/raw/t10k-labels-idx1-ubyte")
    fcl.train(x_train, y_train, 300, show_epochs=(1, 30))
    correct = 0
    for i in range(len(x_test)):
        if np.argmax(fcl.predict(x_test[i])) == labels_test[i]:
            correct += 1
    print("Accuracy:", correct / len(x_test) * 100, "%")


if __name__ == "__main__":
    main()
