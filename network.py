import numpy as np

import activations as act
import loss


class Network:
    """A two-layer fully connected network: ReLU hidden layer, sigmoid output.

    Inputs are column-major: X has shape (input_size, num_samples).
    """

    def __init__(self, input_size, hidden_size, output_size, seed=None):
        rng = np.random.default_rng(seed)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # He initialization for the ReLU layer, Xavier for the sigmoid layer
        self.W1 = rng.standard_normal((hidden_size, input_size)) * np.sqrt(2 / input_size)
        self.B1 = np.zeros((hidden_size, 1))
        self.W2 = rng.standard_normal((output_size, hidden_size)) * np.sqrt(1 / hidden_size)
        self.B2 = np.zeros((output_size, 1))

    def forward(self, X):
        self.z1 = self.W1 @ X + self.B1
        self.a1 = act.relu(self.z1)
        self.z2 = self.W2 @ self.a1 + self.B2
        self.a2 = act.sigmoid(self.z2)
        return self.a2

    def backward(self, X, Y):
        m = X.shape[1]

        # sigmoid + binary cross-entropy simplifies to a2 - Y
        dz2 = self.a2 - Y
        self.dW2 = (dz2 @ self.a1.T) / m
        self.dB2 = np.sum(dz2, axis=1, keepdims=True) / m

        da1 = self.W2.T @ dz2
        dz1 = da1 * act.relu_der(self.z1)
        self.dW1 = (dz1 @ X.T) / m
        self.dB1 = np.sum(dz1, axis=1, keepdims=True) / m

    def update(self, learning_rate):
        self.W1 -= learning_rate * self.dW1
        self.B1 -= learning_rate * self.dB1
        self.W2 -= learning_rate * self.dW2
        self.B2 -= learning_rate * self.dB2

    def train(self, X, Y, learning_rate, epochs, print_every=1000):
        history = []
        for i in range(epochs):
            self.forward(X)
            loss_value = loss.binary_cross_entropy(self.a2, Y)
            history.append(loss_value)
            if print_every and i % print_every == 0:
                print(f"epoch {i:>6}  loss {loss_value:.6f}")
            self.backward(X, Y)
            self.update(learning_rate)
        return history

    def predict(self, X, threshold=0.5):
        return (self.forward(X) >= threshold).astype(int)
