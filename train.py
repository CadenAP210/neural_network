import numpy as np

from network import Network

# XOR: each column is one sample
X = np.array([[0, 0, 1, 1],
              [0, 1, 0, 1]])
Y = np.array([[0, 1, 1, 0]])

if __name__ == "__main__":
    net = Network(input_size=2, hidden_size=16, output_size=1, seed=42)
    net.train(X, Y, learning_rate=0.1, epochs=10000)

    print("\nprobabilities:", np.round(net.forward(X), 3))
    print("predictions:  ", net.predict(X))
    print("targets:      ", Y)
