# Neural Network From Scratch

A small fully connected neural network written in pure NumPy, without ML frameworks. Forward pass, backpropagation and gradient descent are all implemented by hand.

## Architecture

```
input (2) -> dense -> ReLU (16) -> dense -> sigmoid (1)
```

- **Loss:** binary cross-entropy
- **Optimizer:** full-batch gradient descent
- **Initialization:** He for the ReLU layer, Xavier for the sigmoid layer

Data is column-major: `X` has shape `(features, samples)`.

## Project layout

| File | Contents |
| --- | --- |
| `network.py` | `Network` class: `forward`, `backward`, `update`, `train`, `predict` |
| `activations.py` | sigmoid, ReLU, softmax and their derivatives |
| `loss.py` | MSE and binary cross-entropy |
| `train.py` | Trains the network on XOR |

## Usage

```bash
pip install -r requirements.txt
python train.py
```

Example output:

```
epoch   9000  loss 0.000719

probabilities: [[0.001 0.999 1.    0.   ]]
predictions:   [[0 1 1 0]]
targets:       [[0 1 1 0]]
```

## The math

With a sigmoid output and binary cross-entropy loss, the output-layer error simplifies to:

```
dZ2 = A2 - Y
dW2 = dZ2 · A1ᵀ / m
dZ1 = (W2ᵀ · dZ2) ⊙ ReLU'(Z1)
dW1 = dZ1 · Xᵀ / m
```
