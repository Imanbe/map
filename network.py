import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def softmax(z):
    exp = np.exp(z - z.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def init_params(sizes, rng):
    """Веса по Xavier uniform, смещения нулями. sizes — числа нейронов, например [30, 24, 24, 2]."""
    weights, biases = [], []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        limit = np.sqrt(6 / (n_in + n_out))
        weights.append(rng.uniform(-limit, limit, (n_in, n_out)))
        biases.append(np.zeros(n_out))
    return weights, biases


def forward(X, weights, biases):
    """Прямой проход. Возвращает выходы всех слоёв, последний — вероятности классов."""
    activations = [X]
    for W, b in zip(weights[:-1], biases[:-1]):
        activations.append(sigmoid(activations[-1] @ W + b))
    activations.append(softmax(activations[-1] @ weights[-1] + biases[-1]))
    return activations


def binary_cross_entropy(probs, y):
    """Бинарная кросс-энтропия по вероятности класса M (y: 0 — B, 1 — M)."""
    p = np.clip(probs[:, 1], 1e-15, 1 - 1e-15)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def backward(activations, y, weights):
    """Обратное распространение. Возвращает градиенты потерь по весам и смещениям."""
    delta = (activations[-1] - np.eye(2)[y]) / len(y)
    grads_w, grads_b = [], []
    for i in reversed(range(len(weights))):
        grads_w.insert(0, activations[i].T @ delta)
        grads_b.insert(0, delta.sum(axis=0))
        if i > 0:
            a = activations[i]
            delta = (delta @ weights[i].T) * a * (1 - a)
    return grads_w, grads_b


def evaluate(X, y, weights, biases):
    """Потери и точность модели на наборе данных."""
    probs = forward(X, weights, biases)[-1]
    return binary_cross_entropy(probs, y), (probs.argmax(axis=1) == y).mean()
