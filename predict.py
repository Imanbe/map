import argparse

import numpy as np

from analyze import load_data
from network import binary_cross_entropy, forward


def main():
    parser = argparse.ArgumentParser(description="Прогноз обученной моделью")
    parser.add_argument("--dataset", default="data_validation.csv", help="данные для прогноза")
    parser.add_argument("--model", default="model.npz", help="файл обученной модели")
    args = parser.parse_args()

    model = np.load(args.model)
    layers = len(model["sizes"]) - 1
    weights = [model[f"W{i}"] for i in range(layers)]
    biases = [model[f"b{i}"] for i in range(layers)]

    data, X, y = load_data(args.dataset)
    X = (X.to_numpy() - model["mean"]) / model["std"]
    y = y.to_numpy()

    probs = forward(X, weights, biases)[-1]
    predicted = probs.argmax(axis=1)

    print(f"Архитектура: {model['sizes'].tolist()}")
    print(f"Образцов: {len(y)}\n")
    print("     id  верно  прогноз  P(M)")
    for sample_id, true, pred, p in zip(data["id"][:10], y, predicted, probs[:, 1]):
        print(f"{sample_id:>9}  {'BM'[true]:^5}  {'BM'[pred]:^7}  {p:.3f}")

    print(f"\nОшибок: {(predicted != y).sum()} из {len(y)}")
    print(f"Точность: {(predicted == y).mean():.4f}")
    print(f"Бинарная кросс-энтропия: {binary_cross_entropy(probs, y):.4f}")


if __name__ == "__main__":
    main()
