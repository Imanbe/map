import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analyze import load_data
from network import backward, evaluate, forward, init_params


def plot_curves(history, path):
    """Сохраняет и показывает кривые потерь и точности."""
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, key, title in [(ax_loss, "loss", "Потери"), (ax_acc, "acc", "Точность")]:
        ax.plot(history[key], label=f"training {key}")
        ax.plot(history[f"val_{key}"], "--", label=f"validation {key}")
        ax.set_title(title)
        ax.set_xlabel("Эпоха")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Обучение многослойного персептрона")
    parser.add_argument("--train", default="data_training.csv", help="обучающая выборка")
    parser.add_argument("--valid", default="data_validation.csv", help="проверочная выборка")
    parser.add_argument("--layer", type=int, nargs="+", default=[24, 24], help="размеры скрытых слоёв")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42, help="seed весов и перемешивания батчей")
    parser.add_argument("--model", default="model.npz", help="куда сохранить модель")
    args = parser.parse_args()

    _, X_train, y_train = load_data(args.train)
    _, X_valid, y_valid = load_data(args.valid)
    X_train, y_train = X_train.to_numpy(), y_train.to_numpy()
    X_valid, y_valid = X_valid.to_numpy(), y_valid.to_numpy()

    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    X_train = (X_train - mean) / std
    X_valid = (X_valid - mean) / std
    print(f"x_train shape : {X_train.shape}")
    print(f"x_valid shape : {X_valid.shape}")

    rng = np.random.default_rng(args.seed)
    sizes = [X_train.shape[1], *args.layer, 2]
    weights, biases = init_params(sizes, rng)

    history = {"loss": [], "val_loss": [], "acc": [], "val_acc": []}
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(X_train))
        for start in range(0, len(order), args.batch_size):
            batch = order[start:start + args.batch_size]
            activations = forward(X_train[batch], weights, biases)
            grads_w, grads_b = backward(activations, y_train[batch], weights)
            for i in range(len(weights)):
                weights[i] -= args.learning_rate * grads_w[i]
                biases[i] -= args.learning_rate * grads_b[i]

        loss, acc = evaluate(X_train, y_train, weights, biases)
        val_loss, val_acc = evaluate(X_valid, y_valid, weights, biases)
        for key, value in zip(history, (loss, val_loss, acc, val_acc)):
            history[key].append(value)
        print(f"epoch {epoch:02d}/{args.epochs} - loss: {loss:.4f} - val_loss: {val_loss:.4f}"
              f" - acc: {acc:.4f} - val_acc: {val_acc:.4f}")

    print(f"> saving model '{args.model}' to disk...")
    np.savez(
        args.model,
        sizes=sizes, mean=mean, std=std,
        **{f"W{i}": W for i, W in enumerate(weights)},
        **{f"b{i}": b for i, b in enumerate(biases)},
    )
    plot_curves(history, Path(args.model).parent / "plots" / "learning_curves.png")


if __name__ == "__main__":
    main()
