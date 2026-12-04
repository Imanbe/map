from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


FEATURES = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry",
    "fractal_dimension",
]
COLUMNS = ["id", "diagnosis"] + [
    f"{feature}_{group}"
    for group in ("mean", "se", "worst")
    for feature in FEATURES
]


def load_data(path):
    data = pd.read_csv(path, header=None, names=COLUMNS)

    X = data.drop(columns=["id", "diagnosis"]).astype(float)
    y = data["diagnosis"].map({"B": 0, "M": 1})
    return data, X, y


def plot_analysis(X, y, out_dir):
    """Сохраняет графики анализа данных в out_dir."""
    out_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(5, 4))
    plt.bar(["B", "M"], [(y == 0).sum(), (y == 1).sum()], color=["tab:green", "tab:red"])
    plt.title("Баланс классов")
    plt.ylabel("Количество образцов")
    plt.savefig(out_dir / "classes.png", dpi=120)

    features = ["concave_points_worst", "radius_mean", "texture_mean", "fractal_dimension_mean"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, feature in zip(axes.flat, features):
        ax.hist(X[feature][y == 0], bins=30, alpha=0.6, color="tab:green", label="B")
        ax.hist(X[feature][y == 1], bins=30, alpha=0.6, color="tab:red", label="M")
        ax.set_title(feature)
        ax.legend()
    fig.suptitle("Распределения признаков по классам")
    fig.tight_layout()
    fig.savefig(out_dir / "distributions.png", dpi=120)

    means = X[[f"{feature}_mean" for feature in FEATURES]]
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(means.corr(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90)
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    fig.colorbar(image)
    ax.set_title("Корреляция признаков (mean)")
    fig.tight_layout()
    fig.savefig(out_dir / "correlation.png", dpi=120)


def main():
    path = Path(__file__).parent / "data.csv"
    data, X, y = load_data(path)

    print(f"Образцов: {len(data)}")
    print(f"Признаков: {X.shape[1]}")
    print(f"Пропусков: {int(data.isna().sum().sum())}")
    print(f"Полных дубликатов строк: {int(data.duplicated().sum())}")
    print("\nКлассы:")
    for label, name in [(0, "B — доброкачественное"), (1, "M — злокачественное")]:
        count = int((y == label).sum())
        print(f"  {name}: {count} ({count / len(y):.1%})")

    print(f"\nРазмер X: {X.shape}")
    print(f"Размер y: {y.shape}")
    print("\nПервые пять образцов (часть столбцов):")
    print(data[["id", "diagnosis", "radius_mean", "texture_mean", "area_mean"]].head().to_string(index=False))

    print("\nСтатистика признаков:")
    print(X.describe().T[["mean", "std", "min", "max"]].round(4).to_string())

    plot_analysis(X, y, path.parent / "plots")
    print("\nГрафики сохранены в папку plots")


if __name__ == "__main__":
    main()
