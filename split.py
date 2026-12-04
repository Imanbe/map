import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Разделение данных на обучающую и проверочную части")
    parser.add_argument("--dataset", default="data.csv", help="исходный CSV без заголовка")
    parser.add_argument("--valid_part", type=float, default=0.2, help="доля проверочной части")
    parser.add_argument("--seed", type=int, default=42, help="seed перемешивания")
    args = parser.parse_args()

    data = pd.read_csv(args.dataset, header=None, dtype=str)
    order = np.random.default_rng(args.seed).permutation(len(data))
    valid_size = round(len(data) * args.valid_part)
    valid = data.iloc[order[:valid_size]]
    train = data.iloc[order[valid_size:]]

    out_dir = Path(args.dataset).parent
    train.to_csv(out_dir / "data_training.csv", header=False, index=False)
    valid.to_csv(out_dir / "data_validation.csv", header=False, index=False)

    for name, part in [("Обучающая", train), ("Проверочная", valid)]:
        share_m = (part[1] == "M").mean()
        print(f"{name}: {len(part)} образцов, M: {share_m:.1%}")


if __name__ == "__main__":
    main()
