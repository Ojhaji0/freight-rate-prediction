from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"


def clean(data, weight_median, market_median):
    data = data.copy()
    data["date"] = pd.to_datetime(data["date"])
    # some weights are negative (sign error), some are missing
    data["weight"] = data["weight"].abs().fillna(weight_median)
    data["market_index"] = data["market_index"].fillna(market_median)
    return data


def load_data():
    train = pd.read_csv(DATA / "train_test.csv")
    val = pd.read_csv(DATA / "validation.csv")

    # medians come from the training file only
    weight_median = train["weight"].abs().median()
    market_median = train["market_index"].median()
    train = clean(train, weight_median, market_median)
    val = clean(val, weight_median, market_median)

    # rows with an impossible rate per mile are not used for training
    per_mile = train["posted_rate"] / train["distance"]
    train["ok"] = per_mile.between(1.40, 4.00)
    return train, val


if __name__ == "__main__":
    train, val = load_data()
    month = train["date"].dt.to_period("M")
    print((~train["ok"]).groupby(month).agg(["sum", "mean"]))
    print(train["weight"].min(), val["weight"].min())
    print(train.isna().sum().sum(), val.isna().sum().sum())