import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from clean import DATA, load_data
from model import find_near, make_features

train, val = load_data()

# final model: learn from all ten months, January to October
learn = train[train["ok"]]
cities = sorted(set(learn["pickup"]) | set(learn["delivery"]))
near = find_near(cities, train, val)
model = Ridge(alpha=1)
model.fit(make_features(learn, cities, near), np.log(learn["posted_rate"]))

# file 1: the 12,000 validation loads
val["predicted_rate"] = np.exp(model.predict(make_features(val, cities, near))).round(2)
val[["load_id", "predicted_rate"]].to_csv("validation_predictions.csv", index=False)
print("validation rows:", len(val), "missing:", val["predicted_rate"].isna().sum())

# file 2: one fixed load on each day of December
dec_file = DATA / "december_chart_inputs.csv"
dec = pd.read_csv(dec_file)
X = dec.copy()
X["date"] = pd.to_datetime(X["date"])
# this file has no market_index, so use that day's median from the validation loads
daily_index = val.groupby("date")["market_index"].median()
X["market_index"] = X["date"].map(daily_index).ffill()
dec["predicted_rate"] = np.exp(model.predict(make_features(X, cities, near))).round(2)
dec.to_csv(dec_file, index=False)
print("December:", dec["predicted_rate"].iloc[0], "to", dec["predicted_rate"].iloc[-1])