import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def find_near(cities, train, val):
    """For each city the model has not seen, find the 3 closest known cities."""
    both = pd.concat([train, val])
    a = both[["pickup", "pickup_lat", "pickup_lon"]]
    b = both[["delivery", "delivery_lat", "delivery_lon"]]
    a.columns = b.columns = ["city", "lat", "lon"]
    place = pd.concat([a, b]).groupby("city").mean()
    near = {}
    for c in place.index.difference(cities):
        gap = ((place.loc[cities] - place.loc[c]) ** 2).sum(axis=1)
        near[c] = list(gap.nsmallest(3).index)
    return near


def city_columns(names, cities, near):
    """Known city: 1 in its own column. New city: 1/3 in each neighbour's column."""
    table = pd.DataFrame(0.0, index=cities + list(near), columns=cities)
    for c in cities:
        table.loc[c, c] = 1
    for c in near:
        table.loc[c, near[c]] = 1 / 3
    out = table.loc[names]
    out.index = names.index
    return out


def make_features(data, cities, near):
    X = pd.DataFrame(index=data.index)
    # the load: long trips cost less per mile, so distance gets a curve
    X["log_distance"] = np.log(data["distance"])
    X["log_distance_sq"] = X["log_distance"] ** 2
    X["weight"] = data["weight"] / 10000
    X["reefer"] = (data["equipment"] == "Reefer").astype(int)
    X["flatbed"] = (data["equipment"] == "Flatbed").astype(int)
    # time: slow rise over the year, market level, climb in the last 30 days of a quarter
    X["day"] = (data["date"] - pd.Timestamp("2025-01-01")).dt.days / 365
    X["market_index"] = data["market_index"]
    days_left = (data["date"] + pd.offsets.QuarterEnd(0) - data["date"]).dt.days
    X["quarter_push"] = (1 - days_left / 30).clip(lower=0)
    # place: pickup and delivery city
    pickup = city_columns(data["pickup"], cities, near)
    delivery = city_columns(data["delivery"], cities, near)
    return pd.concat([X, pickup.add_prefix("from_"), delivery.add_prefix("to_")], axis=1)


def fit(learn, cities, near):
    """Ridge regression on log(rate), so every effect is a percentage."""
    return Ridge(alpha=1).fit(make_features(learn, cities, near), np.log(learn["posted_rate"]))


def predict(model, data, cities, near):
    return np.exp(model.predict(make_features(data, cities, near)))


def city_list(data):
    return sorted(set(data["pickup"]) | set(data["delivery"]))