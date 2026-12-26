import pandas as pd

from clean import load_data
from model import city_list, find_near, fit, predict

train, val = load_data()
good = train[train["ok"]]
month = good["date"].dt.month


def score(data, pred):
    miss = pred - data["posted_rate"]
    pct = (miss.abs() / data["posted_rate"]).mean() * 100
    return {"MAE $": round(miss.abs().mean(), 2), "average miss $": round(miss.mean(), 2), "error %": round(pct, 2)}


# 1. time splits: always learn from the past, test on the next two months
rows = {}
for last in [4, 6, 8]:
    learn = good[month <= last]
    test = good[(month > last) & (month <= last + 2)]
    name = f"learn months 1-{last}, test {last + 1}-{last + 2}"

    per_mile = (learn["posted_rate"] / learn["distance"]).groupby(learn["equipment"]).median()
    rows[name + " | simple"] = score(test, test["equipment"].map(per_mile) * test["distance"])

    cities = city_list(learn)
    near = find_near(cities, train, val)
    rows[name + " | model"] = score(test, predict(fit(learn, cities, near), test, cities, near))
print(pd.DataFrame(rows).T.to_string())

# 2. new cities: hide every 8th city from training, then test on its loads
learn, test = good[month <= 8], good[month >= 9]
cities = city_list(learn)
hidden = cities[::8]
known = [c for c in cities if c not in hidden]
seen = learn[~learn["pickup"].isin(hidden) & ~learn["delivery"].isin(hidden)]
exam = test[test["pickup"].isin(hidden) | test["delivery"].isin(hidden)]
near = find_near(known, train, val)
model = fit(seen, known, near)
no_help = {c: [] for c in near}
full_near = find_near(cities, train, val)
print("\nhidden cities:", ", ".join(hidden), "| loads:", len(exam))
print("city known     MAE $", score(exam, predict(fit(learn, cities, full_near), exam, cities, full_near))["MAE $"])
print("3 neighbours   MAE $", score(exam, predict(model, exam, known, near))["MAE $"])
print("no city effect MAE $", score(exam, predict(model, exam, known, no_help))["MAE $"])