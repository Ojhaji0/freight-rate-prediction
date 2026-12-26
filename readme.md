# Freight rate prediction

Predicts the posted rate of a truck load. Ridge regression on log(rate), with
features for distance, weight, equipment, time and city.

## Results

Each test learns from the past and predicts the next two months of 2025.

| Learn from | Test on | Simple model error | This model error | This model MAE |
|---|---|---|---|---|
| Jan to Apr | May, Jun | 8.93% | 1.65% | $40.19 |
| Jan to Jun | Jul, Aug | 7.96% | 1.98% | $46.08 |
| Jan to Aug | Sep, Oct | 8.09% | 1.75% | $40.05 |

The simple model is the median rate per mile for each equipment type.

## Files

- `clean.py` loads and cleans the data
- `model.py` builds the features and the model
- `validate.py` reproduces the results above
- `predict.py` trains on January to October and writes both prediction files
- `score.py` is Spotter's format check and chart
- `validation_predictions.csv` holds the 12,000 predicted rates
- `scorer_results/candidate_december.png` is the December chart

## Run it

Needs Python 3.9 or newer. Put the assessment CSV files in `data/`:
`train_test.csv`, `validation.csv` and `december_chart_inputs.csv`.

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python validate.py
python predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

On Mac or Linux, activate with `source .venv/bin/activate`.