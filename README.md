# Freight rate prediction

[![tests](https://github.com/iamsudaiskhan/freight-rate-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/iamsudaiskhan/freight-rate-prediction/actions/workflows/tests.yml)

This predicts `posted_rate` for the 12,000 loads in `validation.csv` (November and December 2025). The model is trained on 48,000 loads from January to October 2025. In six tests on future months, the average error was 3.56%, or 1.22% without the strange prices.

The one-page report is in [report.pdf](report.pdf).

## Running it

The data files are not in this repo. Copy `train_test.csv`, `validation.csv`, `validation_predictions_template.csv` and `december_chart_inputs.csv` into `data/` first. I used Python 3 with the versions in `requirements.txt`.

```bash
pip install -r requirements.txt
python clean.py
python validate.py
python predict.py
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

`clean.py` prints the data problems, `validate.py` tests the model, and `predict.py` writes the predictions. The model is in `model.py`. `score.py` came with the assessment and I did not change it.

The tests use made-up loads with a known price formula, so they run without the data:

```bash
pip install pytest
python -m pytest
```

## Model

It is a linear regression on the log of the price. The inputs are distance, weight, truck type, date, `market_index`, the two cities and the route. I used the log because the effects are percentages: a Reefer costs about 12% more than a Dry Van on short and long trips alike.

## Validation

The real task is to predict two future months, so I tested the same way. I trained on the months before April and predicted April and May, then moved one month forward, six times in total. A random split would mix future loads into training and make the error look too low.

| Mean of 6 tests | All loads | Without strange prices |
| --- | --- | --- |
| MAPE | 3.56% | 1.22% |
| MAE | $81.69 | $29.10 |

| Test months | All loads (MAPE) | Without strange prices |
| --- | --- | --- |
| April, May | 3.86% | 1.29% |
| May, June | 3.52% | 1.23% |
| June, July | 3.31% | 1.23% |
| July, August | 3.49% | 1.20% |
| August, September | 3.44% | 1.19% |
| September, October | 3.74% | 1.20% |

I picked the model with these same six tests, so the real error can be a bit higher.

## Data problems

About 1.4% of the prices are roughly 2 to 6 times too high or too low. I looked for a reason in the other columns and did not find one. They get zero weight in training, which is 677 loads in the final model, but they are still counted in the "All loads" column.

Some weights are negative (292 in train, 145 in validation), so I took the absolute value. Missing weights are filled with the training mean.

I did not use `quote_signal`. In some months it goes up with the price per mile, in others it goes down, and in August there is no link at all.

`market_index` jumps on 16 April, 25 July and 3 October. Prices react to a jump more strongly than to normal changes, so the jumps have their own column.

Eight cities are only in the validation file. Their effect is estimated from the cities near them on the map.

## December

![Predicted December price for one fixed trip, from about $842 to about $886](scorer_results/candidate_december.png)

One fixed trip, Lexington to Fort Wayne, where only the date changes. The price climbs towards the end of the quarter, as it did in March, June and September.

## Limits

There is only one year of data. Prices climbed at the end of March, June and September, and I assume December does the same, but I have no earlier December to check it with.
