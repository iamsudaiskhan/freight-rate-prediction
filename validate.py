# train on the months before m, test on m and m+1, for m = April to September
import pandas as pd

from clean import get_cities, load, prepare
from model import fit, predict


def score(real, pred):
    error = (pred - real).abs()
    # strange prices fall outside this range
    ok = (real / pred).between(0.6, 1.6)
    return {
        "mape_all": (error / real).mean() * 100,
        "mae_all": error.mean(),
        "mape_ok": (error / real)[ok].mean() * 100,
        "mae_ok": error[ok].mean(),
        "strange": (~ok).sum(),
    }


def test_from(m, data):
    month = data["date"].dt.month
    train, test = prepare(data[month < m], data[month.isin([m, m + 1])])
    model = fit(train, get_cities(train, test))
    return score(test["posted_rate"], predict(model, test))


def main():
    data = load("train_test")
    results = pd.DataFrame({f"{m}-{m + 1}": test_from(m, data) for m in range(4, 10)}).T
    results.loc["mean"] = results.mean()
    print(results.round(2))
    results.round(4).to_csv("validation_results.csv", index_label="months")


if __name__ == "__main__":
    main()
