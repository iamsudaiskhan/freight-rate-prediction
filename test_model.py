# made-up loads with a known price formula, because Spotter's data is not in the repo
import numpy as np
import pandas as pd
import pytest

import clean
import model
import predict
import validate

CITIES = {"A": (30, -95), "B": (41, -87), "C": (34, -118), "D": (40, -75), "E": (39, -86)}


def make_loads(n, start, end, cities="ABCD", seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end)
    df = pd.DataFrame({"date": np.sort(rng.choice(days, n))})
    pairs = np.array([rng.choice(list(cities), 2, replace=False) for _ in range(n)])
    for name, col in zip(["pickup", "delivery"], pairs.T):
        df[name] = col
        df[name + "_lat"] = [CITIES[c][0] for c in col]
        df[name + "_lon"] = [CITIES[c][1] for c in col]
    df["distance"] = rng.uniform(100, 2500, n)
    df["weight"] = rng.uniform(10000, 45000, n)
    df["equipment"] = rng.choice(["Dry Van", "Reefer", "Flatbed"], n)
    df["market_index"] = 1 + 0.1 * (df["date"] >= "2025-04-16")
    return df


def add_price(df, seed=1):
    noise = np.random.default_rng(seed).normal(0, 0.01, len(df))
    log_price = 1.5 + 0.9 * np.log(df["distance"]) + 0.12 * (df["equipment"] == "Reefer") + noise
    return df.assign(posted_rate=np.exp(log_price))


@pytest.fixture
def train():
    return add_price(make_loads(4000, "2025-01-01", "2025-10-31"))


def fit_and_predict(train, new):
    a, b = clean.prepare(train, new)
    return model.predict(model.fit(a, clean.get_cities(a, b)), b)


def test_finds_the_known_prices(train):
    new = add_price(make_loads(500, "2025-11-01", "2025-12-31", seed=2), seed=3)
    error = (fit_and_predict(train, new) / new["posted_rate"] - 1).abs()
    assert error.mean() < 0.02


def test_strange_prices_do_not_move_the_model(train):
    new = make_loads(200, "2025-11-01", "2025-12-31", seed=2)
    before = fit_and_predict(train, new)
    train.loc[train.index[::70], "posted_rate"] *= 5
    assert np.allclose(fit_and_predict(train, new), before, rtol=0.01)


def test_new_city_gets_a_sensible_price(train):
    new = add_price(make_loads(200, "2025-11-01", "2025-12-31", cities="ABE", seed=4))
    error = (fit_and_predict(train, new) / new["posted_rate"] - 1).abs()
    assert error.max() < 0.1


def test_bad_values_are_fixed(train):
    new = make_loads(50, "2025-11-01", "2025-12-31")
    train.loc[0, "weight"] *= -1
    new.loc[0, "weight"], new.loc[1, "weight"], new.loc[2, "market_index"] = -20000, np.nan, np.nan
    _, fixed = clean.prepare(train, new)
    assert fixed["weight"][0] == 20000
    assert fixed["weight"][1] == pytest.approx(train["weight"].abs().mean())
    assert not fixed[["weight", "market_index", "market", "jump"]].isna().any().any()


def test_market_jump_is_found_once():
    market = pd.Series(1.0, index=pd.date_range("2025-04-01", "2025-05-31"))
    market["2025-04-16":] += 0.1
    jumps = clean.find_jumps(market)
    assert list(jumps) == [pd.Timestamp("2025-04-16")]
    assert jumps[pd.Timestamp("2025-04-16")] == pytest.approx(0.1)


def test_quarter_end_climb():
    dates = pd.Series(pd.to_datetime(["2025-02-28", "2025-03-01", "2025-03-31", "2025-12-31"]))
    assert list(model.quarter_end(dates)) == [0, 0, 1, 1]


def test_validation_only_trains_on_the_past(train, monkeypatch):
    seen = {}

    def fake_prepare(a, b):
        seen["train"], seen["test"] = a["date"], b["date"]
        return clean.prepare(a, b)

    monkeypatch.setattr(validate, "prepare", fake_prepare)
    validate.test_from(9, train)
    assert seen["train"].max() < seen["test"].min()
    assert set(seen["test"].dt.month) == {9, 10}


def test_predict_writes_both_files(train, tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    val = make_loads(300, "2025-11-01", "2025-12-31", seed=5)
    val.insert(0, "load_id", [f"TE-{i:06d}" for i in range(1, 301)])
    dec = pd.DataFrame({"pickup": "A", "delivery": "B", "distance": 360.0, "equipment": "Dry Van",
                        "weight": 32000.0, "date": pd.date_range("2025-12-01", "2025-12-31")})
    tables = {"train_test": train, "validation": val, "december_chart_inputs": dec,
              "validation_predictions_template": val[["load_id"]].assign(predicted_rate="")}
    for name, df in tables.items():
        df.to_csv(data / f"{name}.csv", index=False)
    monkeypatch.chdir(tmp_path)
    predict.main()
    loads = pd.read_csv("validation_predictions.csv")
    december = pd.read_csv("december_predictions.csv")
    assert list(loads) == ["load_id", "predicted_rate"] and len(loads) == 300
    assert len(december) == 31 and (december["predicted_rate"] > 0).all()
