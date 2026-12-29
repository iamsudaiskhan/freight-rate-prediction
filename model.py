import numpy as np
import pandas as pd

MILES = [120, 200, 350, 600, 1000, 1700]
WEIGHTS = [1.5, 2, 2.5, 3, 3.5, 4, 4.5]  # in 10,000 lb


def bends(x, points):
    # lets the slope change after each point
    return [np.maximum(x - p, 0) for p in points]


def quarter_end(date):
    # 0 on the 1st of the month, 1 on the last day, only in Mar, Jun, Sep, Dec
    progress = (date.dt.day - 1) / (date.dt.days_in_month - 1)
    return (progress * date.dt.month.isin([3, 6, 9, 12])).to_numpy()


def trip_features(df):
    dist = np.log(df["distance"].to_numpy())
    weight = df["weight"].to_numpy() / 10000
    return [dist, weight] + bends(dist, np.log(MILES)) + bends(weight, WEIGHTS)


def market_features(df):
    # 6.6 is log of about 735 miles, a typical trip
    long = np.log(df["distance"].to_numpy()) - 6.6
    market, jump = df["market"].to_numpy(), df["jump"].to_numpy()
    own = df["market_index"].to_numpy() - market
    return [market, market * long, jump, jump * long, own]


def truck_and_date_features(df):
    reefer = (df["equipment"] == "Reefer").to_numpy(float)
    flatbed = (df["equipment"] == "Flatbed").to_numpy(float)
    months = (df["date"] - pd.Timestamp("2025-01-01")).dt.days.to_numpy() / 30.4
    q = quarter_end(df["date"])
    return [reefer, flatbed, months, q, q ** 2, q * reefer, q * flatbed]


def city_features(df, cities):
    # a city counts the same as pickup or delivery
    names = cities["city"].to_numpy()
    pickup = df["pickup"].to_numpy()[:, None] == names
    delivery = df["delivery"].to_numpy()[:, None] == names
    return pickup.astype(float) + delivery


def make_X(df, cities):
    columns = [np.ones(len(df))] + trip_features(df)
    columns += market_features(df) + truck_and_date_features(df)
    return np.column_stack(columns + [city_features(df, cities)])


def city_penalty(cities):
    # nearby cities get similar effects, so a new city borrows from its neighbours
    lat = cities["lat"].to_numpy()
    lon = cities["lon"].to_numpy() * 0.8
    d2 = (lat[:, None] - lat) ** 2 + (lon[:, None] - lon) ** 2
    K = 0.03 ** 2 * np.exp(-d2 / (2 * 9 ** 2)) + 0.05 ** 2 + 0.0012 ** 2 * np.eye(len(cities))
    return 0.0145 ** 2 * np.linalg.inv(K)


def make_penalty(size, cities):
    n = len(cities)
    penalty = np.eye(size) * 1e-6
    penalty[-n:, -n:] = city_penalty(cities)
    return penalty


def tukey_weights(error):
    cutoff = 4.685 * np.median(np.abs(error)) / 0.6745
    return np.where(np.abs(error) < cutoff, (1 - (error / cutoff) ** 2) ** 2, 0)


def robust_ridge(X, y, penalty):
    w = np.ones(len(y))
    for _ in range(25):
        Xw = X.T * w
        coef = np.linalg.solve(Xw @ X + penalty, Xw @ y)
        error = y - X @ coef
        w = tukey_weights(error)
    return coef, error


def route_effect(route, error):
    # the 2.5 pulls routes with few loads towards 0
    groups = pd.Series(error).groupby(route.to_numpy())
    return groups.sum() / (groups.count() + 2.5)


def recent_shift(date, error):
    last_days = date > date.max() - pd.Timedelta(days=14)
    return error[last_days.to_numpy()].mean()


def fit(train, cities):
    X = make_X(train, cities)
    y = np.log(train["posted_rate"].to_numpy())
    coef, error = robust_ridge(X, y, make_penalty(X.shape[1], cities))

    # normal load = formula within about 10% of the price
    ok = np.abs(error) < 0.1
    print(f"trained on {len(train)} loads, {(~ok).sum()} strange prices ignored")
    train, error = train[ok], error[ok]
    route = route_effect(train["route"], error)
    error = error - train["route"].map(route).to_numpy()
    shift = recent_shift(train["date"], error)
    return {"coef": coef, "route": route, "shift": shift, "cities": cities}


def predict(model, df):
    route = df["route"].map(model["route"]).fillna(0).to_numpy()
    log_price = make_X(df, model["cities"]) @ model["coef"]
    return np.exp(log_price + route + model["shift"])
