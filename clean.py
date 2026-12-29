import pandas as pd


def load(name):
    return pd.read_csv(f"data/{name}.csv", parse_dates=["date"])


def daily_market(train, new):
    both = pd.concat([train, new])
    return both.groupby("date")["market_index"].mean()


def find_jumps(market):
    # compare each day with the same weekday last week
    change = market - market.shift(7)
    jumps = {}
    i = 7
    while i < len(market):
        if abs(change.iloc[i]) > 0.05:
            jumps[market.index[i]] = change.iloc[i:i + 7].mean()
            # the next 7 days would show the same jump again
            i += 8
        else:
            i += 1
    return jumps


def jump_level(market):
    level = pd.Series(0.0, index=market.index)
    for day, size in find_jumps(market).items():
        level[level.index >= day] += size
    return level


def clean(df, market, mean_weight):
    df = df.copy()
    # negative weights are sign mistakes
    df["weight"] = df["weight"].abs().fillna(mean_weight)
    df["market"] = df["date"].map(market)
    df["jump"] = df["date"].map(jump_level(market))
    # the december file has no market_index
    if "market_index" not in df:
        df["market_index"] = df["market"]
    df["market_index"] = df["market_index"].fillna(df["market"])
    df["route"] = df["pickup"] + "-" + df["delivery"]
    return df


def prepare(train, new):
    market = daily_market(train, new)
    # mean weight from train only
    mean_weight = train["weight"].abs().mean()
    return clean(train, market, mean_weight), clean(new, market, mean_weight)


def get_cities(*tables):
    df = pd.concat(tables)
    pickup = df[["pickup", "pickup_lat", "pickup_lon"]]
    delivery = df[["delivery", "delivery_lat", "delivery_lon"]]
    pickup.columns = delivery.columns = ["city", "lat", "lon"]
    cities = pd.concat([pickup, delivery]).drop_duplicates("city")
    return cities.sort_values("city").reset_index(drop=True)


def print_problems(name, df):
    print(name, df.shape, df["date"].min().date(), "to", df["date"].max().date())
    print("  negative weight:", (df["weight"] < 0).sum())
    print("  missing weight:", df["weight"].isna().sum())
    print("  missing market_index:", df["market_index"].isna().sum())


def main():
    train, val = load("train_test"), load("validation")
    print_problems("train", train)
    print_problems("validation", val)
    new_cities = set(get_cities(val)["city"]) - set(get_cities(train)["city"])
    print("cities not in train:", sorted(new_cities))
    for day, size in find_jumps(daily_market(train, val)).items():
        print("market jump", day.date(), round(size, 3))


if __name__ == "__main__":
    main()
