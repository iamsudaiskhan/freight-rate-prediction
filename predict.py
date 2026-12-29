import pandas as pd

from clean import get_cities, load, prepare
from model import fit, predict


def save(input_file, pred, output_file):
    df = pd.read_csv(input_file)
    df["predicted_rate"] = pred
    df.to_csv(output_file, index=False)


def main():
    train, val, dec = load("train_test"), load("validation"), load("december_chart_inputs")
    # december has no market_index, prepare takes it from the validation days
    train, new = prepare(train, pd.concat([val, dec]))
    pred = predict(fit(train, get_cities(train, val)), new).round(2)
    n = len(val)
    save("data/validation_predictions_template.csv", pred[:n], "validation_predictions.csv")
    save("data/december_chart_inputs.csv", pred[n:], "december_predictions.csv")


if __name__ == "__main__":
    main()
