"""STEP 2: load the BANKING77 files and check they are what we expect."""
from dataforge.common import SOURCE, read_csv


def load(name):
    path = SOURCE / name
    if not path.exists():
        raise SystemExit(f"Missing file: {path}\nDownload it and put it in data/source.")
    df = read_csv(path)
    if len(df.columns) != 2:
        raise SystemExit(f"{name} should have 2 columns, found {list(df.columns)}")
    df.columns = ["text", "label"]   # the same two names everywhere
    return df


if __name__ == "__main__":
    train = load("train.csv")
    test = load("test.csv")
    print("Train rows:", len(train))
    print("Test rows:", len(test))
    print("Number of intents:", train.label.nunique())
    print(train.head().to_string(index=False))
    print("STEP 2 OK")
