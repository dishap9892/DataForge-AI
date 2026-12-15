"""Small helpers used by every step."""
import re
import unicodedata
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent   # the DataForge-AI folder
SOURCE = ROOT / "data" / "source"               # downloaded files
PREPARED = ROOT / "data" / "prepared"           # files we create
RESULTS = ROOT / "results"                      # numbers and reports


def config():
    """Read the settings from config.yaml."""
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_csv(path):
    """Read a CSV and keep empty text as "" instead of 'missing'."""
    return pd.read_csv(path, keep_default_na=False)


def normalise(text):
    """Make texts comparable: same unicode form, lowercase, no punctuation."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())
