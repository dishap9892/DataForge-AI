# Import the libraries we need. An error here means an install failed.
import pandas as pd
import sklearn
import datasketch
from sentence_transformers import SentenceTransformer

print("pandas", pd.__version__)
print("scikit-learn", sklearn.__version__)
print("datasketch", datasketch.__version__)

# Download a small model that turns a sentence into numbers (an "embedding").
model = SentenceTransformer("all-MiniLM-L6-v2")
vector = model.encode("Where is my card?")

print("Numbers in one embedding:", len(vector))
print("SETUP OK")