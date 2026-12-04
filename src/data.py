from pathlib import Path
from urllib.request import urlretrieve

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "shakespeare.txt"

if not DATA_PATH.exists():
    urlretrieve(DATA_URL, DATA_PATH)

text = DATA_PATH.read_text(encoding="utf-8")

print(f"Total characters: {len(text):,}")
print(f"First 200 characters:\n{text[:200]}")

__all__ = ["text"]
