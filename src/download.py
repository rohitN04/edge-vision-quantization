"""Fetch the four original Fashion-MNIST IDX files from the official zalandoresearch repository."""
import os
import urllib.request

BASE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    for f in FILES:
        p = os.path.join(DATA, f)
        if not os.path.exists(p):
            urllib.request.urlretrieve(BASE + f, p)
        print(f, os.path.getsize(p))
