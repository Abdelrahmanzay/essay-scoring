"""Fetch the ASAP essays and the GloVe vectors into data/.

The official source is https://www.kaggle.com/c/asap-aes (needs a Kaggle login).
This script uses a public GitHub copy of the same file.
"""
import urllib.request

from aes.config import RAW_FILE, ROOT

FILES = {
    RAW_FILE: "https://raw.githubusercontent.com/Turanga1/Automated-Essay-Scoring/HEAD/training_set_rel3.tsv",
    ROOT / "data" / "glove-wiki-gigaword-100.gz":
        "https://github.com/RaRe-Technologies/gensim-data/releases/download/"
        "glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz",
}


def main():
    for path, url in FILES.items():
        if path.exists():
            print("already there:", path.name)
            continue
        print("downloading", path.name)
        path.parent.mkdir(exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.replace(path)


if __name__ == "__main__":
    main()
