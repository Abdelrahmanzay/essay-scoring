"""Handcrafted features for the four qualities in the project brief."""
import re
from functools import lru_cache

import numpy as np
import pandas as pd
from spellchecker import SpellChecker
from wordfreq import zipf_frequency

DICTIONARY = SpellChecker()
# Real words, or leftovers of the dataset's anonymisation, that the dictionary lacks.
ALLOWED = {"num", "caps", "etc", "webcam", "webcams", "texting", "cyber", "mph", "tech",
           "blog", "blogs", "online", "internet", "website", "websites", "saeng"}
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
CONNECTIVES = {"however", "therefore", "because", "although", "furthermore", "moreover",
               "first", "second", "third", "finally", "then", "next", "also", "while",
               "since", "thus", "meanwhile", "instead", "after", "before", "when", "so"}
ARGUMENT = ["i think", "i believe", "in my opinion", "for example", "for instance",
            "in conclusion", "the author", "reason", "shows", "such as", "according to",
            "evidence", "should", "this means", "as a result", "on the other hand"]
STOP = {"the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for", "with",
        "is", "are", "was", "were", "be", "been", "it", "its", "that", "this", "i", "you",
        "he", "she", "they", "we", "his", "her", "their", "my", "your", "as", "by", "from",
        "have", "has", "had", "do", "does", "did", "not", "would", "can", "will", "if", "so"}

# Which feature belongs to which quality. The demo uses this to group feedback.
GROUPS = {
    "Length": ["log_words", "sentences"],
    "Grammar": ["misspelled_rate", "lowercase_start_rate", "repeated_punct_rate", "comma_rate"],
    "Vocabulary": ["root_ttr", "avg_word_length", "long_word_rate", "rare_word_rate"],
    "Coherence": ["connective_rate", "sentence_overlap", "avg_sentence_length",
                  "sentence_length_std"],
    "Argument": ["argument_rate", "quote_rate", "question_rate"],
}
FEATURES = [name for names in GROUPS.values() for name in names]


@lru_cache(maxsize=200_000)
def _zipf(word):
    """How common a word is in English: 0 = unknown, about 7 = 'the'."""
    return zipf_frequency(word, "en")


def misspelled_words(text):
    """Words missing from the dictionary. Capitalised words are skipped as likely names."""
    words = [w for w in WORD.findall(text)
             if w.islower() and len(w) > 2 and "'" not in w and w not in ALLOWED]
    unknown = DICTIONARY.unknown(words)
    return [w for w in words if w in unknown]


def split_sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if WORD.search(s)]


def extract(text):
    words = [w.lower() for w in WORD.findall(text)]
    sentences = split_sentences(text)
    n, s = max(len(words), 1), max(len(sentences), 1)
    lengths = [len(WORD.findall(x)) for x in sentences] or [0]
    content = [{w.lower() for w in WORD.findall(x)} - STOP for x in sentences]
    overlap = [len(a & b) / max(min(len(a), len(b)), 1) for a, b in zip(content, content[1:])]
    lowered = text.lower()
    return {
        "log_words": np.log1p(len(words)),
        "sentences": len(sentences),
        "misspelled_rate": len(misspelled_words(text)) / n,
        "lowercase_start_rate": sum(x.lstrip("\"' ")[:1].islower() for x in sentences) / s,
        "repeated_punct_rate": len(re.findall(r"[!?,]{2,}|\s[,.!?]", text)) / s,
        "comma_rate": text.count(",") / n,
        "root_ttr": len(set(words)) / np.sqrt(n),
        "avg_word_length": sum(map(len, words)) / n,
        "long_word_rate": sum(len(w) >= 7 for w in words) / n,
        "rare_word_rate": sum(1.5 <= _zipf(w) < 4 for w in words) / n,
        "connective_rate": sum(w in CONNECTIVES for w in words) / n,
        "sentence_overlap": float(np.mean(overlap)) if overlap else 0.0,
        "avg_sentence_length": float(np.mean(lengths)),
        "sentence_length_std": float(np.std(lengths)),
        "argument_rate": sum(lowered.count(p) for p in ARGUMENT) / n,
        "quote_rate": text.count('"') / n,
        "question_rate": text.count("?") / s,
    }


def feature_frame(texts):
    return pd.DataFrame([extract(t) for t in texts], columns=FEATURES)
