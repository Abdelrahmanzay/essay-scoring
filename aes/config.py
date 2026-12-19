"""Paths and the facts about each ASAP essay topic ("prompt")."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "data" / "training_set_rel3.tsv"
SPLIT_FILE = ROOT / "data" / "splits.csv"
MODEL_DIR = ROOT / "models"
PRED_DIR = ROOT / "reports" / "predictions"
FIG_DIR = ROOT / "reports" / "figures"
SEED = 42

# set id -> (lowest score, highest score) on the official rubric
SCORE_RANGE = {1: (2, 12), 2: (1, 6), 3: (0, 3), 4: (0, 3),
               5: (0, 4), 6: (0, 4), 7: (0, 30), 8: (0, 60)}

TOPIC = {
    1: "Letter: do computers help or harm people?",
    2: "Persuasive essay: censorship in libraries",
    3: "Reading response: how the setting affects the cyclist",
    4: "Reading response: why the author ends the story this way",
    5: "Reading response: the mood of the memoir",
    6: "Reading response: obstacles to docking airships on a skyscraper",
    7: "Story: a time someone was patient",
    8: "Story: laughter in a relationship",
}
