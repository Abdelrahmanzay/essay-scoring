from itertools import product

import numpy as np
import pytest
import torch

from aes.config import RAW_FILE, SCORE_RANGE
from aes.data import TargetScaler, clean_text, load_split, scale, unscale
from aes.features import FEATURES, extract, misspelled_words
from aes.hmm import HMM, PAD, make_bands
from aes.metrics import per_topic, qwk
from aes.predictors import available, load
from aes.recurrent import CELLS, RecurrentScorer, batches, pad, reverse


def test_clean_text_replaces_tags():
    assert clean_text("Dear @CAPS1,  I met @PERSON2. It’s") == "Dear caps, I met person. It's"


@pytest.mark.parametrize("p", SCORE_RANGE)
def test_scaling_round_trip(p):
    low, high = SCORE_RANGE[p]
    assert [unscale(scale(s, p), p) for s in range(low, high + 1)] == list(range(low, high + 1))
    assert unscale(-1, p) == low and unscale(2, p) == high


def test_qwk_known_values():
    assert qwk([0, 1, 2, 3], [0, 1, 2, 3], 3) == pytest.approx(1)
    assert qwk([0, 1, 2, 3], [3, 2, 1, 0], 3) == pytest.approx(-1)
    near, far = qwk([0, 1, 2, 3], [0, 1, 2, 2], 3), qwk([0, 1, 2, 3], [0, 1, 2, 0], 3)
    assert near > far


def test_per_topic_accuracy():
    r = per_topic([0, 1, 2, 3], [0, 1, 2, 2], [3, 3, 3, 3])[3]
    assert r["accuracy"] == 0.75 and r["within_1"] == 1


@pytest.mark.parametrize("text", ["", "!!!", "word", "No full stop here", "a. b. c."])
def test_features_survive_odd_input(text):
    values = extract(text)
    assert list(values) == FEATURES and np.isfinite(list(values.values())).all()


def test_misspelling_detection():
    assert misspelled_words("the computr is helpfull and good") == ["computr", "helpfull"]


def test_reverse_keeps_padding_at_the_end():
    x = torch.tensor([[[1.], [2.], [3.], [0.]]])
    mask = torch.tensor([[True, True, True, False]])
    assert reverse(x, mask).flatten().tolist() == [3, 2, 1, 0]


def test_target_scaler_round_trip():
    scaler = TargetScaler([0, 0.5, 0.4], [1, 0.1, 0.2])
    values = scaler.transform([0.6, 0.2], [1, 2])
    assert values.tolist() == pytest.approx([1, -1])
    assert scaler.inverse(values, [1, 2]).tolist() == pytest.approx([0.6, 0.2])


def test_batches_cover_every_row_once():
    chunks = batches([5, 1, 9, 3, 7], 2, np.random.default_rng(0))
    assert sorted(np.concatenate(chunks)) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("cell", CELLS)
def test_recurrent_ignores_padding_and_attention_sums_to_one(cell):
    torch.manual_seed(0)
    model = RecurrentScorer(50, cell).eval()
    short, long = [3, 4, 5], list(range(2, 30))
    alone = model(pad([short]), torch.tensor([1]))
    both, weights = model(pad([short, long]), torch.tensor([1, 1]), return_attention=True)
    assert alone[0].item() == pytest.approx(both[0].item(), abs=1e-5)
    assert weights.sum(1).tolist() == pytest.approx([1, 1], abs=1e-5)
    assert weights[0, 3:].sum().item() == pytest.approx(0, abs=1e-6)


def test_hmm_likelihood_matches_brute_force():
    rng = np.random.default_rng(0)
    hmm = HMM(rng.dirichlet([1, 1]), rng.dirichlet([1, 1], 2), rng.dirichlet([1] * 4, 2))
    obs = np.array([[1, 3, 0, 2], [2, 1, PAD, PAD]])
    for row, value in zip(obs, hmm.log_likelihood(obs)):
        words = row[row >= 0]
        total = 0
        for path in product(range(2), repeat=len(words)):  # every possible state path
            p = hmm.start[path[0]] * np.prod([hmm.emit[k, w] for k, w in zip(path, words)])
            total += p * np.prod([hmm.trans[a, b] for a, b in zip(path, path[1:])])
        assert value == pytest.approx(np.log(total))


def test_hmm_training_improves_the_fit():
    obs, flat = np.random.default_rng(0).integers(0, 4, (30, 20)), np.full(4, 0.25)
    fits = [HMM.fit(obs, flat, 3, 0, rounds=k).log_likelihood(obs).sum() for k in (0, 2, 8)]
    assert fits == sorted(fits)


def test_bands_cover_every_score():
    scores = np.array([0] * 2 + [1] * 50 + [2] * 50 + [3] * 3)
    assert make_bands(scores, 20) == [[0, 1], [2, 3]]


@pytest.mark.skipif(not RAW_FILE.exists(), reason="data not downloaded")
def test_split_has_no_overlap():
    frames = load_split()
    texts = [set(f["text"]) for f in frames]
    assert not (texts[0] & texts[1] or texts[0] & texts[2] or texts[1] & texts[2])
    assert all(f["essay_set"].nunique() == 8 for f in frames)
    assert frames[0]["target"].between(0, 1).all()


@pytest.mark.parametrize("name", available())
def test_trained_models_rank_good_above_poor(name):
    poor = "computers is good i like them"
    good = " ".join(["Computers help people learn because they give quick access to information.",
                     "For example, students can read about distant countries and talk with "
                     "experts. However, people should also spend time outdoors with their "
                     "families."] * 8)
    low, high = load(name).predict([poor, good], [1, 1])
    assert 0 <= low < high <= 1
