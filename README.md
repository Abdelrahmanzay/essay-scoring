# Automated essay scoring

This project reads a student essay and predicts the score a human grader would give it. It compares all five architectures from the project brief (HMM, RNN, GRU, LSTM, transformer) with two baselines on the ASAP dataset (12,976 essays, 8 topics), and includes a web demo.

## Results on the test set

The test set has 1,946 essays that were not used for training or for choosing settings. Each figure is the average over the eight topics.

| Model | QWK | 95% interval | Exact accuracy | Within 1 point |
|---|---|---|---|---|
| Essay length only | 0.612 | 0.579 to 0.636 | 45.6% | 79.8% |
| Handcrafted features, gradient boosting | 0.718 | 0.691 to 0.737 | 48.7% | 81.7% |
| HMM | 0.706 | 0.679 to 0.725 | 49.8% | 81.5% |
| RNN, plus features | 0.740 | 0.714 to 0.756 | 49.7% | 82.0% |
| GRU, plus features | 0.747 | 0.721 to 0.764 | 50.5% | 82.4% |
| LSTM, plus features | 0.737 | 0.710 to 0.754 | 49.2% | 82.5% |
| Transformer (DistilBERT) | 0.759 | 0.734 to 0.777 | 51.4% | 83.6% |

The RNN, GRU and LSTM are bidirectional, use attention and also receive the handcrafted features. Reading the text alone, they score 0.498, 0.695 and 0.696.

QWK (quadratic weighted kappa) measures agreement with the human score. 1 is perfect, 0 is chance level, and large mistakes cost more than small ones.

![All models](reports/figures/qwk_overall.png)

![QWK by topic](reports/figures/qwk_by_topic.png)

## Setup

Use Python 3.11 or newer in a new virtual environment, and run every command from this folder.

```
pip install -r requirements.txt
python -m scripts.download_data
```

The official data source is the [ASAP competition on Kaggle](https://www.kaggle.com/c/asap-aes). The script uses a public GitHub copy and also downloads GloVe word vectors (128 MB), which only the RNN, GRU and LSTM training needs.

The trained models are in `models/`. DistilBERT comes as a separate file: unzip `distilbert-model.zip` in this folder, so that `models/transformer/config.json` exists. Without it, everything still runs with the other models.

If scikit-learn 1.9.1 will not install on your machine, install another version and run `python -m scripts.train_baselines` to rebuild the two baselines.

## Use it

```
streamlit run app.py                                              # web demo
python -m scripts.evaluate                                        # tables and figures
python -m scripts.robustness                                      # edited-essay checks
python -m pytest                                                  # unit tests
```

## Train it again

```
python -m scripts.train_baselines                                 # 1 minute
python -m scripts.train_hmm                                       # 6 minutes
python -m scripts.train_recurrent --cell rnn                      # 4 to 12 minutes each on a CPU
python -m scripts.train_recurrent --cell gru
python -m scripts.train_recurrent --cell lstm                     # add --text-only to leave out the features
python -m scripts.train_transformer --epochs 3 --freeze 3 --micro 8 --lr 5e-5
```

The last command took 100 minutes on a 2-core server CPU. To train all of DistilBERT on a free GPU, use `notebooks/train_on_kaggle.ipynb`.

## Files

| Path | Contents |
|---|---|
| `aes/data.py` | Cleaning, score scaling, the train/validation/test split |
| `aes/features.py` | 17 handcrafted features |
| `aes/baseline.py` | The two baselines |
| `aes/hmm.py` | HMM scorer with Baum-Welch training |
| `aes/recurrent.py` | RNN, GRU and LSTM with attention |
| `aes/transformer.py` | DistilBERT scorer |
| `aes/metrics.py` | QWK, accuracy, within 1 point, mean error |
| `scripts/` | Training, evaluation and robustness commands |
| `app.py` | Web demo |
| `reports/` | Saved results, predictions and figures |
| `docs/GUIDE.md` | How everything works, with likely discussion questions |

## Limits

- It only knows the eight ASAP topics, written by US students in grades 7 to 10.
- It pulls extreme essays toward the middle: weak essays score a little too high and strong ones a little too low.
- Except for the HMM, the models hardly notice an essay that answers a different topic, so a person should review scores before they count.
