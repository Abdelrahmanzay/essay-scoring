# Guide to the essay scoring project

Read this with the code open. Every teammate should be able to explain each section.

## 1. The task

Input: an essay and its topic number. Output: a score on that topic's scale. We treat it as regression (predict a number, then round) because scores have an order: predicting 3 when the answer is 4 is better than predicting 0. A plain classifier would treat both mistakes the same.

## 2. Data (`aes/data.py`)

| Topic | Type | Score range | Average words |
|---|---|---|---|
| 1 | Letter about computers | 2 to 12 | 366 |
| 2 | Censorship in libraries | 1 to 6 | 381 |
| 3 to 6 | Answers about a reading text | 0 to 3 (topics 3, 4), 0 to 4 (topics 5, 6) | 95 to 153 |
| 7 | Story about patience | 0 to 30 | 168 |
| 8 | Story about laughter | 0 to 60 | 605 |

What happens to an essay:

1. Names were hidden in the dataset as tags such as `@PERSON1`. We turn them into normal words (`person`).
2. Repeated essays are removed (4 of them), because a copy in both training and test would leak the answer.
3. The score is scaled to 0 to 1 using the topic's range.
4. The data is split 70/15/15 into 9,080 training, 1,946 validation and 1,946 test essays, balanced by topic and score level. The split is saved in `data/splits.csv`, so all models see the same essays.

For the neural models, `TargetScaler` then standardises the target within each topic. Topic 8 scores sit in a narrow part of 0 to 60, so without this step the loss mostly ignored it. With this change and a separate output per topic, the text-only LSTM went from 0.661 to 0.700 validation QWK.

## 3. Models

### Essay length only

One linear regression per topic on the number of words. It reaches 0.612, which tells us how much of the score length alone explains. Any model we claim is good must beat it.

### Handcrafted features (`aes/features.py`)

17 numbers per essay, grouped by the qualities named in the project brief:

| Quality | Examples |
|---|---|
| Grammar | Misspelled words, sentences that start in lowercase, repeated punctuation |
| Vocabulary | Number of different words relative to length, long words, rare words |
| Coherence | Linking words, words shared between neighbouring sentences |
| Argument | Phrases such as "for example" and "the author", use of quotes |
| Length | Words, sentences |

Gradient boosting, fitted per topic, turns them into a score. These features are approximations: counting "for example" does not prove the argument is good.

### HMM (`aes/hmm.py`)

An HMM assumes each word is produced by a hidden state, and that the next state depends only on the current one. It has three tables: start probabilities, transitions between states, and the probability of each word in each state. Baum-Welch (a form of EM) learns them from essays.

An HMM gives the probability of a text, not a score, so we use it like this:

1. For each topic, essays are grouped into score bands. Neighbouring scores are joined until a band has at least 60 essays.
2. One HMM with 2 hidden states is trained per band, so there is an HMM for weak essays, one for average essays, and so on.
3. A new essay is run through every HMM of its topic with the forward algorithm.
4. Bayes' rule turns the likelihoods into a probability for each band, and the prediction is the weighted average of the band scores.

An HMM has no idea how long an essay should be. We added one factor, a normal distribution over log length for each band. It raised validation QWK from 0.524 to 0.715. Say this openly: much of the HMM's score comes from length. The hidden states add little as well, because a version with one state, which ignores word order, reached 0.713.

### RNN, GRU and LSTM with attention (`aes/recurrent.py`)

All three use the same network, and only the recurrent layer changes:

1. Each word becomes a 100-number GloVe vector.
2. One recurrent layer reads left to right and another reads right to left. Joining them gives each word context from both sides.
3. Attention gives every word a weight. The weights sum to 1, and the weighted sum is the essay's summary.
4. The summary is joined with the plain average, a topic vector and the 17 features, and two dense layers produce the score.

| Layer | Gates | What it does |
|---|---|---|
| RNN | none | Rewrites its whole memory at every word |
| GRU | update, reset | Learns how much old memory to keep |
| LSTM | input, forget, output | Like the GRU, with a separate memory cell |

Training uses mean squared error, dropout of 0.4 and early stopping on validation QWK. We trained each one twice:

| Test QWK | RNN | GRU | LSTM |
|---|---|---|---|
| Text only | 0.498 | 0.695 | 0.696 |
| Text plus handcrafted features | 0.740 | 0.747 | 0.737 |

The text-only row shows why gates were invented. Essays run to hundreds of words, and during training the error signal of a plain RNN fades over that distance (vanishing gradients). GRU and LSTM gates let it pass. With the features added, the three are too close to rank, since their 95% intervals overlap almost completely. The features supply what the plain RNN fails to learn.

### DistilBERT (`aes/transformer.py`)

DistilBERT is a smaller version of BERT, already trained on a large amount of English. We add one output neuron and continue training on essays (fine-tuning). The topic description is given as the first segment and the essay as the second.

We froze the embeddings and the first 3 of 6 layers because we trained on a CPU. Essays over 512 tokens are cut, which affects about 13% of the training essays.

## 4. Evaluation

QWK is the main metric because accuracy is misleading here. On topic 8, DistilBERT is exactly right only about 11% of the time because there are 61 possible scores, yet its QWK is about 0.71.

For comparison, the two human graders agree with each other at an average QWK of 0.757 on the same test essays. Do not say the model "beats humans". The model learned from the final scores and is compared with them, while the human figure compares two separate graders, so the two numbers measure different things.

The confusion matrices in `reports/figures/` show that almost all errors are next to the diagonal. They also show the main weakness: few predictions at the lowest and highest scores. Models trained on squared error move toward the average when extreme examples are rare. On the lowest quarter of the scale DistilBERT predicts about 14% of the scale too high, and on the highest quarter about 11% too low.

## 5. Robustness test (`scripts/robustness.py`)

We edited 40 test essays per topic and measured how far the predicted score moved, as a percentage of the scale.

| Edit | HMM | RNN | GRU | LSTM | DistilBERT |
|---|---|---|---|---|---|
| Words in random order | 0.0 | -1.1 | -1.8 | -1.7 | -19.3 |
| Sentences in random order | 0.0 | 0.0 | -0.2 | -0.1 | +0.1 |
| Second half deleted | -14.8 | -16.5 | -15.5 | -16.2 | -14.3 |
| First half pasted twice | -0.8 | -8.0 | -7.4 | -8.1 | -5.5 |
| Answer to a different topic | -25.5 | -2.1 | -0.8 | -1.8 | -1.9 |

The RNN, GRU and LSTM here are the versions with features.

This is the strongest slide in the project. With the words scrambled, the essay is unreadable, and only DistilBERT reacts clearly. With an answer to the wrong topic, only the HMM reacts, because its word probabilities are learned separately for each topic. No model notices scrambled sentences, so none of them really judges the structure of an argument.

## 6. Likely questions

**Why not use accuracy alone?** It counts a miss by 1 point and a miss by 10 points the same.

**How do you know there is no data leakage?** Duplicates are removed, the vocabulary and all scaling values come from training essays only, settings were chosen on validation, and a unit test checks that the three sets share no essay.

**Why is DistilBERT the best?** The other networks learned from 9,080 essays, starting from pretrained word vectors. DistilBERT had already learned English from far more text.

**Why does the plain RNN do so badly on text alone?** Vanishing gradients. See section 3.

**GRU or LSTM, which is better?** Here they are equal within the error margin. The GRU has fewer parameters.

**Why use an HMM for scoring at all?** It is the classical probabilistic approach, and it shows what can be done without a neural network. It is a better fit for labelling tasks such as part-of-speech tagging.

**Why does the simple feature model beat the text-only LSTM?** Length, spelling and vocabulary explain much of the score, and the features supply them directly.

**What does attention do?** It lets the model give some words more influence than others in the summary.

**Why one neural model for all topics?** Each topic has only 723 to 1,805 essays. A shared model learns general writing quality from all of them, and each topic still has its own output.

**Can students trick it?** Partly. See section 5.

**Is it fair?** We cannot tell from this data. It has no information about the writers, and the model copies any bias in the human scores.

**What would you improve?** Train all DistilBERT layers on a GPU, use a model that accepts longer texts, and add an off-topic detector.

## 7. Ideas for the final weeks

- Run the Kaggle notebook and compare the result with the 0.759 here.
- Average the predictions of DistilBERT and the GRU.
- Use the HMM as an off-topic check next to DistilBERT, since each catches what the other misses.
