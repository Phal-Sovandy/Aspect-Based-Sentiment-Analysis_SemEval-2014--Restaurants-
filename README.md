# Aspect-Based Sentiment Analysis on SemEval-2014 Restaurants

Given a restaurant review, find **what** the writer talks about (the aspects) and **how they feel** about each one.

```
The food was great but the service was painfully slow.
  food                 positive
  service              negative

The waiter forgot our drinks and the pasta was cold.
  waiter               negative
  drinks               neutral
  pasta                negative

We went there last Friday.
  -> no aspects found
```

These are real outputs of the final pipeline (BERT finds the aspects, then BERT classifies each one). It is not perfect:

```
Prices are a bit high, though the sushi is worth it.
  Prices               negative
  sushi                negative    <- should be positive
```

## Tasks

1. **Aspect extraction**: tag every word as `B` (start of an aspect), `I` (inside an aspect) or `O` (not an aspect).
   ```
   The  fish  tacos  were  great
   O    B     I      O     O
   ```
2. **Aspect sentiment classification**: given a sentence and one of its aspects, predict positive, negative or neutral.

Three types of model are compared on both tasks:

| | Aspect extraction | Sentiment classification |
|---|---|---|
| Traditional ML | CRF (hand-made word features + POS tags) | Linear SVM (TF-IDF on the words around the aspect) |
| BiLSTM | BiLSTM + Linear, GloVe 300d | BiLSTM + aspect-aware additive attention (ATAE-LSTM style), GloVe 300d |
| BERT | `bert-base-uncased` + token classification | `bert-base-uncased` with input `[CLS] sentence [SEP] aspect [SEP]` |

## Results

Test set: 305 sentences and 356 aspects for classification (10% held out, seed 67).

**Aspect extraction** (exact span match)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| CRF | 0.821 | 0.728 | 0.772 |
| BiLSTM + Linear | 0.791 | 0.811 | 0.801 |
| BERT | **0.841** | **0.864** | **0.852** |

**Sentiment classification**

| Model | Accuracy | Macro-F1 |
|---|---|---|
| SVM | 0.685 | 0.565 |
| BiLSTM + Attention | 0.711 | 0.620 |
| BERT | **0.815** | **0.742** |

**Full pipeline** (extract, then classify; a prediction counts only if both the span and the sentiment are right): F1 **0.700**

![Confusion matrices](results/figures/confusion_matrices.png)

Things worth knowing from the results:

- **GloVe helps the BiLSTM a lot.** With random embeddings the BiLSTM tagger scored 0.758 F1, below the CRF; with GloVe it reaches 0.801.
- **Neutral is the hardest class** for every model.
- **Sentences with mixed sentiment** ("great food, awful service") are much harder. BERT drops from 0.84 to 0.74 accuracy on them, the SVM from 0.73 to 0.53.
- **Multi-word aspects** are harder to extract: BERT recall is 0.90 on single-word aspects and 0.76 on multi-word ones.

## Data

[SemEval-2014 Task 4](https://alt.qcri.org/semeval2014/task4/), restaurant domain. The file used is `Restaurants_Train_v2.xml`, which contains 3,041 sentences and 3,693 aspect terms.

- The XML is used instead of the CSV version because the CSV drops the 1,020 sentences that have no aspect. The extraction model needs to see those, or it learns that every sentence contains an aspect.
- The released test files have no gold sentiment labels, so the training file is split 80/10/10 into train, validation and test, **by sentence** (all aspects of a sentence stay in the same split).
- `conflict` labels (2.5%) are kept for extraction and dropped for classification.

The data is not included in this repository. Put the SemEval-2014 files in `data/raw/`.

## Project structure

```
absa_restaurants.ipynb   everything: exploration, preparation, 6 models, evaluation, demo
data/raw/                SemEval-2014 files (not in the repo)
models/                  saved models (the BERT ones are not in the repo, see below)
results/                 test scores as CSV
results/figures/         confusion matrices, extraction scores
requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
```

Then open `absa_restaurants.ipynb` and run all cells. On first run it also downloads:

- the NLTK part-of-speech tagger (small)
- GloVe `glove-wiki-gigaword-300` through gensim (about 376 MB)
- `bert-base-uncased` from Hugging Face (about 440 MB)

A GPU is strongly recommended for the BERT models; on an RTX 5060 Ti each one trains in a few minutes.

The BERT models are not in the repository because each one is around 420 MB, over GitHub's 100 MB file limit. Running section 6 of the notebook recreates them in `models/`.

**Note:** the setup cell sets `USE_HUB_KERNELS=NO`. Without it, recent versions of `transformers` try to download extra code from Hugging Face during `model.train()` and fail.

## References

- Pontiki et al., 2014. *SemEval-2014 Task 4: Aspect Based Sentiment Analysis.*
- Bahdanau, Cho & Bengio, 2014. *Neural Machine Translation by Jointly Learning to Align and Translate.*
- Pennington, Socher & Manning, 2014. *GloVe: Global Vectors for Word Representation.*
- Wang et al., 2016. *Attention-based LSTM for Aspect-level Sentiment Classification.*
- Devlin et al., 2019. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.*
