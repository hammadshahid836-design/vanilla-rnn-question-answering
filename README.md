# Vanilla RNN Question Answering

A from-scratch **question answering** system built with a plain PyTorch `nn.RNN` — no pretrained embeddings, no transformers, no shortcuts. Every piece of the NLP pipeline (tokenization, vocabulary building, indexing, custom `Dataset`/`DataLoader`) is implemented by hand, followed by a small RNN trained to predict single-word answers to factual questions.

## 🎯 What it does

Given a factual question like *"What is the largest planet in our solar system?"*, the model predicts a single-word answer (*"jupiter"*) by treating answer prediction as a **classification problem over the entire vocabulary** — the RNN encodes the question, and a final linear layer scores every vocabulary word as a candidate answer.

### Example

![Example prediction](figures/example_prediction.png)

> The model also supports an **"I don't know" fallback** — if the softmax confidence for the top predicted word falls below a threshold (default 0.4), it returns `"IDK"` instead of guessing.

## 📊 Dataset

![Dataset statistics](figures/dataset_stats.png)

A custom CSV of factual question–answer pairs (`100_Unique_QA_Dataset.csv`), covering geography, science, literature, and history trivia — e.g. capitals, discoveries, authors, and physical constants. Answers are single words or short hyphenated tokens (e.g. `Harper-Lee`).

## 🏗️ Architecture

![Architecture diagram](figures/architecture_diagram.png)

A minimal, from-scratch RNN pipeline:

1. **Custom tokenizer** — lowercases text and strips punctuation (`.`, `,`, `?`, `!`), then splits on whitespace
2. **Custom vocabulary** — built from scratch by scanning every question and answer in the dataset, mapping each unique token to an integer ID, with an `<UNK>` token (index 0) for unseen words at inference time
3. **`Embedding(326, 50)`** — maps each token ID to a 50-dimensional learned vector
4. **`nn.RNN(50, 64, batch_first=True)`** — a single-layer vanilla RNN that processes the question token-by-token, producing a final hidden state that summarizes the whole question
5. **`Linear(64, 326)`** — projects the RNN's final hidden state onto a score for every word in the vocabulary
6. **Softmax + argmax** — converts scores to probabilities; the highest-probability word is the predicted answer, with an "IDK" fallback if confidence is too low

**Design notes:**
- **Answers are treated as single tokens**, not generated sequences — this is a classification model over the vocabulary, not a sequence-to-sequence generator. It's why the whole answer (even multi-word ones, if any existed) is predicted as one shot rather than word-by-word.
- **Custom `Dataset`/`DataLoader`** (`batch_size=1`) — since questions and answers have variable token lengths and no padding is implemented, each example is processed individually rather than batched.

## 📈 Training

![Training loss](figures/training_loss_log.png)

- **Optimizer:** Adam (`lr=0.001`)
- **Loss:** Cross-entropy (over the full vocabulary)
- **Epochs:** 30
- **Batch size:** 1

| Epoch | Loss | Epoch | Loss |
|---|---|---|---|
| 1 | 526.63 | 16 | 21.24 |
| 5 | 266.84 | 20 | 11.12 |
| 10 | 82.37 | 25 | 6.03 |
| 15 | 25.72 | 30 | **3.73** |

Loss drops smoothly and monotonically across all 30 epochs (shown log-scale above to make the later-epoch convergence visible) — with only 90 training examples and no validation split, the model is expected to essentially memorize the training set rather than generalize broadly, which is consistent with a from-scratch educational RNN rather than a production QA system.

## 📁 Notebook

[`notebooks/vanilla_rnn_question_answering.ipynb`](notebooks/vanilla_rnn_question_answering.ipynb)

## 🛠️ Tech Stack

- **PyTorch** — `nn.Embedding`, `nn.RNN`, `nn.Linear`, `Dataset`/`DataLoader`, `nn.CrossEntropyLoss`, `Adam`
- **Pandas** — loading and iterating over the QA dataset

## 🚀 Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/vanilla-rnn-question-answering.git
   cd vanilla-rnn-question-answering
   ```

2. Install dependencies:
   ```bash
   pip install torch pandas jupyter
   ```

3. Add your own copy of `100_Unique_QA_Dataset.csv` (question, answer columns) and update the file path in the notebook.

4. Launch Jupyter and run the notebook:
   ```bash
   jupyter notebook
   ```

## ⚠️ Limitations

- **Tiny dataset** (90 Q&A pairs) — this is a learning/demo project, not a robust QA system. It will only reliably answer questions very close to its training set.
- **No validation set** — training loss is the only signal tracked; there's no held-out evaluation, so the numbers above describe fit to the training data, not generalization.
- **Single-word answers only** — the architecture can't generate multi-word or free-form answers, since it predicts one vocabulary word per question.
- **Vanilla RNN, not LSTM/GRU** — plain RNNs are prone to vanishing gradients on longer sequences; fine here given short questions, but a limiting choice for longer or more complex inputs.

## 🔮 Future Improvements

- Swap `nn.RNN` for `nn.LSTM` or `nn.GRU` for better handling of longer questions
- Add a train/validation split to measure real generalization
- Support multi-word answers via sequence generation (encoder-decoder / seq2seq) instead of single-token classification
- Pad and batch sequences properly (with `pack_padded_sequence`) to train with larger batch sizes
- Expand the dataset significantly — 90 examples is enough to demonstrate the pipeline, not to build a general-purpose QA model

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
