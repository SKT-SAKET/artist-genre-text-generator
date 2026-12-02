import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# 1. Load dataset, tokenizer, and trained models
df = pd.read_csv("data/artists-data.csv").dropna(subset=["Artist", "Genres"]).copy()
corpus = [
    f"<start> {row['Artist'].strip().lower()} | {row['Genres'].replace(';', ',').lower()} <end>"
    for _, row in df.iterrows()
]
existing_artists = set(df["Artist"].str.strip().str.lower())

with open("models/tokenizer.pkl", "rb") as f:
    meta = pickle.load(f)

tokenizer = meta["tokenizer"]
max_seq_len = meta["max_seq_len"]
index_to_char = {v: k for k, v in tokenizer.word_index.items()}

models = {
    "RNN": tf.keras.models.load_model("models/rnn_model.keras"),
    "LSTM": tf.keras.models.load_model("models/lstm_model.keras"),
    "GRU": tf.keras.models.load_model("models/gru_model.keras"),
}

# 2. Reconstruct held-out test split (last 10% of sequences)
input_sequences = []
for line in corpus:
    token_list = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(token_list)):
        input_sequences.append(token_list[: i + 1])

input_sequences = np.array(
    pad_sequences(input_sequences, maxlen=max_seq_len, padding="pre")
)
X, y = input_sequences[:, :-1], input_sequences[:, -1]

split_idx = int(len(X) * 0.9)
X_test, y_test = X[split_idx:], y[split_idx:]

# 3. Quantitative Evaluation on Test Set
print("=" * 65)
print(f"MODEL EVALUATION ON HELD-OUT TEST SET ({len(X_test):,} sequences)")
print("=" * 65)
print(f"{'Model':<8} | {'Test Loss':<10} | {'Top-1 Acc':<10} | {'Top-3 Acc':<10} | {'Perplexity':<10}")
print("-" * 65)

for arch, model in models.items():
    preds = model.predict(X_test, batch_size=512, verbose=0)
    
    # Cross-entropy loss & perplexity
    loss = tf.keras.losses.sparse_categorical_crossentropy(y_test, preds).numpy().mean()
    perplexity = np.exp(loss)
    
    # Top-1 and Top-3 next-character accuracy
    top1_acc = (np.argmax(preds, axis=1) == y_test).mean() * 100
    top3_preds = np.argsort(preds, axis=1)[:, -3:]
    top3_acc = np.mean([y_test[i] in top3_preds[i] for i in range(len(y_test))]) * 100
    
    print(f"{arch:<8} | {loss:<10.4f} | {top1_acc:<9.2f}% | {top3_acc:<9.2f}% | {perplexity:<10.2f}")

# 4. Qualitative Novelty & Sanity Test on Benchmark Seeds
def generate_sample(model, seed_text, max_chars=55, temperature=0.7):
    output = f"<start> {seed_text.lower()}"
    for _ in range(max_chars):
        token_list = tokenizer.texts_to_sequences([output])[0]
        padded = pad_sequences([token_list], maxlen=max_seq_len - 1, padding="pre")
        preds = model.predict(padded, verbose=0)[0]
        preds = np.log(np.asarray(preds).astype("float64") + 1e-8) / temperature
        probs = np.exp(preds) / np.sum(np.exp(preds))
        next_idx = np.random.choice(len(probs), p=probs)
        output += index_to_char.get(next_idx, "")
        if output.endswith("<end>"):
            break
    return output.replace("<start>", "").replace("<end>", "").strip()

test_seeds = ["mc ", "dj ", "banda ", "the "]
print("\n" + "=" * 65)
print("QUALITATIVE GENERATION & NOVELTY CHECK (temp=0.7)")
print("=" * 65)

for seed in test_seeds:
    print(f"\nSeed: '{seed}'")
    for arch, model in models.items():
        gen = generate_sample(model, seed)
        artist_name = gen.split("|")[0].strip().lower()
        is_novel = "NOVEL" if artist_name not in existing_artists else "MEMORIZED"
        print(f"  [{arch:<4}] ({is_novel:<9}) -> {gen.title()}")