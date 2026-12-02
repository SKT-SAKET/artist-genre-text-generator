import time
import json
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, LSTM, GRU, Dense, Dropout

# 1. NLP Preprocessing
df = pd.read_csv("data/artists-data.csv")
df = df.dropna(subset=["Artist", "Genres"]).copy()

# Combine Artist + Genres into structured training sequences
corpus = [
    f"<start> {row['Artist'].strip().lower()} | {row['Genres'].replace(';', ',').lower()} <end>"
    for _, row in df.iterrows()
]

# 2. Tokenization (Character-level)
tokenizer = Tokenizer(char_level=True, lower=True, filters="")
tokenizer.fit_on_texts(corpus)
total_chars = len(tokenizer.word_index) + 1

# 3. Sequence Modeling (N-gram input sequences)
input_sequences = []
for line in corpus:
    token_list = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(token_list)):
        input_sequences.append(token_list[: i + 1])

max_seq_len = max(len(seq) for seq in input_sequences)
input_sequences = np.array(
    pad_sequences(input_sequences, maxlen=max_seq_len, padding="pre")
)

X, y = input_sequences[:, :-1], input_sequences[:, -1]

# 4. Model Builder (Embeddings + RNN / LSTM / GRU Architectures)
def build_model(arch_type: str, vocab_size: int, seq_len: int):
    model = Sequential()
    model.add(Embedding(input_dim=vocab_size, output_dim=64, input_length=seq_len - 1))
    
    if arch_type == "RNN":
        model.add(SimpleRNN(128, return_sequences=True))
        model.add(Dropout(0.2))
        model.add(SimpleRNN(128))
    elif arch_type == "LSTM":
        model.add(LSTM(128, return_sequences=True))
        model.add(Dropout(0.2))
        model.add(LSTM(128))
    elif arch_type == "GRU":
        model.add(GRU(128, return_sequences=True))
        model.add(Dropout(0.2))
        model.add(GRU(128))
        
    model.add(Dense(vocab_size, activation="softmax"))
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model

# 5. Train & Benchmark All Three Architectures
results = {}
EPOCHS = 15
BATCH_SIZE = 256

for arch in ["RNN", "LSTM", "GRU"]:
    print(f"\n--- Training {arch} ---")
    model = build_model(arch, total_chars, max_seq_len)
    
    start_time = time.time()
    history = model.fit(
        X, y,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        verbose=1
    )
    elapsed_time = round(time.time() - start_time, 2)
    
    val_loss = float(history.history["val_loss"][-1])
    val_acc = float(history.history["val_accuracy"][-1])
    perplexity = round(float(np.exp(val_loss)), 2)
    
    model.save(f"models/{arch.lower()}_model.keras")
    
    results[arch] = {
        "train_loss": [float(v) for v in history.history["loss"]],
        "val_loss": [float(v) for v in history.history["val_loss"]],
        "val_accuracy": [float(v) for v in history.history["accuracy"]],
        "final_val_loss": round(val_loss, 4),
        "final_val_accuracy": round(val_acc * 100, 2),
        "perplexity": perplexity,
        "training_time_sec": elapsed_time,
        "params": int(model.count_params()),
    }

# Save Tokenizer, Config & Comparison Metrics
with open("models/tokenizer.pkl", "wb") as f:
    pickle.dump({"tokenizer": tokenizer, "max_seq_len": max_seq_len}, f)

with open("models/metrics_history.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nTraining complete! All artifacts saved to /models.")