import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# 1. Load saved tokenizer and models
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

# 2. Temperature sampling helper
def sample_with_temperature(preds, temperature=0.7):
    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-8) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    return np.random.choice(len(preds), p=preds)

# 3. Prediction / Text Generation function
def predict_artist_and_genre(model_name="LSTM", seed_text="banda ", max_chars=60, temperature=0.7):
    model = models[model_name.upper()]
    output = f"<start> {seed_text.lower()}"
    
    for _ in range(max_chars):
        token_list = tokenizer.texts_to_sequences([output])[0]
        padded = pad_sequences([token_list], maxlen=max_seq_len - 1, padding="pre")
        preds = model.predict(padded, verbose=0)[0]
        next_idx = sample_with_temperature(preds, temperature)
        next_char = index_to_char.get(next_idx, "")
        output += next_char
        if output.endswith("<end>"):
            break
            
    cleaned = output.replace("<start>", "").replace("<end>", "").strip()
    if "|" in cleaned:
        artist, genres = cleaned.split("|", 1)
        return artist.strip().title(), genres.strip().title()
    return cleaned.title(), "Unknown"

# 4. Run interactive or batch predictions
if __name__ == "__main__":
    seed = input("Enter starting seed text (e.g., 'mc ', 'dj ', 'banda '): ").strip() or "banda "
    raw_temp = input("Enter temperature (0.2 to 1.2, default 0.7): ").strip()
    try:
        temp = float(raw_temp) if raw_temp else 0.7
    except ValueError:
        print("Invalid temperature entered; defaulting to 0.7.")
        temp = 0.7

    print(f"\n--- Predictions for seed '{seed}' (temp={temp}) ---")
    for arch in ["RNN", "LSTM", "GRU"]:
        artist, genres = predict_artist_and_genre(arch, seed_text=seed, temperature=temp)
        print(f"[{arch:4}] Artist: {artist:<25} | Genres: {genres}")
