import json
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="Artist & Genre Sequence Generator", layout="wide")

@st.cache_resource
def load_artifacts():
    with open("models/tokenizer.pkl", "rb") as f:
        meta = pickle.load(f)
    with open("models/metrics_history.json", "r") as f:
        metrics = json.load(f)
    models = {
        "RNN": tf.keras.models.load_model("models/rnn_model.keras"),
        "LSTM": tf.keras.models.load_model("models/lstm_model.keras"),
        "GRU": tf.keras.models.load_model("models/gru_model.keras"),
    }
    return meta["tokenizer"], meta["max_seq_len"], metrics, models

tokenizer, max_seq_len, metrics, models = load_artifacts()
index_to_char = {v: k for k, v in tokenizer.word_index.items()}

def sample_with_temperature(preds, temperature=1.0):
    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-8) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    return np.random.choice(len(preds), p=preds)

def generate_text(model, seed_text, max_chars=60, temperature=0.8):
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
    return output.replace("<start>", "").replace("<end>", "").strip()

# --- UI Layout ---
st.title("Sequence Modeling & Text Generation: RNN vs LSTM vs GRU")
st.markdown("Trained on **4,167 artists and genres** (`artists-data.csv`) using TensorFlow/Keras.")

tab1, tab2, tab3 = st.tabs(["Text Generator", "Model Comparison", "Dataset & Preprocessing"])

with tab1:
    col1, col2 = st.columns([1, 2])
    with col1:
        selected_arch = st.selectbox("Select Architecture", ["LSTM", "GRU", "RNN"])
        seed = st.text_input("Seed Text (Artist start)", value="banda ")
        temp = st.slider("Temperature (Creativity)", 0.2, 1.5, 0.7, 0.1)
        num_samples = st.number_input("Number of Generations", 1, 10, 5)
        generate_btn = st.button("Generate Artists & Genres", type="primary")

    with col2:
        st.subheader(f"Generated Outputs ({selected_arch})")
        if generate_btn:
            for i in range(num_samples):
                generated = generate_text(models[selected_arch], seed, temperature=temp)
                if "|" in generated:
                    artist_part, genre_part = generated.split("|", 1)
                    st.success(f"**Artist:** {artist_part.strip().title()}  |  **Predicted Genres:** {genre_part.strip().title()}")
                else:
                    st.info(generated.title())

with tab2:
    st.subheader("Architecture Benchmark Comparison")
    summary_rows = []
    for arch, data in metrics.items():
        summary_rows.append({
            "Model": arch,
            "Parameters": data["params"],
            "Final Val Loss": data["final_val_loss"],
            "Final Val Accuracy (%)": data["final_val_accuracy"],
            "Perplexity (Lower is better)": data["perplexity"],
            "Training Time (s)": data["training_time_sec"],
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Validation Loss Across Epochs**")
        loss_df = pd.DataFrame({arch: metrics[arch]["val_loss"] for arch in metrics})
        st.line_chart(loss_df)
    with c2:
        st.markdown("**Validation Accuracy Across Epochs**")
        acc_df = pd.DataFrame({arch: metrics[arch]["val_accuracy"] for arch in metrics})
        st.line_chart(acc_df)

with tab3:
    st.subheader("Raw Dataset Sample (`artists-data.csv`)")
    raw_df = pd.read_csv("data/artists-data.csv")
    st.dataframe(raw_df.head(20), use_container_width=True)
    st.markdown(f"**Vocabulary Size (Unique Characters):** `{len(tokenizer.word_index)}` | **Max Sequence Length:** `{max_seq_len}`")