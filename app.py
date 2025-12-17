import streamlit as st
import fitz  # PyMuPDF
import nltk
import os
import re
import networkx as nx
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize

# =========================
# NLTK SETUP (ANTI ERROR)
# =========================
nltk_data_dir = os.path.join(os.getcwd(), "nltk_data")
os.makedirs(nltk_data_dir, exist_ok=True)
nltk.data.path.append(nltk_data_dir)

nltk.download("punkt", download_dir=nltk_data_dir)
nltk.download("punkt_tab", download_dir=nltk_data_dir)
nltk.download("stopwords", download_dir=nltk_data_dir)

stop_id = set(stopwords.words("indonesian"))

# =========================
# STREAMLIT CONFIG
# =========================
st.set_page_config(
    page_title="Word Graph & PageRank",
    layout="wide"
)

st.title("📄 Word Graph & PageRank Centrality")
st.caption(
    "Aplikasi Penambangan Web untuk membangun Word Graph berbasis "
    "Co-occurrence Matrix dan menghitung PageRank Centrality dari dokumen PDF."
)

# =========================
# SIDEBAR
# =========================
st.sidebar.header("⚙️ Pengaturan")
window_size = st.sidebar.slider("Window Size (Co-occurrence)", 1, 5, 2)
top_n = st.sidebar.slider("Top PageRank Ditampilkan", 10, 50, 20)

# =========================
# UPLOAD PDF
# =========================
uploaded_file = st.file_uploader("Upload file PDF", type=["pdf"])

if uploaded_file:
    # =========================
    # EXTRACT PDF
    # =========================
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()

    st.success("PDF berhasil dibaca")

    # =========================
    # TOKENISASI KALIMAT
    # =========================
    sentences = sent_tokenize(text)

    clean_sentences = []
    for sent in sentences:
        sent = sent.lower()
        sent = re.sub(r"[^a-zA-Z\s]", " ", sent)
        tokens = word_tokenize(sent)
        tokens = [w for w in tokens if w not in stop_id and len(w) > 2]
        clean_sentences.append(tokens)

    # =========================
    # VOCAB & MATRIX
    # =========================
    vocab = sorted(list({w for s in clean_sentences for w in s}))
    vocab_index = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)

    co_freq = np.zeros((V, V), dtype=int)

    for sent in clean_sentences:
        for i, word in enumerate(sent):
            w1 = vocab_index[word]
            for j in range(max(0, i - window_size), min(len(sent), i + window_size + 1)):
                if i != j:
                    w2 = vocab_index[sent[j]]
                    co_freq[w1][w2] += 1

    df_freq = pd.DataFrame(co_freq, index=vocab, columns=vocab)

    # =========================
    # WORD GRAPH
    # =========================
    G = nx.DiGraph()
    for i in range(V):
        for j in range(V):
            if co_freq[i][j] > 0:
                G.add_edge(vocab[i], vocab[j], weight=co_freq[i][j])

    # =========================
    # PAGERANK
    # =========================
    pagerank_scores = nx.pagerank(G, weight="weight")
    sorted_pr = sorted(pagerank_scores.items(), key=lambda x: x[1], reverse=True)
    pr_df = pd.DataFrame(sorted_pr[:top_n], columns=["Kata", "PageRank"])

    # =========================
    # TABS (UI RAPI)
    # =========================
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📄 Upload & Info",
        "📊 PageRank Analysis",
        "🌐 Word Graph",
        "🔍 Analisis Kata",
        "🧠 Insight"
    ])

    # =========================
    # TAB 1
    # =========================
    with tab1:
        st.subheader("📄 Informasi Dokumen")
        st.write("Jumlah kalimat:", len(sentences))
        st.write("Jumlah kata unik:", V)
        st.write("Window size:", window_size)

    # =========================
    # TAB 2 — FEATURE 1
    # =========================
    with tab2:
        st.subheader("⭐ Top PageRank Centrality")
        st.dataframe(pr_df, use_container_width=True)

        st.markdown("### 📊 Visualisasi PageRank")
        chart_df = pr_df.set_index("Kata")
        st.bar_chart(chart_df)

    # =========================
    # TAB 3 — WORD GRAPH
    # =========================
    with tab3:
        st.subheader("🌐 Visualisasi Word Graph")

        top_words = [w for w, s in sorted_pr[:30]]
        subG = G.subgraph(top_words)

        plt.figure(figsize=(10, 8))
        pos = nx.spring_layout(subG, seed=42)

        nx.draw(
            subG,
            pos,
            with_labels=True,
            node_size=[pagerank_scores[w] * 6000 for w in subG.nodes()],
            node_color="skyblue",
            edge_color="gray",
            font_size=9
        )

        st.pyplot(plt)

    # =========================
    # TAB 4 — FEATURE 3
    # =========================
    with tab4:
        st.subheader("🔗 Kata Terkait Terkuat")

        kata_target = st.text_input("Masukkan kata target (contoh: svm, data, model)")
        jumlah = st.slider("Jumlah kata ditampilkan", 3, 15, 5)

        if kata_target:
            kata_target = kata_target.lower()
            if kata_target in df_freq.index:
                neighbors = df_freq.loc[kata_target]
                neighbors = neighbors[neighbors > 0].sort_values(ascending=False)[:jumlah]

                if len(neighbors) > 0:
                    df_neighbors = neighbors.reset_index()
                    df_neighbors.columns = ["Kata", "Frekuensi"]
                    st.dataframe(df_neighbors, use_container_width=True)
                else:
                    st.info("Tidak ada kata yang terhubung kuat.")
            else:
                st.warning("Kata tidak ditemukan dalam dokumen.")

    # =========================
    # TAB 5 — FEATURE 4
    # =========================
    with tab5:
        st.subheader("🧠 Insight Otomatis")

        top_word = pr_df.iloc[0]["Kata"]
        top_score = pr_df.iloc[0]["PageRank"]

        st.info(
            f"Kata dengan PageRank tertinggi adalah **'{top_word}'** "
            f"dengan nilai **{top_score:.4f}**, menunjukkan bahwa kata ini "
            "menjadi pusat keterhubungan dalam Word Graph dan merepresentasikan "
            "fokus utama dokumen."
        )

        st.markdown("""
        **Interpretasi:**
        - PageRank tinggi → kata sering muncul dalam banyak konteks.
        - Kata tersebut berperan sebagai penghubung antar topik.
        - Word Graph mencerminkan struktur semantik dokumen.
        """)
