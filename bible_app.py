import streamlit as st
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import re

st.set_page_config(page_title="Bible Verse Search AI", layout="wide")
st.title("✝️ Bible Verse Search AI")
if "favourites" not in st.session_state:
    st.session_state.favourites = []
st.caption("Ask Bible questions and get relevant verses with explanation")

# ----------------------------
# Cache data and model
# ----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("bible.csv")

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def build_index(documents):
    model = load_model()
    embeddings = model.encode(documents)
    embeddings_np = np.array(embeddings).astype("float32")

    dimension = embeddings_np.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings_np)

    return index, embeddings_np

# ----------------------------
# Load data
# ----------------------------
df = load_data()

documents = []
for i in range(len(df)):
    row = df.iloc[i]
    text = f"{row['book']} {row['chapter']}:{row['verse']} - {row['text']}"
    documents.append(text)

import random

with st.container():
    st.subheader("Daily Verse")
    daily_verse = random.choice(documents)
    st.success(daily_verse)

if st.button("New Daily Verse"):
    daily_verse = random.choice(documents)
    st.success(daily_verse)

if st.button("Save Daily Verse"):
    st.session_state.favourites.append(daily_verse)
    st.success("Verse saved to favourites")

model = load_model()
index, doc_embeddings_np = build_index(documents)

# ----------------------------
# Exact verse lookup
# ----------------------------
def exact_lookup(query):
    match = re.search(r'(.+?)\s+(\d+):(\d+)', query)
    if match:
        book = match.group(1).strip()
        chapter = int(match.group(2))
        verse = int(match.group(3))

        result = df[
            (df["book"].str.lower() == book.lower()) &
            (df["chapter"] == chapter) &
            (df["verse"] == verse)
        ]

        if not result.empty:
            row = result.iloc[0]
            return f"{row['book']} {row['chapter']}:{row['verse']} - {row['text']}"
    return None

# ----------------------------
# Chat history
# ----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ----------------------------
# User input
# ----------------------------
st.subheader("Choose a topic")

col1, col2 = st.columns(2)

with col1:
    love_btn = st.button("Love", use_container_width=True)
    faith_btn = st.button("Faith", use_container_width=True)

with col2:
    fear_btn = st.button("Fear", use_container_width=True)
    peace_btn = st.button("Peace", use_container_width=True)

query = None

if love_btn:
    query = "love of God"

elif fear_btn:
    query = "fear and anxiety"

elif faith_btn:
    query = "faith in difficult times"

elif peace_btn:
    query = "peace in difficult times"

manual_query = st.chat_input("Ask your Bible question")

if manual_query:
    query = manual_query

if query:
    st.session_state.messages.append(
        {"role": "user", "content": query}
    )

    # Exact verse
    exact = exact_lookup(query)

    if exact:
        response = exact
    else:
        query_embedding = model.encode([query]).astype("float32")

        k = 5
        distances, indices = index.search(query_embedding, k)

        unique_indices = list(dict.fromkeys(indices[0]))[:3]
        top_verses = [documents[idx] for idx in unique_indices]

        # Explanation
        q = query.lower()

        if "love" in q:
            explanation = "These verses emphasize God's love and compassion."
        elif "fear" in q or "anxiety" in q:
            explanation = "These verses encourage trust in God and freedom from fear."
        elif "peace" in q:
            explanation = "These verses highlight peace and comfort in God."
        elif "faith" in q:
            explanation = "These verses strengthen faith and trust in God's promises."
        else:
            explanation = "These verses provide spiritual guidance related to your question."

        response = explanation + "\n\n"
        for verse in top_verses:
            response += "• " + verse + "\n"
            st.write(".", verse)

            if st.button(f"Save {verse[:20]}"):
                st.session_state.favourites.append(verse)
                st.success("Saved successfully")  

    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )

    with st.expander("Favourite Verses"):

        for verse in st.session_state.favourites:
            st.write(".", verse)

        else:
            st.write("No favourite verses yet.")

    with st.expander("Personal notes"):
        note = st.text_area("Write your reflection")

    if st.button("Save note"):
        st.session_state["note"] = note
        st.success("Note saved successfully")

    if "note" in st.session_state:
        st.write("### Saved Note")
        st.write(st.session_state["note"])

    with st.chat_message("assistant"):
        st.write(response)