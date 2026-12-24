import os
import re
import pandas as pd
import matplotlib.pyplot as plt
from pypdf import PdfReader
from openai import OpenAI
from collections import Counter

# Set OPENAI_API_KEY in your environment
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 1. Extract PDF text page-by-page
def extract_pdf_to_df(pdf_path):
    reader = PdfReader(pdf_path)
    records = []
    for idx, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        cleaned = re.sub(r"\s+", " ", text).strip()
        records.append({
            "page_number": idx + 1,
            "raw_text": cleaned,
            "char_count": len(cleaned),
            "word_count": len(cleaned.split())
        })
    return pd.DataFrame(records)

df_pages = extract_pdf_to_df("sample.pdf")

# 2. EDA
print(f"Total Pages: {len(df_pages)}")
print(f"Total Words: {df_pages['word_count'].sum()}")
print(df_pages[["page_number", "char_count", "word_count"]].describe())

plt.figure(figsize=(8, 4))
plt.bar(df_pages["page_number"], df_pages["word_count"], color="#2b6cb0")
plt.title("Word Count per PDF Page")
plt.xlabel("Page Number")
plt.ylabel("Word Count")
plt.tight_layout()
plt.show()

empty_pages = df_pages[df_pages["word_count"] == 0]["page_number"].tolist()
print(f"Empty pages: {empty_pages}")

# 3. Chunk text with page tracking
def create_chunks(df, chunk_size=150, overlap=30):
    chunks = []
    for _, row in df.iterrows():
        words = row["raw_text"].split()
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            if len(chunk_words) < 10:
                continue
            chunks.append({
                "page_number": row["page_number"],
                "chunk_text": " ".join(chunk_words)
            })
    return pd.DataFrame(chunks)

df_chunks = create_chunks(df_pages)
print(f"Created {len(df_chunks)} chunks.")

# 4. Retrieve top chunks and answer with page citations
def retrieve_top_chunks(query, df_chunks, top_k=3):
    query_tokens = Counter(re.findall(r"\w+", query.lower()))
    scores = []
    for text in df_chunks["chunk_text"]:
        text_tokens = Counter(re.findall(r"\w+", text.lower()))
        scores.append(sum((query_tokens & text_tokens).values()))
    df_temp = df_chunks.copy()
    df_temp["score"] = scores
    return df_temp.sort_values(by="score", ascending=False).head(top_k)

def answer_question(query, df_chunks, model="gpt-4o-mini"):
    top_chunks = retrieve_top_chunks(query, df_chunks, top_k=3)
    context = "\n\n".join(
        f"[Page {row['page_number']}]: {row['chunk_text']}"
        for _, row in top_chunks.iterrows()
    )

    prompt = f"""Answer using ONLY the context below.
If missing, say "Information not found in the document."
Cite exact pages like [Page X].

Context:
{context}

Question: {query}
Answer:"""

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0
    )
    return response.choices[0].message.content
