
import requests
import numpy as np
import re
from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

OLLAMA = "http://localhost:11434"

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"

TOP_K = 3


# ==========================================
# 2. GENERATE EMBEDDINGS
# ==========================================

def embed(texts):

    response = requests.post(
        f"{OLLAMA}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": texts
        },
        timeout=120
    )

    response.raise_for_status()

    return np.array(
        response.json()["embeddings"],
        dtype=np.float32
    )


# ==========================================
# 3. ASK THE LANGUAGE MODEL
# ==========================================

def ask_llm(prompt):

    response = requests.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": CHAT_MODEL,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0
            },
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a legal document assistant. "
                        "Answer strictly using the supplied context. "
                        "Never invent facts or use outside knowledge. "
                        "Always provide exactly five numbered points."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        },
        timeout=180
    )

    response.raise_for_status()

    return response.json()["message"]["content"]


# ==========================================
# 4. LOAD AND SPLIT DOCUMENTS
# ==========================================

docs_folder = Path("docs")

if not docs_folder.exists():
    raise FileNotFoundError(
        "The 'docs' folder was not found."
    )

chunks = []

for file in docs_folder.glob("*.md"):

    text = file.read_text(encoding="utf-8")

    sections = re.split(
        r"(?=^#{1,3}\s+Rule\s+\d+)",
        text,
        flags=re.MULTILINE | re.IGNORECASE
    )

    for section in sections:

        section = section.strip()

        if section:
            chunks.append(section)


if not chunks:
    raise ValueError(
        "No Markdown documents found in the docs folder."
    )


print(f"\nLoaded {len(chunks)} document chunks.")


# ==========================================
# 5. GENERATE DOCUMENT EMBEDDINGS
# ==========================================

print("Generating embeddings...")

chunk_vectors = embed(chunks)

print("Document indexing completed successfully!\n")


# ==========================================
# 6. RETRIEVE RELEVANT CHUNKS
# ==========================================

def retrieve(question, k=TOP_K):

    query_vector = embed([question])[0]

    scores = (
        chunk_vectors @ query_vector
    ) / (
        np.linalg.norm(chunk_vectors, axis=1)
        * np.linalg.norm(query_vector)
        + 1e-10
    )

    top_indices = np.argsort(scores)[::-1][:k]

    return [chunks[i] for i in top_indices]


# ==========================================
# 7. QUESTION-ANSWERING LOOP
# ==========================================

print("======================================")
print("         LOCAL LEGAL RAG SYSTEM")
print("======================================")

print("Ask questions about your legal documents.")
print("Type 'exit' to stop.\n")


while True:

    question = input("Ask: ").strip()

    if question.lower() in ["exit", "quit"]:
        print("\nRAG system stopped.")
        break

    if not question:
        continue

    try:

        # Retrieve relevant chunks silently.
        context = "\n\n".join(
            retrieve(question)
        )

        # Five-point answer prompt.
        prompt = f"""
Answer the question using ONLY the context below.

STRICT INSTRUCTIONS:

1. Give exactly 5 numbered points.
2. Each point must contain one main piece of information.
3. Keep each point short and simple.
4. Do not repeat information.
5. Do not invent facts or use outside knowledge.
6. If information is not specified, clearly mention that.
7. If fewer than 5 distinct facts are available,
   use the remaining points to clarify existing facts.
8. Do not include an introduction or conclusion.
9. Output only the 5 numbered points.

CONTEXT:

{context}

QUESTION:

{question}

ANSWER:
"""

        # Generate and display only the final answer.
        answer = ask_llm(prompt)

        print("\n========== ANSWER ==========\n")
        print(answer)
        print("\n============================\n")


    except requests.exceptions.RequestException as error:

        print(f"\nOllama connection error: {error}\n")


    except (KeyError, ValueError) as error:

        print(f"\nError: {error}\n")
