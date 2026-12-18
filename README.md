<!-- Paste this into README.md in github.com/siddhantverma24/RAG and commit. It only claims what rag.py actually does. -->

# Driving Laws India — Local RAG Q&A

A fully local retrieval-augmented generation (RAG) pipeline that answers questions about the **Delhi Motor Vehicles Rules, 1993** using only the supplied legal handbook — no cloud APIs, no API keys.

## How it works

1. **Chunking** — `docs/handbook.md` is split into rule-aware chunks at each `Rule N` heading (23 rules), so each chunk is one complete legal rule with its plain-language explanation and retrieval keywords.
2. **Embeddings** — chunks are embedded locally with **nomic-embed-text** served by [Ollama](https://ollama.com).
3. **Retrieval** — the question is embedded and matched against chunk vectors with **NumPy cosine similarity**; the top 3 chunks are retrieved. No external vector database — the index is in-memory, which is the right size for this corpus.
4. **Generation** — **Qwen3 4B** (`qwen3:4b-instruct`, temperature 0) answers under a strict grounding prompt: use only the retrieved context, never invent facts or use outside knowledge, flag anything not specified, and respond in exactly five numbered points.

## Tech stack

- Python (NumPy, Requests)
- Ollama — `nomic-embed-text` for embeddings, `qwen3:4b-instruct` for generation
- Markdown legal handbook (`docs/handbook.md`)

## Run it

```bash
# 1. Install Ollama, then pull the models
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct

# 2. Install dependencies and run
uv sync
uv run python rag.py
```

Then ask questions at the prompt, e.g. *"What does Rule 3 say about licensing authority?"* Type `exit` to stop.

## Design choices

- **Local-first:** legal Q&A shouldn't need to send documents to a cloud API; everything runs on-device via Ollama.
- **Rule-aware chunking** instead of fixed-size windows, so retrieval returns whole rules rather than fragments cut mid-provision.
- **Grounding over fluency:** temperature 0, context-only instructions, and explicit "not specified" flagging to reduce hallucination on legal text.

## Limitations / next steps

- In-memory index is rebuilt each run; a persistent vector store (e.g. Chroma/FAISS) would suit a larger corpus.
- Answers don't yet cite the source rule numbers — adding citations is the next improvement.
- No evaluation set yet; a small question/answer benchmark would measure retrieval and answer accuracy.
