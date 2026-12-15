# Retrieval-Augmented Answers

A small RAG app that answers questions from local `.txt` and `.md` documents.

## Requirements covered
- Documents are split into overlapping chunks.
- Every chunk is embedded with `text-embedding-3-small`.
- Cosine similarity retrieves relevant passages.
- The answer is generated using only retrieved passages.
- Retrieved source filename, chunk number, score, and passage are shown.
- If evidence is insufficient, the app says `Not in the documents.`

## Setup
Python 3.10+ is recommended.

```bash
python -m venv .venv
pip install -r requirements.txt
```

Set `OPENAI_API_KEY`, then run:

```bash
python app.py
```

Put your own `.txt` or `.md` files in `documents/`.

Example supported question:
`What should a README explain?`

Example unsupported question:
`What is the capital of Japan?`

The second should return `Not in the documents.`

## Tests
```bash
python -m unittest -v
```

Tests do not call the API.

## Design decision
This uses simple in-memory cosine similarity instead of a vector database so the project stays small while demonstrating the full RAG pipeline.
