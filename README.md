## Local PDF/DOC RAG with Streamlit, Chroma, HuggingFace, and Ollama

This app lets you upload PDFs and Word docs, indexes them into a local ChromaDB using HuggingFace sentence-transformers, and answers questions using an Ollama model. Everything runs locally with no API keys.

### Prerequisites
- Python 3.10 or 3.11 recommended
- [Ollama](https://ollama.com) installed and running
- Pull the default model (Gemma 2B):

```bash
ollama pull gemma:2b
```

### Setup

```bash
cd /Users/pranav.dua/Desktop/RAG
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run

```bash
streamlit run app.py
```

Open the URL printed in the terminal. Use the sidebar to upload PDFs/DOCX, then ask questions in the input box.

### How it works
- PDFs via `pypdf`, DOCX via `Docx2txtLoader`
- Text is chunked with `RecursiveCharacterTextSplitter`
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Vector store: local persistent ChromaDB at `chroma_db/`
- Conversational retrieval over Ollama (`gemma:2b` by default)

### Notes
- Reset the knowledge base via the sidebar; it deletes `chroma_db/`.
- If you need table-preserving DOCX parsing later, we can add `python-docx`-based loader logic.
