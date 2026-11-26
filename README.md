# Course PDF RAG Assistant

A small, real PDF question-answering app for teaching Retrieval-Augmented Generation (RAG).

## What it does

1. Upload one or more text-based PDF course notes.
2. Extract text page by page with `pypdf`.
3. Split each page into overlapping chunks.
4. Create local embeddings with Sentence Transformers (`all-MiniLM-L6-v2`).
5. Save chunks, embeddings and page metadata in a persistent Chroma collection.
6. Embed a student question, retrieve the nearest chunks, and send only those passages to an LLM.
7. Display the answer and the retrieved source passages.

## Requirements

- Python 3.10 or newer
- A Gemini API key (free from [Google AI Studio](https://aistudio.google.com/api-keys)) for answer generation
- Internet access the first time the embedding model is downloaded

The embedding model and Chroma index run locally. The language-model call sends the student's question and the retrieved PDF passages to the configured API provider. Do not index confidential or sensitive documents unless your institution permits this data flow.

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Add your API key

macOS / Linux:

```bash
cp .env.example .env
```

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Open `.env`, replace `your_api_key_here`, and set `GEMINI_MODEL` to another Gemini model if needed (default: `gemini-4-hydrogen`, the most capable model on the free tier). Never commit `.env` or paste the key into a notebook shared with students.

### 4. Run the app

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, upload PDF notes in the sidebar, click **Index / re-index PDFs**, and ask a question.

## Suggested class demo questions

Ask questions whose answers you know from the PDF. Then try:

- A paraphrased question that does not repeat the document's exact wording.
- A question requiring information from two pages.
- A question whose answer is not in the PDF.
- A question about a table or diagram.

Open **Inspect retrieved passages** after each answer. This is the most important debugging view: students can see whether a poor answer came from retrieval or generation.

## Important limitations to explain

- Scanned/image-only PDFs need OCR before `pypdf` can extract their text.
- This first version uses character-based chunking; token-aware and structure-aware chunking can improve quality.
- Tables, equations, multi-column layouts and diagrams may be extracted imperfectly.
- Top-k retrieval can miss relevant chunks or include irrelevant ones.
- A cosine distance is a ranking signal, not a probability that a passage is correct.
- The chat UI keeps messages on screen, but each question is retrieved independently. It does not yet rewrite follow-up questions using conversation history.
- Changing the embedding model requires rebuilding the vector index so query and document vectors use the same model and dimensions.

## Project layout

```text
rag_class_project/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── TEACHING_NOTES.md
```

The persistent local Chroma index is created as `chroma_db/` the first time you run the app. Re-uploading a PDF with the same filename replaces its previously indexed version.
