# AI PDF Chatbot using RAG

College Project 76. Upload one PDF and ask questions about it. The app answers from the document text only.

## Technology

- Python
- Streamlit
- Google Gemini API (`google-genai`, model `gemini-3.5-flash-lite`)
- PyMuPDF
- Sentence Transformers (`all-MiniLM-L6-v2`)
- FAISS
- NumPy

## Setup

1. Open a terminal in this folder.
2. Create a virtual environment and install the libraries:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS or Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

3. Copy `.env.example` to `.env`.
4. Get a key from [Google AI Studio](https://aistudio.google.com/apikey).
5. Put the key in `.env`:

```text
GOOGLE_API_KEY=your_google_api_key_here
```

Do not put the key in the Python files. `.env` is listed in `.gitignore`.

The first PDF processing run downloads the embedding model `all-MiniLM-L6-v2`. That needs an internet connection.

## Run

```bash
streamlit run app.py
```

## How to use

1. Upload one PDF in the sidebar.
2. Check the filename and file size.
3. Click **Process PDF**.
4. Ask a question in the chat box.
5. Read the answer and open **Sources** to see the filename, page number, and snippet.
6. Click **Clear chat** to remove the conversation. The processed PDF stays loaded.

Scanned image-only PDFs have no selectable text, so the app will ask you to upload a different file.

## Project files

| File | Role |
| --- | --- |
| `app.py` | Streamlit interface |
| `pdf_processor.py` | PDF text extraction and chunking |
| `vector_store.py` | Embeddings and FAISS search |
| `chatbot.py` | Gemini prompt and answer |
| `requirements.txt` | Python libraries |
| `.env.example` | Sample API key file |
| `.gitignore` | Files Git should ignore |

## RAG workflow

1. PyMuPDF reads the PDF one page at a time and keeps the page number.
2. The text is split into chunks of about 700 characters with about 100 characters of overlap.
3. `all-MiniLM-L6-v2` converts each chunk into a numeric vector (an embedding).
4. FAISS stores those vectors.
5. The user's question is converted into a vector in the same way.
6. FAISS returns the 3 closest chunks.
7. Gemini reads only those chunks and the question, then writes the answer.
8. The screen shows the filename, page number, and a short snippet for each chunk.

If those chunks do not contain the answer, the app says: `I couldn't find this information in the uploaded PDF.`
