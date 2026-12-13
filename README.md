# Document Chatbot

Upload PDF, DOCX or TXT files and ask questions about them. Answers come only from
your documents and show which file and page they came from.

![Demo of the chatbot answering questions about a sample handbook](docs/demo.gif)

[Watch the full-size video](docs/demo.mp4). Waiting time is cut from both recordings.
To try the same demo, upload [the sample handbook](sample/Employee_Handbook.pdf).

Built with Python, Google Gemini, ChromaDB and Streamlit.

## Setup

You need Python 3.11 or newer.

1. Get a free API key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).
2. Download this repository and install the dependencies from its folder:

   Windows (PowerShell)
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   copy .env.example .env
   ```

   macOS or Linux
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env
   ```
3. Open `.env` and set `GEMINI_API_KEY`.
4. Start the app:
   ```
   streamlit run app.py
   ```

Upload files in the sidebar, click **Process documents**, then ask a question.

## Settings (`.env`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | none | Required |
| `CHAT_MODEL` | `gemini-3.8-flash` | Writes the answers |
| `EMBEDDING_MODEL` | `gemini-embedding-2` | Powers the search. If you change it, process your documents again |
| `MIN_SIMILARITY` | `0.3` | Chunks scoring below this are ignored |

Restart the app after changing `.env`.

## Good to know

- **Privacy:** document text is sent to the Gemini API. Google may use free-tier
  content to improve its products, so avoid uploading confidential files.
- **Page numbers** exist only for PDFs. DOCX and TXT sources show the filename.
- **Scanned PDFs** contain images, not text. Run OCR on them first.
- **Rate limits:** the app waits and retries automatically. If processing still stops,
  click **Process documents** again and it continues where it left off.
- **Slow answers:** response time depends on the model and how busy the free tier is.
  If answers take too long, try `CHAT_MODEL=gemini-3.1-flash-lite` in `.env`.
- **Updated files:** an edited file counts as a new one, and the old version stays
  indexed until you clear the database.

## Code layout

| File | Role |
| --- | --- |
| `app.py` | Streamlit UI |
| `rag/ingest.py` | Reads, chunks and indexes files |
| `rag/embeddings.py` | Gemini embedding calls |
| `rag/store.py` | ChromaDB wrapper |
| `rag/chat.py` | Retrieval, prompt and the LLM call |
| `rag/common.py` | Settings, error messages and retries |

## Switching to xAI Grok

Only `rag/chat.py` changes. Run `pip install openai`, add `XAI_API_KEY` to `.env`, set
`CHAT_MODEL` to a Grok model, and replace `stream_llm` with:

```python
import os
from openai import OpenAI

def stream_llm(system, messages):
    client = OpenAI(api_key=os.environ["XAI_API_KEY"], base_url="https://api.x.ai/v1")
    stream = with_retry(lambda: client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": system}, *messages],
        stream=True,
    ))
    for piece in stream:
        if piece.choices and piece.choices[0].delta.content:
            yield piece.choices[0].delta.content
```

Embeddings still use Gemini, so keep `GEMINI_API_KEY`.
