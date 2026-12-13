"""Gemini embedding calls for document chunks and user questions."""

from google.genai import types

from .common import EMBEDDING_MODEL, RagError, gemini_client, with_retry

# Kept small because the free tier limits tokens per minute.
BATCH_SIZE = 20

# gemini-embedding-001 takes a task_type parameter. Newer models ignore it and
# expect the task to be written into the text instead.
USES_TASK_TYPE = EMBEDDING_MODEL.removeprefix("models/") == "gemini-embedding-001"


def _embed(texts: list[str], task_type: str) -> list[list[float]]:
    config = types.EmbedContentConfig(task_type=task_type) if USES_TASK_TYPE else None
    # One Content per text asks for one vector per text. A plain list of strings
    # may be treated as parts of a single input and merged into one vector.
    contents = [types.Content(parts=[types.Part(text=text)]) for text in texts]
    response = with_retry(
        lambda: gemini_client().models.embed_content(
            model=EMBEDDING_MODEL, contents=contents, config=config
        )
    )
    vectors = [item.values for item in response.embeddings or []]
    if len(vectors) == len(texts):
        return vectors
    if len(texts) == 1:
        raise RagError("The embedding model returned an unexpected response.")
    # The model merged the batch, so fall back to one request per text.
    return [_embed([text], task_type)[0] for text in texts]


def embed_documents(texts: list[str], title: str) -> list[list[float]]:
    """Embed one batch of chunks from the document called `title`."""
    if not USES_TASK_TYPE:
        texts = [f"title: {title} | text: {text}" for text in texts]
    return _embed(texts, "RETRIEVAL_DOCUMENT")


def embed_query(question: str) -> list[float]:
    """Embed a user question for searching against document chunks."""
    if not USES_TASK_TYPE:
        question = f"task: question answering | query: {question}"
    return _embed([question], "RETRIEVAL_QUERY")[0]
