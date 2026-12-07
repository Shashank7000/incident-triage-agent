"""Function tools exposed to ADK agents."""
from __future__ import annotations

from functools import lru_cache

from .knowledge_base import Retriever, build_retriever

MAX_TOP_K = 10


@lru_cache(maxsize=1)
def get_knowledge_base() -> Retriever:
    """Retriever chosen by the RETRIEVER env var: 'tfidf' (default) or 'embedding'."""
    return build_retriever()


def search_similar_incidents(ticket_text: str, top_k: int = 5) -> dict:
    """Find past IT tickets similar to a new ticket.

    Args:
        ticket_text: The text of the new ticket (subject and/or description).
        top_k: How many similar tickets to return (1-10).

    Returns:
        A dict with "status" and "results": a list of past tickets with their
        summary, body excerpt, type, category, queue, priority, impact and a
        similarity score (higher is more similar).
    """
    if not ticket_text or not ticket_text.strip():
        return {"status": "error", "message": "ticket_text is empty", "results": []}
    top_k = max(1, min(int(top_k), MAX_TOP_K))
    try:
        results = get_knowledge_base().search(ticket_text, k=top_k)
    except FileNotFoundError as exc:
        return {"status": "error", "message": str(exc), "results": []}
    return {"status": "success", "results": results}
