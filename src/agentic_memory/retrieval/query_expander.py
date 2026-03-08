"""Query expansion via LLM reformulation."""

from __future__ import annotations

import json
import logging
from typing import Any

from google import genai

from agentic_memory.config import settings

logger = logging.getLogger(__name__)

_EXPANSION_PROMPT = """\
Generate {max_expansions} alternative phrasings of this search query. \
Each should emphasize different aspects or use different terminology. \
Return a JSON array of strings, nothing else.

Query: {query}
"""


class QueryExpander:
    """Expand a query into multiple reformulations using an LLM."""

    def __init__(self, llm_client: Any | None = None) -> None:
        self._llm = llm_client or genai.Client(api_key=settings.gemini_api_key)
        self._model = settings.gemini_extraction_model

    def expand(self, query: str, max_expansions: int = 3) -> list[str]:
        """Return up to max_expansions alternative phrasings.

        Always includes the original query as the first element.
        Falls back to [query] on LLM failure.
        """
        if not query or not query.strip():
            return [query] if query else []

        try:
            response = self._llm.models.generate_content(
                model=self._model,
                contents=_EXPANSION_PROMPT.format(
                    query=query, max_expansions=max_expansions,
                ),
            )
            variations = json.loads(response.text)
            if not isinstance(variations, list):
                return [query]
            # Deduplicate and prepend original
            seen = {query.lower()}
            result = [query]
            for v in variations:
                if isinstance(v, str) and v.strip() and v.lower() not in seen:
                    seen.add(v.lower())
                    result.append(v.strip())
            return result[:max_expansions + 1]
        except Exception:
            logger.debug("Query expansion failed, using original query", exc_info=True)
            return [query]
