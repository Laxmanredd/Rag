"""
Synthesizer — context fusion from retrieved chunks + answer generation via Groq.
Handles rate limits, timeouts, retries, and source attribution.
"""

import os
import time
import logging
from typing import List, Dict, Any, Tuple

from groq import Groq, RateLimitError, APITimeoutError, APIStatusError

from exceptions import (
    GroqAPIKeyError,
    GroqRateLimitError,
    GroqTimeoutError,
    GroqEmptyResponseError,
)

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

GROQ_MODEL = "llama3-70b-8192"
MAX_CONTEXT_CHARS = 6000     # keep context within Groq token budget
MAX_RETRIES = 2
RETRY_WAIT_SECONDS = 8
TEMPERATURE = 0.2            # low temp for factual synthesis

SYSTEM_PROMPT = """You are a precise, helpful AI assistant that answers questions \
strictly based on the provided context.

Rules:
- Answer ONLY from the context given. Do not hallucinate.
- If the context does not contain enough information, say so clearly.
- Keep answers concise and well-structured.
- Always cite sources by referencing the document name at the end of your answer.
- Format: Answer first, then "Sources: [doc1, doc2, ...]"
"""


class Synthesizer:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise GroqAPIKeyError()
        self.client = Groq(api_key=api_key)
        self._validate_api_key()
        logger.info(f"Synthesizer ready — model: {GROQ_MODEL}")

    # ── Public API ────────────────────────────────────────────────────────────

    def synthesize(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
    ) -> Tuple[str, str, Dict[str, Any]]:
        """
        Fuse retrieved chunks into context, call Groq, return answer.

        Returns:
            answer      : LLM-generated answer string
            context     : fused context string shown in UI
            usage_meta  : token counts and latency
        """
        context, sources = self._fuse_context(chunks)
        prompt = self._build_prompt(query, context)

        t0 = time.perf_counter()
        answer = self._call_groq(prompt)
        groq_latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        usage_meta = {
            "groq_latency_ms": groq_latency_ms,
            "sources": sources,
            "chunk_count": len(chunks),
            "model": GROQ_MODEL,
        }

        logger.info(f"Synthesis complete | latency={groq_latency_ms}ms | sources={sources}")
        return answer, context, usage_meta

    # ── Context Fusion ────────────────────────────────────────────────────────

    def _fuse_context(
        self, chunks: List[Dict[str, Any]]
    ) -> Tuple[str, List[str]]:
        """
        Deduplicate, order by relevance, and build a structured context block.
        Truncates to MAX_CONTEXT_CHARS to stay within the LLM token budget.
        """
        seen_texts = set()
        unique_chunks = []
        for chunk in chunks:
            text = chunk["text"].strip()
            if text not in seen_texts:
                seen_texts.add(text)
                unique_chunks.append(chunk)

        sources = list(dict.fromkeys(
            c["metadata"].get("source", "Unknown") for c in unique_chunks
        ))

        context_parts = []
        total_chars = 0
        for i, chunk in enumerate(unique_chunks, start=1):
            source = chunk["metadata"].get("source", "Unknown")
            sheet = chunk["metadata"].get("sheet", "")
            label = f"[{i}] Source: {source}" + (f" | Sheet: {sheet}" if sheet else "")
            block = f"{label}\n{chunk['text']}"

            if total_chars + len(block) > MAX_CONTEXT_CHARS:
                break
            context_parts.append(block)
            total_chars += len(block)

        return "\n\n---\n\n".join(context_parts), sources

    # ── Prompt Builder ────────────────────────────────────────────────────────

    @staticmethod
    def _build_prompt(query: str, context: str) -> str:
        return (
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )

    # ── Groq Call with Retry ──────────────────────────────────────────────────

    def _call_groq(self, prompt: str) -> str:
        last_error = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self.client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=TEMPERATURE,
                    max_tokens=1024,
                    timeout=30,
                )
                answer = response.choices[0].message.content
                if not answer or not answer.strip():
                    raise GroqEmptyResponseError()
                return answer.strip()

            except RateLimitError as e:
                retry_after = RETRY_WAIT_SECONDS
                logger.warning(f"Rate limit hit (attempt {attempt}). Waiting {retry_after}s...")
                if attempt < MAX_RETRIES:
                    time.sleep(retry_after)
                    last_error = GroqRateLimitError(retry_after)
                else:
                    raise GroqRateLimitError(retry_after) from e

            except APITimeoutError as e:
                logger.warning(f"Groq timeout (attempt {attempt}).")
                if attempt < MAX_RETRIES:
                    time.sleep(2)
                    last_error = GroqTimeoutError()
                else:
                    raise GroqTimeoutError() from e

            except APIStatusError as e:
                logger.error(f"Groq API status error: {e.status_code} — {e.message}")
                raise GroqEmptyResponseError() from e

            except (GroqEmptyResponseError, GroqAPIKeyError):
                raise

            except Exception as e:
                logger.error(f"Unexpected Groq error: {e}")
                raise GroqEmptyResponseError() from e

        if last_error:
            raise last_error

    # ── Startup Validation ────────────────────────────────────────────────────

    def _validate_api_key(self):
        """Quick smoke-test at startup to catch bad API keys early."""
        try:
            self.client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
            )
        except RateLimitError:
            pass  # valid key, just rate-limited
        except Exception as e:
            err_str = str(e).lower()
            if "api key" in err_str or "unauthorized" in err_str or "auth" in err_str:
                raise GroqAPIKeyError()
            # Other errors (network, timeout) — don't block startup
            logger.warning(f"API key validation inconclusive: {e}")
