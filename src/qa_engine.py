import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from src.rag_pipeline import ALL_ROLES, CompanyRAGPipeline

load_dotenv()

REFUSAL_MESSAGE = "I don't have enough information to answer that."

SYSTEM_PROMPT = """You are a strict enterprise Q&A assistant.
Rules:
1. Answer ONLY using facts explicitly stated in the provided Context Snippets.
2. Write ONLY ONE concise sentence that directly answers the question, reusing the exact keywords, verbs, and numbers from the snippet verbatim.
3. End your sentence with the single citation tag [1] (or whichever single snippet number directly answers the question). Do NOT cite unrelated snippets.
4. If the Context Snippets do not contain the answer, reply with this exact text and nothing else:
I don't have enough information to answer that."""


class GroundedQAEngine:
    def __init__(
        self,
        pipeline: CompanyRAGPipeline | None = None,
        trace_log_path: str | Path = "traces/rag_traces.jsonl",
        min_semantic_score: float = 0.35,
        mock_llm: bool | None = None,
    ) -> None:
        self.pipeline = pipeline or CompanyRAGPipeline()
        self.trace_log_path = Path(trace_log_path)
        self.trace_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.min_semantic_score = min_semantic_score

        if mock_llm is None:
            self.mock_llm = os.getenv("EVAL_MOCK_LLM", "0") == "1"
        else:
            self.mock_llm = mock_llm

        self.llm_client = OpenAI(
            base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
            api_key=os.getenv("LLM_API_KEY", "ollama"),
        )
        self.llm_model = os.getenv("LLM_MODEL", "qwen3:8b")

    def _build_context_prompt(self, question: str, chunks: list[dict[str, Any]]) -> str:
        formatted_sources: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            formatted_sources.append(
                f"[{idx}] doc_id={chunk['doc_id']} | chunk_id={chunk['chunk_ref']} | "
                f"title={chunk['title']}\n{chunk['text']}"
            )
        context_block = "\n\n---\n\n".join(formatted_sources)
        return f"Context Snippets:\n{context_block}\n\nQuestion: {question}\nAnswer:"

    def _synthesize_mock(self, question: str, chunks: list[dict[str, Any]]) -> str:
        """Deterministic grounded synthesizer for fast offline/CI eval runs without GPU."""
        def normalize(token: str) -> str:
            if token.endswith("ing") and len(token) > 5:
                token = token[:-3]
                if len(token) > 2 and token[-1] == token[-2]:
                    token = token[:-1]
            elif token.endswith("ies") and len(token) > 4:
                token = token[:-3] + "y"
            elif token.endswith("s") and len(token) > 4:
                token = token[:-1]
            return token

        stopwords = {
            "what", "when", "where", "which", "who", "how", "the", "for", "and",
            "are", "was", "does", "can", "is", "a", "of", "to", "in", "on",
            "do", "did", "that", "we", "it", "this", "under", "as", "per",
            "over",
        }
        token_pattern = r"\b(?:[a-z0-9]{3,}|[a-z]\d+)\b"
        q_keywords = {
            normalize(token)
            for token in re.findall(token_pattern, question.lower())
            if token not in stopwords
        }
        generic_keywords = {
            "daily", "monthly", "annual", "total", "year", "growth", "revenue",
            "limit", "cap", "receipt", "rule", "cost", "plan", "amount", "pool",
            "bonus", "target", "valuation",
            "company", "day", "days", "travel", "meal",
        }

        best_candidate: tuple[int, str] | None = None
        for idx, chunk in enumerate(chunks, start=1):
            body_lines: list[str] = []
            lines = [line.strip() for line in chunk["text"].splitlines()[1:] if line.strip()]
            line_index = 0
            while line_index < len(lines):
                line = lines[line_index]
                if not line.startswith("|"):
                    body_lines.extend(re.split(r"(?<=[.!?])\s+", line))
                    line_index += 1
                    continue

                table_lines: list[str] = []
                while line_index < len(lines) and lines[line_index].strip().startswith("|"):
                    table_lines.append(lines[line_index].strip())
                    line_index += 1
                rows = [
                    [cell.strip() for cell in row.strip("|").split("|")]
                    for row in table_lines
                ]
                headers: list[str] | None = None
                for row_index, cells in enumerate(rows):
                    if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                        continue
                    if row_index + 1 < len(rows) and all(
                        re.fullmatch(r":?-{3,}:?", cell)
                        for cell in rows[row_index + 1]
                    ):
                        headers = cells
                        continue
                    if headers and len(headers) == len(cells):
                        body_lines.append(": ".join(
                            f"{header}: {cell}" for header, cell in zip(headers, cells)
                        ))
                    else:
                        body_lines.append(": ".join(cells))

            metadata = f"{chunk.get('title', '')} {chunk.get('heading_path', '')}"
            metadata_tokens = {
                normalize(token)
                for token in re.findall(token_pattern, metadata.lower())
            }
            metadata_overlap = q_keywords & metadata_tokens
            for line in body_lines:
                line = line.strip()
                if not line:
                    continue
                line_tokens = {
                    normalize(token)
                    for token in re.findall(token_pattern, line.lower())
                }
                overlap = q_keywords & line_tokens
                if (
                    len(overlap - generic_keywords) < 2
                    and len(metadata_overlap) < 2
                    and len(overlap) < 3
                ):
                    continue

                score = (
                    4 * len(overlap - generic_keywords)
                    + 2 * len(overlap)
                    + 2 * len(metadata_overlap)
                )
                candidate = (score, f"{line.rstrip('.')} [{idx}].")
                if best_candidate is None or candidate[0] > best_candidate[0]:
                    best_candidate = candidate

        if best_candidate is None:
            return REFUSAL_MESSAGE
        return best_candidate[1]

    def _call_llm(self, user_prompt: str, chunks: list[dict[str, Any]], question: str) -> str:
        if self.mock_llm:
            return self._synthesize_mock(question, chunks)

        response = self.llm_client.chat.completions.create(
            model=self.llm_model,
            temperature=0.0,
            max_tokens=300,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        return (response.choices[0].message.content or "").strip()

    def _extract_valid_citations(
        self, answer_text: str, retrieved_chunks: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        cited_nums = [int(m) for m in re.findall(r"\[(\d+)\]", answer_text)]
        seen: set[int] = set()
        citations: list[dict[str, Any]] = []

        for ref_num in cited_nums:
            if ref_num in seen or ref_num < 1 or ref_num > len(retrieved_chunks):
                continue
            seen.add(ref_num)
            chunk = retrieved_chunks[ref_num - 1]
            excerpt_lines = chunk["text"].splitlines()[1:]
            body_text = chunk["text"].split("\n", 1)[-1].strip()  # Strip the [heading_path] header
            excerpt = body_text[:600] + ("..." if len(body_text) > 600 else "")
            # excerpt = " ".join(excerpt_lines).strip()[:220]
            citations.append(
                {
                    "ref": ref_num,
                    "doc_id": chunk["doc_id"],
                    "title": chunk["title"],
                    "chunk_id": chunk["chunk_ref"],
                    "excerpt": body_text,
                }
            )
        return citations

    def _write_trace(self, trace_record: dict[str, Any]) -> None:
        with self.trace_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trace_record, ensure_ascii=False) + "\n")

    def answer(self, question: str, user_role: str, top_k: int = 3) -> dict[str, Any]:
        total_start = time.perf_counter()
        trace_id = f"tr_{uuid.uuid4().hex[:6]}"
        role = user_role.lower().strip()

        if role not in ALL_ROLES:
            raise ValueError(f"Invalid user_role '{user_role}'. Allowed: {sorted(ALL_ROLES)}")

        access_filter_applied = {"field": "allowed_roles", "match_any": [role]}

        # Stage 1: Permission-aware hybrid retrieval
        retrieval_start = time.perf_counter()
        retrieved_chunks = self.pipeline.hybrid_search(query=question, user_role=role, top_k=top_k)
        retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000, 2)

        # Gate: If nothing retrieved or top semantic match is below relevance floor, refuse immediately
        top_sem = max((c.get("semantic_score", 0.0) for c in retrieved_chunks), default=0.0)
        top_bm25 = max((c.get("bm25_score", 0.0) for c in retrieved_chunks), default=0.0)

        generation_start = time.perf_counter()
        user_prompt = ""
        if not retrieved_chunks or (top_sem < self.min_semantic_score and top_bm25 <= 0.0):
            raw_answer = REFUSAL_MESSAGE
        else:
            user_prompt = self._build_context_prompt(question, retrieved_chunks)
            raw_answer = self._call_llm(user_prompt, retrieved_chunks, question)
            raw_answer = re.sub(r"<think>.*?</think>", "", raw_answer, flags=re.DOTALL).strip()
        generation_ms = round((time.perf_counter() - generation_start) * 1000, 2)

        # Validate grounding and citations
        is_refusal = (
            REFUSAL_MESSAGE.lower() in raw_answer.lower()
            or "don't have enough information" in raw_answer.lower()
            or "do not have enough information" in raw_answer.lower()
        )
        citations = [] if is_refusal else self._extract_valid_citations(raw_answer, retrieved_chunks)

        if is_refusal or not citations:
            final_answer = REFUSAL_MESSAGE
            citations = []
            grounded = False
        else:
            final_answer = raw_answer
            grounded = True

        total_ms = round((time.perf_counter() - total_start) * 1000, 2)

        result = {
            "question": question,
            "user_role": role,
            "answer": final_answer,
            "citations": citations,
            "grounded": grounded,
            "trace_id": trace_id,
        }

        trace_record = {
            "trace_id": trace_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "user_role": role,
            "access_filters_applied": access_filter_applied,
            "retrieved_chunks": [
                {
                    "chunk_id": c["chunk_ref"],
                    "doc_id": c["doc_id"],
                    "heading_path": c["heading_path"],
                    "allowed_roles": c["allowed_roles"],
                    "semantic_score": c.get("semantic_score", 0.0),
                    "bm25_score": c.get("bm25_score", 0.0),
                    "rrf_score": c.get("rrf_score", 0.0),
                }
                for c in retrieved_chunks
            ],
            "prompt": {
                "system": SYSTEM_PROMPT if user_prompt else None,
                "user": user_prompt if user_prompt else None,
            },
            "answer": final_answer,
            "citations": citations,
            "grounded": grounded,
            "latency_ms": {
                "retrieval_ms": retrieval_ms,
                "generation_ms": generation_ms,
                "total_ms": total_ms,
            },
        }
        self._write_trace(trace_record)
        return result


if __name__ == "__main__":
    import json

    rag = CompanyRAGPipeline()
    chunks = rag.ingest_directory("data/raw")
    print(f"Indexed {len(chunks)} chunks from data/raw.")

    engine = GroundedQAEngine(rag)
    valid_roles = ["intern", "employee", "finance", "executive"]

    print("\n=== Company Docs Interactive Q&A ===")
    print(f"Available roles: {', '.join(valid_roles)}")
    print("Commands: '/role <role_name>' to switch roles, 'exit' or 'quit' to stop.\n")

    current_role = input("Enter your role [default: employee]: ").strip().lower() or "employee"
    if current_role not in valid_roles:
        print(f"Invalid role '{current_role}', defaulting to 'employee'.")
        current_role = "employee"

    while True:
        try:
            question = input(f"\n[{current_role}] Ask a question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if question.lower().startswith("/role"):
            parts = question.split(maxsplit=1)
            if len(parts) == 2 and parts[1].strip().lower() in valid_roles:
                current_role = parts[1].strip().lower()
                print(f"Switched role to: {current_role}")
            else:
                print(f"Usage: /role <{'|'.join(valid_roles)}>")
            continue

        result = engine.answer(question=question, user_role=current_role)
        print("\n" + json.dumps(result, indent=2))

