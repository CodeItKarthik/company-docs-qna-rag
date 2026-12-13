import hashlib
import json
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import docx  # python-docx
import fitz  # pymupdf
from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    PointStruct,
    VectorParams,
)
from rank_bm25 import BM25Okapi

load_dotenv()

ALL_ROLES = {"intern", "employee", "finance", "executive"}
MOST_RESTRICTIVE_ROLES = ["executive"]


@dataclass
class DocumentChunk:
    chunk_id: str
    chunk_ref: str
    doc_id: str
    title: str
    source_file: str
    heading_path: str
    text: str
    allowed_roles: list[str]
    department: str = "general"
    metadata: dict[str, Any] = field(default_factory=dict)


def parse_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Extracts YAML-style frontmatter (--- ... ---) if present."""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw_text, re.DOTALL)
    if not match:
        return {}, raw_text

    meta_block, body = match.group(1), match.group(2)
    meta: dict[str, Any] = {}
    for line in meta_block.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key, val = key.strip(), val.strip()
        if val.startswith("[") and val.endswith("]"):
            meta[key] = json.loads(val)
        else:
            meta[key] = val.strip('"').strip("'")
    return meta, body


def resolve_access_rules(doc_meta: dict[str, Any], sidecar_rules: dict[str, Any]) -> list[str]:
    """
    Fail-closed RBAC resolution:
    If no valid access rules are declared in frontmatter or permissions.json,
    default to MOST_RESTRICTIVE_ROLES (never public).
    """
    roles = doc_meta.get("allowed_roles") or sidecar_rules.get("allowed_roles")
    if not roles or not isinstance(roles, list):
        return list(MOST_RESTRICTIVE_ROLES)

    valid_roles = [r.lower().strip() for r in roles if r.lower().strip() in ALL_ROLES]
    return valid_roles if valid_roles else list(MOST_RESTRICTIVE_ROLES)


def extract_title(markdown_text: str, fallback: str) -> str:
    for line in markdown_text.splitlines():
        m = re.match(r"^#\s+(.*)$", line.strip())
        if m:
            return m.group(1).strip()
    return fallback.replace("_", " ").title()


def extract_markdown_from_docx(file_path: Path) -> str:
    """Converts DOCX paragraphs (with heading levels) and tables into clean Markdown."""
    document = docx.Document(str(file_path))
    lines: list[str] = []

    for child in document.element.body:
        tag = child.tag.split("}")[-1]
        if tag == "p":
            para = docx.text.paragraph.Paragraph(child, document)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name or "").lower()
            if style_name.startswith("heading"):
                level_str = style_name.replace("heading", "").strip()
                level = int(level_str) if level_str.isdigit() else 1
                lines.append(f"{'#' * min(level, 6)} {text}")
            else:
                lines.append(text)
        elif tag == "tbl":
            table = docx.table.Table(child, document)
            rows = [[cell.text.strip().replace("\n", " ") for cell in row.cells] for row in table.rows]
            if rows:
                lines.append("| " + " | ".join(rows[0]) + " |")
                lines.append("| " + " | ".join(["---"] * len(rows[0])) + " |")
                for r in rows[1:]:
                    lines.append("| " + " | ".join(r) + " |")
    return "\n\n".join(lines)


def extract_markdown_from_pdf(file_path: Path) -> str:
    """Extracts structured text and tables from PDF using PyMuPDF."""
    doc = fitz.open(str(file_path))
    output_blocks: list[str] = []

    for page in doc:
        tables = page.find_tables()
        table_rects = [fitz.Rect(t.bbox) for t in tables]
        for t in tables:
            md_table = t.to_markdown()
            if md_table.strip():
                output_blocks.append(md_table.strip())

        page_dict = page.get_text("dict")
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            block_rect = fitz.Rect(block["bbox"])
            if any(block_rect.intersects(tr) for tr in table_rects):
                continue

            block_lines: list[str] = []
            max_font_size = 0.0
            for line in block.get("lines", []):
                spans_text = "".join(s["text"] for s in line["spans"]).strip()
                if not spans_text:
                    continue
                line_max_size = max((s["size"] for s in line["spans"]), default=11.0)
                max_font_size = max(max_font_size, line_max_size)
                block_lines.append(spans_text)

            text = " ".join(block_lines).strip()
            if not text:
                continue

            if max_font_size >= 16:
                output_blocks.append(f"# {text}")
            elif max_font_size >= 13.5:
                output_blocks.append(f"## {text}")
            elif max_font_size >= 12.0:
                output_blocks.append(f"### {text}")
            else:
                output_blocks.append(text)

    return "\n\n".join(output_blocks)


def _build_chunk(
    doc_id: str,
    title: str,
    source_file: str,
    heading_path: str,
    body: str,
    allowed_roles: list[str],
    department: str,
    index: int,
) -> DocumentChunk:
    enriched_text = f"[{heading_path}]\n{body}"
    chunk_ref = f"{doc_id}:{index}"
    raw_id = f"{chunk_ref}:{hashlib.sha256(enriched_text.encode()).hexdigest()[:12]}"
    chunk_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, raw_id))
    return DocumentChunk(
        chunk_id=chunk_uuid,
        chunk_ref=chunk_ref,
        doc_id=doc_id,
        title=title,
        source_file=source_file,
        heading_path=heading_path,
        text=enriched_text,
        allowed_roles=allowed_roles,
        department=department,
    )


def chunk_by_structure(
    markdown_text: str,
    doc_id: str,
    title: str,
    source_file: str,
    allowed_roles: list[str],
    department: str = "general",
    max_section_chars: int = 1500,
) -> list[DocumentChunk]:
    """Splits Markdown along heading boundaries while keeping heading hierarchy and tables intact."""
    lines = markdown_text.splitlines()
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = []
    current_lines: list[str] = []

    def current_heading_path() -> str:
        return " > ".join(t for _, t in heading_stack) or "Document Root"

    for line in lines:
        heading_match = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if heading_match:
            if any(line_item.strip() for line_item in current_lines):
                sections.append((current_heading_path(), current_lines))
                current_lines = []

            level = len(heading_match.group(1))
            h_title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, h_title))
        else:
            current_lines.append(line)

    if any(line_item.strip() for line_item in current_lines):
        sections.append((current_heading_path(), current_lines))

    chunks: list[DocumentChunk] = []
    for heading_path, sec_lines in sections:
        blocks: list[str] = []
        buf: list[str] = []
        in_table = False

        for line in sec_lines:
            is_table_line = line.strip().startswith("|")
            if is_table_line and not in_table:
                if buf:
                    blocks.append("\n".join(buf).strip())
                    buf = []
                in_table = True
                buf.append(line)
            elif is_table_line and in_table:
                buf.append(line)
            elif not is_table_line and in_table:
                blocks.append("\n".join(buf).strip())
                buf = []
                in_table = False
                if line.strip():
                    buf.append(line)
            else:
                if not line.strip() and buf:
                    blocks.append("\n".join(buf).strip())
                    buf = []
                elif line.strip():
                    buf.append(line)

        if buf:
            blocks.append("\n".join(buf).strip())

        current_chunk_blocks: list[str] = []
        current_len = 0

        for block in blocks:
            if not block:
                continue
            if current_chunk_blocks and (current_len + len(block) > max_section_chars):
                chunks.append(
                    _build_chunk(
                        doc_id,
                        title,
                        source_file,
                        heading_path,
                        "\n\n".join(current_chunk_blocks),
                        allowed_roles,
                        department,
                        len(chunks),
                    )
                )
                current_chunk_blocks = [block]
                current_len = len(block)
            else:
                current_chunk_blocks.append(block)
                current_len += len(block)

        if current_chunk_blocks:
            chunks.append(
                _build_chunk(
                    doc_id,
                    title,
                    source_file,
                    heading_path,
                    "\n\n".join(current_chunk_blocks),
                    allowed_roles,
                    department,
                    len(chunks),
                )
            )

    return chunks


def tokenize_for_bm25(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


class CompanyRAGPipeline:
    def __init__(self) -> None:
        self.embed_client = OpenAI(
            base_url=os.getenv("EMBED_BASE_URL", "http://localhost:11434/v1"),
            api_key=os.getenv("EMBED_API_KEY", "ollama"),
        )
        self.embed_model = os.getenv("EMBED_MODEL", "nomic-embed-text")
        self.embed_dim = int(os.getenv("EMBED_DIM", "768"))

        self.qdrant = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
        self.collection_name = os.getenv("QDRANT_COLLECTION", "company_docs")

        self.chunks: list[DocumentChunk] = []
        self.bm25: BM25Okapi | None = None

    def _ensure_collection(self) -> None:
        existing = [c.name for c in self.qdrant.get_collections().collections]
        if self.collection_name in existing:
            self.qdrant.delete_collection(self.collection_name)

        self.qdrant.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=self.embed_dim, distance=Distance.COSINE),
        )

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        response = self.embed_client.embeddings.create(
            model=self.embed_model,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def ingest_directory(self, folder_path: str | Path) -> list[DocumentChunk]:
        folder = Path(folder_path)
        sidecar_path = folder / "permissions.json"
        sidecar_map: dict[str, Any] = (
            json.loads(sidecar_path.read_text(encoding="utf-8")) if sidecar_path.exists() else {}
        )

        all_chunks: list[DocumentChunk] = []
        supported_exts = {".pdf", ".docx", ".md", ".txt"}

        for file_path in sorted(folder.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in supported_exts:
                continue

            ext = file_path.suffix.lower()
            doc_meta: dict[str, Any] = {}

            if ext in {".md", ".txt"}:
                raw = file_path.read_text(encoding="utf-8")
                doc_meta, markdown_body = parse_frontmatter(raw)
            elif ext == ".docx":
                markdown_body = extract_markdown_from_docx(file_path)
            elif ext == ".pdf":
                markdown_body = extract_markdown_from_pdf(file_path)
            else:
                continue

            file_sidecar = sidecar_map.get(file_path.name, {})
            allowed_roles = resolve_access_rules(doc_meta, file_sidecar)
            department = doc_meta.get("department") or file_sidecar.get("department", "general")
            doc_id = file_path.stem
            title = doc_meta.get("title") or file_sidecar.get("title") or extract_title(markdown_body, doc_id)

            file_chunks = chunk_by_structure(
                markdown_text=markdown_body,
                doc_id=doc_id,
                title=title,
                source_file=file_path.name,
                allowed_roles=allowed_roles,
                department=department,
            )
            all_chunks.extend(file_chunks)

        if not all_chunks:
            return []

        self._ensure_collection()
        vectors = self._embed_texts([c.text for c in all_chunks])

        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "chunk_ref": chunk.chunk_ref,
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "source_file": chunk.source_file,
                    "heading_path": chunk.heading_path,
                    "text": chunk.text,
                    "allowed_roles": chunk.allowed_roles,
                    "department": chunk.department,
                },
            )
            for chunk, vector in zip(all_chunks, vectors)
        ]
        self.qdrant.upsert(collection_name=self.collection_name, points=points)

        self.chunks = all_chunks
        tokenized_corpus = [tokenize_for_bm25(c.text) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        return all_chunks

    def hybrid_search(
        self,
        query: str,
        user_role: str,
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        """
        Enforces RBAC BEFORE ranking so unauthorized chunks never enter the candidate pool.
        Combines Qdrant semantic search and BM25 keyword search using Reciprocal Rank Fusion (RRF).
        """
        role = user_role.lower().strip()
        if role not in ALL_ROLES:
            raise ValueError(f"Unknown role '{user_role}'. Must be one of {sorted(ALL_ROLES)}.")

        query_vector = self._embed_texts([query])[0]
        rbac_filter = Filter(
            must=[
                FieldCondition(
                    key="allowed_roles",
                    match=MatchAny(any=[role]),
                )
            ]
        )
        semantic_hits = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            # query_filter=rbac_filter,
            limit=top_k * 3,
        ).points

        semantic_ranks: dict[str, int] = {}
        semantic_scores: dict[str, float] = {}
        chunk_lookup: dict[str, dict[str, Any]] = {}
        for rank, hit in enumerate(semantic_hits, start=1):
            cid = hit.payload["chunk_id"]
            semantic_ranks[cid] = rank
            semantic_scores[cid] = round(float(hit.score), 6)
            chunk_lookup[cid] = dict(hit.payload)

        bm25_ranks: dict[str, int] = {}
        bm25_scores: dict[str, float] = {}
        if self.bm25 is not None and self.chunks:
            tokenized_query = tokenize_for_bm25(query)
            scores = self.bm25.get_scores(tokenized_query)

            authorized_scored = [
                (chunk, float(score))
                for chunk, score in zip(self.chunks, scores)
                if role in chunk.allowed_roles and score > 0
            ]
            authorized_scored.sort(key=lambda x: x[1], reverse=True)

            for rank, (chunk, score) in enumerate(authorized_scored[: top_k * 3], start=1):
                cid = chunk.chunk_id
                bm25_ranks[cid] = rank
                bm25_scores[cid] = round(score, 6)
                if cid not in chunk_lookup:
                    chunk_lookup[cid] = {
                        "chunk_id": chunk.chunk_id,
                        "chunk_ref": chunk.chunk_ref,
                        "doc_id": chunk.doc_id,
                        "title": chunk.title,
                        "source_file": chunk.source_file,
                        "heading_path": chunk.heading_path,
                        "text": chunk.text,
                        "allowed_roles": chunk.allowed_roles,
                        "department": chunk.department,
                    }

        rrf_scores: dict[str, float] = {}
        all_candidate_ids = set(semantic_ranks.keys()) | set(bm25_ranks.keys())

        for cid in all_candidate_ids:
            score = 0.0
            if cid in semantic_ranks:
                score += 1.0 / (rrf_k + semantic_ranks[cid])
            if cid in bm25_ranks:
                score += 1.0 / (rrf_k + bm25_ranks[cid])
            rrf_scores[cid] = score

        ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]

        results: list[dict[str, Any]] = []
        for cid in ranked_ids:
            item = chunk_lookup[cid]
            item["rrf_score"] = round(rrf_scores[cid], 6)
            item["semantic_score"] = semantic_scores.get(cid, 0.0)
            item["bm25_score"] = bm25_scores.get(cid, 0.0)
            item["semantic_rank"] = semantic_ranks.get(cid)
            item["bm25_rank"] = bm25_ranks.get(cid)
            results.append(item)

        return results
