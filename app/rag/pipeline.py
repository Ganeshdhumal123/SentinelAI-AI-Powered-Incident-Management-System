"""RAG pipeline using LangChain and ChromaDB for safety procedure retrieval."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import Settings
from app.models.schemas import RetrievedProcedure


class LocalHashEmbeddings(Embeddings):
    """Deterministic offline embedding model using signed token/n-gram hashing.

    Used automatically when GOOGLE_API_KEY is not configured so that ChromaDB
    indexing and semantic-style similarity search work reliably offline.
    """

    def __init__(self, dimension: int = 256) -> None:
        self.dimension = dimension

    def _embed_text(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        # Unigrams + bigrams for better phrase matching
        features = list(tokens) + [
            f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)
        ]
        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_text(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_text(text)


class SafetyRAGPipeline:
    """Manages ingestion and retrieval of safety SOPs in ChromaDB."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._embeddings = self._build_embeddings()
        self._vectorstore: Optional[Chroma] = None
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=100,
            separators=["\n## ", "\n### ", "\n\n", "\n", " "],
        )

    def _build_embeddings(self) -> Embeddings:
        if self.settings.google_api_key.strip():
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            return GoogleGenerativeAIEmbeddings(
                model=self.settings.gemini_embedding_model,
                google_api_key=self.settings.google_api_key,
            )
        return LocalHashEmbeddings()

    @property
    def embedding_provider(self) -> str:
        return "gemini" if self.settings.google_api_key.strip() else "local-hash"

    def _get_vectorstore(self) -> Chroma:
        if self._vectorstore is None:
            persist_dir = Path(self.settings.chroma_persist_dir)
            persist_dir.mkdir(parents=True, exist_ok=True)
            self._vectorstore = Chroma(
                collection_name=self.settings.chroma_collection_name,
                embedding_function=self._embeddings,
                persist_directory=str(persist_dir),
                collection_metadata={"hnsw:space": "cosine"},
            )
        return self._vectorstore

    def ingest_documents(self, force_reindex: bool = False) -> int:
        """Load safety docs from disk, split into chunks, and store in ChromaDB."""
        docs_dir = Path(self.settings.safety_docs_dir)
        if not docs_dir.exists():
            return 0

        vectorstore = self._get_vectorstore()
        existing_count = vectorstore._collection.count()
        if existing_count > 0 and not force_reindex:
            return existing_count

        if force_reindex and existing_count > 0:
            vectorstore.delete_collection()
            self._vectorstore = None
            vectorstore = self._get_vectorstore()

        raw_docs: list[Document] = []
        for path in sorted(docs_dir.glob("*")):
            if path.suffix.lower() not in {".md", ".txt"}:
                continue
            text = path.read_text(encoding="utf-8")
            first_line = text.splitlines()[0].lstrip("# ").strip() if text else path.stem
            raw_docs.append(
                Document(
                    page_content=text,
                    metadata={"source": path.name, "title": first_line},
                )
            )

        if not raw_docs:
            return 0

        chunks = self._text_splitter.split_documents(raw_docs)
        vectorstore.add_documents(chunks)
        return len(chunks)

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[RetrievedProcedure]:
        """Retrieve the most relevant safety procedure chunks for a query."""
        self.ingest_documents(force_reindex=False)
        vectorstore = self._get_vectorstore()
        if vectorstore._collection.count() == 0:
            return []

        k = top_k or self.settings.rag_top_k
        results = vectorstore.similarity_search_with_score(query, k=k)

        procedures: list[RetrievedProcedure] = []
        for doc, distance in results:
            similarity = 1.0 - float(distance)
            procedures.append(
                RetrievedProcedure(
                    source=str(doc.metadata.get("source", "unknown")),
                    title=str(doc.metadata.get("title", "Safety Procedure")),
                    content=doc.page_content.strip(),
                    relevance_score=round(max(0.0, min(1.0, similarity)), 4),
                )
            )
        return procedures

    def synthesize_guidance(
        self, query: str, procedures: list[RetrievedProcedure]
    ) -> str:
        """Synthesize actionable guidance from retrieved safety procedures."""
        if not procedures:
            return "No matching safety procedures found in the knowledge base."

        if self.settings.google_api_key.strip():
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI

                llm = ChatGoogleGenerativeAI(
                    model=self.settings.gemini_model,
                    google_api_key=self.settings.google_api_key,
                    temperature=0.1,
                )
                context = "\n\n---\n\n".join(
                    f"[{p.source}] {p.title}\n{p.content}" for p in procedures
                )
                prompt = (
                    "You are SentinelAI's safety procedure assistant. "
                    "Based strictly on the retrieved SOP excerpts below, provide a concise, "
                    "step-by-step response summary for the query.\n\n"
                    f"Query: {query}\n\n"
                    f"Retrieved SOPs:\n{context}"
                )
                response = llm.invoke(prompt)
                return str(response.content).strip()
            except Exception:
                pass

        # Deterministic summary fallback when running offline
        top = procedures[0]
        lines = [f"Top matched SOP: {top.title} ({top.source})."]
        for idx, proc in enumerate(procedures[:3], start=1):
            snippet = " ".join(proc.content.splitlines()[:4]).strip()
            lines.append(f"{idx}. [{proc.source}] {snippet[:220]}")
        return "\n".join(lines)
