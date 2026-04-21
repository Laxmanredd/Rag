"""
Indexer — handles all file types, chunking, metadata enrichment,
dense embedding, BM25 sparse index, and ChromaDB persistence.
"""

import os
import hashlib
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple

import chardet
import pandas as pd
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from langchain_text_splitters import RecursiveCharacterTextSplitter

from exceptions import (
    UnsupportedFileTypeError,
    FileTooLargeError,
    EmptyFileError,
    CorruptFileError,
    DuplicateDocumentError,
    TooManyColumnsError,
    EncodingDetectionError,
    EmbeddingError,
    VectorStoreError,
)

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".csv", ".xlsx", ".xls"}
MAX_FILE_SIZE_MB = 20
MAX_COLUMNS = 50
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
_LOCAL_EMBED = "./models/all-MiniLM-L6-v2"
EMBED_MODEL_NAME = _LOCAL_EMBED if os.path.exists(_LOCAL_EMBED) else "all-MiniLM-L6-v2"
CHROMA_DIR = "./chroma_db"


# ── Indexer Class ─────────────────────────────────────────────────────────────

class Indexer:
    def __init__(self):
        logger.info("Initializing Indexer...")
        self.embed_model = SentenceTransformer(EMBED_MODEL_NAME)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", " ", ""]
        )
        self.chroma_client = chromadb.PersistentClient(
            path=CHROMA_DIR,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name="rag_documents",
            metadata={"hnsw:space": "cosine"}
        )
        # BM25 state — rebuilt on every new index
        self.bm25: BM25Okapi | None = None
        self.bm25_chunks: List[Dict[str, Any]] = []
        self._reload_bm25()
        logger.info("Indexer ready.")

    # ── Public API ────────────────────────────────────────────────────────────

    def index_file(self, file_path: str) -> Dict[str, Any]:
        """
        Entry point for indexing any supported file.
        Returns a summary dict with chunk count and metadata.
        """
        path = Path(file_path)
        self._validate_file(path)

        ext = path.suffix.lower()
        file_hash = self._file_hash(path)
        self._check_duplicate(file_hash, path.name)

        logger.info(f"Indexing '{path.name}' (ext={ext})")

        if ext in {".csv", ".xlsx", ".xls"}:
            chunks, df_preview = self._process_tabular(path, ext, file_hash)
        else:
            chunks = self._process_document(path, ext, file_hash)
            df_preview = None

        if not chunks:
            raise EmptyFileError(path.name)

        self._embed_and_store(chunks)
        self._rebuild_bm25()

        logger.info(f"Indexed {len(chunks)} chunks from '{path.name}'")
        return {
            "file_name": path.name,
            "chunk_count": len(chunks),
            "file_hash": file_hash,
            "df_preview": df_preview,
        }

    def get_all_chunks(self) -> List[Dict[str, Any]]:
        """Return all stored chunks (for BM25 rebuild after restart)."""
        return self.bm25_chunks

    def clear_index(self):
        """Wipe all indexed documents."""
        try:
            self.chroma_client.delete_collection("rag_documents")
            self.collection = self.chroma_client.get_or_create_collection(
                name="rag_documents",
                metadata={"hnsw:space": "cosine"}
            )
            self.bm25 = None
            self.bm25_chunks = []
            logger.info("Index cleared.")
        except Exception as e:
            raise VectorStoreError("clear", str(e))

    # ── File Validation ───────────────────────────────────────────────────────

    def _validate_file(self, path: Path):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFileTypeError(path.name)

        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > MAX_FILE_SIZE_MB:
            raise FileTooLargeError(path.name, size_mb, MAX_FILE_SIZE_MB)

    def _check_duplicate(self, file_hash: str, file_name: str):
        existing = self.collection.get(where={"file_hash": file_hash})
        if existing and existing["ids"]:
            raise DuplicateDocumentError(file_name)

    @staticmethod
    def _file_hash(path: Path) -> str:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(8192), b""):
                h.update(block)
        return h.hexdigest()

    # ── Document Parsers ──────────────────────────────────────────────────────

    def _process_document(self, path: Path, ext: str, file_hash: str) -> List[Dict[str, Any]]:
        raw_text = self._extract_text(path, ext)
        if not raw_text.strip():
            raise EmptyFileError(path.name)

        splits = self.splitter.split_text(raw_text)
        chunks = []
        for i, text in enumerate(splits):
            chunks.append({
                "id": f"{file_hash}_{i}",
                "text": text.strip(),
                "metadata": {
                    "source": path.name,
                    "file_hash": file_hash,
                    "chunk_index": i,
                    "total_chunks": len(splits),
                    "file_type": ext.lstrip("."),
                }
            })
        return chunks

    def _extract_text(self, path: Path, ext: str) -> str:
        try:
            if ext == ".pdf":
                return self._extract_pdf(path)
            elif ext == ".txt":
                return self._extract_txt(path)
            elif ext == ".docx":
                return self._extract_docx(path)
        except (EmptyFileError, CorruptFileError):
            raise
        except Exception as e:
            raise CorruptFileError(path.name, str(e))
        return ""

    def _extract_pdf(self, path: Path) -> str:
        # Try pdfplumber first (better for complex layouts), fall back to pypdf2
        try:
            import pdfplumber
            with pdfplumber.open(str(path)) as pdf:
                text = "\n".join(
                    page.extract_text() or "" for page in pdf.pages
                )
            if text.strip():
                return text
        except Exception:
            pass

        try:
            import PyPDF2
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                if reader.is_encrypted:
                    raise CorruptFileError(path.name, "PDF is password-protected")
                text = "\n".join(
                    page.extract_text() or "" for page in reader.pages
                )
            return text
        except CorruptFileError:
            raise
        except Exception as e:
            raise CorruptFileError(path.name, str(e))

    def _extract_txt(self, path: Path) -> str:
        raw = path.read_bytes()
        detected = chardet.detect(raw)
        encoding = detected.get("encoding") or "utf-8"
        if not encoding:
            raise EncodingDetectionError(path.name)
        try:
            return raw.decode(encoding, errors="replace")
        except Exception as e:
            raise CorruptFileError(path.name, str(e))

    def _extract_docx(self, path: Path) -> str:
        try:
            from docx import Document
            doc = Document(str(path))
            return "\n".join(para.text for para in doc.paragraphs if para.text.strip())
        except Exception as e:
            raise CorruptFileError(path.name, str(e))

    # ── Tabular Parsers ───────────────────────────────────────────────────────

    def _process_tabular(
        self, path: Path, ext: str, file_hash: str
    ) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
        try:
            if ext == ".csv":
                df_map = self._load_csv(path)
            else:
                df_map = self._load_excel(path)
        except (TooManyColumnsError, EmptyFileError, EncodingDetectionError):
            raise
        except Exception as e:
            raise CorruptFileError(path.name, str(e))

        all_chunks = []
        first_df = None

        for sheet_name, df in df_map.items():
            if first_df is None:
                first_df = df

            df = df.dropna(how="all")
            if df.empty:
                continue

            if len(df.columns) > MAX_COLUMNS:
                raise TooManyColumnsError(path.name, len(df.columns))

            df = df.fillna("N/A").astype(str)
            rows_text = self._dataframe_to_text(df)

            splits = self.splitter.split_text("\n".join(rows_text))
            for i, text in enumerate(splits):
                all_chunks.append({
                    "id": f"{file_hash}_{sheet_name}_{i}",
                    "text": text.strip(),
                    "metadata": {
                        "source": path.name,
                        "file_hash": file_hash,
                        "sheet": sheet_name,
                        "chunk_index": i,
                        "total_chunks": len(splits),
                        "file_type": ext.lstrip("."),
                    }
                })

        return all_chunks, first_df

    def _load_csv(self, path: Path) -> Dict[str, pd.DataFrame]:
        raw = path.read_bytes()
        detected = chardet.detect(raw)
        encoding = detected.get("encoding") or "utf-8"
        if not encoding:
            raise EncodingDetectionError(path.name)
        df = pd.read_csv(path, encoding=encoding, encoding_errors="replace")
        if df.empty:
            raise EmptyFileError(path.name)
        return {"Sheet1": df}

    def _load_excel(self, path: Path) -> Dict[str, pd.DataFrame]:
        sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl")
        if not sheets:
            raise EmptyFileError(path.name)
        return sheets

    @staticmethod
    def _dataframe_to_text(df: pd.DataFrame) -> List[str]:
        """Convert each row to a natural language sentence."""
        rows = []
        for _, row in df.iterrows():
            parts = [f"{col} is {val}" for col, val in row.items() if val not in ("N/A", "", "nan")]
            if parts:
                rows.append(", ".join(parts) + ".")
        return rows

    # ── Embedding & Storage ───────────────────────────────────────────────────

    def _embed_and_store(self, chunks: List[Dict[str, Any]]):
        texts = [c["text"] for c in chunks]
        try:
            embeddings = self.embed_model.encode(
                texts, show_progress_bar=False, batch_size=32
            ).tolist()
        except Exception as e:
            raise EmbeddingError(str(e))

        try:
            self.collection.add(
                ids=[c["id"] for c in chunks],
                documents=texts,
                embeddings=embeddings,
                metadatas=[c["metadata"] for c in chunks],
            )
        except Exception as e:
            raise VectorStoreError("add", str(e))

    # ── BM25 ──────────────────────────────────────────────────────────────────

    def _rebuild_bm25(self):
        try:
            result = self.collection.get(include=["documents", "metadatas"])
            self.bm25_chunks = [
                {"id": id_, "text": doc, "metadata": meta}
                for id_, doc, meta in zip(
                    result["ids"], result["documents"], result["metadatas"]
                )
            ]
            if self.bm25_chunks:
                tokenized = [c["text"].lower().split() for c in self.bm25_chunks]
                self.bm25 = BM25Okapi(tokenized)
            else:
                self.bm25 = None
        except Exception as e:
            logger.warning(f"BM25 rebuild failed: {e}")
            self.bm25 = None

    def _reload_bm25(self):
        """Load BM25 from existing ChromaDB data on startup."""
        self._rebuild_bm25()
