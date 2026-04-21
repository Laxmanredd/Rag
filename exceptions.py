"""
Custom exception hierarchy for the RAG pipeline.
All user-facing messages are written to be clear and actionable.
"""


class RAGBaseException(Exception):
    """Root exception for all RAG pipeline errors."""
    def __init__(self, message: str, details: str = ""):
        self.message = message
        self.details = details
        super().__init__(message)

    def user_message(self) -> str:
        if self.details:
            return f"{self.message} — {self.details}"
        return self.message


# ── Upload / File Exceptions ──────────────────────────────────────────────────

class UnsupportedFileTypeError(RAGBaseException):
    """Raised when the uploaded file format is not supported."""
    def __init__(self, file_name: str):
        ext = file_name.rsplit(".", 1)[-1] if "." in file_name else "unknown"
        super().__init__(
            message=f"Unsupported file type: .{ext}",
            details="Supported formats: PDF, TXT, DOCX, CSV, XLSX, XLS"
        )


class FileTooLargeError(RAGBaseException):
    """Raised when the uploaded file exceeds the size limit."""
    def __init__(self, file_name: str, size_mb: float, limit_mb: float):
        super().__init__(
            message=f"File '{file_name}' is too large ({size_mb:.1f} MB)",
            details=f"Maximum allowed size is {limit_mb} MB"
        )


class EmptyFileError(RAGBaseException):
    """Raised when the uploaded file contains no extractable content."""
    def __init__(self, file_name: str):
        super().__init__(
            message=f"File '{file_name}' appears to be empty or has no readable content",
            details="Please check the file and try again"
        )


class CorruptFileError(RAGBaseException):
    """Raised when the file cannot be parsed (corrupt or password-protected)."""
    def __init__(self, file_name: str, reason: str = ""):
        super().__init__(
            message=f"Could not read '{file_name}' — file may be corrupt or password-protected",
            details=reason
        )


class DuplicateDocumentError(RAGBaseException):
    """Raised when the same document is uploaded more than once."""
    def __init__(self, file_name: str):
        super().__init__(
            message=f"'{file_name}' has already been indexed",
            details="To re-index, please remove it first or upload a different version"
        )


class TooManyColumnsError(RAGBaseException):
    """Raised for CSV/Excel files with an excessive number of columns."""
    def __init__(self, file_name: str, col_count: int, limit: int = 50):
        super().__init__(
            message=f"'{file_name}' has {col_count} columns (limit: {limit})",
            details="Please select or trim the relevant columns before uploading"
        )


class EncodingDetectionError(RAGBaseException):
    """Raised when file encoding cannot be determined."""
    def __init__(self, file_name: str):
        super().__init__(
            message=f"Could not detect text encoding for '{file_name}'",
            details="Try saving the file as UTF-8 and re-uploading"
        )


# ── Indexing Exceptions ───────────────────────────────────────────────────────

class EmbeddingError(RAGBaseException):
    """Raised when the embedding model fails to encode text."""
    def __init__(self, reason: str = ""):
        super().__init__(
            message="Embedding model failed to process the document",
            details=reason or "The model may be overloaded — please retry"
        )


class VectorStoreError(RAGBaseException):
    """Raised when ChromaDB fails to persist or retrieve data."""
    def __init__(self, operation: str, reason: str = ""):
        super().__init__(
            message=f"Vector store error during '{operation}'",
            details=reason
        )


# ── Retrieval Exceptions ──────────────────────────────────────────────────────

class NoRelevantChunksError(RAGBaseException):
    """Raised when retrieval finds no chunks above the relevance threshold."""
    def __init__(self, query: str):
        super().__init__(
            message="No relevant information found for your query",
            details="Try rephrasing, or upload documents related to your question"
        )


class RerankerError(RAGBaseException):
    """Raised when the cross-encoder reranker fails — system falls back gracefully."""
    def __init__(self, reason: str = ""):
        super().__init__(
            message="Reranker encountered an error — falling back to dense retrieval",
            details=reason
        )


class EmptyQueryError(RAGBaseException):
    """Raised when the user submits a blank or whitespace-only query."""
    def __init__(self):
        super().__init__(
            message="Query cannot be empty",
            details="Please enter a question or keyword to search"
        )


# ── Groq API Exceptions ───────────────────────────────────────────────────────

class GroqAPIKeyError(RAGBaseException):
    """Raised at startup when the Groq API key is missing or invalid."""
    def __init__(self):
        super().__init__(
            message="Groq API key is missing or invalid",
            details="Set GROQ_API_KEY in your .env file and restart the app"
        )


class GroqRateLimitError(RAGBaseException):
    """Raised when Groq returns a 429 rate-limit response."""
    def __init__(self, retry_after: int = 10):
        super().__init__(
            message="Groq API rate limit reached",
            details=f"Please wait {retry_after} seconds before retrying"
        )


class GroqTimeoutError(RAGBaseException):
    """Raised when the Groq API call times out."""
    def __init__(self):
        super().__init__(
            message="Groq API request timed out",
            details="The service may be temporarily slow — please retry"
        )


class GroqEmptyResponseError(RAGBaseException):
    """Raised when Groq returns an empty or malformed response."""
    def __init__(self):
        super().__init__(
            message="Received an empty response from the language model",
            details="Please retry — if the issue persists, rephrase your query"
        )


# ── Monitoring Exceptions ─────────────────────────────────────────────────────

class MonitoringError(RAGBaseException):
    """Raised when the monitoring/logging layer fails (non-critical)."""
    def __init__(self, reason: str = ""):
        super().__init__(
            message="Monitoring system encountered an error (non-critical)",
            details=reason
        )
