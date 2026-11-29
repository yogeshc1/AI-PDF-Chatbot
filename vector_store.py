"""Turn text chunks into embeddings and search them with FAISS."""

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class VectorStoreError(Exception):
    """Raised when embeddings or FAISS search fail."""


class VectorStore:
    """Holds one FAISS index and the chunks that were embedded into it."""

    def __init__(self, model):
        self.model = model
        self.index = None
        self.chunks = []

    def build(self, chunks):
        """Embed every chunk and store the vectors in a FAISS index."""
        if not chunks:
            raise VectorStoreError("There is no text to embed.")

        try:
            import faiss
            import numpy as np
        except ImportError as exc:
            raise VectorStoreError(
                "faiss-cpu or numpy is not installed. Run: pip install -r requirements.txt"
            ) from exc

        texts = [chunk["text"] for chunk in chunks]
        try:
            embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise VectorStoreError(f"Could not create embeddings: {exc}") from exc

        embeddings = np.asarray(embeddings, dtype="float32")
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise VectorStoreError("Embedding output had an unexpected shape.")

        try:
            index = faiss.IndexFlatL2(int(embeddings.shape[1]))
            index.add(embeddings)
        except Exception as exc:
            raise VectorStoreError(f"Could not build the FAISS index: {exc}") from exc

        self.index = index
        self.chunks = list(chunks)

    def search(self, query, top_k=3):
        """Return the closest chunks for a question.

        FAISS IndexFlatL2 uses Euclidean distance. A smaller distance means
        the chunk is more similar to the question.
        """
        if self.index is None or not self.chunks:
            raise VectorStoreError("Process a PDF before asking a question.")
        if not query or not str(query).strip():
            raise VectorStoreError("Please enter a question.")

        try:
            import numpy as np
        except ImportError as exc:
            raise VectorStoreError(
                "numpy is not installed. Run: pip install -r requirements.txt"
            ) from exc

        try:
            query_vector = self.model.encode(
                [str(query).strip()],
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            query_vector = np.asarray(query_vector, dtype="float32")
            k = min(top_k, len(self.chunks))
            distances, indices = self.index.search(query_vector, k)
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"FAISS search failed: {exc}") from exc

        results = []
        for distance, index in zip(distances[0], indices[0]):
            position = int(index)
            if position < 0 or position >= len(self.chunks):
                continue
            chunk = self.chunks[position]
            results.append(
                {
                    "text": chunk["text"],
                    "page_number": chunk["page_number"],
                    "filename": chunk["filename"],
                    "distance": float(distance),
                }
            )
        return results
