# src/retriever.py
import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Union

# Embedding backends
_HAS_SBERT = False
try:
    from sentence_transformers import SentenceTransformer
    _HAS_SBERT = True
except Exception:
    SentenceTransformer = None

# Chroma
_HAS_CHROMA = False
try:
    import chromadb
    from chromadb.config import Settings
    _HAS_CHROMA = True
except Exception:
    chromadb = None
    Settings = None

# Default config
CHROMA_DIR = "artifacts/chroma_store"
CHROMA_COLLECTION = "products"
DEFAULT_SBERT = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_BGE = "BAAI/bge-large-en"  # user must ensure HF access & resources
DEFAULT_BATCH = 256


def build_doc_text_from_row(row: pd.Series) -> str:
    """Vectorized-friendly doc text builder; keep important tokens."""
    name = "" if pd.isna(row.get("name")) else str(row.get("name")).strip()
    brand = "" if pd.isna(row.get("brand_name")) else str(row.get("brand_name")).strip()
    cat = "" if pd.isna(row.get("category_name")) else str(row.get("category_name")).strip()
    desc = "" if pd.isna(row.get("item_description")) else str(row.get("item_description")).strip()
    parts = [p for p in [name, f"brand: {brand}" if brand else "", f"category: {cat}" if cat else "", desc] if p]
    return " | ".join(parts)


class ProductRetriever:
    """
    Retriever that indexes product text into Chroma and retrieves top-k similar docs.
    Key design choices:
      - Lazy embedder init: embedding model loads only when needed
      - Accepts either embedder_name (str) or embedding_model instance
      - Will not overwrite existing 'text' column; constructs it only if missing
      - Stores metadata (price, brand, condition) in Chroma for auditable responses
    """

    def __init__(self,
                 df: Optional[pd.DataFrame] = None,
                 embedder_name: Optional[str] = None,
                 # embedding_model: Optional[Any] = None,
                 chroma_dir: str = CHROMA_DIR,
                 collection_name: str = CHROMA_COLLECTION):
        self.df = df
        self.embedder_name = embedder_name or "sentence-transformers/all-MiniLM-L6-v2"
        self.chroma_dir = chroma_dir
        self.collection_name = collection_name

        # Chroma client is initialized here
        if not _HAS_CHROMA:
            raise RuntimeError("chromadb not installed. install chromadb to use ProductRetriever.")
        # self.chroma = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=self.chroma_dir))  # type: ignore
        self.chroma = chromadb.PersistentClient(path=self.chroma_dir)  # type: ignore
        # get_or_create collection (avoid raising if exists)
        try:
            self.collection = self.chroma.get_collection(self.collection_name)
        except Exception:
            self.collection = self.chroma.create_collection(name=self.collection_name)

    # ---------------------------
    # Embedding model helpers
    # ---------------------------
    def _load_embedder(self, embedder_name: Optional[str] = None):
        """
        Lazy-loading embedder. Supports:
         - 'sbert_all_minilm' -> sentence-transformers all-MiniLM-L6-v2
         - 'bge_large'       -> BGE large (if available in environment)
        Or accepts None to reuse a preloaded embedding_model.
        """

        name = embedder_name or self.embedder_name
        if name.startswith("sentence-transformers"):
            if not _HAS_SBERT:
                raise RuntimeError("sentence-transformers not available. install sentence-transformers.")
            print(f"[retriever] loading sentence-transformers model: {DEFAULT_SBERT}")
            self._embedding_model = SentenceTransformer(DEFAULT_SBERT)  # type: ignore
            return self._embedding_model

        if name.startswith("bge"):
            # Attempt to use SentenceTransformer wrapper for BGE if available, else user must pass embedding_model
            if not _HAS_SBERT:
                raise RuntimeError("BGE requested but sentence-transformers not installed; pass an embedding_model instance or install HF client.")
            print(f"[retriever] loading BGE model: {DEFAULT_BGE}")
            self._embedding_model = SentenceTransformer(DEFAULT_BGE)  # may need GPU/HF access # type: ignore
            return self._embedding_model

        raise ValueError(f"Unknown embedder_name: {name}")

    # ---------------------------
    # Indexing
    # ---------------------------
    def prepare_and_index(self,
                          df: Optional[pd.DataFrame] = None,
                          embedder_name: Optional[str] = None,
                          batch_size: int = DEFAULT_BATCH,
                          normalize_embeddings: bool = True,
                          overwrite_collection: bool = False):
        """
        Build 'text' column (if missing), compute embeddings in batches, and add to Chroma.
        - df: optional; uses self.df if None
        - embedder_name: optional override
        - normalize_embeddings: when True, embeddings are L2-normalized (good for cosine)
        - overwrite_collection: if True, drop and recreate collection
        """
        df = df if df is not None else self.df
        if df is None:
            raise ValueError("No dataframe provided to index. pass df or set self.df")

        # build text if missing
        if "text" not in df.columns: 
            # faster vectorized approach
            df = df.copy()
            df["text"] = df.apply(build_doc_text_from_row, axis=1)
        else:
            df = df.copy()

        # optionally recreate collection
        if overwrite_collection:
            try:
                self.chroma.delete_collection(self.collection_name)
            except Exception:
                pass
            self.collection = self.chroma.create_collection(name=self.collection_name)

        # load embedder lazily
        embedder = self._load_embedder(embedder_name)

        n = len(df)
        ids = df.index.astype(str).tolist()
        docs = df["text"].tolist()

        # metadata list for each doc (store useful fields)
        metadatas = []
        for _, row in df.iterrows():
            price_val = row.get("price", None)
            cond_val = row.get("item_condition_id", None)
            cat_val = row.get("cat_main") if "cat_main" in row else None
            meta = {
                "price": float(price_val) if pd.notna(price_val) else -1.0, 
                "brand_name": str(row.get("brand_name", "")).strip(),
                "item_condition_id": int(cond_val) if pd.notna(cond_val) else -1,
                "cat_main": str(cat_val) if (cat_val is not None and pd.notna(cat_val)) else "",
            }
            metadatas.append(meta)

        # batch embedding & add to chroma
        for i in range(0, n, batch_size):
            batch_ids = ids[i:i+batch_size]
            batch_docs = docs[i:i+batch_size]
            batch_metas = metadatas[i:i+batch_size]

            emb = embedder.encode(batch_docs, convert_to_numpy=True, show_progress_bar=False)
            if normalize_embeddings:
                norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
                emb = emb / norms
            # Chroma expects list of floats
            emb_list = emb.astype("float32").tolist()

            # Add to collection (safe)
            try:
                self.collection.add(ids=batch_ids, documents=batch_docs, metadatas=batch_metas, embeddings=emb_list)
            except Exception as e:
                print(f"[retriever][error] failed to add batch starting at {i}: {e}")
                raise

            print(f"[retriever] indexed batch {i}..{i+len(batch_ids)} (total {n})")

        print(f"[retriever] finished indexing {n} documents into collection '{self.collection_name}'")

    # ---------------------------
    # Retrieval
    # ---------------------------
    def retrieve(self, listing: Dict[str, Any], n_results: int = 5, embedder_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Retrieve top-n_results comparables for a listing dict.
        - builds query text if needed
        - lazy-loads embedder if required
        Returns list of dicts: {doc_id, document, metadata, distance}
        """
        # build query text
        query_text = listing.get("text") or build_doc_text_from_row(pd.Series(listing))
        # ensure embedder is loaded (Chroma can also perform text search without embeddings, but we prefer embedding query)
        embedder = self._load_embedder(embedder_name)
        # print ('embedder', embedder)
        q_emb = embedder.encode([query_text], convert_to_numpy=True)
        # normalize
        q_emb = q_emb.astype("float32")
        norm = np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-12
        q_emb = (q_emb / norm).tolist()

        # query chroma
        results = self.collection.query(query_embeddings=q_emb, n_results=n_results, include=["metadatas", "documents", "distances"]) # type: ignore
        print ('results', results)
        docs = results.get("documents", [[]])[0]  # type: ignore
        ids = results.get("ids", [[]])[0]  # type: ignore
        metas = results.get("metadatas", [[]])[0]  # type: ignore
        dists = results.get("distances", [[]])[0]  # type: ignore

        hits = []
        for doc_id, doc_text, meta, dist in zip(ids, docs, metas, dists):
            hits.append({
                "doc_id": str(doc_id),
                "text": doc_text,
                "meta": meta,
                "distance": float(dist)
            })
        return hits
