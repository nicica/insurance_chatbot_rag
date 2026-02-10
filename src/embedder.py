import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_chunks(path: str) -> List[Dict[str, Any]]:
    chunks = json.loads(Path(path).read_text(encoding="utf-8"))
    
    cleaned = [c for c in chunks if c.get("text") and c["text"].strip()]
    return cleaned


def build_faiss_store(chunks_path: str, out_dir: str = "vectorstore_sbert") -> None:
    chunks = load_chunks(chunks_path)
    texts = [c["text"] for c in chunks]

    print(f"Loading SBERT model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print(f"Embedding {len(texts)} chunks...")
    
    vectors = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)  
    index.add(vectors)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(out / "index.faiss"))
    (out / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out / "config.json").write_text(
        json.dumps(
            {"embedding_model": MODEL_NAME, "metric": "cosine_via_ip", "dim": dim},
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"   Saved FAISS store to {out.resolve()}")
    print(f"   vectors: {index.ntotal}, dim: {dim}")


if __name__ == "__main__":

    build_faiss_store(chunks_path="../data/processed/documents_metadata.json", out_dir="../data/processed/vectorstore_sbert")