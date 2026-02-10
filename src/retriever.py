import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def simple_tokenize(text: str) -> List[str]:
    return re.findall(r"[^\W_]+", (text or "").lower(), flags=re.UNICODE)

def rrf_fusion(ranked_lists: List[List[int]], k0: int = 60) -> Dict[int, float]:
    """
    Returns dict: doc_id -> rrf_score
    """
    scores: Dict[int, float] = {}
    for lst in ranked_lists:
        for rank, doc_id in enumerate(lst, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k0 + rank)
    return scores


def keyword_overlap_score(query_tokens: List[str], doc_tokens_set: set) -> float:
    if not query_tokens:
        return 0.0
    hits = sum(1 for t in query_tokens if t in doc_tokens_set)
    return hits / len(query_tokens)


def length_penalty(text: str, target_chars: int = 900) -> float:
    """
    Penalize chunks that are far from a reasonable target length.
    Returns a multiplier in (0,1].
    """
    n = len(text)
    if n <= 0:
        return 0.1
    dist = abs(n - target_chars) / target_chars
    return 1.0 / (1.0 + dist)

def is_lexical_query(q: str) -> bool:
    ql = q.lower()
    if "@" in ql:
        return True
    if re.search(r"\b\d{3,}\b", ql):  
        return True
    if re.search(r"\b(address|email|e-mail|tel|fax)\b", ql):
        return True
    return False



class Retriever:
    def __init__(self, store_dir: str = "vectorstore_sbert"):
        store = Path(store_dir)
        self.index = faiss.read_index(str(store / "index.faiss"))
        self.chunks: List[Dict[str, Any]] = json.loads((store / "chunks.json").read_text(encoding="utf-8"))

        
        self.model = SentenceTransformer(MODEL_NAME)

        
        self.corpus_tokens = [simple_tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(self.corpus_tokens)

       
        self.doc_token_sets = [set(toks) for toks in self.corpus_tokens]

    def dense_search(self, query: str, k: int) -> Tuple[List[int], List[float]]:
        qvec = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        scores, ids = self.index.search(qvec, k)
        dense_ids = [int(i) for i in ids[0] if i != -1]
        dense_scores = [float(s) for s in scores[0][: len(dense_ids)]]
        return dense_ids, dense_scores

    def sparse_search(self, query: str, k: int) -> Tuple[List[int], List[float]]:
        qtokens = simple_tokenize(query)
        bm25_scores = self.bm25.get_scores(qtokens)  
        
        top_ids = np.argsort(bm25_scores)[::-1][:k]
        sparse_ids = [int(i) for i in top_ids]
        sparse_scores = [float(bm25_scores[i]) for i in sparse_ids]
        return sparse_ids, sparse_scores

    def retrieve(self, query: str, k_dense: int = 30, k_sparse: int = 30, k_final: int = 8) -> List[Dict[str, Any]]:
        
        dense_ids, _ = self.dense_search(query, k_dense)
        sparse_ids, _ = self.sparse_search(query, k_sparse)

        
        rrf_scores = rrf_fusion([dense_ids, sparse_ids], k0=60)

        
        candidate_ids = list(rrf_scores.keys())

        
        qtokens = simple_tokenize(query)

        reranked = []
        for doc_id in candidate_ids:
            chunk = self.chunks[doc_id]
            text = chunk.get("text", "")
            sec = chunk.get("section")

            
            overlap = keyword_overlap_score(qtokens, self.doc_token_sets[doc_id])        
            len_mult = length_penalty(text, target_chars=350)                            
                                               

            
            score = rrf_scores.get(doc_id, 0.0)
            score += 0.35 * overlap
            score *= len_mult

            reranked.append((score, doc_id))

        reranked.sort(reverse=True, key=lambda x: x[0])
        top = reranked[:k_final]

        results = []
        for score, doc_id in top:
            c = self.chunks[doc_id]
            results.append(
                {
                    "id": doc_id,
                    "score": float(score),
                    "source": c.get("source"),
                    "section": c.get("section"),
                    "pages": c.get("pages"),
                    "text": c.get("text"),
                }
            )
        return results

if __name__ == "__main__":
    r = Retriever(store_dir="../data/processed/vectorstore_sbert")

    query = "Az adatkezelés célja a biztosítási szerződés megkötése és teljesítése során milyen?"
    hits = r.retrieve(query, k_dense=60, k_sparse=60, k_final=8)

    for h in hits:
        print("\n---")
        print("score:", h["score"])
        print("source:", h["source"])
        print("section:", h["section"])
        print("pages:", h["pages"])