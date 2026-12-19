"""Hybrid retrieval: dense vectors + BM25, reciprocal-rank fusion and optional cross-encoder."""
from collections import Counter, defaultdict
import math, re, hashlib
from pathlib import Path
from functools import lru_cache
from .config import settings

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]+", re.I)
STOP_WORDS = {"the","and","for","with","from","that","this","what","when","where","does","are","how","can","you","your","into","have","has","will","which","their","they","about","please","based","document","documents","say","tell","explain","according","supplied","materials","total","units","unit","price","cost","calculate","compute","lookup","stock","please"}

@lru_cache(maxsize=2)
def _load_embedding_model(model_name):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)

@lru_cache(maxsize=2)
def _load_reranker_model(model_name):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name)

def tokenize(text):
    return TOKEN_RE.findall(text.lower())

class BM25Index:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [tokenize(c.text) for c in chunks]
        self.lengths = [len(x) for x in self.docs]
        self.avg_len = sum(self.lengths) / max(1, len(self.lengths))
        self.df = Counter()
        for doc in self.docs:
            self.df.update(set(doc))
        self.n = len(self.docs)

    def search(self, query, top_k=10):
        terms = tokenize(query)
        scores = []
        for i, doc in enumerate(self.docs):
            tf = Counter(doc)
            score = 0.0
            for term in terms:
                if term not in tf:
                    continue
                df = self.df[term]
                idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
                denom = tf[term] + self.k1 * (1 - self.b + self.b * self.lengths[i] / max(1, self.avg_len))
                score += idf * tf[term] * (self.k1 + 1) / denom
            if score > 0:
                scores.append((i, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

class DenseIndex:
    def __init__(self, chunks, model_name=None, persist_dir=None):
        self.enabled = False
        self.reason = None
        self.model_name = model_name or settings.embedding_model
        self.model = None
        self.collection = None
        self._vectors = None
        if not chunks:
            self.reason = "No chunks"
            return
        try:
            import chromadb
            self.model = _load_embedding_model(self.model_name)
            client = chromadb.PersistentClient(path=str(persist_dir or settings.vector_store_dir))
            collection_name = "forge_" + hashlib.sha1("|".join(c.chunk_id for c in chunks).encode()).hexdigest()[:16]
            self.collection = client.get_or_create_collection(collection_name, metadata={"hnsw:space": "cosine"})
            if self.collection.count() == 0:
                vectors = self.model.encode([c.text for c in chunks], normalize_embeddings=True).tolist()
                self.collection.add(ids=[c.chunk_id for c in chunks],
                                    embeddings=vectors,
                                    documents=[c.text for c in chunks],
                                    metadatas=[{"source": c.source, "page": c.page or 0,
                                                "chunk_id": c.chunk_id} for c in chunks])
            self.enabled = True
        except Exception as exc:
            self.reason = f"{type(exc).__name__}: {exc}"

    def search(self, query, top_k=10):
        if not self.enabled:
            return []
        vector = self.model.encode([query], normalize_embeddings=True).tolist()[0]
        result = self.collection.query(query_embeddings=[vector], n_results=min(top_k, self.collection.count()))
        ids = result.get("ids", [[]])[0]
        distances = result.get("distances", [[]])[0]
        return [(cid, max(0.0, 1.0 - float(dist))) for cid, dist in zip(ids, distances)]

class HybridRetriever:
    def __init__(self, chunks, retrieval_config=None, persist_dir=None):
        self.chunks = chunks
        self.config = retrieval_config
        self.by_id = {c.chunk_id: c for c in chunks}
        self.bm25 = BM25Index(chunks)
        self.dense = DenseIndex(chunks, getattr(retrieval_config, "embedding_model", None), persist_dir)
        self.reranker = None
        self.reranker_reason = "disabled"
        if chunks and getattr(retrieval_config, "rerank", settings.use_reranker):
            try:
                model_name = getattr(retrieval_config, "reranker_model", settings.reranker_model)
                self.reranker = _load_reranker_model(model_name)
                self.reranker_reason = None
            except Exception as exc:
                self.reranker_reason = f"{type(exc).__name__}: {exc}"

    def diagnostics(self):
        return {
            "backend": "hybrid_dense_sparse" if self.dense.enabled else "bm25_fallback",
            "dense_enabled": self.dense.enabled,
            "dense_reason": self.dense.reason,
            "bm25_enabled": True,
            "reranker_enabled": self.reranker is not None,
            "reranker_reason": self.reranker_reason,
            "embedding_model": self.dense.model_name,
            "chunks_indexed": len(self.chunks),
        }

    def search(self, query, top_k=5):
        if not self.chunks:
            return []
        candidate_k = max(top_k * 4, 12)
        sparse = self.bm25.search(query, candidate_k)
        dense = self.dense.search(query, candidate_k) if self.dense.enabled else []
        # Reciprocal Rank Fusion avoids mixing incomparable raw score scales.
        fused = defaultdict(float)
        for rank, (idx, _) in enumerate(sparse, 1):
            fused[self.chunks[idx].chunk_id] += 1.0 / (60 + rank)
        for rank, (cid, _) in enumerate(dense, 1):
            fused[cid] += 1.0 / (60 + rank)
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:candidate_k]
        dense_scores = dict(dense)
        query_terms = set(tokenize(query)) - STOP_WORDS
        def lexical_coverage(cid):
            terms = set(tokenize(self.by_id[cid].text))
            return len(query_terms & terms) / max(1, len(query_terms))
        if self.reranker and ranked:
            pairs = [(query, self.by_id[cid].text) for cid, _ in ranked]
            try:
                scores = self.reranker.predict(pairs)
                ranked_scores = sorted(zip([cid for cid, _ in ranked], scores),
                                       key=lambda x: float(x[1]), reverse=True)
                def calibrated(value):
                    value = max(-30.0, min(30.0, float(value)))
                    return 1.0 / (1.0 + math.exp(-value))
                return [{"chunk": self.by_id[cid],
                         "score": 0.75 * calibrated(score) + 0.25 * lexical_coverage(cid),
                         "retrieval_score": float(score), "reranked": True,
                         "retrieval_mode": "hybrid_dense_sparse_reranked"}
                        for cid, score in ranked_scores[:top_k]]
            except Exception:
                pass
        output = []
        for cid, rrf_score in ranked[:top_k]:
            coverage = lexical_coverage(cid)
            if self.dense.enabled and cid in dense_scores:
                confidence = 0.65 * float(dense_scores[cid]) + 0.35 * coverage
            else:
                # Do not normalize the best sparse result to 1.0: a weak one-word match
                # must not masquerade as strong evidence.
                confidence = coverage
            output.append({"chunk": self.by_id[cid], "score": float(confidence),
                           "retrieval_score": float(rrf_score), "reranked": False,
                           "retrieval_mode": "hybrid_dense_sparse" if self.dense.enabled else "bm25_fallback"})
        return output

# Backwards-compatible name for the earlier prototype's callers.
Retriever = HybridRetriever
