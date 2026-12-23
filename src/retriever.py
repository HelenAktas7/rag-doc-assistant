import os
import re
import time
from dataclasses import dataclass

import faiss
import numpy as np
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from src.chunker import TextChunk


@dataclass
class RetrievedChunk:
    """Arama sonucu dönen metin parçası ve benzerlik skorları."""
    chunk: TextChunk
    score: float
    vector_score: float
    bm25_score: float


def _tokenize(text: str) -> list[str]:
    """BM25 anahtar kelime araması için Türkçe uyumlu basit kelime ayırıcı."""
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    """
    FAISS (anlamsal vektör araması) + BM25 (tam anahtar kelime araması) motorlarını
    Reciprocal Rank Fusion (RRF) algoritmasıyla birleştiren Hibrit Arama sınıfı.
    """

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        self.embedder = TextEmbedding(model_name=self.model_name)
        self.chunks: list[TextChunk] = []
        self.index: faiss.IndexFlatIP | None = None
        self.bm25: BM25Okapi | None = None

    def build_index(self, chunks: list[TextChunk]) -> float:
        """
        Parçaların vektörlerini hesaplar, FAISS ve BM25 indekslerini kurar.
        Döndürür: indeksleme süresi (ms)
        """
        if not chunks:
            raise ValueError("İndekslenecek metin parçası bulunamadı.")

        start = time.perf_counter()
        self.chunks = chunks

        texts = [c.text for c in chunks]
        embeddings = np.array(list(self.embedder.embed(texts)), dtype=np.float32)

        # L2 normalizasyonu sayesinde IndexFlatIP tam olarak Cosine Similarity hesaplar
        faiss.normalize_L2(embeddings)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        # BM25 anahtar kelime indeksi
        tokenized_corpus = [_tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        return (time.perf_counter() - start) * 1000

    def search(
        self,
        query: str,
        top_k: int = 4,
        mode: str = "hybrid",
        rrf_k: int = 60,
    ) -> tuple[list[RetrievedChunk], float]:
        """
        Sorguya en alakalı top_k parçayı döndürür.
        mode: 'hybrid' (FAISS + BM25 + RRF), 'vector' (sadece FAISS), 'bm25' (sadece BM25)
        Döndürür: (RetrievedChunk listesi, arama_süresi_ms)
        """
        if not self.chunks or self.index is None or self.bm25 is None:
            raise RuntimeError("Önce build_index() ile belgeleri indekslemelisin.")

        start = time.perf_counter()
        total_chunks = len(self.chunks)
        candidate_k = min(total_chunks, max(top_k * 3, 10))

        # 1. Vektör araması (FAISS Cosine Similarity)
        q_vec = np.array(list(self.embedder.embed([query])), dtype=np.float32)
        faiss.normalize_L2(q_vec)
        vec_scores_raw, vec_indices = self.index.search(q_vec, candidate_k)

        vector_rank: dict[int, int] = {}
        vector_score_map: dict[int, float] = {}
        for rank, (idx, score) in enumerate(zip(vec_indices[0], vec_scores_raw[0]), start=1):
            if idx == -1:
                continue
            vector_rank[int(idx)] = rank
            vector_score_map[int(idx)] = float(score)

        # 2. Anahtar kelime araması (BM25)
        q_tokens = _tokenize(query)
        bm25_scores_all = self.bm25.get_scores(q_tokens)
        bm25_sorted_indices = np.argsort(bm25_scores_all)[::-1][:candidate_k]

        bm25_rank: dict[int, int] = {}
        bm25_score_map: dict[int, float] = {}
        for rank, idx in enumerate(bm25_sorted_indices, start=1):
            score = float(bm25_scores_all[idx])
            if score > 0:
                bm25_rank[int(idx)] = rank
                bm25_score_map[int(idx)] = score

        # 3. Seçilen moda göre skorları birleştir
        if mode == "vector":
            candidate_ids = list(vector_rank.keys())
            scored = [
                (idx, vector_score_map.get(idx, 0.0))
                for idx in candidate_ids
            ]
        elif mode == "bm25":
            candidate_ids = list(bm25_rank.keys())
            scored = [
                (idx, bm25_score_map.get(idx, 0.0))
                for idx in candidate_ids
            ]
        else:
            # Hybrid: Reciprocal Rank Fusion (RRF)
            candidate_ids = set(vector_rank.keys()) | set(bm25_rank.keys())
            scored = []
            for idx in candidate_ids:
                rrf_score = 0.0
                if idx in vector_rank:
                    rrf_score += 1.0 / (rrf_k + vector_rank[idx])
                if idx in bm25_rank:
                    rrf_score += 1.0 / (rrf_k + bm25_rank[idx])
                scored.append((idx, rrf_score))

        scored.sort(key=lambda item: item[1], reverse=True)

        results = [
            RetrievedChunk(
                chunk=self.chunks[idx],
                score=final_score,
                vector_score=vector_score_map.get(idx, 0.0),
                bm25_score=bm25_score_map.get(idx, 0.0),
            )
            for idx, final_score in scored[:top_k]
        ]

        elapsed_ms = (time.perf_counter() - start) * 1000
        return results, elapsed_ms