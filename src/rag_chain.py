import os
import time
from dataclasses import dataclass

from groq import Groq

from src.retriever import HybridRetriever, RetrievedChunk


RAG_SYSTEM_PROMPT = (
    "Sen yalnızca verilen belge parçalarına dayanarak cevap veren güvenilir bir doküman asistanısın.\n"
    "KESİN KURALLARIN:\n"
    "1. Cevabını YALNIZCA aşağıda verilen [Kaynak X] metinlerine dayandır. Kendi genel bilgini veya tahminini ASLA ekleme.\n"
    "2. Kullandığın her bilginin yanına hangi kaynaktan aldığını parantez içinde belirt: örneğin [Kaynak 1] veya [Kaynak 2].\n"
    "3. Eğer sorunun cevabı verilen kaynaklarda yoksa veya yetersizse KESİNLİKLE uydurma; sadece şunu söyle: "
    "'Yüklenen belgelerde bu bilgi yer almıyor.'\n"
    "4. Cevabın sorunun dilinde (Türkçe veya İngilizce), açık, düzenli ve anlaşılır olsun."
)

NO_CONTEXT_MESSAGE = "Yüklenen belgelerde bu soruya yanıt verecek ilgili bir bilgi bulunamadı."


@dataclass
class RAGResponse:
    """RAG sorgusunun tüm çıktısını, kaynaklarını ve gecikme metriklerini tutar."""
    answer: str
    sources: list[RetrievedChunk]
    retrieval_ms: float
    llm_ms: float
    grounded: bool


class RAGChain:
    """Hibrit arama sonuçlarını Groq LLM'e bağlayıp kaynaklı ve halüsinasyonsuz cevap üretir."""

    def __init__(
        self,
        retriever: HybridRetriever,
        api_key: str | None = None,
        model: str | None = None,
    ):
        self.retriever = retriever
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY bulunamadı. .env dosyasını kontrol et.")

        self.model = model or os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
        self.client = Groq(api_key=self.api_key)

    @staticmethod
    def _format_context(sources: list[RetrievedChunk]) -> str:
        blocks = []
        for idx, item in enumerate(sources, start=1):
            c = item.chunk
            blocks.append(
                f"[Kaynak {idx} | Dosya: {c.source} | Sayfa: {c.page}]\n{c.text}"
            )
        return "\n\n---\n\n".join(blocks)

    def ask(
        self,
        question: str,
        top_k: int = 4,
        search_mode: str = "hybrid",
        min_vector_score: float = 0.28,
    ) -> RAGResponse:
        """
        1) Hibrit arama ile en alakalı parçaları bulur.
        2) Katman 1 Halüsinasyon Koruması: hiçbir parça yeterince ilgili değilse LLM'i çağırmadan reddeder.
        3) Katman 2 Halüsinasyon Koruması: sıkı kaynak promptuyla Groq LLM'den atıflı cevap üretir.
        """
        sources, retrieval_ms = self.retriever.search(
            query=question,
            top_k=top_k,
            mode=search_mode,
        )

        # Katman 1: Alaka eşiği kontrolü (Relevance Gate)
        best_vec = max((s.vector_score for s in sources), default=0.0)
        best_bm25 = max((s.bm25_score for s in sources), default=0.0)

        if not sources or (best_vec < min_vector_score and best_bm25 == 0.0):
            return RAGResponse(
                answer=NO_CONTEXT_MESSAGE,
                sources=sources,
                retrieval_ms=retrieval_ms,
                llm_ms=0.0,
                grounded=False,
            )

        context_block = self._format_context(sources)
        user_prompt = (
            f"BELGE KAYNAKLARI:\n{context_block}\n\n"
            f"KULLANICI SORUSU:\n{question}"
        )

        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,  # Halüsinasyonu en aza indirmek için çok düşük temperature
            max_tokens=900,
        )
        llm_ms = (time.perf_counter() - start) * 1000

        answer = (response.choices[0].message.content or "").strip()
        is_grounded = "yer almıyor" not in answer.lower()

        return RAGResponse(
            answer=answer,
            sources=sources,
            retrieval_ms=retrieval_ms,
            llm_ms=llm_ms,
            grounded=is_grounded,
        )