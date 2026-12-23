import json
import os
import re
from dataclasses import dataclass

from groq import Groq

from src.chunker import TextChunk
from src.retriever import RetrievedChunk


JUDGE_SYSTEM_PROMPT = (
    "Sen tarafsız bir RAG değerlendirme yargıcısın (LLM-as-a-Judge). "
    "Sana bir Soru, Retriever'ın getirdiği Kaynaklar ve Asistanın Cevabı verilecek. "
    "SADECE geçerli bir JSON objesi döndür, başka hiçbir metin ekleme.\n"
    "Şema:\n"
    "{\n"
    '  "faithfulness": <1-5 tam sayı: Cevaptaki her iddia kaynaklara dayanıyor mu? Uydurma varsa 1-2, tamamen sadıksa veya belgede yoksa dürüstçe reddettiyse 5>,\n'
    '  "answer_relevance": <1-5 tam sayı: Cevap soruyu ne kadar net ve doğrudan yanıtladı?>,\n'
    '  "context_relevance": <1-5 tam sayı: Getirilen kaynak parçaları soruyla ne kadar alakalı?>,\n'
    '  "reasoning": "<1-2 cümlelik kısa Türkçe gerekçe>"\n'
    "}"
)


@dataclass
class EvalResult:
    """Tek bir soru için LLM-as-a-Judge değerlendirme puanları."""
    question: str
    answer: str
    faithfulness: int
    answer_relevance: int
    context_relevance: int
    reasoning: str

    @property
    def overall_score(self) -> float:
        return round((self.faithfulness + self.answer_relevance + self.context_relevance) / 3, 2)


def _extract_json(raw_text: str) -> dict:
    """Model yanıtından güvenli şekilde JSON objesi çıkarır."""
    cleaned = raw_text.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


class RAGEvaluator:
    """RAG sistemini LLM-as-a-Judge yaklaşımıyla ölçen değerlendirme sınıfı."""

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY bulunamadı.")
        self.model = model or os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
        self.client = Groq(api_key=self.api_key)

    def evaluate_single(
        self,
        question: str,
        answer: str,
        sources: list[RetrievedChunk],
    ) -> EvalResult:
        """Tek bir RAG cevabını Faithfulness, Answer Relevance ve Context Relevance üzerinden 1-5 puanlar."""
        context_text = "\n\n".join(
            f"[{s.chunk.source} | Sayfa {s.chunk.page}] {s.chunk.text}"
            for s in sources
        ) or "(Kaynak bulunamadı)"

        user_msg = (
            f"SORU:\n{question}\n\n"
            f"GETİRİLEN KAYNAKLAR:\n{context_text}\n\n"
            f"ASİSTANIN CEVABI:\n{answer}"
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=500,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content or "{}"
        data = _extract_json(raw)

        return EvalResult(
            question=question,
            answer=answer,
            faithfulness=max(1, min(5, int(data.get("faithfulness", 3)))),
            answer_relevance=max(1, min(5, int(data.get("answer_relevance", 3)))),
            context_relevance=max(1, min(5, int(data.get("context_relevance", 3)))),
            reasoning=str(data.get("reasoning", "Değerlendirme tamamlandı.")),
        )

    def generate_test_questions(self, chunks: list[TextChunk], num_questions: int = 5) -> list[str]:
        """
        Yüklenen belgelerden otomatik değerlendirme soruları üretir:
        (num_questions - 1) adet belgeden cevaplanabilir soru + 1 adet belgede OLMAYAN halüsinasyon tuzak sorusu.
        """
        sample_step = max(1, len(chunks) // 6)
        sampled = chunks[::sample_step][:6]
        excerpt = "\n\n".join(f"[{c.source} s.{c.page}] {c.text}" for c in sampled)

        prompt = (
            f"Aşağıdaki belge parçalarına bakarak toplam {num_questions} adet Türkçe test sorusu üret.\n"
            f"- İlk {num_questions - 1} soru doğrudan bu metinlerde cevabı olan net bilgi soruları olsun.\n"
            f"- Son 1 soru ise bu belgelerde KESİNLİKLE geçmeyen alakasız bir konu hakkında olsun (halüsinasyon testi).\n"
            'SADECE şu formatta geçerli bir JSON döndür: {"questions": ["soru1", "soru2", ...]}'
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": excerpt},
            ],
            temperature=0.3,
            max_tokens=600,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content or "{}"
        data = _extract_json(raw)
        questions = data.get("questions", [])
        return [str(q).strip() for q in questions if str(q).strip()][:num_questions]