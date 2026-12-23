from dataclasses import dataclass

from src.loader import DocumentPage


@dataclass
class TextChunk:
    """Vektör veritabanına ve BM25'e eklenecek tek bir metin parçası."""
    chunk_id: str
    source: str
    page: int
    text: str


def _find_split_point(text: str, start: int, end: int) -> int:
    """Metni kelime ortasından kesmemek için en yakın paragraf, cümle veya boşluk noktasını bulur."""
    if end >= len(text):
        return len(text)

    window = text[start:end]
    min_cut = int(len(window) * 0.5)  # Parçayı yarıdan daha kısa kesme

    for sep in ("\n\n", ". ", "! ", "? ", "\n", " "):
        pos = window.rfind(sep)
        if pos >= min_cut:
            return start + pos + len(sep)

    return end


def chunk_documents(
    pages: list[DocumentPage],
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[TextChunk]:
    """DocumentPage listesini kaynak ve sayfa metadata'sını koruyarak TextChunk listesine böler."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap, chunk_size değerinden küçük olmalıdır.")

    chunks: list[TextChunk] = []
    global_idx = 0

    for doc in pages:
        text = doc.text
        start = 0

        while start < len(text):
            target_end = min(start + chunk_size, len(text))
            split_end = _find_split_point(text, start, target_end)

            piece = text[start:split_end].strip()
            if piece:
                global_idx += 1
                chunks.append(
                    TextChunk(
                        chunk_id=f"{doc.source}_p{doc.page}_c{global_idx}",
                        source=doc.source,
                        page=doc.page,
                        text=piece,
                    )
                )

            if split_end >= len(text):
                break

            next_start = max(split_end - chunk_overlap, start + 1)
            start = next_start

    return chunks