import io
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class DocumentPage:
    """Bir belgenin tek bir sayfasını ve metadata bilgisini tutar."""
    source: str
    page: int
    text: str


def _clean_text(text: str) -> str:
    """PDF'lerden gelen bozuk boşlukları ve kontrol karakterlerini temizler."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf_bytes(file_bytes: bytes, filename: str) -> list[DocumentPage]:
    """PDF dosyasını sayfa sayfa okuyup boş olmayan sayfaları döndürür."""
    reader = PdfReader(io.BytesIO(file_bytes))
    pages: list[DocumentPage] = []

    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = _clean_text(raw_text)
        if cleaned:
            pages.append(DocumentPage(source=filename, page=idx, text=cleaned))

    return pages


def load_text_bytes(file_bytes: bytes, filename: str) -> list[DocumentPage]:
    """Markdown (.md) veya düz metin (.txt) dosyasını okur."""
    raw_text = file_bytes.decode("utf-8", errors="ignore")
    cleaned = _clean_text(raw_text)
    if not cleaned:
        return []
    return [DocumentPage(source=filename, page=1, text=cleaned)]


def load_file_bytes(file_bytes: bytes, filename: str) -> list[DocumentPage]:
    """Dosya uzantısına göre uygun yükleyiciyi seçer."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return load_pdf_bytes(file_bytes, filename)
    if ext in {".md", ".txt"}:
        return load_text_bytes(file_bytes, filename)
    raise ValueError(f"Desteklenmeyen dosya türü: {ext} (Desteklenenler: .pdf, .md, .txt)")


def load_file_path(file_path: str | Path) -> list[DocumentPage]:
    """Yerel diskteki bir dosyayı okuyup DocumentPage listesine çevirir."""
    path = Path(file_path)
    return load_file_bytes(path.read_bytes(), filename=path.name)