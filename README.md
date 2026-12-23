# 📚 DocuMind — Kaynak Gösteren Hibrit RAG Asistanı & Evaluation Platformu

[![Live Demo](https://img.shields.io/badge/🚀_Canlı_Demo-Streamlit_Cloud-4F46E5?style=for-the-badge)](https://doc-rag-as.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Groq](https://img.shields.io/badge/LLM-Groq_API-F55036?style=for-the-badge)](https://console.groq.com/)

PDF, Markdown ve TXT dokümanlarını sayfa numarasını koruyarak akıllı parçalara ayıran, **Hibrit Arama (FAISS + BM25 + RRF)** ile en alakalı bağlamı bulan, **çift katmanlı halüsinasyon koruması** altında sayfa numaralı kaynak göstererek yanıt üreten ve kendi başarımını **LLM-as-a-Judge** yöntemiyle ölçen **%100 ücretsiz** uçtan uca RAG (*Retrieval-Augmented Generation*) platformu.

> 🌐 **Canlı Uygulama:** [https://doc-rag-as.streamlit.app/](https://documind-rag-assistant.streamlit.app) *(Farklı bir alt alan adı seçtiysen bu linki kendi `.streamlit.app` adresinle güncelle.)*

---

## ✨ Öne Çıkan Özellikler

- **📄 Çoklu Belge & Sayfa Metadata Koruması (`src/loader.py`, `src/chunker.py`):** `.pdf`, `.md` ve `.txt` dosyalarını sayfa numarasını kaybetmeden okur; cümle/paragraf sınırlarına duyarlı, örtüşmeli (*overlap*) parçalama yapar.
- **🔀 Gerçek Hibrit Arama (`src/retriever.py`):**
  - **FAISS (`IndexFlatIP` + L2 Normalizasyonu):** Çok dilli ONNX embedding (`paraphrase-multilingual-MiniLM-L12-v2`) ile anlamsal (*semantic*) Cosine Similarity araması.
  - **BM25 (`rank-bm25`):** Teknik terimler, kodlar ve özel isimler için tam anahtar kelime (*lexical*) araması.
  - **Reciprocal Rank Fusion (RRF):** Vektör ve BM25 sıralamalarını $1 / (60 + \text{rank})$ formülüyle tek puanda birleştirir. Arayüzden **Hibrit / Sadece Vektör / Sadece BM25** modları canlı karşılaştırılabilir.
- **🛡️ Çift Katmanlı Halüsinasyon Koruması & Kaynak Atfı (`src/rag_chain.py`):**
  - **Katman 1 (Relevance Gate):** En iyi gelen parça belirlenen benzerlik eşiğinin altındaysa LLM çağrılmadan soru reddedilir.
  - **Katman 2 (Grounded Prompt + Düşük Temperature `0.1`):** LLM yalnızca `[Kaynak X]` bloklarına dayanarak cevap verir; belgede olmayan bilgide *"Yüklenen belgelerde bu bilgi yer almıyor."* yanıtını döner.
- **⚖️ Otomatik RAG Evaluation — LLM-as-a-Judge (`src/evaluator.py`):**
  - Yüklenen belgelerden otomatik olarak **N-1 gerçek soru + 1 belgede olmayan tuzak halüsinasyon sorusu** üretir.
  - Her yanıtı **Faithfulness (Sadakat)**, **Answer Relevance (Cevap Alakası)** ve **Context Quality (Bağlam Kalitesi)** üzerinden `1–5` arası puanlar ve Markdown değerlendirme raporu olarak indirilebilir.
- **🔎 Şeffaf Parça (Chunk) İnceleyici:** Belgelerin nasıl bölündüğünü, parça boyutlarını ve her kaynak için Vektör / BM25 / RRF skorlarını canlı olarak gösterir.

---

## 🏗️ Sistem Mimarisi

```mermaid
flowchart TD
    A["📄 PDF / MD / TXT Belgeleri"] --> B["loader.py<br/>Sayfa Bazlı Okuma"]
    B --> C["chunker.py<br/>Sınır Duyarlı + Overlap Parçalama"]
    C --> D1["🧠 FAISS Index<br/>fastembed ONNX (Cosine)"]
    C --> D2["🔤 BM25 Index<br/>Anahtar Kelime"]

    Q["❓ Kullanıcı Sorusu"] --> R["🔀 retriever.py<br/>Reciprocal Rank Fusion (RRF)"]
    D1 --> R
    D2 --> R

    R --> G{"🛡️ Relevance Gate<br/>(Eşik Kontrolü)"}
    G -->|"Eşik Altı"| N["Belgede Bilgi Yok<br/>(Halüsinasyon Engellendi)"]
    G -->|"İlgili Kaynaklar"| L["🤖 rag_chain.py<br/>Groq LLM + [Kaynak X] Atfı"]

    L --> UI["📚 Streamlit UI (app.py)<br/>Sohbet · Kaynak Kartları · Chunk İnceleyici"]
    L --> E["⚖️ evaluator.py<br/>LLM-as-a-Judge (Faithfulness / Relevance)"]
    E --> UI
```

---

## 🛠️ Teknoloji Yığını

| Katman | Teknoloji | Neden Seçildi? |
| :--- | :--- | :--- |
| **Dil** | Python 3.11+ | Tip güvenliği (`dataclass`) ve AI ekosistemi |
| **Embedding** | `fastembed` (`paraphrase-multilingual-MiniLM-L12-v2`) | PyTorch gerektirmeyen hafif ONNX motoru (Streamlit Cloud RAM dostu, güçlü TR/EN desteği) |
| **Vektör İndeks** | `faiss-cpu` | Yüksek hızlı, endüstri standardı vektör benzerlik araması |
| **Kelime Arama** | `rank-bm25` | Özel terim ve sayılarda yüksek isabet |
| **Belge Okuma** | `pypdf` | Saf Python, sayfa numaralı PDF ayrıştırma |
| **LLM & Judge** | **Groq API** (`openai/gpt-oss-120b`) | Düşük gecikmeli üretim & yapısal JSON yargıç değerlendirmesi |
| **Arayüz & Deploy** | `streamlit` + Streamlit Community Cloud | 3 sekmeli interaktif arayüz ve ücretsiz canlı yayın |

---

## 📁 Proje Klasör Yapısı

```text
rag-doc-assistant/
├── .env.example            # Ortam değişkeni şablonu (.env .gitignore içindedir)
├── .gitignore
├── requirements.txt
├── README.md
├── app.py                  # 3 sekmeli Streamlit web arayüzü
├── sample_docs/            # Test belgeleri için klasör
└── src/
    ├── __init__.py
    ├── loader.py           # PDF / MD / TXT sayfa bazlı yükleyici
    ├── chunker.py          # Cümle/paragraf duyarlı overlap parçalayıcı
    ├── retriever.py        # FAISS + BM25 + RRF Hibrit Arama motoru
    ├── rag_chain.py        # Kaynaklı yanıt ve çift katmanlı halüsinasyon koruması
    └── evaluator.py        # LLM-as-a-Judge puanlama ve otomatik soru üretici
```

---

## 🚀 Kurulum ve Çalıştırma

### 1. Depoyu Klonla ve Sanal Ortamı Kur
```powershell
git clone https://github.com/HelenAktas7/rag-doc-assistant.git
cd rag-doc-assistant
python -m venv venv
.\venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Ortam Değişkenlerini Ayarla
[Groq Console](https://console.groq.com/keys) üzerinden ücretsiz bir API anahtarı al, `.env.example` dosyasını `.env` olarak kopyala ve anahtarını ekle:

```env
GROQ_API_KEY=gsk_buraya_kendi_anahtarini_yaz
LLM_MODEL=openai/gpt-oss-120b
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

### 3. Uygulamayı Başlat
```powershell
.\venv\Scripts\streamlit.exe run app.py
```

---

## 🔒 Güvenlik Notu
Gerçek API anahtarlarını içeren `.env` dosyası ve `venv/` klasörü `.gitignore` ile Git takibinin dışında tutulur; canlı ortamda anahtarlar **Streamlit Cloud Secrets** üzerinden güvenle okunur.
