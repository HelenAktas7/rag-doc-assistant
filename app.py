import os
from datetime import datetime

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.chunker import chunk_documents
from src.evaluator import EvalResult, RAGEvaluator
from src.loader import load_file_bytes
from src.rag_chain import RAGChain
from src.retriever import HybridRetriever

load_dotenv()

# Streamlit Cloud Secrets desteği (yerel .env ile de tam uyumlu)
try:
    for _key in ("GROQ_API_KEY", "LLM_MODEL", "EMBEDDING_MODEL"):
        if _key in st.secrets:
            os.environ[_key] = str(st.secrets[_key]).strip()
except Exception:
    pass

st.set_page_config(
    page_title="DocuMind RAG — Kaynaklı Doküman Asistanı",
    page_icon="📚",
    layout="wide",
)

SEARCH_MODES = {
    "🔀 Hibrit (FAISS + BM25 + RRF)": "hybrid",
    "🧠 Sadece Vektör (FAISS)": "vector",
    "🔤 Sadece Anahtar Kelime (BM25)": "bm25",
}


def inject_css() -> None:
    st.markdown(
        """
        <style>
        /* Koyu gece laciverti ana arka plan */
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(180deg, #060A17 0%, #0B132B 55%, #121B3A 100%);
            color: #E2E8F0;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        /* Sol panel derin lacivert + mor kenarlık */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #080E21 0%, #101936 100%);
            border-right: 1px solid #2D225A;
        }

        /* Parlak mor-lavanta başlık */
        .hero-title {
            font-size: 2.05rem;
            font-weight: 800;
            background: linear-gradient(90deg, #DDD6FE 0%, #A78BFA 45%, #7C3AED 100%);
            -webkit-background-clip: text;
            background-clip: text;
            -webkit-text-fill-color: transparent;
            filter: drop-shadow(0 3px 12px rgba(124, 58, 237, 0.35));
            margin-bottom: 0.2rem;
        }

        /* Ana butonlar: koyu mor */
        button[kind="primary"] {
            background: linear-gradient(135deg, #5B21B6 0%, #4C1D95 100%) !important;
            border: 1px solid #7C3AED !important;
            border-radius: 14px !important;
            color: #F5F3FF !important;
            font-weight: 700 !important;
            box-shadow: 0 4px 14px rgba(91, 33, 182, 0.45) !important;
            transition: all 0.2s ease !important;
        }

        button[kind="primary"]:hover {
            background: linear-gradient(135deg, #6D28D9 0%, #5B21B6 100%) !important;
            box-shadow: 0 6px 18px rgba(124, 58, 237, 0.55) !important;
        }

        /* İkincil butonlar & indir butonu: lacivert-mor */
        button[kind="secondary"], [data-testid="stDownloadButton"] button {
            background: #171D3D !important;
            border: 1px solid #5B21B6 !important;
            border-radius: 14px !important;
            color: #DDD6FE !important;
            font-weight: 600 !important;
        }

        button[kind="secondary"]:hover, [data-testid="stDownloadButton"] button:hover {
            background: #222654 !important;
            border-color: #8B5CF6 !important;
            color: #FFFFFF !important;
        }

        /* Sohbet mesaj kartları */
        [data-testid="stChatMessage"] {
            background: rgba(17, 26, 54, 0.78);
            border: 1px solid #262E59;
            border-radius: 16px;
            padding: 12px 16px;
            margin-bottom: 10px;
        }

        /* Metrik kutucukları (Evaluation sekmesi) */
        [data-testid="stMetric"] {
            background: linear-gradient(135deg, #111A38 0%, #191B45 100%);
            border: 1px solid #4C1D95;
            border-radius: 16px;
            padding: 12px 16px;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.4);
        }

        /* Dark mode rozetler */
        .badge-ok {
            display: inline-block;
            background: rgba(16, 185, 129, 0.16);
            color: #6EE7B7;
            border: 1px solid rgba(16, 185, 129, 0.4);
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            margin-bottom: 6px;
        }

        .badge-guard {
            display: inline-block;
            background: rgba(245, 158, 11, 0.16);
            color: #FCD34D;
            border: 1px solid rgba(245, 158, 11, 0.4);
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            margin-bottom: 6px;
        }

        /* Koyu lacivert + mor şeritli kaynak kartları */
        .source-card {
            background: #0F1733;
            color: #E2E8F0;
            border: 1px solid #2C275B;
            border-left: 4px solid #7C3AED;
            border-radius: 12px;
            padding: 12px 14px;
            margin-bottom: 10px;
            font-size: 0.88rem;
        }

        /* Chat giriş kutusu */
        [data-testid="stChatInput"] > div {
            background: #111A36 !important;
            border: 1px solid #5B21B6 !important;
            border-radius: 16px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_eval_markdown(results: list[EvalResult], search_mode: str) -> str:
    avg_f = sum(r.faithfulness for r in results) / len(results)
    avg_ar = sum(r.answer_relevance for r in results) / len(results)
    avg_cr = sum(r.context_relevance for r in results) / len(results)
    avg_all = sum(r.overall_score for r in results) / len(results)

    lines = [
        f"# 📊 RAG Evaluation Raporu ({datetime.now().strftime('%Y-%m-%d %H:%M')})",
        "",
        f"- **Arama Modu:** `{search_mode}`",
        f"- **Değerlendirilen Soru Sayısı:** {len(results)}",
        "",
        "## Ortalama Puanlar (1–5)",
        "",
        "| Metrik | Ortalama |",
        "| :--- | :--- |",
        f"| Faithfulness (Sadakat) | **{avg_f:.2f} / 5** |",
        f"| Answer Relevance (Cevap Alakası) | **{avg_ar:.2f} / 5** |",
        f"| Context Relevance (Bağlam Kalitesi) | **{avg_cr:.2f} / 5** |",
        f"| **Genel RAG Skoru** | **{avg_all:.2f} / 5** |",
        "",
        "## Soru Bazlı Sonuçlar",
        "",
    ]

    for idx, r in enumerate(results, start=1):
        lines.extend(
            [
                f"### Soru {idx}: {r.question}",
                f"- **Asistan Cevabı:** {r.answer}",
                f"- **Puanlar:** Faithfulness `{r.faithfulness}/5` | Answer Relevance `{r.answer_relevance}/5` | Context `{r.context_relevance}/5` | **Genel:** `{r.overall_score}/5`",
                f"- **Yargıç Gerekçesi:** {r.reasoning}",
                "",
            ]
        )
    return "\n".join(lines)


inject_css()

st.markdown('<div class="hero-title">📚 DocuMind — Kaynak Gösteren RAG Asistanı</div>', unsafe_allow_html=True)
st.caption("Hibrit Arama (FAISS + BM25 + RRF)  •  Sayfa Numaralı Kaynaklar  •  Halüsinasyon Koruması  •  LLM-as-a-Judge Evaluation")

# --- SOL PANEL: BELGE YÜKLEME VE RAG AYARLARI ---
with st.sidebar:
    st.header("📄 1. Belgelerini Yükle")
    uploaded_files = st.file_uploader(
        "PDF, Markdown veya TXT dosyaları seç",
        type=["pdf", "md", "txt"],
        accept_multiple_files=True,
    )

    st.header("⚙️ 2. RAG Parametreleri")
    search_mode_label = st.selectbox("Arama Modu", list(SEARCH_MODES.keys()), index=0)
    search_mode = SEARCH_MODES[search_mode_label]

    top_k = st.slider("Getirilecek Kaynak (Top-K)", min_value=2, max_value=8, value=4)
    chunk_size = st.slider("Parça Boyutu (Karakter)", min_value=400, max_value=1200, value=700, step=50)
    chunk_overlap = st.slider("Örtüşme (Overlap)", min_value=50, max_value=250, value=120, step=10)
    min_vec_score = st.slider(
        "Halüsinasyon Eşiği (Min Vektör Skoru)",
        min_value=0.15,
        max_value=0.55,
        value=0.28,
        step=0.02,
        help="Bu eşiğin altındaki alakasız sorularda model uydurma yapmaz.",
    )

    if st.button("🚀 Belgeleri İndeksle", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Önce en az bir PDF, MD veya TXT dosyası yüklemelisin.")
        else:
            with st.spinner("Belgeler okunuyor, parçalanıyor ve FAISS + BM25 indeksi kuruluyor..."):
                all_pages = []
                for uf in uploaded_files:
                    all_pages.extend(load_file_bytes(uf.getvalue(), uf.name))

                chunks = chunk_documents(
                    all_pages,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )

                retriever = HybridRetriever()
                index_ms = retriever.build_index(chunks)
                rag_chain = RAGChain(retriever=retriever)
                evaluator = RAGEvaluator()

                st.session_state.indexed = True
                st.session_state.doc_names = [uf.name for uf in uploaded_files]
                st.session_state.page_count = len(all_pages)
                st.session_state.chunks = chunks
                st.session_state.index_ms = index_ms
                st.session_state.rag_chain = rag_chain
                st.session_state.evaluator = evaluator
                st.session_state.chat_history = []
                st.session_state.eval_questions = []
                st.session_state.eval_results = []

            st.success(f"İndeks hazır! {len(all_pages)} sayfa → {len(chunks)} parça ({index_ms:.0f} ms)")

    if st.session_state.get("indexed"):
        st.divider()
        st.subheader("📌 Aktif İndeks")
        st.write(f"**Dosyalar:** {', '.join(st.session_state.doc_names)}")
        st.write(f"**Sayfa:** {st.session_state.page_count} | **Parça:** {len(st.session_state.chunks)}")
        st.caption(f"İndeksleme süresi: {st.session_state.index_ms:.0f} ms")


# --- ANA EKRAN ---
if not st.session_state.get("indexed"):
    st.info(
        "👈 Sol panelden PDF, Markdown veya TXT dokümanlarını yükleyip **Belgeleri İndeksle** butonuna bas. "
        "İndeks kurulduktan sonra kaynaklı soru sorabilir ve otomatik RAG Evaluation çalıştırabilirsin!"
    )
    st.stop()

tab_chat, tab_eval, tab_chunks = st.tabs(
    ["💬 Kaynaklı Sohbet", "📊 RAG Evaluation (LLM-as-a-Judge)", "🔎 Parça (Chunk) İnceleyici"]
)

# ======================== SEKME 1: KAYNAKLI SOHBET ========================
with tab_chat:
    for idx, item in enumerate(st.session_state.chat_history):
        with st.chat_message("user"):
            st.write(item["question"])

        with st.chat_message("assistant"):
            badge = (
                '<span class="badge-ok">✅ Kaynaklara Dayalı (Grounded)</span>'
                if item["grounded"]
                else '<span class="badge-guard">🛡️ Halüsinasyon Koruması Devrede</span>'
            )
            st.markdown(badge, unsafe_allow_html=True)
            st.write(item["answer"])
            st.caption(
                f"⏱️ Arama ({item['mode']}): {item['retrieval_ms']:.0f} ms  |  "
                f"LLM: {item['llm_ms']:.0f} ms  |  "
                f"Toplam: {(item['retrieval_ms'] + item['llm_ms']) / 1000:.2f} sn"
            )

            if item["sources"]:
                with st.expander(f"📚 Kullanılan Kaynaklar ({len(item['sources'])} parça)"):
                    for s_idx, src in enumerate(item["sources"], start=1):
                        c = src.chunk
                        st.markdown(
                            f"""
                            <div class="source-card">
                                <strong>[Kaynak {s_idx}] {c.source} — Sayfa {c.page}</strong><br/>
                                <small style="color:#64748B;">
                                    Vektör (Cosine): {src.vector_score:.3f} &nbsp;|&nbsp;
                                    BM25: {src.bm25_score:.2f} &nbsp;|&nbsp;
                                    Birleşik Skor: {src.score:.4f}
                                </small>
                                <p style="margin-top:8px; margin-bottom:0;">{c.text}</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            # Tekil cevabı anlık LLM-as-a-Judge ile puanlama
            if item.get("judge"):
                j: EvalResult = item["judge"]
                st.info(
                    f"⚖️ **Yargıç Puanı:** Faithfulness `{j.faithfulness}/5` · "
                    f"Answer Relevance `{j.answer_relevance}/5` · "
                    f"Context `{j.context_relevance}/5` — *{j.reasoning}*"
                )
            else:
                if st.button("⚖️ Bu Cevabı Puanla (LLM-as-a-Judge)", key=f"judge_btn_{idx}"):
                    with st.spinner("Yargıç LLM cevabı değerlendiriyor..."):
                        j = st.session_state.evaluator.evaluate_single(
                            item["question"], item["answer"], item["sources"]
                        )
                        st.session_state.chat_history[idx]["judge"] = j
                    st.rerun()

    question = st.chat_input("Belgelerin hakkında bir soru sor (ör. 'Bu belgenin ana amacı nedir?')...")
    if question:
        with st.spinner("Belgelerde hibrit arama yapılıyor ve kaynaklı cevap üretiliyor..."):
            res = st.session_state.rag_chain.ask(
                question=question,
                top_k=top_k,
                search_mode=search_mode,
                min_vector_score=min_vec_score,
            )
            st.session_state.chat_history.append(
                {
                    "question": question,
                    "answer": res.answer,
                    "sources": res.sources,
                    "retrieval_ms": res.retrieval_ms,
                    "llm_ms": res.llm_ms,
                    "grounded": res.grounded,
                    "mode": search_mode,
                    "judge": None,
                }
            )
        st.rerun()

# ======================== SEKME 2: RAG EVALUATION ========================
with tab_eval:
    st.subheader("🧪 Otomatik RAG Değerlendirme (LLM-as-a-Judge)")
    st.write(
        "Yüklediğin belgelerden **4 gerçek soru + 1 belgede olmayan tuzak soru** üretip "
        "sisteminin **Sadakat (Faithfulness)**, **Cevap Alakası** ve **Bağlam Kalitesi** puanlarını ölç."
    )

    col_a, col_b = st.columns([1, 1])
    with col_a:
        num_q = st.slider("Test Soru Sayısı", min_value=3, max_value=8, value=5)
    with col_b:
        if st.button("✨ Belgelerden Otomatik Test Soruları Üret", use_container_width=True):
            with st.spinner("Belgelerden test soruları (1 tuzak soru dahil) üretiliyor..."):
                st.session_state.eval_questions = st.session_state.evaluator.generate_test_questions(
                    st.session_state.chunks, num_questions=num_q
                )

    default_q_text = "\n".join(st.session_state.get("eval_questions", []))
    questions_text = st.text_area(
        "Test Soruları (Her satıra 1 soru — dilersen düzenleyebilir veya kendin yazabilirsin):",
        value=default_q_text,
        height=150,
    )

    if st.button("🚀 Değerlendirmeyi Başlat", type="primary"):
        q_list = [q.strip() for q in questions_text.splitlines() if q.strip()]
        if not q_list:
            st.warning("Önce otomatik soru üret veya en az bir soru yaz.")
        else:
            results: list[EvalResult] = []
            progress = st.progress(0.0, text="Değerlendirme başlatılıyor...")

            for idx, q in enumerate(q_list):
                progress.progress((idx + 0.5) / len(q_list), text=f"Soru {idx + 1}/{len(q_list)} test ediliyor...")
                rag_res = st.session_state.rag_chain.ask(
                    question=q,
                    top_k=top_k,
                    search_mode=search_mode,
                    min_vector_score=min_vec_score,
                )
                ev = st.session_state.evaluator.evaluate_single(q, rag_res.answer, rag_res.sources)
                results.append(ev)
                progress.progress((idx + 1) / len(q_list), text=f"Soru {idx + 1}/{len(q_list)} puanlandı!")

            st.session_state.eval_results = results
            st.success("Değerlendirme tamamlandı!")

    if st.session_state.get("eval_results"):
        results: list[EvalResult] = st.session_state.eval_results
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Faithfulness (Sadakat)", f"{sum(r.faithfulness for r in results)/len(results):.2f} / 5")
        c2.metric("Answer Relevance", f"{sum(r.answer_relevance for r in results)/len(results):.2f} / 5")
        c3.metric("Context Quality", f"{sum(r.context_relevance for r in results)/len(results):.2f} / 5")
        c4.metric("Genel RAG Skoru", f"{sum(r.overall_score for r in results)/len(results):.2f} / 5")

        df = pd.DataFrame(
            [
                {
                    "Soru": r.question,
                    "Cevap": r.answer[:160] + ("..." if len(r.answer) > 160 else ""),
                    "Faithfulness": r.faithfulness,
                    "Answer Rel.": r.answer_relevance,
                    "Context Rel.": r.context_relevance,
                    "Genel": r.overall_score,
                    "Yargıç Gerekçesi": r.reasoning,
                }
                for r in results
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)

        report_md = format_eval_markdown(results, search_mode)
        st.download_button(
            label="⬇️ RAG Evaluation Raporunu İndir (.md)",
            data=report_md,
            file_name=f"rag_eval_{datetime.now().strftime('%Y%m%d_%H%M')}.md",
            mime="text/markdown",
        )

# ======================== SEKME 3: CHUNK İNCELEYİCİ ========================
with tab_chunks:
    st.subheader(f"🔎 İndekslenen Metin Parçaları ({len(st.session_state.chunks)} adet)")
    chunk_rows = [
        {
            "Chunk ID": c.chunk_id,
            "Dosya": c.source,
            "Sayfa": c.page,
            "Karakter": len(c.text),
            "Metin Önizleme": c.text[:220] + ("..." if len(c.text) > 220 else ""),
        }
        for c in st.session_state.chunks
    ]
    st.dataframe(pd.DataFrame(chunk_rows), use_container_width=True, hide_index=True)