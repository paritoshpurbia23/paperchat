# PaperChat: Research Paper Q&A Chatbot (Retrieval-Augmented Generation)

A chatbot (GLM-5.3-Flash by default) that streams answers, remembers the conversation
and cites the pages of the paper each answer comes from.

Upload a research paper (PDF), or **search more than 250 million papers on OpenAlex** and
load one with a click. Then ask questions in plain English and get answers that are
**grounded in the paper and cited by page number**.

## 1. Problem statement

Reading a research paper to find one specific fact (the optimiser, a hyper-parameter, a
score) is slow. General chatbots can answer, but they often *hallucinate*: they give
confident answers that are not in the paper. This project builds a **Retrieval-Augmented
Generation (RAG)** system. It first *retrieves* the relevant passages from the paper, then
*answers only from those passages*, and shows the evidence so the user can verify it.

## 2. System architecture

```
 OpenAlex search ──► open-access PDF (or abstract if no PDF)
                         │
 Upload / sample PDF ────┤
                         ▼
          ┌──────────────┐   ┌────────────────────────┐
 PDF ───► │  Ingestion   │──►│ Sentence-aware chunks  │  (~180 words, 40-word overlap,
          │ pypdf + clean│   │ with page numbers      │   never crossing a page)
          └──────────────┘   └───────────┬────────────┘
                                         │ indexed twice
                         ┌───────────────┴───────────────┐
                         ▼                               ▼
                ┌─────────────────┐             ┌──────────────────┐
                │ BM25 (sparse,   │             │ MiniLM-L6 dense  │
                │ keyword match)  │             │ embeddings       │
                └────────┬────────┘             └────────┬─────────┘
 Question ──────────────►│                               │
                         └──────► Reciprocal Rank ◄──────┘
                                  Fusion (hybrid)
                                        │ top 20
                                        ▼
                              Cross-encoder re-ranker
                              (ms-marco-MiniLM-L-6)
                                        │ top k (default 5)
                         ┌──────────────┴──────────────┐
                         ▼                             ▼
              Extractive reader               Claude (generative)
              TinyRoBERTa-SQuAD2              answers only from the
              (offline, free; picks           sources, cites [1][2]
               the exact answer span)         (needs API key)
                         └──────────────┬──────────────┘
                                        ▼
                       Answer + confidence + highlighted
                       source passages with page numbers
```

### Key techniques (talking points for the viva)

| Component | Technique | Why |
|---|---|---|
| Paper discovery | **OpenAlex API**: title/abstract search, open-access filter, PDF download | Users can find and load papers without leaving the app; abstracts are rebuilt from OpenAlex's inverted index when no PDF is available |
| Chunking | Sentence-aware, overlapping, page-bounded | Facts are not cut mid-sentence, and every chunk maps to an exact page for citation |
| Sparse retrieval | **BM25** (Okapi) | Strong on exact terms, numbers and names ("Adam", "P100") |
| Dense retrieval | **Sentence-BERT** (all-MiniLM-L6-v2), cosine similarity | Matches meaning even with different wording ("optimiser" ≈ "trained with") |
| Fusion | **Reciprocal Rank Fusion**, score = Σ 1/(60 + rank) | Combines both rankers without needing to calibrate their scores |
| Re-ranking | **Cross-encoder** reads (question, passage) together | More accurate than bi-encoders, so used only on the top 20 to keep it fast |
| Reader | **Extractive QA** (RoBERTa fine-tuned on SQuAD 2.0) | Returns an exact span from the text, so it cannot hallucinate; it can also say "no answer" |
| Answer selection | Span probability × retrieval prior 1/√rank | Combines reader evidence with retriever evidence |
| Generator (optional) | **GLM-5.3-Flash** (Z.ai) or **Claude**, same grounding prompt and citations | Fluent answers for "why/how" questions that span several sentences |

## 3. How to run

```bash
git clone https://github.com/paritoshpurbia23/paperchat.git
cd paperchat
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 1. Copy .env.example to .env and add your keys (.env is git-ignored)
#    ZAI_API_KEY=your-z.ai-key
#    GLM_MODEL=glm-5.3-flash
#    OPENALEX_API_KEY=            (optional)

# 2. Start the chatbot (opens http://localhost:8501)
streamlit run app.py

# Evaluation: prints the tables below and saves eval/results.csv
python evaluate.py
```

The first run downloads about 500 MB of models from Hugging Face. After that everything
runs **offline on a CPU**.

**OpenAlex search:** choose "Search OpenAlex", enter a topic, pick a paper and click
*Load this paper*. No key is needed, but keyless requests share a small free daily
allowance per IP address. If you hit the limit, get a free key at
https://openalex.org/settings/api and paste it in the sidebar, or set `OPENALEX_API_KEY`.

**GLM mode (optional):** select "GLM (Z.ai)" in the sidebar, choose `glm-5.3-flash`
(paid, about $0.15 / $0.50 per million input / output tokens) or `glm-4.7-flash`
(listed as free), and paste a Z.ai API key or set `ZAI_API_KEY`. It calls the
OpenAI-compatible endpoint `https://api.z.ai/api/paas/v4/chat/completions`.

**Claude mode (optional):** select it in the sidebar and paste an Anthropic API key, or set
the `ANTHROPIC_API_KEY` environment variable. The key is kept only in the browser session
and never written to disk.

## 4. Evaluation

**Test set:** 20 hand-written questions about *"Attention Is All You Need"* (Vaswani et
al., 2017), each labelled with the page(s) that contain the answer
([eval/questions.json](eval/questions.json)). The questions are paraphrased rather than
copied from the text, so they test real understanding and not just keyword overlap.

### 4.1 Retrieval: does the right passage get found?

| Method | Hit@1 | Hit@3 | Hit@5 | MRR | Time / query |
|---|---|---|---|---|---|
| BM25 (keyword) | 0.80 | 0.95 | **1.00** | 0.887 | 0.4 ms |
| Dense (embeddings) | 0.70 | 0.85 | 0.90 | 0.779 | 11 ms |
| Hybrid (RRF) | 0.70 | 0.95 | **1.00** | 0.835 | 10 ms |
| **Hybrid + cross-encoder re-rank** | **0.85** | 0.90 | **1.00** | **0.900** | ~1.2 s |

*Hit@k: fraction of questions where a correct page is in the top k. MRR: mean reciprocal
rank of the first correct passage.*

**Findings**
- The correct passage is in the **top 5 for 100% of questions** with BM25, hybrid and
  re-ranked retrieval.
- **Re-ranking gives the best top-1 accuracy (85%) and MRR (0.90)**, at the cost of about
  1 second per query on a CPU.
- BM25 beats dense retrieval on this paper. Research papers are full of exact technical
  terms and numbers, where keyword matching is strong. Dense retrieval alone missed 2 of
  the 20 questions in its top 5.

### 4.2 Answering: is the extracted answer correct?

Offline extractive reader on hybrid + re-rank, top-5: **50% answer match, mean token-F1 0.49**.

### 4.3 Error analysis

| Error type | Example | Cause |
|---|---|---|
| Distractor span | "Which optimizer?" → *"dropout rate Pdrop = 0.1"* | A confident but wrong span in a lower-ranked passage |
| Similar fact confusion | "Base model training time?" → *"3.5 days"* (the big model) | Both facts are in the same sentence; the reader picked the wrong one |
| "Why/how" questions | "Why scale by √dk?" → no answer | Extractive QA returns short spans and cannot summarise reasoning |
| PDF extraction noise | "Complexity per layer?" → *"One"* | Maths such as O(n²·d) is garbled by PDF text extraction |
| Figure captions | "How many attention heads?" → *"Two"* (p. 14) | A figure caption about two example heads outranked the method section |

**Conclusion:** retrieval is reliable (100% Hit@5), so the bottleneck is the **reader**. This
is why the system offers a **generative mode (Claude)**, which can combine information
across sentences and answer "why/how" questions while still citing its sources.

## 5. Limitations

- Scanned PDFs without a text layer are not supported (they would need OCR).
- Equations and tables lose their structure during PDF text extraction.
- The evaluation set is small (20 questions, one paper). A larger benchmark (for example
  QASPER) would give more reliable numbers.
- GLM and Claude modes send the retrieved passages to external APIs (Z.ai's servers are
  outside India). Do not use them with confidential or unpublished documents.

## 6. Future work

- Evaluate on the **QASPER** dataset (about 5,000 questions on NLP papers).
- Layout-aware parsing (for example GROBID or Nougat) to keep tables and equations.
- Measure generative answer quality with faithfulness metrics (for example RAGAS).
- Multi-paper comparison questions ("How does paper A's method differ from paper B's?").
- Questions and answers in Indian languages (for example IndicTrans2 to translate the query).

## 7. Project structure

```
paperchat/
├── app.py                 # Streamlit web app
├── evaluate.py            # Retrieval + reader evaluation → eval/results.csv
├── rag/
│   ├── openalex.py        # OpenAlex search + open-access PDF download
│   ├── ingest.py          # PDF → cleaned, page-aware chunks
│   ├── retriever.py       # BM25, dense, hybrid (RRF), cross-encoder re-rank
│   └── generator.py       # Extractive reader + Claude generator
├── eval/
│   ├── questions.json     # 20 labelled test questions
│   └── results.csv        # Evaluation output
├── samples/
│   └── attention_is_all_you_need.pdf
├── docs/
│   └── PaperChat_Presentation.pptx
├── system_prompt.txt      # editable chatbot instructions
├── .env.example           # template for your API keys
└── requirements.txt
```

## 8. References

1. Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS.
2. Robertson & Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.*
3. Reimers & Gurevych (2019). *Sentence-BERT.* EMNLP.
4. Cormack, Clarke & Büttcher (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR.
5. Nogueira & Cho (2019). *Passage Re-ranking with BERT.*
6. Rajpurkar, Jia & Liang (2018). *Know What You Don't Know: Unanswerable Questions for SQuAD* (SQuAD 2.0). ACL.
7. Vaswani et al. (2017). *Attention Is All You Need.* NeurIPS (sample document).
8. Priem, Piwowar & Orr (2022). *OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts.* arXiv:2205.01833.

## 9. Licence

Released under the [MIT License](LICENSE). The sample paper in `samples/` is © its authors
(Vaswani et al., arXiv:1706.03762) and is included only as a test document; the original is
available at https://arxiv.org/abs/1706.03762.
