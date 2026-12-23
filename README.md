# HalluRAG

**HalluRAG** is a Retrieval-Augmented Generation (RAG) system with built-in hallucination detection and faithfulness verification. It answers questions over a corpus of arXiv papers (cs.CL, cs.AI) and provides sentence-level verification using Natural Language Inference (NLI).

## Architecture

```
┌─────────┐    ┌──────────┐    ┌────────┐    ┌──────────┐    ┌────────┐    ┌─────┐
│ Query   │───▶│ Retrieve │───▶│ Rerank │───▶│ Generate │───▶│ Verify │───▶│ UI  │
└─────────┘    └──────────┘    └────────┘    └──────────┘    └────────┘    └─────┘
                  │                                        │
                  ▼                                        ▼
            ┌──────────┐                           ┌──────────────┐
            │ FAISS +  │                           │ DeBERTa-v3   │
            │ BM25     │                           │ (NLI)        │
            │ (hybrid) │                           │ entail/      │
            │ RRF k=60 │                           │ neutral/     │
            └──────────┘                           │ contradict   │
                                                   └──────────────┘
```

### Components

| Stage | Technology | Purpose |
|-------|------------|---------|
| **Retrieve** | FAISS (bge-small-en-v1.5) + BM25 + RRF fusion | Hybrid dense/sparse search |
| **Rerank** | cross-encoder/ms-marco-MiniLM-L-6-v2 | Cross-encoder re-ranking |
| **Generate** | OpenAI-compatible LLM (Ollama, NVIDIA NIM, OpenRouter) | Cited answer generation |
| **Verify** | cross-encoder/nli-deberta-v3-small (NLI) | Sentence-level faithfulness |
| **UI** | Streamlit | Interactive chat with verification |

## Setup

### 1. Create virtual environment
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download NLTK data
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

### 4. Configure LLM provider (`.env`)
```bash
# Ollama (local, free)
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen2.5:3b-instruct

# NVIDIA NIM (free tier, no local GPU)
# LLM_BASE_URL=https://integrate.api.nvidia.com/v1
# LLM_API_KEY=your_nvidia_key
# LLM_MODEL=nvidia/llama-3.1-nemotron-nano-8b-v1

# OpenRouter (free tier available)
# LLM_BASE_URL=https://openrouter.ai/api/v1
# LLM_API_KEY=your_openrouter_key
# LLM_MODEL=meta-llama/llama-3.1-8b-instruct:free
```

> **Note**: For Ollama, set `OLLAMA_CONTEXT_LENGTH=8192` before `ollama serve` (or use Modelfile with `PARAMETER num_ctx 8192`) to avoid context truncation.

## Data Pipeline

### Exact command sequence

```bash
# 1. Download & filter arXiv papers (cs.CL, cs.AI, 2022+)
python scripts/01_download_data.py

# 2. Build chunks (fixed + semantic, with quality filtering)
python scripts/02_build_chunks.py

# 3. Build FAISS + BM25 indexes
python scripts/03_build_indexes.py

# 4. Draft gold QA set (auto-generated from passages)
python scripts/04_draft_gold_set.py
# → Hand-review data/gold/gold_qa_draft.jsonl → save as gold_qa.jsonl

# 5. Run retrieval-only experiments (fast, no LLM)
python scripts/05_run_experiments.py --retrieval-only

# 6. Run full experiments (with LLM + verification)
python scripts/05_run_experiments.py

# 7. Export for human labelling
python scripts/06_export_for_human_labels.py
# → Label data/results/human_labels_todo.csv by hand

# 8. Compute human agreement
python scripts/07_human_agreement.py

# 9. Launch UI
streamlit run app/streamlit_app.py
```

## Configuration

Key settings in `config.yaml`:

```yaml
data:
  categories: ["cs.CL", "cs.AI"]
  max_papers: 600
  year_min: 2022
  keywords: ["retrieval", "hallucination", "question answering", "language model", "RAG", "factual"]

chunking:
  fixed: {chunk_tokens: 512, overlap_tokens: 50}
  semantic: {max_tokens: 512, min_tokens: 80}

generation:
  max_tokens: 3000
  max_context_tokens: 6000
  timeout: 180

faithfulness:
  nli_model: cross-encoder/nli-deberta-v3-small
  entail_threshold: 0.5
  contradict_threshold: 0.5
```

## UI Features

- **Three tabs**: Ask / Experiments / About
- **Answer card**: Faithfulness %, Supported/Unverified/Unsupported counts
- **Sentence highlights**: Green (supported), Amber (unverified), Red (unsupported)
- **Claim popovers**: NLI probabilities + best evidence + source chunk
- **Sources expander**: Per-chunk scores (Rerank prob / Cosine / BM25 / RRF)
- **Compare mode**: Side-by-side two configs with diff
- **Debug expander**: Prompt tokens, finish_reason, usage, raw LLM response
- **Export**: Download full trace as JSON

## Results

### Historical retrieval-only benchmark

The saved evaluation contains 31 questions across eight retrieval configurations (248 per-question records), including 26 with reference evidence and five unanswerable controls. These figures are taken from [results/summary.csv](results/summary.csv) and checked against [results/per_question.csv](results/per_question.csv). All records in this run are marked `retrieval_only`.

| Configuration | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fixed_dense_rerank0` | 0.4194 | 0.4839 | 0.5161 | 0.5806 | 0.4645 |
| `fixed_dense_rerank1` | 0.6129 | 0.6774 | 0.6774 | 0.6774 | 0.6452 |
| `fixed_hybrid_rerank0` | 0.5806 | 0.6774 | 0.7097 | 0.8065 | 0.6420 |
| `fixed_hybrid_rerank1` | 0.6774 | 0.7742 | 0.7742 | 0.8065 | 0.7312 |
| `semantic_dense_rerank0` | 0.3871 | 0.5161 | 0.5161 | 0.5806 | 0.4552 |
| `semantic_dense_rerank1` | 0.5806 | 0.6452 | 0.6452 | 0.6452 | 0.6129 |
| `semantic_hybrid_rerank0` | 0.5484 | 0.6129 | 0.6774 | 0.7742 | 0.6068 |
| `semantic_hybrid_rerank1` | 0.6774 | 0.7742 | 0.7742 | 0.8065 | 0.7304 |

**Key finding:** with fixed chunking, dense retrieval without reranking found reference evidence in the top five for **16/31 questions (51.6%)**. Hybrid retrieval without reranking reached **22/31 (71.0%)**, and hybrid retrieval with reranking reached **24/31 (77.4%)**. The fixed and semantic hybrid-reranked configurations both reached 24/31.

Here Recall@k is the fraction of questions for which at least one relevant chunk appears among the top k retrieved chunks. Relevance requires the same paper ID and at least 60% overlap of the reference passage's unique tokens, as implemented in [src/evaluation.py](src/evaluation.py). The denominator includes the five unanswerable controls, which are retrieval misses by construction; this is not a measure of abstention.

**Scope:** this is a historical retrieval-only run, not a measurement of answer correctness, hallucination rate, claim-verifier faithfulness or end-to-end latency. Zero-valued generation metrics in the summary CSV are placeholders for unmeasured metrics, not observed scores.

**Reproducibility:** the saved answerable gold questions reference papers from 2010–2018, whereas the current download configuration uses `year_min: 2022`. Rebuilding from the current filters alone cannot reproduce this historical benchmark. Reuse the historical corpus/index if available, or construct and label a new benchmark matched to the new corpus; do not compare the two runs as though the corpus were identical.

### Ablation Study (historical retrieval only)

Each row averages the four configurations that share the indicated setting, using the saved per-question records. These are descriptive comparisons, not statistical significance tests.

| Configuration | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed chunking | 0.5726 | 0.6532 | 0.6694 | 0.7177 | 0.6207 |
| Semantic chunking | 0.5484 | 0.6371 | 0.6532 | 0.7016 | 0.6013 |
| Dense retrieval | 0.5000 | 0.5806 | 0.5887 | 0.6210 | 0.5444 |
| Hybrid retrieval | 0.6210 | 0.7097 | 0.7339 | 0.7984 | 0.6776 |
| Reranking disabled | 0.4839 | 0.5726 | 0.6048 | 0.6855 | 0.5421 |
| Reranking enabled | 0.6371 | 0.7177 | 0.7177 | 0.7339 | 0.6799 |

### Human Agreement (separate preliminary labelling exercise)

*Previously reported human-label agreement; this is separate from the retrieval-only benchmark above and is not a claim that the answer or verifier is 58.1% accurate.*

```markdown
## Human Agreement on Faithfulness Labels

Agreed: 18/31 (58.1%)
Cohen's kappa: 0.23

| Metric              | Value   |
|---------------------|---------|
| Agreement %         | 58.1%   |
| Cohen's κ           | 0.23    |
| Annotator A "Supported" | 12  |
| Annotator B "Supported" | 15  |
| Disagreements       | 13      |

### Disagreement Analysis

Common causes:
- **Borderline entailment**: NLI score ~0.45-0.55 (threshold 0.5)
- **Partial support**: Evidence covers part of claim but not all
- **Implicit knowledge**: Annotators used domain knowledge not in passage

### Next Steps

- [ ] Adjust entail_threshold to 0.45 for higher recall
- [ ] Add "partially supported" label
- [ ] Calibrate with more annotators
```

## Testing

```bash
# Run all tests (no LLM API required - mocks used)
pytest tests/ -v

# Quick smoke test
python -c "
import sys; sys.path.insert(0, '.')
from src.config import load_config
from src.retrieval import build_retriever
cfg = load_config()
retriever = build_retriever('semantic', cfg)
result = retriever.retrieve('What is RAG?', mode='hybrid', use_rerank=True, top_k=5)
print(f'Retrieved {result.final_count} chunks in {result.timings}')
"
```

## Project Structure

```
hallurag/
├── app/
│   └── streamlit_app.py      # Main UI
├── src/
│   ├── chunking.py           # Fixed & semantic chunking
│   ├── config.py             # YAML + .env config loader
│   ├── data_prep.py          # PDF extraction + section detection
│   ├── evaluation.py         # Metrics (recall, MRR, faithfulness, etc.)
│   ├── faithfulness.py       # NLI verification
│   ├── generation.py         # LLM generation with citations
│   ├── indexing.py           # FAISS + BM25 index build/load
│   ├── retrieval.py          # Dense/BM25/hybrid + rerank
│   └── utils.py              # JSONL I/O
├── scripts/
│   ├── 00_corpus_report.py   # Corpus statistics
│   ├── 01_download_data.py   # arXiv download + filtering
│   ├── 02_build_chunks.py    # Chunking pipeline
│   ├── 03_build_indexes.py   # Index building
│   ├── 04_draft_gold_set.py  # Auto-generate gold QA
│   ├── 05_run_experiments.py # Full experiment runner
│   ├── 06_export_for_human_labels.py
│   └── 07_human_agreement.py # Inter-annotator agreement
├── data/
│   ├── raw/                  # PDFs + metadata
│   ├── processed/            # Extracted paper JSON
│   ├── chunks/               # chunked JSONL
│   ├── index/                # FAISS + BM25 indexes
│   ├── gold/                 # gold_qa.jsonl
│   └── results/              # Experiment outputs
├── tests/                    # 57 unit/integration tests
├── config.yaml               # Main configuration
├── requirements.txt
└── .streamlit/config.toml    # Streamlit theme
```

## Team

- **Yashwanth Kumar E** 

## License

MIT
