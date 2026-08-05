# Stage 2 RAG Retrieval

Stage 2 has three blocks:
- Knowledge base build (IPC/BNS/CrPC corpus -> dense index)
- Hybrid retrieval (BM25 + FAISS dense)
- Similar case retrieval (Sentence-BERT + FAISS cosine over ILDC)

## 0) Run everything in one command (recommended)

```bash
venv\Scripts\python.exe stage2_rag/run_stage2_pipeline.py --allow-model-download --case-limit 500
```

Output summary:
- `stage2_rag/outputs/stage2_pipeline_results.json`

## 1) Build statutory knowledge base

```bash
venv\Scripts\python.exe stage2_rag/build_knowledge_base.py --allow-model-download
```

Outputs:
- `data/statutory_data.json`
- `data/statutory_index.faiss`
- `data/statutory_embeddings.npy`

## 2) Hybrid statutory retrieval

```bash
venv\Scripts\python.exe stage2_rag/retriever.py --query "punishment for murder under Indian law" --top-k 5 --allow-model-download
```

## 3) Build similar-case index (ILDC)

```bash
venv\Scripts\python.exe stage2_rag/build_case_index.py --input-csv data/ILDC_multi_train.csv --limit 2000 --allow-model-download
```

Outputs:
- `data/case_data.json`
- `data/case_index.faiss`
- `data/case_embeddings.npy`

## 4) Similar case retrieval

```bash
venv\Scripts\python.exe stage2_rag/similar_case_retriever.py --query "dowry harassment and cruelty by husband" --top-k 5 --allow-model-download
```
