# Local Embedding Setup

Embedding-based tool retrieval uses local embeddings. Database searches use an API by default, independently of the chat server.

## Available Models

| Short Name | Full Path | Description |
|------------|-----------|-------------|
| `qwen3-0.6b` (default) | Qwen/Qwen3-Embedding-0.6B | Best quality, on par with text-embedding-3-small |
| `pubmedbert` | pritamdeka/PubMedBERT-mnli-snli-scinli-scitail-mednli-stsb | Biomedical NLI, 768 dim |
| `biomedbert` | microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract | Biomedical abstracts, 768 dim |

These are defined in `spatialagent/agent/make_llm.py` as `LOCAL_EMBEDDING_MODELS`.

## Configuration

To use local embeddings for database searches, set the following variable before starting Python.

```bash
export USE_LOCAL_EMBEDDINGS=true
```

To change the local model:

```bash
export LOCAL_EMBEDDING_MODEL=pubmedbert
```

## Usage

### Automatic selection

The `ToolRegistry` in `tool_system.py` uses `qwen3-0.6b` by default for tool retrieval. Database search tools (`search_panglao`, `search_cellmarker2`, `extract_czi_markers`) also use local embeddings when `USE_LOCAL_EMBEDDINGS=true`.

### Programmatic

```python
from spatialagent.agent import make_llm_emb, make_llm_emb_local

# Use default local model (qwen3-0.6b)
emb = make_llm_emb_local()

# Use a specific model
emb = make_llm_emb_local("pubmedbert")

# Override the environment for one call
emb = make_llm_emb(use_local=True)

# Embed texts
vectors = emb.embed_documents(["CD4+ T cell", "B lymphocyte"])
query_vec = emb.embed_query("immune cell marker genes")
```

### Custom Models

Any HuggingFace sentence-transformers model works:

```python
from spatialagent.agent import LocalEmbeddings

emb = LocalEmbeddings("sentence-transformers/all-mpnet-base-v2")
```

## API Fallback

When `USE_LOCAL_EMBEDDINGS=false`, `make_llm_emb()` uses a custom embedding endpoint or falls back to Azure OpenAI. With `CUSTOM_MODEL_ONLY=true`, Azure fallback and automatic embedding downloads are disabled. Use a cached local model or set `CUSTOM_EMBED_BASE_URL`.

## Troubleshooting

**Slow first load**: Models download from HuggingFace on first use. Set cache directory:
```bash
export HF_HOME=/path/to/cache
```

**Out of memory**: Use a smaller model like `pubmedbert` (768 dim, ~440MB) instead of larger alternatives.

**GPU**: sentence-transformers automatically uses GPU if available. Force CPU with:
```python
emb = LocalEmbeddings("qwen3-0.6b")
emb.model = emb.model.to("cpu")
```
