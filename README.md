## SpatialAgent

This is the official implementation for **SpatialAgent: An autonomous AI agent for spatial biology**.

![teaser](teaser.png)

### Overview

SpatialAgent is an autonomous AI agent for spatial transcriptomics, single-cell RNA-seq, and molecular biology. It integrates large language models with dynamic tool execution and adaptive reasoning, spanning the entire research workflow from experimental design to multimodal data analysis and hypothesis generation.

Key features:
- **Plan-Act-Conclude architecture** with direct code execution
- **72 specialized tools** for database queries, literature mining, spatial analytics, and genomic analysis
- **17 skill templates** for guided workflows (annotation, CCI, panel design, spatial mapping, etc.)
- **Multi-model support**: Claude, GPT, and Gemini model families

### Installation

```bash
# Setup environment
./setup_env.sh              # Creates 'spatial_agent' environment, python 3.11
conda activate spatial_agent

# Set API keys
export ANTHROPIC_API_KEY=your_key    # For Claude models
export OPENAI_API_KEY=your_key       # For GPT models
export GOOGLE_API_KEY=your_key       # For Gemini models (optional)
```

### Quick Start

See `main.ipynb` for a quick overview.

```python
from spatialagent.agent import SpatialAgent, make_llm

llm = make_llm()
agent = SpatialAgent(llm=llm, save_path="./experiments/demo/")

result = agent.run(
    "Find mouse brain cortex datasets from CZI and analyze neuronal cell types",
    config={"thread_id": "analysis_1"}
)
```

### Ollama and vLLM

Set these in the shell or a Git-ignored `.env` in the project root.
Use the exact model ID returned by the server's `/v1/models` endpoint.

```bash
export CUSTOM_MODEL_BASE_URL=http://127.0.0.1:11434/v1  # vLLM typically uses port 8000
export CUSTOM_MODEL_NAME=your-served-model
export CUSTOM_MODEL_ONLY=true
```

Set `CUSTOM_MODEL_API_KEY` if required. Use `make_llm()` or `SpatialAgent()` to
load this configuration. An explicit model name overrides the served ID.
`CUSTOM_MODEL_ONLY` blocks hosted chat fallback, hosted web search and
automatic Azure embeddings. Literature and dataset tools can still use the network.
For local retrieval set `USE_LOCAL_EMBEDDINGS=true` and `LOCAL_EMBEDDING_MODEL`
to a cached sentence-transformers model.

Optional settings include `CUSTOM_MODEL_TIMEOUT` (seconds),
`CUSTOM_MODEL_REASONING_EFFORT`, `CUSTOM_MODEL_CONTEXT_WINDOW` and
`CUSTOM_MODEL_MAX_TOKENS`. The context window must match the server.
The agent reserves the output budget and shortens oversized planner history
without changing the stored transcript. Oversized prompts can still fail.

### Project Structure

```
SpatialAgent/
├── spatialagent/
│   ├── agent/              # Agent implementation
│   ├── skill/              # Skill templates (17 guided workflows)
│   ├── tool/               # Tool implementations (72 tools)
│   └── hooks.py            # Event hooks
├── data/                   # Reference databases (CellMarker, PanglaoDB, CZI catalog)
├── resource/               # Dependencies and external packages
├── notebooks/              # Example notebooks
├── docs/                   # Documentation
├── main.ipynb              # Quick start notebook
└── setup_env.sh            # Environment setup
```

### Citation

```bibtex
@article{spatialagent,
	author = {Hanchen Wang and Yichun He and Coelho Paula and Matthew Bucci and Abbas Nazir and other},
	title = {SpatialAgent: An autonomous AI agent for spatial biology},
	doi = {10.1101/2025.04.01.646459},
	publisher = {Cold Spring Harbor Laboratory},
	URL = {https://www.biorxiv.org/content/early/2025/04/01/2024.04.01.646459},
	journal = {bioRxiv},
	year = {2025},
}
```

### License

MIT License. See [LICENSE.txt](LICENSE.txt).
