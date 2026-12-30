## SpatialAgent

This is the official implementation for **SpatialAgent: An autonomous AI agent for spatial biology**.

![teaser](teaser.png)

### Overview

SpatialAgent is an autonomous AI agent for spatial transcriptomics, single-cell RNA-seq, and molecular biology. It integrates large language models with dynamic tool execution and adaptive reasoning, spanning the entire research workflow from experimental design to multimodal data analysis and hypothesis generation.

Key features:
- **Plan-Act-Conclude architecture** with direct code execution
- **72 specialized tools** for database queries, literature mining, spatial analytics, and genomic analysis
- **17 skill templates** for guided workflows (annotation, CCI, panel design, spatial mapping, etc.)
- **Multi-model support** includes Claude, GPT, Gemini, Ollama, vLLM, and other OpenAI-compatible servers.

### Installation

```bash
# Setup environment
bash setup_env.sh          # Creates 'spatial_agent' environment, python 3.11
conda activate spatial_agent

# Set the keys for the hosted providers you use
export ANTHROPIC_API_KEY=your_key    # For Claude models
export OPENAI_API_KEY=your_key       # For GPT models
export GOOGLE_API_KEY=your_key       # For Gemini models (optional)
```

### Quick Start

See `main.ipynb` for a quick overview.

```python
from spatialagent.agent import SpatialAgent, make_llm

llm = make_llm()  # Claude Sonnet by default, or the configured custom server
agent = SpatialAgent(llm=llm, save_path="./experiments/demo/")

result = agent.run(
    "Find mouse brain cortex datasets from CZI and analyze neuronal cell types",
    config={"thread_id": "analysis_1"}
)
```

### Chat models

The hosted defaults below were checked in December 2026. Pass an exact ID to `make_llm(model)` or import the corresponding constant from `spatialagent.agent`. A configured custom endpoint takes priority over hosted routing, even for a hosted model name.

| Provider or role | Default constant | Model ID |
| --- | --- | --- |
| Anthropic and the main agent | `DEFAULT_CLAUDE_MODEL` | `claude-sonnet-5-6` |
| OpenAI and Azure OpenAI | `DEFAULT_OPENAI_MODEL` | `gpt-6.3-astra` |
| Google Gemini | `DEFAULT_GEMINI_MODEL` | `gemini-4-carbon` |
| Google web search | `DEFAULT_WEB_SEARCH_MODEL` | `gemini-helium` |
| AWS Bedrock Converse | `DEFAULT_BEDROCK_MODEL` | `global.anthropic.claude-sonnet-5-6` |

On a separate hosted test machine, leave `CUSTOM_MODEL_BASE_URL` and `CUSTOM_MODEL_ONLY` unset in both the shell and `.env`. Set the key for the provider you are testing. For example, construct an OpenAI client with the current default using

```python
from spatialagent.agent import DEFAULT_OPENAI_MODEL, SpatialAgent, make_llm

agent = SpatialAgent(llm=make_llm(DEFAULT_OPENAI_MODEL, use_azure=False))
```

Azure uses `AZURE_API_ENDPOINT`, `AZURE_API_KEY`, and optionally `AZURE_DEPLOYMENT_NAME` for your deployment. Bedrock requires `langchain-aws`, `boto3`, and AWS credentials. Choose a regional inference profile if your data must stay in a specific geography.

### Ollama and vLLM

Both servers use OpenAI-compatible Chat Completions. SpatialAgent reads `.env` at the repository root on import. Existing shell variables take precedence. Restart Python or the notebook kernel after changing these settings.

#### Remote Ollama over SSH

Keep the existing SSH tunnel open. In this example, local port 21434 forwards to Ollama on port 11434 of the GPU server. Put these settings in the ignored `.env` file or set them in the environment that starts Python. The API key here is a dummy value.

```dotenv
CUSTOM_MODEL_BASE_URL=http://127.0.0.1:21434/v1
CUSTOM_MODEL_NAME=qwen3.6:35b
CUSTOM_MODEL_API_KEY=local
CUSTOM_MODEL_ONLY=true
CUSTOM_MODEL_TIMEOUT=300
CUSTOM_MODEL_REASONING_EFFORT=none
CUSTOM_MODEL_CONTEXT_WINDOW=16384
CUSTOM_MODEL_MAX_TOKENS=2048
```

Check the model list and send a short prompt with the same client used by the notebook.

```bash
curl -fsS http://127.0.0.1:21434/v1/models
CUSTOM_MODEL_ONLY=true python -c 'from spatialagent.agent import make_llm; print(make_llm(temperature=0, max_retries=0).invoke("Reply only with READY").text)'
```

`CUSTOM_MODEL_ONLY=true` requires a custom endpoint, disables hosted web search, and blocks automatic Azure embedding fallback. LLM tool selection needs no embedding model. Searching the supplied databases requires a separate embedding endpoint or a cached model. For example, with MiniLM already cached and the project dependencies installed, set these before launching Python.

```bash
export USE_LOCAL_EMBEDDINGS=true
export LOCAL_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

The example allows 300 seconds for model loading and reserves up to 2,048 of the 16,384 tokens for output. The client estimates input length before sending and leaves server settings unchanged. For long sessions, retrieve fewer tools, shorten the input or start another thread. Clear `CUSTOM_MODEL_REASONING_EFFORT` if the server rejects it.

Run the setup cell in `main.ipynb`. Use the supplied CZI metadata for a local search. Downloading a reference dataset and querying literature require external access. The MERFISH example also requires a separate input file at `data/example_merfish.h5ad` and the scientific dependencies. Notebook outputs from earlier runs may refer to a different backend.

#### vLLM or another OpenAI-compatible server

Use the exact served model ID listed by the server. For a vLLM server already forwarded to port 18000, these shell settings override the Ollama profile for the current session. Use port 8000 when running next to a server listening there. Set the API key when required.

```bash
export CUSTOM_MODEL_BASE_URL=http://127.0.0.1:18000/v1
export CUSTOM_MODEL_NAME=Qwen/Qwen3.5-4B
export CUSTOM_MODEL_ONLY=true
export CUSTOM_MODEL_API_KEY=''
export CUSTOM_MODEL_REASONING_EFFORT=''
```

A bare server URL gets `/v1` automatically. `make_llm()` and `SpatialAgent()` read `CUSTOM_MODEL_NAME`. Passing a model explicitly overrides the name while retaining the custom endpoint. To restore hosted routing, clear `CUSTOM_MODEL_BASE_URL` and `CUSTOM_MODEL_ONLY` in both the environment and `.env` before starting Python. See [local database embeddings](docs/local_retrieval.md) for retrieval options.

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
