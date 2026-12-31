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
from spatialagent.agent import DEFAULT_CLAUDE_MODEL, SpatialAgent, make_llm

llm = make_llm(DEFAULT_CLAUDE_MODEL)
agent = SpatialAgent(llm=llm, save_path="./experiments/demo/")

result = agent.run(
    "Find mouse brain cortex datasets from CZI and analyze neuronal cell types",
    config={"thread_id": "analysis_1"}
)
```

To use OpenAI or Gemini directly, import `DEFAULT_OPENAI_MODEL` or `DEFAULT_GEMINI_MODEL` from `spatialagent.agent` and pass it to `make_llm()`.

For Amazon Bedrock, configure AWS credentials and set `AWS_REGION` before importing the agent. Both models use Bedrock Converse with AWS authentication.

```python
from spatialagent.agent import DEFAULT_BEDROCK_MODEL, DEFAULT_BEDROCK_OPENAI_MODEL, make_llm

claude = make_llm(DEFAULT_BEDROCK_MODEL)
gpt = make_llm(DEFAULT_BEDROCK_OPENAI_MODEL)  # global.openai.gpt-6.3-astra
```

### Hosted defaults and cost estimates

Standard USD per million uncached text tokens, checked December 30, 2026. Global Bedrock profiles use the same base rates as their direct counterparts.

| Model | Default ID | Input | Output |
| --- | --- | ---: | ---: |
| [Claude Sonnet 5.6](https://platform.claude.com/docs/en/about-claude/pricing) | `claude-sonnet-5-6` | $2.00 | $10.00 |
| [GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra) | `gpt-6.3-astra` | $8.00 | $40.00 |
| [Gemini Carbon](https://ai.google.dev/gemini-api/docs/pricing) | `gemini-4-carbon` | $4.00 | $20.00 |
| [Gemini Helium](https://ai.google.dev/gemini-api/docs/models/gemini-helium#pricing) for web search | `gemini-helium` | $1.50 | $7.50 |

The chat cost callback estimates short-context text usage. Actual charges can vary with caching, long prompts, and regional profiles. The separate web search tool and its grounding fees are outside the chat callback.

For older Bedrock configurations, replace explicit Sonnet 4.5 IDs with `DEFAULT_BEDROCK_MODEL`. [AWS lists Sonnet 4.5 as legacy](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-4-5.html) with end of life on April 8, 2027 in commercial regions.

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

### Ollama and vLLM

In the notebook setup cell, choose the model ID that matches your server.

```python
from spatialagent.agent.make_llm import DEFAULT_OLLAMA_MODEL, DEFAULT_VLLM_MODEL, LOCAL_MODELS, make_llm

llm = make_llm(DEFAULT_OLLAMA_MODEL)  # Ollama on port 11434
# llm = make_llm(DEFAULT_VLLM_MODEL)  # vLLM on port 8000
```

For another model or forwarded port, register the exact ID from `/v1/models`
before calling `make_llm`. The agent and subagents share this mapping.

```python
LOCAL_MODELS["my-model"] = {"base_url": "http://127.0.0.1:18000/v1"}
llm = make_llm("my-model")
```

Include `api_key` in the mapping if required. Local chat has zero API cost.
Embeddings and web search are configured separately.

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
