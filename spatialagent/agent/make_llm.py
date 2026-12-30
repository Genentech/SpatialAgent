"""Chat and embedding clients for hosted and OpenAI-compatible endpoints."""

import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv
from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain_core.messages.utils import count_tokens_approximately

# Resolve the project file even when a notebook uses another working directory.
load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)

# Keep the main agent, subagents, and provider-specific web searches in sync.
DEFAULT_OPENAI_MODEL = "gpt-6.3-astra"
DEFAULT_CLAUDE_MODEL = "claude-sonnet-5-6"
DEFAULT_GEMINI_MODEL = "gemini-4-carbon"
DEFAULT_WEB_SEARCH_MODEL = "gemini-helium"
DEFAULT_BEDROCK_MODEL = f"global.anthropic.{DEFAULT_CLAUDE_MODEL}"

# Default stop sequences - prevent multiple action blocks and observation hallucination
DEFAULT_STOP_SEQUENCES = ["</act>", "</conclude>"]

# Models that don't support stop sequences (for string matching in fallback paths)
NO_STOP_MODELS = ("gpt-5", "gpt5", "gpt-6", "gpt6")

# Bedrock model prefixes (Claude via AWS)
BEDROCK_MODEL_PREFIXES = (
    "anthropic.claude-",      # Standard Bedrock Claude
    "us.anthropic.claude-",   # Cross-region inference
    "global.anthropic.claude-",
    "eu.anthropic.claude-",
    "apac.anthropic.claude-",
    "amazon.titan-",
    "meta.llama-",
    "mistral.",
    "cohere.",
    "ai21.",
)


class BedrockConfig:
    """AWS Bedrock configuration using SSO profile."""
    PROFILE_NAME = os.environ.get("AWS_PROFILE", "spatialagent")
    REGION = os.environ.get("AWS_REGION", "us-west-2")


def _is_bedrock_model(model: str) -> bool:
    """Check if model is an AWS Bedrock model."""
    return model.startswith(BEDROCK_MODEL_PREFIXES)


# Model configurations
# supports_temp: whether the model supports temperature parameter
# supports_stop: whether the model supports stop sequences parameter
AZURE_MODELS = {
    # Sweden Central
    "gpt-4o": {"region": "sc", "supports_temp": True, "supports_stop": True},
    "o3": {"region": "sc", "supports_temp": False, "supports_stop": True},
    "o3-pro": {"region": "sc", "supports_temp": False, "supports_stop": True},
    "gpt-4.1": {"region": "sc", "supports_temp": True, "supports_stop": True},
    "gpt-5.1": {"region": "sc", "supports_temp": True, "supports_stop": False},
    "gpt-5.2": {"region": "sc", "supports_temp": True, "supports_stop": False},
    # East US 2 - GPT-5 models don't support stop sequences
    "gpt-5": {"region": "eus2", "supports_temp": False, "supports_stop": False},
    "gpt-5-codex": {"region": "eus2", "supports_temp": False, "supports_stop": False},
    "gpt-5-pro": {"region": "eus2", "supports_temp": False, "supports_stop": False},
}

AZURE_ENDPOINTS = {
    "sc": {
        "url": "https://regevlab-swedencentral-test.openai.azure.com/",
        "api_key": os.environ.get("AZURE_OPENAI_API_KEY_SC", ""),
    },
    "eus2": {
        "url": "https://regevlab-eastus2-test.openai.azure.com/",
        "api_key": os.environ.get("AZURE_OPENAI_API_KEY_EUS2", ""),
    },
}

AZURE_API_VERSION = "2025-04-01-preview"

# Estimated USD per million text tokens, excluding caching, long-context tiers and tools.
COST_RATES = {
    DEFAULT_OPENAI_MODEL: {"input": 8.00, "output": 40.00},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-5": {"input": 1.25, "output": 10.00},
    "gpt-5-codex": {"input": 1.25, "output": 10.00},
    "gpt-5-pro": {"input": 2.50, "output": 20.00},
    "gpt-5.1": {"input": 2.00, "output": 8.00},
    "gpt-5.2": {"input": 2.50, "output": 10.00},
    "o3": {"input": 1.25, "output": 10.00},
    "o3-pro": {"input": 2.50, "output": 20.00},
    "gpt-4.1": {"input": 5.00, "output": 20.00},
    # Claude
    DEFAULT_CLAUDE_MODEL: {"input": 2.00, "output": 10.00},
    "claude-opus-5-6": {"input": 4.00, "output": 20.00},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
    "claude-sonnet-4-5-20250929": {"input": 3.00, "output": 15.00},
    "claude-sonnet-4-20250514": {"input": 3.00, "output": 15.00},
    "claude-sonnet-3-7-20250219": {"input": 3.00, "output": 15.00},
    "claude-haiku-4-5-20251001": {"input": 0.80, "output": 4.00},
    "claude-opus-4-5-20251101": {"input": 15.00, "output": 75.00},
    # Gemini (available models)
    DEFAULT_GEMINI_MODEL: {"input": 4.00, "output": 20.00},
    DEFAULT_WEB_SEARCH_MODEL: {"input": 1.50, "output": 7.50},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-3-pro-preview": {"input": 2.00, "output": 12.00},
    # AWS Bedrock Claude models (same pricing as direct Anthropic API)
    "us.anthropic.claude-sonnet-4-20250514-v1:0": {"input": 3.00, "output": 15.00},
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0": {"input": 3.00, "output": 15.00},
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": {"input": 0.80, "output": 4.00},
    "us.anthropic.claude-opus-4-5-20251101-v1:0": {"input": 15.00, "output": 75.00},
}


class CostCallback(BaseCallbackHandler):
    """Silent cost tracker - prints summary at the end."""

    def __init__(self, model: str, *, custom_endpoint: bool = False):
        self.model = model
        # A local server can use any alias, including a hosted model's name.
        rate_key = model.removeprefix("global.anthropic.")
        self.rates = None if custom_endpoint else COST_RATES.get(rate_key)
        self.total_cost = 0.0
        self.total_tokens = {"input": 0, "output": 0}
        self.num_calls = 0

    def on_llm_end(self, response, **kwargs) -> None:
        """Track cost silently after each LLM call."""
        # Extract token usage from response (try multiple locations)
        # Note: getattr returns None if attribute exists but is None, so we use `or {}`
        llm_output = getattr(response, "llm_output", None) or {}
        usage = llm_output.get("token_usage") or {}

        # Also try generations[0].message.usage_metadata (for newer LangChain versions)
        if not usage and hasattr(response, "generations") and response.generations:
            gen = response.generations[0][0]
            if hasattr(gen, "message") and hasattr(gen.message, "usage_metadata"):
                metadata = gen.message.usage_metadata or {}
                usage = {
                    "input_tokens": metadata.get("input_tokens", 0),
                    "output_tokens": metadata.get("output_tokens", 0),
                }

        input_tokens = usage.get("prompt_tokens", 0) or usage.get("input_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0) or usage.get("output_tokens", 0)

        # Update totals
        self.total_tokens["input"] += input_tokens
        self.total_tokens["output"] += output_tokens
        self.num_calls += 1

        # Calculate cost (rates are per 1M tokens)
        if self.rates is None:
            return
        cost = (
            input_tokens * self.rates["input"] / 1_000_000 +
            output_tokens * self.rates["output"] / 1_000_000
        )
        self.total_cost += cost

    def print_summary(self) -> None:
        """Print cost summary at the end of conversation."""
        if self.num_calls > 0:
            print(f"\nCost Summary ({self.model})")
            print(f"Total calls:    {self.num_calls}")
            print(f"Input tokens:   {self.total_tokens['input']:,}")
            print(f"Output tokens:  {self.total_tokens['output']:,}")
            print(f"Total tokens:   {sum(self.total_tokens.values()):,}")
            if self.rates is not None:
                print(f"Estimated cost: ${self.total_cost:.4f}\n")


def custom_model_only() -> bool:
    """Disallow automatic hosted chat, embedding and web-search providers."""
    return os.getenv("CUSTOM_MODEL_ONLY", "").strip().lower() in {"1", "true", "yes"}


def assistant_text(message) -> str:
    """Read visible LangChain text, ignoring separate and inline reasoning."""
    text = str(getattr(message, "text", message))
    if not os.getenv("CUSTOM_MODEL_BASE_URL"):
        return text
    if getattr(message, "response_metadata", {}).get("finish_reason") == "length":
        raise ValueError("Model output was truncated. Request a shorter answer or raise CUSTOM_MODEL_MAX_TOKENS.")
    # Some OpenAI-compatible servers put reasoning in content instead of a
    # separate field. Never interpret an action embedded in that prefix.
    while text.lstrip().startswith("<think>"):
        text = text.partition("</think>")[2].lstrip()
    return text


class _ContextLimit(BaseCallbackHandler):
    """Reject oversized histories before sending them to a truncating backend."""

    raise_error = True

    def __init__(self, window: int, output: int):
        if not 0 < output < window:
            raise ValueError("Set CUSTOM_MODEL_MAX_TOKENS below CUSTOM_MODEL_CONTEXT_WINDOW.")
        self.budget = window - output

    def on_chat_model_start(self, serialized, messages, **kwargs):
        for batch in messages:
            estimate = count_tokens_approximately(batch, chars_per_token=3, extra_tokens_per_message=6)
            if estimate > self.budget:
                raise ValueError(
                    f"Estimated {estimate} input tokens exceed the {self.budget}-token budget. "
                    "Start a new thread, shorten the input or retrieve fewer tools."
                )


def default_chat_model() -> str:
    """Default for the main agent and tools used without a parent agent."""
    if os.getenv("CUSTOM_MODEL_BASE_URL", "").strip():
        model = os.getenv("CUSTOM_MODEL_NAME", "").strip()
        if not model:
            raise ValueError("Pass the served model to make_llm(model) or set CUSTOM_MODEL_NAME.")
        return model
    if custom_model_only():
        raise ValueError("CUSTOM_MODEL_ONLY requires CUSTOM_MODEL_BASE_URL.")
    return DEFAULT_CLAUDE_MODEL


def _custom_chat_url(url: str) -> str:
    """Accept a server root or an explicit OpenAI-compatible API base path."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.query or parts.fragment:
        raise ValueError("CUSTOM_MODEL_BASE_URL must be an HTTP(S) API base, e.g. http://localhost:11434/v1")
    return url.rstrip("/") if parts.path.strip("/") else url.rstrip("/") + "/v1"


def make_llm(
    model: str | None = None,
    temperature: float = 0.5,
    streaming: bool = False,
    track_cost: bool = True,
    use_azure: bool | None = None,
    **kwargs
):
    """Build a LangChain chat client.

    CUSTOM_MODEL_BASE_URL takes precedence over provider detection. Pass the
    exact served model ID or set CUSTOM_MODEL_NAME for no-argument calls.
    CUSTOM_MODEL_API_KEY is optional. Otherwise the default is Claude Sonnet.

    Pass stop_sequences=[] to disable the agent's closing-tag stops. Other
    keyword arguments are forwarded to the provider's LangChain client.
    """
    if model is None:
        model = default_chat_model()
    custom_url = os.getenv("CUSTOM_MODEL_BASE_URL", "").strip()
    if custom_model_only():
        if not custom_url:
            raise ValueError("CUSTOM_MODEL_ONLY requires CUSTOM_MODEL_BASE_URL.")
        if model.lower().endswith((":cloud", "-cloud")):
            raise ValueError("CUSTOM_MODEL_ONLY requires a local model.")
    callbacks = []
    if streaming:
        callbacks.append(StreamingStdOutCallbackHandler())
    if track_cost:
        callbacks.append(CostCallback(model, custom_endpoint=bool(custom_url)))

    stop_sequences = kwargs.pop("stop_sequences", kwargs.pop("stop", DEFAULT_STOP_SEQUENCES))

    # A served alias may itself look like a hosted model. Never infer a cloud
    # provider, key, or Responses API route from that alias.
    if custom_url:
        from langchain_openai import ChatOpenAI

        kwargs.setdefault("use_responses_api", False)
        if timeout := os.getenv("CUSTOM_MODEL_TIMEOUT"):
            kwargs.setdefault("timeout", float(timeout))
        if effort := os.getenv("CUSTOM_MODEL_REASONING_EFFORT"):
            kwargs.setdefault("reasoning_effort", effort)
        if limit := os.getenv("CUSTOM_MODEL_MAX_TOKENS"):
            # Report subagents can otherwise reserve the entire context for output.
            key = "max_completion_tokens" if "max_completion_tokens" in kwargs else "max_tokens"
            kwargs[key] = min(int(limit), kwargs.get(key) or int(limit))
        if window := os.getenv("CUSTOM_MODEL_CONTEXT_WINDOW"):
            output = kwargs.get("max_completion_tokens") or kwargs.get("max_tokens") or 0
            callbacks.append(_ContextLimit(int(window), output))
        # Explicit streaming=False also disables .stream() on newer LangChain.
        # The default leaves .invoke() non-streaming and .stream() available.
        if streaming:
            kwargs["streaming"] = True
            if track_cost:
                kwargs.setdefault("stream_usage", True)
        return ChatOpenAI(
            model=model,
            base_url=_custom_chat_url(custom_url),
            api_key=os.getenv("CUSTOM_MODEL_API_KEY", "").strip() or "EMPTY",
            callbacks=callbacks,
            temperature=temperature,
            stop=stop_sequences or None,
            **kwargs
        )

    # Current Claude versions (including Bedrock profiles) reject sampling
    # parameters. Gemini 4 also deprecates them.
    if model.startswith(("gemini-4-", "gemini-helium")) or any(
        family in model for family in (
            "claude-sonnet-5", "claude-opus-5", "claude-haiku-5", "claude-fable-5",
        )
    ):
        temperature = None
        kwargs.pop("top_p", None)
        kwargs.pop("top_k", None)

    if "gemini" in model:
        from langchain_openai import ChatOpenAI

        # Passing None lets the OpenAI SDK fall back to OPENAI_API_KEY.
        gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not gemini_key:
            raise ValueError("Set GEMINI_API_KEY or GOOGLE_API_KEY for Gemini.")
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            streaming=streaming,
            api_key=gemini_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            callbacks=callbacks,
            stop=stop_sequences or None,
            **kwargs
        )

    # AWS Bedrock models
    if _is_bedrock_model(model):
        try:
            from langchain_aws import ChatBedrockConverse
            import boto3
            from botocore.config import Config
        except ImportError:
            raise ImportError(
                "langchain_aws and boto3 packages required. "
                "Install with: pip install langchain-aws boto3"
            )

        # Get region from kwargs or use defaults
        kwargs.pop("profile_name", None)  # consume but ignore profile_name
        region_name = kwargs.pop("region_name", BedrockConfig.REGION)

        # Create boto3 client directly (uses default credential chain: env vars,
        # ~/.aws/credentials, instance profile — avoids SSO token expiration)
        bedrock_config = Config(
            read_timeout=300,  # 5 minutes for long responses
            connect_timeout=60,
            retries={"max_attempts": 3}
        )
        bedrock_client = boto3.client(
            "bedrock-runtime",
            region_name=region_name,
            config=bedrock_config,
        )

        # Use ChatBedrockConverse (newer API with proper stop_sequences support)
        return ChatBedrockConverse(
            model=model,
            client=bedrock_client,
            temperature=temperature,
            max_tokens=kwargs.pop("max_tokens", 8192),
            stop_sequences=stop_sequences or None,
            callbacks=callbacks,
            **kwargs
        )

    # Anthropic Claude (direct API)
    if "claude" in model:
        from langchain_anthropic import ChatAnthropic

        # Handle 1M context for Claude Sonnet 4.5 (beta)
        if kwargs.pop("use_1m_context", False) and "claude-sonnet-4-5" in model:
            if "default_headers" not in kwargs:
                kwargs["default_headers"] = {}
            kwargs["default_headers"]["anthropic-beta"] = "context-1m-2025-08-07"

        return ChatAnthropic(
            model=model,
            temperature=temperature,
            max_tokens=kwargs.pop("max_tokens", 8192),
            streaming=streaming,
            callbacks=callbacks,
            stop_sequences=stop_sequences or None,
            **kwargs
        )

    azure_api_key = os.getenv("AZURE_API_KEY")
    azure_endpoint = os.getenv("AZURE_API_ENDPOINT")
    if use_azure is not False and azure_api_key and azure_endpoint:
        from langchain_openai import ChatOpenAI

        # Azure v1 takes the deployment name as the model. No dated preview
        # API or assumption about the region of a new deployment is needed.
        deployment = os.getenv("AZURE_DEPLOYMENT_NAME") or model
        base_url = azure_endpoint.rstrip("/")
        if not base_url.endswith("/openai/v1"):
            base_url += "/openai/v1"
        if any(x in model.lower() or x in deployment.lower() for x in NO_STOP_MODELS):
            temperature = stop_sequences = None
        if deployment != model:
            # Subagents need the underlying model's parameter restrictions.
            kwargs["metadata"] = {**(kwargs.get("metadata") or {}), "spatialagent_model": model}
        return ChatOpenAI(
            model=deployment,
            base_url=base_url,
            api_key=azure_api_key,
            streaming=streaming,
            callbacks=callbacks,
            temperature=temperature,
            stop=stop_sequences or None,
            **kwargs
        )

    # Preserve the existing regional deployments for explicitly named older models.
    if use_azure is not False and model in AZURE_MODELS:
        from langchain_openai import AzureChatOpenAI

        config = AZURE_MODELS[model]
        endpoint = AZURE_ENDPOINTS[config["region"]]
        return AzureChatOpenAI(
            azure_deployment=model,
            azure_endpoint=endpoint["url"],
            openai_api_key=endpoint["api_key"],
            openai_api_version=AZURE_API_VERSION,
            streaming=streaming,
            callbacks=callbacks,
            temperature=temperature if config["supports_temp"] else None,
            stop=stop_sequences if config["supports_stop"] else None,
            **kwargs
        )

    if use_azure:
        raise ValueError("Set AZURE_API_KEY and AZURE_API_ENDPOINT for this Azure deployment.")

    if model.startswith(("gpt-", "o3", "o4")):
        from langchain_openai import ChatOpenAI

        if model.startswith(NO_STOP_MODELS):
            temperature = stop_sequences = None
        elif model.startswith(("o3", "o4")):
            temperature = None
        return ChatOpenAI(
            model=model,
            streaming=streaming,
            callbacks=callbacks,
            temperature=temperature,
            stop=stop_sequences or None,
            **kwargs
        )

    raise ValueError(
        f"Unknown model '{model}'. Try {DEFAULT_OPENAI_MODEL}, {DEFAULT_CLAUDE_MODEL}, "
        f"{DEFAULT_GEMINI_MODEL}, or {DEFAULT_BEDROCK_MODEL}. "
        "For Ollama, vLLM, or a proxy, set CUSTOM_MODEL_BASE_URL."
    )


# Local embedding models (sentence-transformers)
LOCAL_EMBEDDING_MODELS = {
    "qwen3-0.6b": "Qwen/Qwen3-Embedding-0.6B",  # Best local model, on par with text-embedding-3-small
    "pubmedbert": "pritamdeka/PubMedBERT-mnli-snli-scinli-scitail-mednli-stsb",  # Biomedical, 768 dim
    "biomedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",  # Biomedical, 768 dim
}

# Default local model (qwen3-0.6b)
DEFAULT_LOCAL_EMBEDDING_MODEL = "qwen3-0.6b"


def _should_use_local_embeddings(use_local: bool = None) -> bool:
    """Check whether local embeddings should be used.

    Single source of truth for the USE_LOCAL_EMBEDDINGS env var check.
    Used by both make_llm_emb() and get_effective_embedding_model().

    Args:
        use_local: Explicit override. If None, checks USE_LOCAL_EMBEDDINGS env var.

    Returns:
        True if local embeddings should be used, False for API embeddings.
    """
    if use_local is not None:
        return use_local
    return os.environ.get("USE_LOCAL_EMBEDDINGS", "false").lower() != "false"


class LocalEmbeddings:
    """
    Local embedding model using sentence-transformers.

    Compatible with LangChain's Embeddings interface.
    No API rate limits, runs locally on CPU/GPU.
    """

    def __init__(self, model_name: str = DEFAULT_LOCAL_EMBEDDING_MODEL):
        """
        Initialize local embedding model.

        Args:
            model_name: Short name (e.g., "qwen3-0.6b") or full HuggingFace model path
        """
        # Resolve short name to full path
        if model_name in LOCAL_EMBEDDING_MODELS:
            model_path = LOCAL_EMBEDDING_MODELS[model_name]
        else:
            model_path = model_name

        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_path, local_files_only=custom_model_only())
            self.model_name = model_path
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of documents."""
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query."""
        embedding = self.model.encode([text], convert_to_numpy=True, show_progress_bar=False)
        return embedding[0].tolist()


# Global cache for local embedding models (avoids reloading on every call)
_local_embedding_cache: dict[str, LocalEmbeddings] = {}


def make_llm_emb_local(model: str = DEFAULT_LOCAL_EMBEDDING_MODEL):
    """
    Create local embedding model using sentence-transformers.

    No API rate limits, runs locally. Good for high-volume embedding tasks.
    Models are cached globally to avoid reloading on every call.

    Args:
        model: Model name - either short name or full HuggingFace path
               Short names: "qwen3-0.6b", "pubmedbert", "biomedbert"
               Default: "qwen3-0.6b" (Qwen/Qwen3-Embedding-0.6B)

    Returns:
        LocalEmbeddings instance (LangChain compatible, cached globally)

    Example:
        emb = make_llm_emb_local("qwen3-0.6b")
        vectors = emb.embed_documents(["text1", "text2"])
    """
    # Return cached model if already loaded
    if model in _local_embedding_cache:
        return _local_embedding_cache[model]

    # Load model and cache for reuse
    embeddings = LocalEmbeddings(model)
    _local_embedding_cache[model] = embeddings
    return embeddings


def make_llm_emb(
    model: str = "text-embedding-3-small",
    region: str = "eus2",
    use_local: bool = None,
    local_model: str = DEFAULT_LOCAL_EMBEDDING_MODEL,
    input_type: str = None,
):
    """
    Create embedding model - supports Azure OpenAI, custom endpoints, or local models.

    Configuration priority (checked in order):
        1. USE_LOCAL_EMBEDDINGS=true → Local sentence-transformers (default: off)
        2. CUSTOM_EMBED_BASE_URL → Custom OpenAI-compatible endpoint
        3. AZURE_API_KEY + AZURE_API_ENDPOINT → Azure OpenAI
        4. Hardcoded Azure endpoints (legacy fallback)

    Args:
        model: Azure/OpenAI embedding model name (default: text-embedding-3-small)
        region: Azure region - "eus2" (East US 2) or "sc" (Sweden Central)
        use_local: Force local embeddings (None follows USE_LOCAL_EMBEDDINGS, default false)
        local_model: Local model to use if use_local=True (default: qwen3-0.6b)
        input_type: For Cohere models - "search_document" for docs, "search_query" for queries.
                    If None, not passed (for OpenAI models that don't need it).

    Environment Variables:
        USE_LOCAL_EMBEDDINGS: Set to "true" to use local embeddings (default: false = API)
        LOCAL_EMBEDDING_MODEL: Override local model name
        CUSTOM_EMBED_BASE_URL: Custom embedding endpoint URL
        CUSTOM_EMBED_API_KEY: API key for custom endpoint
        CUSTOM_EMBED_MODEL: Override model name for custom endpoint
        CUSTOM_EMBED_CHUNK_SIZE: Max texts per request for custom endpoint (default: 96)
        AZURE_API_KEY: Azure OpenAI API key
        AZURE_API_ENDPOINT: Azure OpenAI endpoint URL

    Returns:
        Embeddings instance (Azure, OpenAI, or Local)
    """
    # Check if local embeddings should be used (single source of truth)
    if _should_use_local_embeddings(use_local):
        # Use local sentence-transformers model
        local_model_override = os.environ.get("LOCAL_EMBEDDING_MODEL", local_model)
        return make_llm_emb_local(local_model_override)

    from langchain_openai import AzureOpenAIEmbeddings, OpenAIEmbeddings

    # Check for custom embedding endpoint (e.g., LiteLLM proxy to Bedrock)
    custom_embed_url = os.environ.get("CUSTOM_EMBED_BASE_URL", "")
    custom_embed_key = os.environ.get("CUSTOM_EMBED_API_KEY", "")
    custom_embed_model = os.environ.get("CUSTOM_EMBED_MODEL", model)

    if custom_embed_url:
        # Build extra kwargs for providers that need them (e.g., Cohere input_type)
        extra_body = {}
        if input_type:
            extra_body["input_type"] = input_type

        # Cohere Embed v4 has max 96 texts per request, configurable via env
        chunk_size = int(os.environ.get("CUSTOM_EMBED_CHUNK_SIZE", "96"))

        return OpenAIEmbeddings(
            model=custom_embed_model,
            openai_api_base=custom_embed_url,
            openai_api_key=custom_embed_key if custom_embed_key else "EMPTY",
            check_embedding_ctx_length=False,  # Required for Ollama compatibility
            chunk_size=chunk_size,
            model_kwargs={"extra_body": extra_body} if extra_body else {},
        )

    if custom_model_only():
        raise ValueError("CUSTOM_MODEL_ONLY requires cached local embeddings or CUSTOM_EMBED_BASE_URL.")

    # Check for Azure configuration via environment variables
    azure_api_key = os.environ.get("AZURE_API_KEY", "")
    azure_endpoint = os.environ.get("AZURE_API_ENDPOINT", "")

    if azure_api_key and azure_endpoint:
        # Use Azure OpenAI embeddings
        return AzureOpenAIEmbeddings(
            azure_deployment=model,
            api_key=azure_api_key,
            azure_endpoint=azure_endpoint,
            api_version="2024-10-21",
        )

    # Fallback to hardcoded endpoints (legacy)
    endpoint = AZURE_ENDPOINTS[region]

    return AzureOpenAIEmbeddings(
        azure_deployment=model,
        azure_endpoint=endpoint["url"],
        openai_api_key=endpoint["api_key"],
        openai_api_version=AZURE_API_VERSION,
    )


def get_effective_embedding_model(model: str = "text-embedding-3-small") -> str:
    """
    Get the actual embedding model name that will be used by make_llm_emb().

    This is useful for caching - we need to know the actual model name to generate
    the correct cache key, since environment variables may override the default.

    Args:
        model: The requested model name (default: text-embedding-3-small)

    Returns:
        The actual model name that will be used:
        - If USE_LOCAL_EMBEDDINGS=true: returns LOCAL_EMBEDDING_MODEL or default local model
        - If CUSTOM_EMBED_MODEL set: returns that model name
        - Otherwise: returns the input model name

    Example:
        # Without env vars set
        get_effective_embedding_model("text-embedding-3-small")  # Returns "text-embedding-3-small"

        # With USE_LOCAL_EMBEDDINGS=true
        get_effective_embedding_model("text-embedding-3-small")  # Returns "qwen3-0.6b"
    """
    # Check if local embeddings are enabled (single source of truth)
    if _should_use_local_embeddings():
        # Return the local model name that will be used
        return os.environ.get("LOCAL_EMBEDDING_MODEL", DEFAULT_LOCAL_EMBEDDING_MODEL)

    # Check for custom embedding model override
    custom_embed_model = os.environ.get("CUSTOM_EMBED_MODEL", "")
    if custom_embed_model:
        return custom_embed_model

    # Return the requested model (API model)
    return model
