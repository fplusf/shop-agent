"""Model providers and failover.

One env var picks the chain:  MODEL_CHAIN=deepseek,groq   (or bedrock,vertex,deepseek ...)
The first model answers; if it errors (429, timeout, outage) the next one takes the same request.

deepseek, groq   OpenAI-compatible APIs, what this repo runs on day to day.
bedrock          Amazon Bedrock Converse API (Claude, Llama, Nova ...) with your AWS credentials.
vertex           Google Vertex AI (Gemini) with your gcloud application-default credentials.
"""

import os
from collections.abc import Callable, Sequence
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool


def _key(name: str) -> str | None:
    """API key from NAME or from a file at NAME_FILE (keeps keys out of shell history)."""
    if v := os.getenv(name):
        return v
    if f := os.getenv(f"{name}_FILE"):
        return Path(f).expanduser().read_text().strip()
    return None


def deepseek() -> BaseChatModel:
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"), api_key=_key("DEEPSEEK_API_KEY"),
                      base_url="https://api.deepseek.com", temperature=0.2, timeout=30, max_retries=1)


def groq() -> BaseChatModel:
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"), api_key=_key("GROQ_API_KEY"),
                      base_url="https://api.groq.com/openai/v1", temperature=0.2, timeout=30, max_retries=1)


def bedrock() -> BaseChatModel:
    from langchain_aws import ChatBedrockConverse
    # Model id is an inference profile from the Bedrock console, e.g. "eu.anthropic.claude-...".
    return ChatBedrockConverse(model=os.environ["BEDROCK_MODEL_ID"],
                               region_name=os.getenv("AWS_REGION", "eu-central-1"), temperature=0.2)


def vertex() -> BaseChatModel:
    from langchain_google_vertexai import ChatVertexAI
    return ChatVertexAI(model=os.getenv("VERTEX_MODEL", "gemini-2.5-flash"), project=os.environ["GOOGLE_CLOUD_PROJECT"],
                        location=os.getenv("VERTEX_LOCATION", "europe-west1"), temperature=0.2)


PROVIDERS: dict[str, Callable[[], BaseChatModel]] = {
    "deepseek": deepseek, "groq": groq, "bedrock": bedrock, "vertex": vertex,
}


def chain_models(spec: str | None = None) -> list[BaseChatModel]:
    names = [n.strip() for n in (spec or os.getenv("MODEL_CHAIN", "deepseek,groq")).split(",") if n.strip()]
    unknown = [n for n in names if n not in PROVIDERS]
    if unknown:
        raise ValueError(f"unknown providers {unknown}, choose from {list(PROVIDERS)}")
    return [PROVIDERS[n]() for n in names]


def with_failover(models: Sequence[BaseChatModel], tools: Sequence[BaseTool] = (),
                  schema: type | None = None) -> Runnable:
    """Bind tools (or a structured-output schema) to EVERY model, then chain them as fallbacks.

    Binding before chaining matters: a RunnableWithFallbacks has no bind_tools of its own, and each
    provider formats tool schemas differently (OpenAI functions, Bedrock toolSpec, Gemini declarations).
    """
    def prep(m: BaseChatModel) -> Runnable:
        if schema is not None:
            return m.with_structured_output(schema)
        return m.bind_tools(tools) if tools else m

    first, *rest = [prep(m) for m in models]
    return first.with_fallbacks(rest) if rest else first
