"""Unified LLM-client construction for judging and data generation.

The original scripts contained four near-identical ``setup_client`` copies that
fell into two distinct auth profiles. They are consolidated here as two faithful
constructors so behavior is byte-for-byte unchanged:

  * :func:`build_aad_client` — Azure AD token auth (used by the causality
    judges, Exp~1/Exp~2). Reads ``AZURE_OPENAI_ENDPOINT`` /
    ``AZURE_OPENAI_API_VERSION`` / ``DEEPSEEK_ENDPOINT``. For DeepSeek it strips
    the ``/openai/v1`` suffix and still uses the token provider.
  * :func:`build_key_client` — Azure API-key auth (used by the coverage judge,
    the coverage ground-truth generator, and the causality dataset generator).
    Reads ``AZURE_ENDPOINT`` / ``AZURE_API_KEY`` / ``API_VERSION``. For DeepSeek
    it returns an OpenAI-compatible client pointed at ``<endpoint>openai/v1/``.

Env-var names differ between the two profiles exactly as in the original code;
they are preserved to avoid changing any deployment's runtime behavior.
"""

import os

from openai import AzureOpenAI, OpenAI


def build_aad_client(model: str) -> AzureOpenAI:
    """Azure AD (token) client, matching the Exp~1/Exp~2 judges."""
    from azure.identity import DefaultAzureCredential, get_bearer_token_provider

    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")
    credential = DefaultAzureCredential()
    token_provider = get_bearer_token_provider(
        credential, "https://cognitiveservices.azure.com/.default"
    )

    if "deepseek" in model.lower():
        endpoint = os.getenv("DEEPSEEK_ENDPOINT", "")
        # Strip /openai/v1/ suffix — AzureOpenAI appends its own path.
        for suffix in ("/openai/v1/", "/openai/v1"):
            if endpoint.endswith(suffix):
                endpoint = endpoint[: -len(suffix)]
                break
    else:
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "")

    if not endpoint:
        raise ValueError("Endpoint must be set in .env")

    return AzureOpenAI(
        azure_endpoint=endpoint,
        azure_ad_token_provider=token_provider,
        api_version=api_version,
    )


def build_key_client(model: str):
    """Azure API-key client, matching the coverage judge / GT / dataset gen.

    Returns an :class:`OpenAI` client for DeepSeek and an :class:`AzureOpenAI`
    client otherwise.
    """
    azure_endpoint = os.getenv("AZURE_ENDPOINT", "")
    azure_api_key = os.getenv("AZURE_API_KEY", "")
    api_version = os.getenv("API_VERSION", "2025-01-01-preview")
    if not azure_endpoint or not azure_api_key:
        raise ValueError("Azure endpoint and API key must be set in the environment.")

    if "deepseek" in model.lower():
        return OpenAI(base_url=azure_endpoint + "openai/v1/", api_key=azure_api_key)
    return AzureOpenAI(
        azure_endpoint=azure_endpoint, api_key=azure_api_key, api_version=api_version
    )
