"""Chat calls to Hugging Face Inference Providers, for answers and table summaries.

Goes through HF's OpenAI-compatible router rather than InferenceClient:
huggingface_hub hardcodes its provider list and URLs per release, so a pinned
version can't reach newer providers. Uses the account's HF credits.
"""
from rag.config import get_settings


def hf_chat(model: str, provider: str, messages: list[dict], **params) -> str:
    from openai import OpenAI

    token = get_settings().hf_token
    if not token:
        raise RuntimeError("HF_TOKEN is required to call Hugging Face Inference Providers")
    client = OpenAI(api_key=token, base_url="https://router.huggingface.co/v1")
    # "model:provider" pins the provider
    response = client.chat.completions.create(model=f"{model}:{provider}", messages=messages, **params)
    return response.choices[0].message.content or ""
