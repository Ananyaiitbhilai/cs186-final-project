"""OpenRouter API client with exponential-backoff retry."""
import os
import time
from openai import OpenAI, RateLimitError, APIError
from config import OPENROUTER_BASE_URL

_client: OpenAI = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENROUTER_API_KEY not set. Check your .env file.")
        _client = OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=api_key,
            default_headers={
                "HTTP-Referer": "https://github.com/cs186-moral-dumbfounding",
                "X-Title": "LLM Moral Dumbfounding Study",
            },
        )
    return _client


def chat_complete(
    model: str,
    messages: list,
    temperature: float = 0.0,
    max_tokens: int = 500,
    max_retries: int = 5,
    base_delay: float = 2.0,
) -> str:
    """
    Call OpenRouter chat completion with exponential backoff.
    Returns the assistant message content string.
    """
    client = get_client()
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content.strip()
        except RateLimitError:
            if attempt == max_retries - 1:
                raise
            time.sleep(base_delay * (2 ** attempt))
        except APIError:
            if attempt == max_retries - 1:
                raise
            time.sleep(base_delay)
    raise RuntimeError(f"chat_complete failed after {max_retries} attempts")
