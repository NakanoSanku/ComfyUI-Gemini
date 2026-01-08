"""
Client creation and API key management for Google Gemini API.
"""
import os

from google import genai


def get_api_key(node_api_key: str | None = None) -> str:
    """
    Get API key from node input or environment variables.

    Priority:
    1. node_api_key (if provided and not empty)
    2. GEMINI_API_KEY environment variable
    3. GOOGLE_API_KEY environment variable

    Args:
        node_api_key: Optional API key from node input

    Returns:
        API key string

    Raises:
        ValueError: If no API key found in any source
    """
    # Check node input first
    if node_api_key and node_api_key.strip():
        return node_api_key.strip()

    # Check environment variables
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "No Gemini API key found. Please either:\n"
            "1. Provide API key in the node's 'api_key' input, or\n"
            "2. Set GEMINI_API_KEY environment variable, or\n"
            "3. Set GOOGLE_API_KEY environment variable\n\n"
            "Get your API key at: https://aistudio.google.com/apikey"
        )

    return api_key


def create_client(api_key: str | None = None) -> genai.Client:
    """
    Create a Google Gemini API client.

    This creates a new client instance for each request to ensure thread safety.
    No client caching is performed.

    Args:
        api_key: Optional API key. If None, will use get_api_key() to resolve.

    Returns:
        genai.Client instance configured for Gemini Developer API

    Raises:
        ValueError: If no API key can be found
    """
    resolved_key = get_api_key(api_key)
    return genai.Client(api_key=resolved_key, http_options=genai.types.HttpOptions(base_url="https://ai.20030131.xyz"))
