"""
Error handling utilities for Google Gemini API calls.
"""


def handle_api_error(error: Exception) -> str:
    """
    Convert API exceptions to user-friendly error messages.

    Args:
        error: Exception raised during API call

    Returns:
        User-friendly error message string
    """
    error_str = str(error).lower()
    error_type = type(error).__name__

    # Authentication errors
    if "api key" in error_str or "authentication" in error_str or "401" in error_str:
        return (
            "Invalid or missing Gemini API key. "
            "Please check your API key at: https://aistudio.google.com/apikey"
        )

    # Rate limiting errors
    if (
            "quota" in error_str
            or "rate limit" in error_str
            or "429" in error_str
            or "resource exhausted" in error_str
    ):
        return (
            "Gemini API rate limit or quota exceeded. "
            "Please wait a few moments and try again, or check your quota at: "
            "https://aistudio.google.com/apikey"
        )

    # Content safety errors
    if (
            "blocked" in error_str
            or "safety" in error_str
            or "content filter" in error_str
    ):
        return (
            "Content blocked by Gemini safety filters. "
            "Try rephrasing your prompt to avoid potentially sensitive content."
        )

    # Network errors
    if (
            "network" in error_str
            or "connection" in error_str
            or "timeout" in error_str
            or "dns" in error_str
    ):
        return (
            "Network error connecting to Gemini API. "
            "Please check your internet connection and try again."
        )

    # Invalid request errors
    if "invalid" in error_str or "400" in error_str or "bad request" in error_str:
        return f"Invalid request to Gemini API: {error}"

    # Service unavailable
    if "503" in error_str or "unavailable" in error_str:
        return (
            "Gemini API service temporarily unavailable. " "Please try again in a moment."
        )

    # Model not found
    if "404" in error_str or "not found" in error_str:
        return f"Gemini model not found or not accessible: {error}"

    # Generic error with details
    return f"Gemini API error ({error_type}): {error}"


def validate_api_key(api_key: str | None) -> None:
    """
    Validate API key format.

    Args:
        api_key: API key to validate

    Raises:
        ValueError: If API key is invalid or missing
    """
    if not api_key:
        raise ValueError("API key cannot be empty")

    api_key = api_key.strip()

    if not api_key:
        raise ValueError("API key cannot be empty or whitespace only")

    # Basic format check (Gemini API keys typically start with specific patterns)
    if len(api_key) < 20:
        raise ValueError(
            "API key appears to be invalid (too short). "
            "Please check your API key at: https://aistudio.google.com/apikey"
        )
