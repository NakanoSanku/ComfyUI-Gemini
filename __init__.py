"""
ComfyUI-Gemini: Custom nodes for Google Gemini API.

This extension provides custom ComfyUI nodes for interacting with Google's
Gemini AI models using the google-genai Python SDK directly.

Nodes:
- GeminiTextGeneration: Generate text with multimodal inputs
- GeminiImageGeneration: Generate images (Nano Banana)
- GeminiImageGenerationPro: Generate high-quality images (Nano Banana Pro)

Installation:
1. Install dependencies: pip install -r requirements.txt
2. Set GEMINI_API_KEY environment variable or provide API key in node
3. Restart ComfyUI

Get your API key at: https://aistudio.google.com/apikey
"""
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io
from .nodes import (
    GeminiImageGenerationProNode,
    GeminiTextGenerationNode,
)


class GeminiExtension(ComfyExtension):
    """ComfyUI extension for Google Gemini API nodes."""

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        """Return list of node classes provided by this extension."""
        return [
            GeminiTextGenerationNode,
            GeminiImageGenerationProNode,
        ]


async def comfy_entrypoint() -> GeminiExtension:
    """
    ComfyUI calls this function to load the extension and its nodes.

    Returns:
        GeminiExtension instance with all registered nodes
    """
    return GeminiExtension()
