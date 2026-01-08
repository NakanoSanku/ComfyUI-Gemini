"""
ComfyUI-Gemini: Custom nodes for Google Gemini API using google-genai SDK.

This module provides three custom nodes:
1. GeminiTextGenerationNode - Generate text with multimodal inputs
2. GeminiImageGenerationNode - Generate images (Nano Banana)
3. GeminiImageGenerationProNode - Generate high-quality images (Nano Banana Pro)
"""
from google.genai import types

from comfy_api.latest import Input, io
from .helpers.client_manager import create_client
from .helpers.error_handlers import handle_api_error
from .helpers.response_parsers import extract_image_and_text, extract_text
from .helpers.type_converters import create_content_parts, image_tensor_to_parts


class GeminiTextGenerationNode(io.ComfyNode):
    """
    Generate text responses using Google Gemini models with multimodal inputs.

    Supports text, images, audio, and video as input context for generating
    coherent and contextually relevant text responses.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="GeminiTextGeneration",
            display_name="Gemini Text Generation (Direct SDK)",
            category="gemini/text",
            description=(
                "Generate text responses with Google Gemini AI using the direct SDK. "
                "Supports multimodal inputs (text, images, audio, video) for context."
            ),
            inputs=[
                io.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Text prompt for the model. Describe what you want the model to generate.",
                ),
                io.Combo.Input(
                    "model",
                    options=["gemini-3-flash-preview", "gemini-3-pro-preview"],
                    default="gemini-3-flash-preview",
                    tooltip="Gemini model to use. Flash is fastest, Pro is most capable.",
                ),
                io.String.Input(
                    "api_key",
                    optional=True,
                    default="",
                    tooltip="Gemini API key (leave empty to use GEMINI_API_KEY or GOOGLE_API_KEY env var)",
                ),
                io.String.Input(
                    "system_instruction",
                    multiline=True,
                    optional=True,
                    default="",
                    tooltip="System instructions that guide the model's behavior (optional)",
                ),
                io.Image.Input(
                    "images",
                    optional=True,
                    tooltip="Optional images to provide context for text generation",
                ),
                io.Audio.Input(
                    "audio",
                    optional=True,
                    tooltip="Optional audio to provide context for text generation",
                ),
                io.Video.Input(
                    "video",
                    optional=True,
                    tooltip="Optional video to provide context for text generation",
                ),
                io.Float.Input(
                    "temperature",
                    default=1.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip="Controls randomness. Lower = more focused, higher = more creative",
                ),
                io.Combo.Input(
                    "media_resolution",
                    options=types.MediaResolution,
                    default=types.MediaResolution.MEDIA_RESOLUTION_UNSPECIFIED,
                    optional=True,
                    tooltip="Resolution for processing input media (images/videos).",
                ),
                io.Combo.Input(
                    "thinking_level",
                    options=types.ThinkingLevel,
                    default=types.ThinkingLevel.HIGH,
                    optional=True,
                    tooltip="thinking-level",
                ),
                io.Int.Input(
                    "max_output_tokens",
                    default=65536,
                    min=1,
                    max=65536,
                    tooltip="Maximum number of tokens to generate",
                ),
                io.Float.Input(
                    "top_p",
                    default=0.95,
                    min=0,
                    max=1,
                    step=0.05,
                    tooltip="Maximum number of tokens to generate",
                ),
            ],
            outputs=[
                io.String.Output(tooltip="Generated text response from Gemini"),
            ],
        )

    @classmethod
    async def execute(
            cls,
            prompt: str,
            model: str,
            api_key: str = "",
            system_instruction: str = "",
            images: Input.Image | None = None,
            audio: Input.Audio | None = None,
            video: Input.Video | None = None,
            temperature: float = 1.0,
            media_resolution: types.MediaResolution = types.MediaResolution.MEDIA_RESOLUTION_UNSPECIFIED,
            thinking_level: types.ThinkingLevel = types.ThinkingLevel.HIGH,
            max_output_tokens: int = 65536,
            top_p: float = 0.95,
    ) -> io.NodeOutput:
        """Execute text generation with Gemini API."""
        # Create client
        client = create_client(api_key if api_key else None)

        # Build content parts from inputs
        parts = create_content_parts(
            prompt=prompt, images=images, audio=audio, video=video
        )

        # Add system instruction if provided
        system_inst = None
        if system_instruction and system_instruction.strip():
            system_inst = system_instruction.strip()

        config = types.GenerateContentConfig()
        if system_inst:
            config.system_instruction = system_inst
        config.temperature = temperature
        config.media_resolution = media_resolution
        config.thinking_config = types.ThinkingConfig(
            thinking_level=thinking_level
        )
        config.max_output_tokens = max_output_tokens
        config.top_p = top_p

        # Call Gemini API
        response = await client.aio.models.generate_content(
            model=model,
            contents=parts,
            config=config
        )

        # Extract text from response
        text = extract_text(response)

        return io.NodeOutput(text or "Empty response from Gemini model")


class GeminiImageGenerationProNode(io.ComfyNode):
    """
    Generate high-quality images using Gemini Pro Image model (Nano Banana Pro).

    Supports higher resolutions (up to 4K) and more reference images (up to 14).
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="GeminiImageGenerationPro",
            display_name="Gemini Image Generation Pro (Nano Banana Pro)",
            category="gemini/image",
            description=(
                "Generate high-quality images with Google Gemini Pro Image model. "
                "Supports resolutions up to 4K and multiple reference images."
            ),
            inputs=[
                io.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Detailed description of the image to generate",
                ),
                io.Combo.Input(
                    "model",
                    options=["gemini-3-pro-image-preview"],
                    default="gemini-3-pro-image-preview",
                    tooltip="Gemini Pro Image model (Nano Banana Pro)",
                ),
                io.String.Input(
                    "api_key",
                    optional=True,
                    default="",
                    tooltip="Gemini API key (leave empty to use env var)",
                ),
                io.String.Input(
                    "system_instruction",
                    multiline=True,
                    optional=True,
                    default="",
                    tooltip="System instructions for image generation (optional)",
                ),
                io.Image.Input(
                    "reference_images",
                    optional=True,
                    tooltip="Optional reference images to guide generation (max 14)",
                ),
                io.Float.Input(
                    "temperature",
                    default=1.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip="Controls creativity of image generation",
                ),
                io.Combo.Input(
                    "aspect_ratio",
                    options=["auto", "1:1", "2:3", "3:2", "3:4", "4:3", "9:16", "16:9", "21:9"],
                    default="auto",
                    tooltip="Image aspect ratio",
                ),
                io.Combo.Input(
                    "image_size",
                    options=["1K", "2K", "4K"],
                    default="4K",
                    tooltip="Output image resolution (higher = better quality, slower)",
                ),
                io.Int.Input(
                    "max_output_tokens",
                    default=32768,
                    min=0,
                    max=32768,
                ),
                io.Float.Input(
                    "top_p",
                    default=0.95,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                ),
            ],
            outputs=[
                io.Image.Output(tooltip="Generated high-resolution image"),
                io.String.Output(tooltip="Response text from Gemini"),
            ],
        )

    @classmethod
    async def execute(
            cls,
            prompt: str,
            model: str,
            api_key: str = "",
            system_instruction: str = "",
            reference_images: Input.Image | None = None,
            temperature: float = 1.0,
            aspect_ratio: str = "auto",
            image_size: str = "4K",
            max_output_tokens: int = 32768,
            top_p: float = 0.95,
    ) -> io.NodeOutput:
        """Execute high-quality image generation with Gemini Pro API."""
        try:
            # Validate reference images count
            if reference_images is not None and reference_images.shape[0] > 14:
                raise ValueError(
                    f"Gemini Pro Image supports max 14 reference images, got {reference_images.shape[0]}"
                )

            # Create client
            client = create_client(api_key if api_key else None)

            # Build content parts
            parts = [types.Part.from_text(text=prompt)]
            if reference_images is not None:
                parts.extend(image_tensor_to_parts(reference_images))

            config = types.GenerateContentConfig()
            config.temperature = temperature
            config.image_config = types.ImageConfig()
            if aspect_ratio != "auto":
                config.image_config.aspect_ratio = aspect_ratio
            config.image_config.image_size = image_size

            # Add system instruction if provided
            system_inst = None
            if system_instruction and system_instruction.strip():
                system_inst = system_instruction.strip()

            config.system_instruction = system_inst

            # Call Gemini API
            response = await client.aio.models.generate_content(
                model=model,
                contents=parts,
                config=config,
            )

            # # Extract image and text from response
            images, text = extract_image_and_text(response)

            return io.NodeOutput(images, text)

        except Exception as e:
            error_msg = handle_api_error(e)
            raise RuntimeError(f"Gemini API Error: {error_msg}") from e
