"""
Type conversion utilities between ComfyUI types and google-genai types.
"""
from io import BytesIO
from typing import TYPE_CHECKING

import torch
from PIL import Image
from google.genai import types

if TYPE_CHECKING:
    from comfy_api.latest import Input


def tensor_to_pil(image_tensor: torch.Tensor) -> Image.Image:
    """
    Convert a single ComfyUI image tensor to PIL Image.

    Args:
        image_tensor: Tensor of shape [H, W, C] with values in [0, 1]

    Returns:
        PIL Image in RGB mode
    """
    # Convert from [H, W, C] to [H, W, C] and scale to 0-255
    image_np = (image_tensor.cpu().numpy() * 255).astype("uint8")

    # Handle different channel counts
    if image_np.shape[2] == 4:  # RGBA
        return Image.fromarray(image_np, mode="RGBA")
    elif image_np.shape[2] == 3:  # RGB
        return Image.fromarray(image_np, mode="RGB")
    elif image_np.shape[2] == 1:  # Grayscale
        return Image.fromarray(image_np[:, :, 0], mode="L")
    else:
        raise ValueError(f"Unsupported channel count: {image_np.shape[2]}")


def pil_to_bytes(pil_image: Image.Image, format: str = "PNG") -> bytes:
    """
    Convert PIL Image to bytes.

    Args:
        pil_image: PIL Image
        format: Image format (PNG, JPEG, etc.)

    Returns:
        Image bytes
    """
    buffer = BytesIO()
    # Convert RGBA to RGB for JPEG
    if format.upper() == "JPEG" and pil_image.mode == "RGBA":
        pil_image = pil_image.convert("RGB")
    pil_image.save(buffer, format=format)
    return buffer.getvalue()


def image_tensor_to_parts(
        images: "Input.Image", max_images: int = 0
) -> list[types.Part]:
    """
    Convert ComfyUI Image tensor to list of google-genai Part objects.

    Args:
        images: ComfyUI Image tensor of shape [B, H, W, C] with values in [0, 1]
        max_images: Maximum number of images to convert (0 = all)

    Returns:
        List of Part objects with inline image data (PNG format)
    """
    if images is None:
        return []

    parts = []
    batch_size = images.shape[0]
    num_to_convert = batch_size if max_images == 0 else min(batch_size, max_images)

    for i in range(num_to_convert):
        # Get single image from batch
        single_image = images[i]  # [H, W, C]

        # Convert to PIL
        pil_image = tensor_to_pil(single_image)

        # Convert to bytes
        image_bytes = pil_to_bytes(pil_image, format="PNG")

        # Create Part
        part = types.Part.from_bytes(data=image_bytes, mime_type="image/png")
        parts.append(part)

    return parts


def audio_to_part(audio: "Input.Audio") -> types.Part:
    """
    Convert ComfyUI Audio to google-genai Part.

    Args:
        audio: ComfyUI Audio dict with 'waveform' tensor and 'sample_rate'

    Returns:
        Part object with inline audio data (MP3 format)
    """
    import torchaudio

    # Get waveform and sample rate
    waveform = audio["waveform"]  # [B, C, T]
    sample_rate = audio["sample_rate"]

    # Take first batch item if batched
    if waveform.shape[0] > 1:
        waveform = waveform[0:1]

    # Save to bytes buffer as MP3
    buffer = BytesIO()
    torchaudio.save(buffer, waveform, sample_rate, format="mp3")
    audio_bytes = buffer.getvalue()

    return types.Part.from_bytes(data=audio_bytes, mime_type="audio/mp3")


def video_to_part(video: "Input.Video") -> types.Part:
    """
    Convert ComfyUI Video to google-genai Part.

    Args:
        video: ComfyUI Video object

    Returns:
        Part object with inline video data (MP4 format)
    """
    # Import video conversion utilities
    from comfy_api_nodes.util.conversions import video_to_base64_string
    from comfy_api.latest import Types
    import base64

    # Convert video to base64 MP4
    base64_str = video_to_base64_string(
        video, container_format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264
    )

    # Decode base64 to bytes
    video_bytes = base64.b64decode(base64_str)

    return types.Part.from_bytes(data=video_bytes, mime_type="video/mp4")


def create_content_parts(
        prompt: str,
        images: "Input.Image | None" = None,
        audio: "Input.Audio | None" = None,
        video: "Input.Video | None" = None,
) -> list[types.Part]:
    """
    Create a list of google-genai Parts from multimodal inputs.

    Parts are ordered as: text prompt first, then images, audio, video.

    Args:
        prompt: Text prompt
        images: Optional image tensor
        audio: Optional audio dict
        video: Optional video object

    Returns:
        List of Part objects
    """
    parts = []

    # Add text prompt first
    if prompt:
        parts.append(types.Part.from_text(text=prompt))

    # Add images
    if images is not None:
        parts.extend(image_tensor_to_parts(images))

    # Add audio
    if audio is not None:
        parts.append(audio_to_part(audio))

    # Add video
    if video is not None:
        parts.append(video_to_part(video))

    return parts
