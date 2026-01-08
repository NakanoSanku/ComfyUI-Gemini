"""
Response parsing utilities for extracting data from google-genai responses.
"""
import base64
from io import BytesIO
from typing import TYPE_CHECKING

import torch
from PIL import Image
from google.genai import types

if TYPE_CHECKING:
    from comfy_api.latest import Input


def pil_to_tensor(pil_image: Image.Image) -> torch.Tensor:
    """
    Convert PIL Image to ComfyUI tensor format.

    Args:
        pil_image: PIL Image

    Returns:
        Tensor of shape [1, H, W, C] with values in [0, 1]
    """
    import numpy as np

    # Validate input
    if pil_image is None:
        raise ValueError("pil_image cannot be None")

    if not isinstance(pil_image, Image.Image):
        raise TypeError(f"Expected PIL Image, got {type(pil_image)}")

    # Ensure the image has a mode attribute and convert to RGB (ComfyUI uses RGB format)
    if not hasattr(pil_image, 'mode'):
        raise AttributeError(f"PIL Image object missing 'mode' attribute. Object type: {type(pil_image)}")

    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    # Convert to numpy array and normalize to [0, 1]
    image_np = np.array(pil_image).astype(np.float32) / 255.0

    # Convert to torch tensor
    image_tensor = torch.from_numpy(image_np)

    # Add batch dimension [H, W, C] -> [1, H, W, C]
    if len(image_tensor.shape) == 3:
        image_tensor = image_tensor.unsqueeze(0)

    return image_tensor


def extract_text(response: types.GenerateContentResponse) -> str:
    """
    Extract all text from response candidates.

    Args:
        response: Google Gemini API response

    Returns:
        Concatenated text from all text parts, or empty string if none
    """
    if not response.candidates:
        # Check if blocked by safety filters
        if response.prompt_feedback and response.prompt_feedback.block_reason:
            feedback = response.prompt_feedback
            return f"[Content blocked: {feedback.block_reason}]"
        return ""

    # Get first candidate
    candidate = response.candidates[0]

    if not candidate.content or not candidate.content.parts:
        return ""

    # Extract all text parts
    text_parts = []
    for part in candidate.content.parts:
        if hasattr(part, "text") and part.text:
            text_parts.append(part.text)

    return "\n".join(text_parts)


def extract_images(response: types.GenerateContentResponse) -> "Input.Image":
    """
    Extract images from response and convert to ComfyUI Image tensor.

    Args:
        response: Google Gemini API response

    Returns:
        Tensor of shape [B, H, W, C] with values in [0, 1]
        Returns placeholder tensor if no images found
    """
    if not response.candidates:
        # Return placeholder
        return torch.zeros((1, 1024, 1024, 4))

    # Get first candidate
    candidate = response.candidates[0]

    if not candidate.content or not candidate.content.parts:
        return torch.zeros((1, 1024, 1024, 4))

    # Extract all image parts
    image_tensors = []
    for part in candidate.content.parts:
        if hasattr(part, "inline_data") and part.inline_data:
            # Check if it's an image
            if part.inline_data.mime_type and "image" in part.inline_data.mime_type:
                try:
                    pil_image = None

                    # The google-genai SDK may provide data as bytes or base64 string
                    # Try using the part's as_image() method if available
                    if hasattr(part, "as_image"):
                        pil_image = part.as_image()

                    # If as_image() failed or doesn't exist, use fallback
                    if pil_image is None or not isinstance(pil_image, Image.Image):
                        # Fallback: handle data as bytes or base64
                        data = part.inline_data.data
                        if isinstance(data, str):
                            # It's a base64 string, decode it
                            image_bytes = base64.b64decode(data)
                        else:
                            # It's already bytes
                            image_bytes = data

                        # Convert to PIL
                        pil_image = Image.open(BytesIO(image_bytes))

                    # Validate that we have a proper PIL Image
                    if pil_image is not None and isinstance(pil_image, Image.Image):
                        # Convert to tensor
                        tensor = pil_to_tensor(pil_image)
                        image_tensors.append(tensor)
                    else:
                        print(f"Warning: Failed to get valid PIL Image from response part. Got type: {type(pil_image)}")

                except Exception as e:
                    # Log the error but continue processing other images
                    print(f"Warning: Failed to extract image from response part: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

    if not image_tensors:
        # Return placeholder
        return torch.zeros((1, 1024, 1024, 4))

    # If we have multiple images, return only the largest one
    if len(image_tensors) > 1:
        # Find the image with the largest total pixel count
        largest_tensor = max(image_tensors, key=lambda t: t.shape[1] * t.shape[2])
        return largest_tensor

    # Return single image
    return image_tensors[0]


def extract_image_and_text(
        response: types.GenerateContentResponse,
) -> tuple["Input.Image", str]:
    """
    Extract both images and text from response.

    Args:
        response: Google Gemini API response

    Returns:
        Tuple of (image_tensor, text_string)
    """
    images = extract_images(response)
    text = extract_text(response)
    return images, text
