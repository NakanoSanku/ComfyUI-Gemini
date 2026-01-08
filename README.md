# ComfyUI-Gemini

Custom ComfyUI nodes for Google Gemini AI using the `google-genai` Python SDK.

## Features

Three custom nodes for Gemini API:

1. **Gemini Text Generation** - Generate text with multimodal inputs (text, images, audio, video)
2. **Gemini Image Generation (Nano Banana)** - Fast image generation with gemini-2.5-flash-image
3. **Gemini Image Generation Pro (Nano Banana Pro)** - High-quality image generation up to 4K with
   gemini-3-pro-image-preview

## Installation

1. Install the `google-genai` package:
   ```bash
   pip install -r requirements.txt
   ```

2. Get your Gemini API key from: https://aistudio.google.com/apikey

3. Set your API key (choose one method):
    - **Option 1**: Set environment variable:
      ```bash
      export GEMINI_API_KEY="your-api-key-here"
      ```
    - **Option 2**: Provide API key directly in the node's `api_key` input field

4. Restart ComfyUI

## Nodes

### Gemini Text Generation (Direct SDK)

Generate text responses using Gemini models with optional multimodal context.

**Category**: `gemini/text`

**Inputs**:

- `prompt` (String): Main text prompt
- `model` (Combo): gemini-2.5-flash, gemini-2.5-pro, or gemini-3.0-pro
- `api_key` (String, optional): API key (uses env var if empty)
- `system_instruction` (String, optional): System prompt
- `images` (Image, optional): Reference images for context
- `audio` (Audio, optional): Audio input for context
- `video` (Video, optional): Video input for context
- `temperature` (Float): 0.0-2.0, controls randomness
- `max_output_tokens` (Int): Maximum tokens to generate
- `media_resolution` (Combo, optional): AUTO, LOW, MEDIUM, HIGH - Resolution for processing input media
- `thinking_mode` (Combo, optional): UNSPECIFIED, DISABLED, ENABLED - Enable extended thinking for reasoning tasks

**Outputs**:

- Generated text response

### Gemini Image Generation (Nano Banana)

Fast image generation using Gemini's flash image model.

**Category**: `gemini/image`

**Inputs**:

- `prompt` (String): Image description
- `model` (Combo): gemini-2.5-flash-image
- `api_key` (String, optional): API key
- `system_instruction` (String, optional): System prompt
- `reference_images` (Image, optional): Reference images
- `aspect_ratio` (Combo): auto, 1:1, 16:9, 9:16, 4:3, 3:4
- `response_modality` (Combo): IMAGE or IMAGE+TEXT
- `temperature` (Float): Controls creativity

**Outputs**:

- Generated image
- Optional text response (if IMAGE+TEXT mode)

### Gemini Image Generation Pro (Nano Banana Pro)

High-quality image generation with resolution up to 4K and support for up to 14 reference images.

**Category**: `gemini/image`

**Inputs**:

- `prompt` (String): Detailed image description
- `model` (Combo): gemini-3-pro-image-preview
- `api_key` (String, optional): API key
- `system_instruction` (String, optional): System prompt
- `reference_images` (Image, optional): Up to 14 reference images
- `aspect_ratio` (Combo): auto, 1:1, 16:9, 9:16, 4:3, 3:4, 21:9
- `resolution` (Combo): 1K, 2K, or 4K
- `response_modality` (Combo): IMAGE or IMAGE+TEXT
- `temperature` (Float): Controls creativity

**Outputs**:

- High-resolution generated image
- Optional text response (if IMAGE+TEXT mode)

## Architecture

```
ComfyUI-Gemini/
├── __init__.py                 # Extension entry point
├── nodes.py                    # Node class definitions
├── helpers/
│   ├── client_manager.py      # API client creation
│   ├── type_converters.py     # ComfyUI ↔ google-genai type conversion
│   ├── response_parsers.py    # Extract data from API responses
│   └── error_handlers.py      # User-friendly error messages
├── requirements.txt           # google-genai dependency
└── google-genai.md           # SDK documentation
```

## Implementation Details

- **Direct SDK**: Uses `google-genai` SDK directly (not via proxy)
- **Async Execution**: Non-blocking API calls with `async def execute`
- **Thread-Safe**: Creates new client per request
- **Error Handling**: Converts all API errors to user-friendly messages
- **Multimodal Support**: Handles images, audio, video inputs
- **Type Safety**: Full type hints throughout

## Usage Examples

### Text Generation with Image Context

1. Add "Gemini Text Generation" node
2. Connect an image to the `images` input
3. Enter prompt: "Describe this image in detail"
4. Run the workflow

### Image Generation

1. Add "Gemini Image Generation (Nano Banana)" node
2. Enter prompt: "A futuristic city at sunset"
3. Set aspect ratio: "16:9"
4. Run the workflow

### High-Quality Image Generation

1. Add "Gemini Image Generation Pro" node
2. Enter detailed prompt
3. Set resolution: "4K"
4. Optionally add reference images
5. Run the workflow

## Troubleshooting

**"No Gemini API key found" error**:

- Set `GEMINI_API_KEY` environment variable, or
- Provide API key in the node's `api_key` input field

**"Rate limit exceeded" error**:

- Wait a few moments and try again
- Check your quota at: https://aistudio.google.com/apikey

**"Content blocked" error**:

- Rephrase your prompt to avoid potentially sensitive content

## License

This extension uses the Google Generative AI SDK. See `google-genai.md` for SDK documentation.

## Credits

Reference implementation patterns from `comfy_api_nodes/nodes_gemini.py`.
