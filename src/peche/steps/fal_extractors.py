"""
Default extractors for various fal.ai models.
"""

from collections.abc import Callable
from typing import Any


def extract_standard_image(result: dict[str, Any]) -> str:
    """Standard image extractor for most image models."""
    return result["images"][0]["url"]


def extract_standard_video(result: dict[str, Any]) -> str:
    """Standard video extractor for most video models."""
    return result["video"]["url"]


def extract_kling_video(result: dict[str, Any]) -> str:
    """Extractor for Kling video models."""
    return result["videos"][0]["url"]


def extract_moonvalley_video(result: dict[str, Any]) -> str:
    """Extractor for Moonvalley video models."""
    return result["output"]["url"]


def extract_wan_effects(result: dict[str, Any]) -> str:
    """Extractor for Wan Effects models."""
    return result["video"]["url"]


def extract_qwen_image(result: dict[str, Any]) -> str:
    """Extractor for Qwen image models."""
    # Try different formats
    if "image" in result:
        if isinstance(result["image"], dict) and "url" in result["image"]:
            return result["image"]["url"]
        if isinstance(result["image"], str):
            return result["image"]
    # Fallback to standard format
    return result["images"][0]["url"]


def extract_flux_pro(result: dict[str, Any]) -> str:
    """Extractor for Flux Pro models."""
    return result["images"][0]["url"]


def extract_nano_banana(result: dict[str, Any]) -> str:
    """Extractor for Nano Banana models."""
    return result["images"][0]["url"]


def extract_csm_1b(result: dict[str, Any]) -> str:
    """Extractor for CSM-1B models."""
    return result["images"][0]["url"]


def extract_uso(result: dict[str, Any]) -> str:
    """Extractor for USO models."""
    return result["images"][0]["url"]


def extract_lyria2(result: dict[str, Any]) -> str:
    """Extractor for Lyria2 models."""
    return result["audio"]["url"]


def extract_elevenlabs_tts(result: dict[str, Any]) -> str:
    """Extractor for ElevenLabs TTS models."""
    return result["audio_url"]["url"]


def extract_sonauto_music(result: dict[str, Any]) -> str:
    """Extractor for Sonauto music models."""
    return result["audio_file"]["url"]


def extract_playai_tts(result: dict[str, Any]) -> str:
    """Extractor for PlayAI TTS models."""
    return result["audio_url"]["url"]


def extract_veo3(result: dict[str, Any]) -> str:
    """Extractor for Veo3 models."""
    return result["video"]["url"]


def extract_minimax_video(result: dict[str, Any]) -> str:
    """Extractor for Minimax video models."""
    return result["video"]["url"]


def extract_bytedance_seedance(result: dict[str, Any]) -> str:
    """Extractor for ByteDance Seedance models."""
    return result["video"]["url"]


def extract_dia_tts(result: dict[str, Any]) -> str:
    """Extractor for DIA TTS models."""
    return result["audio_url"]["url"]


def extract_vibevoice(result: dict[str, Any]) -> str:
    """Extractor for VibeVoice models."""
    return result["audio"]["url"]


def extract_imagen4(result: dict[str, Any]) -> str:
    """Extractor for Imagen4 models."""
    return result["images"][0]["url"]


def extract_gemini_flash_image(result: dict[str, Any]) -> str:
    """Extractor for Gemini Flash image models."""
    return result["image"]["url"]


def extract_veo2(result: dict[str, Any]) -> str:
    """Extractor for Veo2 models."""
    return result["video"]["url"]


def extract_wan_pro(result: dict[str, Any]) -> str:
    """Extractor for Wan Pro models."""
    return result["video"]["url"]


def extract_fallback(result: dict[str, Any]) -> str:
    """Fallback extractor that tries common patterns."""
    # Try most common patterns in order of likelihood

    # Video patterns
    if "video" in result:
        if isinstance(result["video"], dict) and "url" in result["video"]:
            return result["video"]["url"]
        if isinstance(result["video"], str):
            return result["video"]

    if (
        "videos" in result
        and isinstance(result["videos"], list)
        and len(result["videos"]) > 0
    ):
        video_item = result["videos"][0]
        if isinstance(video_item, dict) and "url" in video_item:
            return video_item["url"]
        if isinstance(video_item, str):
            return video_item

    # Image patterns
    if (
        "images" in result
        and isinstance(result["images"], list)
        and len(result["images"]) > 0
    ):
        image_item = result["images"][0]
        if isinstance(image_item, dict) and "url" in image_item:
            return image_item["url"]
        if isinstance(image_item, str):
            return image_item

    if "image" in result:
        if isinstance(result["image"], dict) and "url" in result["image"]:
            return result["image"]["url"]
        if isinstance(result["image"], str):
            return result["image"]

    # Audio patterns
    if "audio" in result:
        if isinstance(result["audio"], dict) and "url" in result["audio"]:
            return result["audio"]["url"]
        if isinstance(result["audio"], str):
            return result["audio"]

    if "audio_url" in result:
        if isinstance(result["audio_url"], dict) and "url" in result["audio_url"]:
            return result["audio_url"]["url"]
        if isinstance(result["audio_url"], str):
            return result["audio_url"]

    if "audio_file" in result:
        if isinstance(result["audio_file"], dict) and "url" in result["audio_file"]:
            return result["audio_file"]["url"]
        if isinstance(result["audio_file"], str):
            return result["audio_file"]

    # Other patterns
    if "output" in result:
        if isinstance(result["output"], dict) and "url" in result["output"]:
            return result["output"]["url"]
        if isinstance(result["output"], str):
            return result["output"]

    if "url" in result:
        return result["url"]

    msg = f"Could not extract media URL from result: {result}"
    raise ValueError(msg)


def get_default_extractor(model: str) -> Callable[[dict[str, Any]], str]:
    """Get the appropriate default extractor for a given model."""
    # Video models
    if "kling-video" in model:
        return extract_kling_video
    if "moonvalley" in model or "marey" in model:
        return extract_moonvalley_video
    if "wan-effects" in model:
        return extract_wan_effects
    if "veo3" in model:
        return extract_veo3
    if "veo2" in model:
        return extract_veo2
    if "minimax" in model and ("video" in model or "hailuo" in model):
        return extract_minimax_video
    if "bytedance" in model or "seedance" in model:
        return extract_bytedance_seedance
    if "wan-pro" in model or (
        "wan" in model and ("video" in model or "text-to-video" in model)
    ):
        return extract_wan_pro
    if any(video_keyword in model for video_keyword in ["video", "v2.2-a14b"]):
        return extract_standard_video

    # Image models
    if "qwen-image" in model:
        return extract_qwen_image
    if "flux-pro" in model:
        return extract_flux_pro
    if "nano-banana" in model:
        return extract_nano_banana
    if "csm-1b" in model:
        return extract_csm_1b
    if "uso" in model:
        return extract_uso
    if "imagen4" in model:
        return extract_imagen4
    if "gemini" in model and "image" in model:
        return extract_gemini_flash_image
    if any(image_keyword in model for image_keyword in ["image", "qwen", "flux"]):
        return extract_standard_image

    # Audio models
    if "lyria2" in model:
        return extract_lyria2
    if "elevenlabs" in model:
        return extract_elevenlabs_tts
    if "sonauto" in model:
        return extract_sonauto_music
    if "playai" in model:
        return extract_playai_tts
    if "dia-tts" in model:
        return extract_dia_tts
    if "vibevoice" in model:
        return extract_vibevoice
    if any(audio_keyword in model for audio_keyword in ["tts", "audio", "music"]):
        return extract_elevenlabs_tts  # Default TTS format

    # Unknown model - use fallback
    return extract_fallback


# Model categories for easy reference
IMAGE_MODELS = [
    "fal-ai/qwen-image",
    "fal-ai/qwen-image-edit",
    "fal-ai/flux-pro/kontext",
    "fal-ai/nano-banana",
    "fal-ai/csm-1b",
    "fal-ai/uso",
    "fal-ai/imagen4/preview",
    "fal-ai/gemini-25-flash-image/edit",
]

VIDEO_MODELS = [
    "fal-ai/kling-video/v2/master/image-to-video",
    "fal-ai/kling-video/v2.1/master/image-to-video",
    "fal-ai/kling-video/v2.1/standard/image-to-video",
    "fal-ai/kling-video/v2/master/text-to-video",
    "fal-ai/wan-effects",
    "fal-ai/wan-pro/image-to-video",
    "fal-ai/wan/v2.2-a14b/text-to-video",
    "fal-ai/veo3",
    "fal-ai/veo3/fast",
    "fal-ai/veo3/image-to-video",
    "fal-ai/veo2/image-to-video",
    "fal-ai/minimax/hailuo-02/standard/text-to-video",
    "fal-ai/minimax/video-01/image-to-video",
    "fal-ai/bytedance/seedance/v1/pro/image-to-video",
    "moonvalley/marey/i2v",
]

AUDIO_MODELS = [
    "fal-ai/lyria2",
    "fal-ai/elevenlabs/tts/eleven-v3",
    "fal-ai/elevenlabs/tts/turbo-v2.5",
    "fal-ai/playai/tts/dialog",
    "fal-ai/playai/tts/v3",
    "fal-ai/dia-tts",
    "fal-ai/vibevoice/7b",
    "sonauto/v2/text-to-music",
    "sonauto/v2/inpaint",
]


def get_model_type(model: str) -> str:
    """Determine if a model is for image, video, or audio generation."""
    if any(model.startswith(m) or m in model for m in VIDEO_MODELS):
        return "video"
    if any(model.startswith(m) or m in model for m in AUDIO_MODELS):
        return "audio"
    if any(model.startswith(m) or m in model for m in IMAGE_MODELS):
        return "image"
    # Try to infer from model name
    if any(keyword in model.lower() for keyword in ["video", "v2v", "i2v"]):
        return "video"
    if any(keyword in model.lower() for keyword in ["tts", "audio", "music", "voice"]):
        return "audio"
    if any(keyword in model.lower() for keyword in ["image", "img", "i2i"]):
        return "image"
    return "unknown"
