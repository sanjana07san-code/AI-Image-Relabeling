import hashlib
import logging
import threading

import cv2
import numpy as np
from PIL import Image


INPAINT_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"
INPAINT_MODEL_REVISION = "8a4288a76071f7280aedbdb3253bdb9e9d5d84bb"
CONTROLNET_MODEL_ID = "lllyasviel/control_v11p_sd15_canny"
CONTROLNET_MODEL_REVISION = "115a470d547982438f70198e353a921996e2e819"

logger = logging.getLogger(__name__)
pipeline = None
pipeline_lock = threading.Lock()


class LineartModelUnavailable(RuntimeError):
    pass


def _load_pipeline():
    global pipeline

    with pipeline_lock:
        if pipeline is not None:
            return pipeline

        try:
            import torch
            from diffusers import (
                ControlNetModel,
                StableDiffusionControlNetInpaintPipeline,
            )
        except ImportError as error:
            raise LineartModelUnavailable(
                "Illustration mode requires optional dependencies. "
                "Install them with "
                "'pip install -r backend/requirements-illustration.txt' "
                "and restart the backend."
            ) from error

        device = "cuda" if torch.cuda.is_available() else "cpu"
        load_options = {
            "torch_dtype": torch.float16 if device == "cuda" else torch.float32,
            "use_safetensors": True,
            "low_cpu_mem_usage": True,
            "variant": "fp16",
        }

        try:
            controlnet = ControlNetModel.from_pretrained(
                CONTROLNET_MODEL_ID,
                revision=CONTROLNET_MODEL_REVISION,
                **load_options
            )
            loaded_pipeline = (
                StableDiffusionControlNetInpaintPipeline.from_pretrained(
                    INPAINT_MODEL_ID,
                    revision=INPAINT_MODEL_REVISION,
                    controlnet=controlnet,
                    **load_options
                )
            )
            loaded_pipeline.to(device)

            if device == "cpu":
                loaded_pipeline.enable_attention_slicing()

            loaded_pipeline.set_progress_bar_config(disable=True)
        except Exception as error:
            logger.exception("Could not load the illustration inpainting models")
            raise LineartModelUnavailable(
                "Could not load the illustration inpainting models. "
                "Check the network connection, available memory, and "
                "Hugging Face model cache, then retry."
            ) from error

        pipeline = loaded_pipeline
        return pipeline


def inpaint_illustration(image, mask):
    if image.size != mask.size:
        raise ValueError(
            f"Image size {image.size} does not match mask size {mask.size}"
        )

    source = image.convert("RGB")
    binary_mask = mask.convert("L").point(
        lambda value: 255 if value > 0 else 0
    )

    if binary_mask.getbbox() is None:
        raise ValueError("Inpainting mask is empty")

    source_array = np.asarray(source, dtype=np.uint8)
    mask_array = np.asarray(binary_mask, dtype=np.uint8)

    pad_height = (-source.height) % 8
    pad_width = (-source.width) % 8
    padding = ((0, pad_height), (0, pad_width))

    padded_source = np.pad(
        source_array,
        padding + ((0, 0),),
        mode="reflect"
    )
    padded_mask = np.pad(
        mask_array,
        padding,
        mode="constant",
        constant_values=0
    )

    gray = cv2.cvtColor(padded_source, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    edges[padded_mask > 0] = 0
    control_array = np.repeat(edges[:, :, None], 3, axis=2)

    pipeline_instance = _load_pipeline()

    try:
        import torch
    except ImportError as error:
        raise LineartModelUnavailable(
            "Illustration mode requires PyTorch. Install the optional "
            "illustration requirements and restart the backend."
        ) from error

    content_hash = hashlib.sha256(
        source_array.tobytes() + mask_array.tobytes()
    ).digest()
    seed = int.from_bytes(content_hash[:4], byteorder="little")
    generator = torch.Generator(
        device=pipeline_instance.device
    ).manual_seed(seed)

    with pipeline_lock:
        generated = pipeline_instance(
            prompt=(
                "clean illustration background, smooth continuous lines, "
                "matching flat colors and surrounding artwork"
            ),
            negative_prompt=(
                "text, lettering, blur, smudge, jagged edges, "
                "extra outlines, artifacts"
            ),
            image=Image.fromarray(padded_source),
            mask_image=Image.fromarray(padded_mask),
            control_image=Image.fromarray(control_array),
            height=padded_source.shape[0],
            width=padded_source.shape[1],
            num_inference_steps=30,
            guidance_scale=5.0,
            controlnet_conditioning_scale=0.8,
            generator=generator,
        ).images[0]

    return generated.convert("RGB").crop(
        (0, 0, source.width, source.height)
    )
