
import os
from PIL import Image

from config import MAX_IMAGE_PIXELS


# Keep Pillow's warning threshold at the application's pixel cap.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


class ImagePixelLimitError(ValueError):
    """Raised when an image exceeds the configured pixel limit."""


def validate_image_dimensions(width, height):
    pixel_count = width * height
    if pixel_count > MAX_IMAGE_PIXELS:
        raise ImagePixelLimitError(
            f"Image resolution {width:,} x {height:,} "
            f"({pixel_count:,} pixels) exceeds the maximum allowed "
            f"of {MAX_IMAGE_PIXELS:,} pixels."
        )


def open_image(image_path):
    """Open an image after enforcing the configured pixel limit."""
    try:
        image = Image.open(image_path)
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as error:
        raise ImagePixelLimitError(
            "Image exceeds the maximum allowed size of "
            f"{MAX_IMAGE_PIXELS:,} pixels."
        ) from error

    try:
        validate_image_dimensions(image.width, image.height)
    except ImagePixelLimitError:
        image.close()
        raise

    return image


def allowed_file(filename):
    """Check whether the uploaded file is a supported image."""
    allowed_extensions = {
        "png",
        "jpg",
        "jpeg",
        "webp",
        "tif",
        "tiff",
        "eps",
    }

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in allowed_extensions
    )


def load_image(image_path):
    """Open an image and convert it to RGB."""
    with open_image(image_path) as image:
        return image.convert("RGB")


def save_image(image, output_path):
    """Save the processed image."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    extension = os.path.splitext(output_path)[1].lower()

    if extension in {".jpg", ".jpeg"}:
        image.convert("RGB").save(output_path, quality=95)
    else:
        image.save(output_path)

    return output_path


def get_image_info(image_path):
    """Return basic image information."""
    with open_image(image_path) as image:
        return {
            "width": image.width,
            "height": image.height,
            "format": image.format,
            "mode": image.mode
        }
