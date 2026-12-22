
import os
from PIL import Image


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
    with Image.open(image_path) as image:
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
    with Image.open(image_path) as image:
        return {
            "width": image.width,
            "height": image.height,
            "format": image.format,
            "mode": image.mode
        }
