
import os

# Backend folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Main project folder
PROJECT_DIR = os.path.dirname(BASE_DIR)

# Project directories
UPLOAD_FOLDER = os.path.join(PROJECT_DIR, "uploads")
OUTPUT_FOLDER = os.path.join(PROJECT_DIR, "outputs")
MODEL_FOLDER = os.path.join(PROJECT_DIR, "models")

# Allowed image formats
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

# Maximum upload size: 20 MB
MAX_CONTENT_LENGTH = 20 * 1024 * 1024

# A 225 MP RGB image needs about 644 MiB for one decoded buffer.
MAX_IMAGE_PIXELS = int(
    os.environ.get("PIXELMIND_MAX_IMAGE_PIXELS", "225000000")
)
if MAX_IMAGE_PIXELS <= 0:
    raise ValueError("PIXELMIND_MAX_IMAGE_PIXELS must be a positive integer")

# Create folders if they don't exist
for folder in (UPLOAD_FOLDER, OUTPUT_FOLDER, MODEL_FOLDER):
    os.makedirs(folder, exist_ok=True)
