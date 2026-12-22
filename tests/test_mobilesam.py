
import os
import numpy as np
from PIL import Image
import torch
from mobile_sam import sam_model_registry, SamPredictor

# Project paths
BASE_DIR = r"F:\AI-Image-Relabeling"
MODEL_PATH = os.path.join(BASE_DIR, "models", "mobile_sam.pt")
IMAGE_PATH = os.path.join(BASE_DIR, "tests", "lama_original.png")
OUTPUT_PATH = os.path.join(BASE_DIR, "tests", "mobilesam_mask.png")
PREVIEW_PATH = os.path.join(BASE_DIR, "tests", "mobilesam_preview.png")

# CPU mode
device = "cpu"

print("Loading MobileSAM...")

sam = sam_model_registry["vit_t"](checkpoint=MODEL_PATH)
sam.to(device=device)
sam.eval()

predictor = SamPredictor(sam)

print("Loading test image...")

image = np.array(Image.open(IMAGE_PATH).convert("RGB"))

predictor.set_image(image)

# Simulate one positive cursor click on the orange object
point_coords = np.array([[300, 130]])
point_labels = np.array([1])

print("Selecting object from cursor point...")

masks, scores, logits = predictor.predict(
    point_coords=point_coords,
    point_labels=point_labels,
    multimask_output=True
)

# Select the mask with the highest confidence
best_index = int(np.argmax(scores))
best_mask = masks[best_index]

# Save binary mask
mask_image = Image.fromarray(
    (best_mask.astype(np.uint8) * 255)
)
mask_image.save(OUTPUT_PATH)

# Create a red overlay to visualize the selected region
original = Image.fromarray(image).convert("RGBA")
overlay = Image.new("RGBA", original.size, (255, 0, 0, 0))

red_pixels = np.zeros(
    (image.shape[0], image.shape[1], 4),
    dtype=np.uint8
)
red_pixels[best_mask] = [255, 0, 0, 110]

overlay = Image.fromarray(red_pixels, "RGBA")
preview = Image.alpha_composite(original, overlay)
preview.save(PREVIEW_PATH)

print("SUCCESS: MobileSAM selected the object!")
print("Confidence:", float(scores[best_index]))
print("Mask:", OUTPUT_PATH)
print("Preview:", PREVIEW_PATH)
