
import os
from PIL import Image, ImageFilter
from simple_lama_inpainting import SimpleLama

os.environ["LAMA_MODEL"] = (
    r"F:\AI-Image-Relabeling\models\lama\big-lama.pt"
)

BASE = r"F:\AI-Image-Relabeling\tests"

image = Image.open(
    os.path.join(BASE, "lama_original.png")
).convert("RGB")

mask = Image.open(
    os.path.join(BASE, "mobilesam_mask.png")
).convert("L")

print("Expanding selection boundary...")

# Expand the mask by approximately 15 pixels
expanded_mask = mask.filter(ImageFilter.MaxFilter(31))

expanded_mask.save(
    os.path.join(BASE, "mobilesam_mask_expanded.png")
)

print("Loading LaMa...")

lama = SimpleLama()

print("Reconstructing background...")

result = lama(image, expanded_mask)

result.save(
    os.path.join(BASE, "lama_improved_result.png")
)

print("SUCCESS: Improved inpainting test completed.")
