
import os
from PIL import Image, ImageDraw
from simple_lama_inpainting import SimpleLama

# Use the model stored on F: drive
os.environ["LAMA_MODEL"] = (
    r"F:\AI-Image-Relabeling\models\lama\big-lama.pt"
)

# Create a sample image
image = Image.new("RGB", (600, 400), "#dce8f2")
draw = ImageDraw.Draw(image)

# Draw a simple background pattern
for x in range(0, 600, 40):
    draw.line((x, 0, x, 400), fill="#c4d5e5", width=1)

for y in range(0, 400, 40):
    draw.line((0, y, 600, y), fill="#c4d5e5", width=1)

# Draw an object to remove
draw.rectangle((230, 110, 370, 300), fill="#e36b42")
draw.ellipse((245, 75, 355, 185), fill="#e36b42")

# Save original
test_dir = r"F:\AI-Image-Relabeling\tests"
image_path = os.path.join(test_dir, "lama_original.png")
mask_path = os.path.join(test_dir, "lama_mask.png")
output_path = os.path.join(test_dir, "lama_result.png")

image.save(image_path)

# Create a mask: white = remove, black = keep
mask = Image.new("L", image.size, 0)
mask_draw = ImageDraw.Draw(mask)
mask_draw.rectangle((220, 65, 380, 310), fill=255)
mask.save(mask_path)

print("Loading LaMa model...")

lama = SimpleLama()

print("Removing the selected object...")

result = lama(image, mask)

result.save(output_path)

print("SUCCESS!")
print("Original:", image_path)
print("Mask:", mask_path)
print("Result:", output_path)
