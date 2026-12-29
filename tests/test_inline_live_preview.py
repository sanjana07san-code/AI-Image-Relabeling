import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, ImageChops, ImageDraw, ImageFont

sys_path = Path(__file__).resolve().parents[1] / "backend"

sys.path.insert(0, str(sys_path))
import app as backend


class InlineLivePreviewTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)

        self.output_directory = os.path.join(
            self.temporary_directory.name,
            "outputs",
        )
        os.makedirs(self.output_directory)

        output_folder = patch.object(
            backend,
            "OUTPUT_FOLDER",
            self.output_directory,
        )
        output_folder.start()
        self.addCleanup(output_folder.stop)

        self.client = backend.app.test_client()

    def test_preview_and_download_use_the_same_rendered_text(self):
        background_filename = "edited_clean-background.png"
        background_path = os.path.join(
            self.output_directory,
            background_filename,
        )
        background = Image.new("RGB", (260, 100), "#dce8f2")
        draw = ImageDraw.Draw(background)
        for x in range(0, background.width, 12):
            color = "#cbd8e2" if x % 24 else "#e5eef4"
            draw.line((x, 0, x, background.height), fill=color, width=2)
        background.save(background_path)

        cases = (
            ("Arial", 24, "Short", 190, 45, True),
            ("Georgia", 20, "A much longer replacement", 230, 50, False),
        )
        style = {
            "font_family": "Arial",
            "font_size": 24,
            "font_color": "#123456",
            "font_weight": "bold",
            "font_style": "italic",
            "text_align": "center",
            "letter_spacing": 1,
            "vertical_scale": 100,
            "text_effect": "outline",
            "outline_color": "#FFFFFF",
            "outline_width": 1,
            "shadow_color": "#000000",
            "shadow_blur": 0,
        }

        for family, size, text, width, height, preserve_size in cases:
            with self.subTest(family=family, size=size, text=text):
                request_style = {
                    **style,
                    "font_family": family,
                    "font_size": size,
                }
                payload = {
                    "filename": "source.png",
                    "background_filename": background_filename,
                    "replacement_text": text,
                    "original_text": "Old text",
                    "x": 10,
                    "y": 10,
                    "width": width,
                    "height": height,
                    "target_x": 10,
                    "target_y": 10,
                    "auto_match_font": False,
                    "style_overrides": request_style,
                    "preserve_font_size": preserve_size,
                }

                preview_response = self.client.post(
                    "/api/preservation/inline-edit",
                    json={**payload, "preview_only": True},
                )
                self.assertEqual(
                    preview_response.status_code,
                    200,
                    preview_response.get_json(silent=True),
                )
                preview_bytes = preview_response.data
                preview_response.close()

                final_response = self.client.post(
                    "/api/preservation/inline-edit",
                    json=payload,
                )
                self.assertEqual(
                    final_response.status_code,
                    200,
                    final_response.get_json(),
                )
                output_filename = final_response.get_json()["output_filename"]
                final_response.close()

                download_response = self.client.get(
                    f"/api/outputs/{output_filename}"
                )
                self.assertEqual(download_response.status_code, 200)
                self.assertEqual(download_response.data, preview_bytes)
                download_response.close()

    def test_contrast_mask_fallback_targets_text_not_whole_region(self):
        image = Image.new("RGB", (150, 70), "#e8edf2")
        draw = ImageDraw.Draw(image)
        for x in range(0, image.width, 10):
            draw.line((x, 0, x, image.height), fill="#e1e7ec", width=1)
        draw.line((132, 10, 132, 60), fill="#d52b45", width=3)

        font = ImageFont.truetype(
            os.path.join(backend.WINDOWS_FONT_DIR, "arial.ttf"),
            22,
        )
        draw.text((20, 20), "LABEL", font=font, fill="#1b2630")

        with patch.object(
            backend.pytesseract,
            "image_to_boxes",
            return_value="",
        ):
            mask, character_count = backend.build_character_text_mask(
                image,
                15,
                15,
                85,
                35,
                padding=1,
            )

        self.assertEqual(character_count, 0)
        self.assertIsNotNone(mask.getbbox())
        self.assertEqual(mask.size, (85, 35))
        self.assertEqual(mask.getpixel((0, 0)), 0)
        self.assertEqual(mask.getpixel((75, 20)), 0)

        text_mask = Image.new("L", mask.size, 0)
        ImageDraw.Draw(text_mask).text(
            (5, 5),
            "LABEL",
            font=font,
            fill=255,
        )
        overlap = ImageChops.multiply(mask, text_mask)
        self.assertIsNotNone(overlap.getbbox())

    def test_detailed_photo_restoration_uses_existing_lama_backend(self):
        image = Image.new("RGB", (180, 100), "#e8edf2")
        draw = ImageDraw.Draw(image)
        for x in range(0, image.width, 10):
            draw.line((x, 0, x, image.height), fill="#8796a3", width=2)
        mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).rectangle((80, 40, 100, 55), fill=255)

        lama = Mock(
            side_effect=lambda crop, _mask: Image.new(
                "RGB",
                crop.size,
                "#D52B45",
            )
        )

        with (
            patch.object(
                backend,
                "estimate_smooth_background",
                return_value=(None, 100.0),
            ),
            patch.object(backend, "load_lama", return_value=lama),
        ):
            restored = backend.inpaint_background(
                image,
                mask,
                feather_radius=2,
                restoration_mode="photo",
            )

        lama.assert_called_once()
        self.assertEqual(restored.size, image.size)
        self.assertEqual(restored.getpixel((10, 10)), image.getpixel((10, 10)))
        self.assertEqual(restored.getpixel((90, 47)), (213, 43, 69))


if __name__ == "__main__":
    unittest.main()
