import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import app as backend


MANUAL_STYLE = {
    "font_family": "Georgia",
    "font_size": 22,
    "font_color": "#123456",
    "font_weight": "bold",
    "font_style": "italic",
    "text_align": "right",
    "letter_spacing": 3,
    "vertical_scale": 120,
    "text_effect": "outline",
    "outline_color": "#abcdef",
    "outline_width": 2,
    "shadow_color": "#654321",
    "shadow_blur": 4,
}


class InlineEditFontMatchingTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)

        self.source_path = os.path.join(
            self.temporary_directory.name,
            "source.png",
        )
        Image.new("RGB", (200, 100), "white").save(self.source_path)

        output_folder = patch.object(
            backend,
            "OUTPUT_FOLDER",
            self.temporary_directory.name,
        )
        output_folder.start()
        self.addCleanup(output_folder.stop)

        self.client = backend.app.test_client()
        self.payload = {
            "filename": "source.png",
            "replacement_text": "Changed",
            "original_text": "",
            "x": 10,
            "y": 10,
            "width": 80,
            "height": 30,
            "target_x": 10,
            "target_y": 10,
            "style_overrides": MANUAL_STYLE,
        }

    def endpoint_patches(self):
        return (
            patch.object(
                backend,
                "get_safe_source_path",
                return_value=self.source_path,
            ),
            patch.object(
                backend,
                "build_character_text_mask",
                side_effect=lambda image, x, y, width, height, padding=1: (
                    Image.new("L", (width, height), 255),
                    1,
                ),
            ),
            patch.object(
                backend,
                "inpaint_background",
                side_effect=lambda image, mask, **kwargs: image.copy(),
            ),
        )

    def assert_manual_style(self, applied_style):
        expected_style = {
            **MANUAL_STYLE,
            "outline_color": MANUAL_STYLE["outline_color"].upper(),
        }
        for key, value in expected_style.items():
            self.assertEqual(applied_style[key], value, key)

    def test_font_matching_is_skipped_by_default(self):
        source_path, build_mask, restore_background = self.endpoint_patches()
        with source_path, build_mask, restore_background, \
                patch.object(
                    backend,
                    "estimate_matching_font",
                    side_effect=AssertionError(
                        "font matching must be opt-in"
                    ),
                ) as estimate_font:
            response = self.client.post(
                "/api/preservation/inline-edit",
                json={**self.payload, "preview_only": True},
            )

        self.assertEqual(response.status_code, 200, response.get_json())
        estimate_font.assert_not_called()
        body = response.get_json()
        self.assertNotIn("font_match_warning", body)
        self.assert_manual_style(body["applied_style"])

    def test_failed_opt_in_matching_falls_back_to_selected_style(self):
        source_path, build_mask, restore_background = self.endpoint_patches()
        estimate_failure = ValueError(
            "Could not recognize the original text to estimate its font."
        )
        rendered_settings = []

        def draw_text(image, **settings):
            rendered_settings.append(settings)
            return image.copy()

        with source_path, build_mask, restore_background, \
                patch.object(
                    backend,
                    "estimate_matching_font",
                    side_effect=estimate_failure,
                ) as estimate_font, \
                patch.object(
                    backend,
                    "get_replacement_font",
                    return_value=ImageFont.load_default(),
                ) as get_font, \
                patch.object(
                    backend,
                    "draw_styled_text",
                    side_effect=draw_text,
                ):
            preview_response = self.client.post(
                "/api/preservation/inline-edit",
                json={
                    **self.payload,
                    "auto_match_font": True,
                    "preview_only": True,
                },
            )
            edit_response = self.client.post(
                "/api/preservation/inline-edit",
                json={
                    **self.payload,
                    "auto_match_font": True,
                },
            )

        self.assertEqual(preview_response.status_code, 200)
        self.assertEqual(edit_response.status_code, 200, edit_response.get_json())
        self.assertEqual(estimate_font.call_count, 2)

        preview_body = preview_response.get_json()
        edit_body = edit_response.get_json()
        self.assertIn("font_match_warning", preview_body)
        self.assertIn("font_match_warning", edit_body)
        self.assert_manual_style(preview_body["applied_style"])
        self.assert_manual_style(edit_body["applied_style"])

        get_font.assert_called_once_with(
            "Georgia",
            "bold",
            "italic",
            22,
            strict=True,
        )
        self.assertEqual(rendered_settings[0]["text_align"], "right")
        self.assertEqual(rendered_settings[0]["text_effect"], "outline")
        self.assertEqual(rendered_settings[0]["font_weight"], "bold")
        self.assertEqual(rendered_settings[0]["vertical_scale"], 120)

    def test_inline_edit_falls_back_to_detected_region_when_character_ocr_fails(
        self,
    ):
        ocr_failures = (
            ("no boxes", ""),
            ("tesseract unavailable", backend.pytesseract.TesseractNotFoundError()),
            ("tesseract error", backend.pytesseract.TesseractError(1, "failed")),
        )

        for failure_name, ocr_result in ocr_failures:
            with self.subTest(failure=failure_name):
                masks = []

                def restore_background(image, mask, **kwargs):
                    masks.append(mask.copy())
                    return image.copy()

                source_path = patch.object(
                    backend,
                    "get_safe_source_path",
                    return_value=self.source_path,
                )
                character_ocr = (
                    patch.object(
                        backend.pytesseract,
                        "image_to_boxes",
                        return_value=ocr_result,
                    )
                    if isinstance(ocr_result, str)
                    else patch.object(
                        backend.pytesseract,
                        "image_to_boxes",
                        side_effect=ocr_result,
                    )
                )
                with source_path, character_ocr, \
                        patch.object(
                            backend,
                            "inpaint_background",
                            side_effect=restore_background,
                        ), \
                        patch.object(
                            backend,
                            "get_replacement_font",
                            return_value=ImageFont.load_default(),
                        ), \
                        patch.object(
                            backend,
                            "draw_styled_text",
                            side_effect=lambda image, **kwargs: image.copy(),
                        ):
                    response = self.client.post(
                        "/api/preservation/inline-edit",
                        json={
                            **self.payload,
                            "x": 42,
                            "y": 37,
                            "width": 30,
                            "height": 20,
                            "target_x": 42,
                            "target_y": 37,
                            "original_text": "Already detected text",
                        },
                    )

                self.assertEqual(
                    response.status_code,
                    200,
                    response.get_json(),
                )
                self.assertEqual(masks[0].getbbox(), (42, 37, 72, 57))
                self.assertEqual(masks[0].getpixel((75, 40)), 0)
                self.assert_manual_style(response.get_json()["applied_style"])

    def test_text_movement_preserves_source_pixels_without_font_matching(self):
        source = Image.open(self.source_path).convert("RGB")
        source.putpixel((12, 13), (18, 52, 86))
        source.save(self.source_path)

        def build_mask(image, x, y, width, height, padding=1):
            mask = Image.new("L", (width, height), 0)
            mask.putpixel((12 - x, 13 - y), 255)
            return mask, 1

        def restore_background(image, mask, **kwargs):
            cleaned = image.copy()
            cleaned.paste((255, 255, 255), mask=mask)
            return cleaned

        payload = {
            **self.payload,
            "target_x": 100,
            "target_y": 50,
            "auto_match_font": True,
            "move_only": True,
        }
        source_path = patch.object(
            backend,
            "get_safe_source_path",
            return_value=self.source_path,
        )
        with source_path, \
                patch.object(
                    backend,
                    "build_character_text_mask",
                    side_effect=build_mask,
                ), \
                patch.object(
                    backend,
                    "inpaint_background",
                    side_effect=restore_background,
                ), \
                patch.object(
                    backend,
                    "estimate_matching_font",
                    side_effect=AssertionError(
                        "moving text must not estimate its font"
                    ),
                ) as estimate_font, \
                patch.object(
                    backend,
                    "get_replacement_font",
                    side_effect=AssertionError(
                        "moving text must not select a replacement font"
                    ),
                ), \
                patch.object(
                    backend,
                    "draw_styled_text",
                    side_effect=AssertionError(
                        "moving text must not be redrawn"
                    ),
                ):
            response = self.client.post(
                "/api/preservation/inline-edit",
                json=payload,
            )

        self.assertEqual(response.status_code, 200, response.get_json())
        estimate_font.assert_not_called()
        self.assertNotIn("applied_style", response.get_json())
        output_path = os.path.join(
            self.temporary_directory.name,
            response.get_json()["edited_filename"],
        )
        with Image.open(output_path) as moved_image:
            self.assertEqual(moved_image.getpixel((12, 13)), (255, 255, 255))
            self.assertEqual(moved_image.getpixel((102, 53)), (18, 52, 86))

    def test_text_movement_does_not_paste_fallback_region_background(self):
        source = Image.open(self.source_path).convert("RGB")
        source.putpixel((12, 13), (18, 52, 86))
        source.putpixel((107, 57), (20, 40, 200))
        source.save(self.source_path)

        def restore_background(image, mask, **kwargs):
            cleaned = image.copy()
            cleaned.paste((255, 255, 255), mask=mask)
            return cleaned

        source_path = patch.object(
            backend,
            "get_safe_source_path",
            return_value=self.source_path,
        )
        with source_path, \
                patch.object(
                    backend.pytesseract,
                    "image_to_boxes",
                    return_value="",
                ), \
                patch.object(
                    backend,
                    "inpaint_background",
                    side_effect=restore_background,
                ), \
                patch.object(
                    backend,
                    "estimate_matching_font",
                    side_effect=AssertionError(
                        "moving text must not estimate its font"
                    ),
                ):
            response = self.client.post(
                "/api/preservation/inline-edit",
                json={
                    **self.payload,
                    "target_x": 100,
                    "target_y": 50,
                    "move_only": True,
                },
            )

        self.assertEqual(response.status_code, 200, response.get_json())
        output_path = os.path.join(
            self.temporary_directory.name,
            response.get_json()["edited_filename"],
        )
        with Image.open(output_path) as moved_image:
            self.assertEqual(moved_image.getpixel((12, 13)), (255, 255, 255))
            self.assertEqual(moved_image.getpixel((102, 53)), (18, 52, 86))
            self.assertEqual(moved_image.getpixel((107, 57)), (20, 40, 200))

    def test_consecutive_moves_preserve_each_region_color_without_detection(self):
        source = Image.new("RGB", (220, 100), "white")
        first_color = (18, 52, 86)
        second_color = (184, 216, 248)
        source.putpixel((12, 13), first_color)
        source.putpixel((62, 13), second_color)
        source.save(self.source_path)

        def get_source_path(image_filename):
            path = os.path.join(self.temporary_directory.name, image_filename)
            return path if os.path.isfile(path) else None

        def build_mask(image, x, y, width, height, padding=1):
            mask = Image.new("L", (width, height), 0)
            mask.putpixel((2, 3), 255)
            return mask, 1

        def restore_background(image, mask, **kwargs):
            cleaned = image.copy()
            cleaned.paste((255, 255, 255), mask=mask)
            return cleaned

        source_path = patch.object(
            backend,
            "get_safe_source_path",
            side_effect=get_source_path,
        )
        with source_path, \
                patch.object(
                    backend,
                    "build_character_text_mask",
                    side_effect=build_mask,
                ), \
                patch.object(
                    backend,
                    "inpaint_background",
                    side_effect=restore_background,
                ), \
                patch.object(
                    backend,
                    "estimate_text_color",
                    side_effect=AssertionError(
                        "moving text must not estimate its color"
                    ),
                ) as estimate_color, \
                patch.object(
                    backend,
                    "estimate_matching_font",
                    side_effect=AssertionError(
                        "moving text must not estimate its font"
                    ),
                ):
            moves = (
                (10, 10, 100, 20, "#123456"),
                (60, 10, 120, 60, "#B8D8F8"),
                (100, 20, 150, 20, "#123456"),
            )
            image_filename = "source.png"
            responses = []
            for x, y, target_x, target_y, original_color in moves:
                response = self.client.post(
                    "/api/preservation/inline-edit",
                    json={
                        "filename": image_filename,
                        "replacement_text": "recognized",
                        "x": x,
                        "y": y,
                        "width": 30,
                        "height": 20,
                        "target_x": target_x,
                        "target_y": target_y,
                        "original_text": "recognized",
                        "original_color": original_color,
                        "move_only": True,
                        "auto_match_font": False,
                        "style_overrides": {
                            "font_color": "#B8D8F8",
                        },
                    },
                )
                self.assertEqual(response.status_code, 200, response.get_json())
                responses.append(response.get_json())
                image_filename = response.get_json()["edited_filename"]

        estimate_color.assert_not_called()
        with Image.open(
            os.path.join(
                self.temporary_directory.name,
                responses[0]["edited_filename"],
            )
        ) as first_move:
            self.assertEqual(first_move.getpixel((102, 23)), first_color)

        with Image.open(
            os.path.join(
                self.temporary_directory.name,
                responses[1]["edited_filename"],
            )
        ) as second_move:
            self.assertEqual(second_move.getpixel((102, 23)), first_color)
            self.assertEqual(second_move.getpixel((122, 63)), second_color)

        with Image.open(
            os.path.join(
                self.temporary_directory.name,
                responses[2]["edited_filename"],
            )
        ) as third_move:
            self.assertEqual(third_move.getpixel((102, 23)), (255, 255, 255))
            self.assertEqual(third_move.getpixel((152, 23)), first_color)
            self.assertEqual(third_move.getpixel((122, 63)), second_color)


if __name__ == "__main__":
    unittest.main()
