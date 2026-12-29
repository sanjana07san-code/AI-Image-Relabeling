import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import app as backend
import utils.image_processor as image_processor


class UploadPixelLimitTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)

        upload_folder = patch.object(
            backend,
            "UPLOAD_FOLDER",
            self.temporary_directory.name,
        )
        upload_folder.start()
        self.addCleanup(upload_folder.stop)

        self.client = backend.app.test_client()

    def test_png_and_jpg_uploads_succeed(self):
        for filename, image_format in (
            ("sample.png", "PNG"),
            ("sample.jpg", "JPEG"),
        ):
            with self.subTest(filename=filename):
                image_bytes = io.BytesIO()
                Image.new("RGB", (20, 10), "white").save(
                    image_bytes,
                    format=image_format,
                )
                image_bytes.seek(0)

                response = self.client.post(
                    "/api/upload",
                    data={"image": (image_bytes, filename)},
                    content_type="multipart/form-data",
                )

                try:
                    self.assertEqual(response.status_code, 201)
                    self.assertEqual(
                        response.get_json()["image_info"],
                        {
                            "width": 20,
                            "height": 10,
                            "format": image_format,
                            "mode": "RGB",
                        },
                    )
                finally:
                    response.close()

    def test_203_megapixel_jpg_upload_preserves_original(self):
        source_path = os.path.join(
            self.temporary_directory.name,
            "large-source.jpg",
        )
        large_image = Image.new("L", (15000, 13543), 128)
        large_image.save(source_path, format="JPEG", quality=85)
        large_image.close()

        with open(source_path, "rb") as source_file:
            original_bytes = source_file.read()

        response = self.client.post(
            "/api/upload",
            data={
                "image": (
                    io.BytesIO(original_bytes),
                    "large.jpg",
                )
            },
            content_type="multipart/form-data",
        )

        try:
            self.assertEqual(response.status_code, 201)
            result = response.get_json()
        finally:
            response.close()

        self.assertEqual(result["image_info"]["width"], 15000)
        self.assertEqual(result["image_info"]["height"], 13543)

        download_response = self.client.get(result["image_url"])
        try:
            self.assertEqual(download_response.status_code, 200)
            self.assertEqual(download_response.data, original_bytes)
        finally:
            download_response.close()

    def test_upload_rejects_images_above_configured_pixel_limit(self):
        image_bytes = io.BytesIO()
        Image.new("RGB", (20, 10), "white").save(
            image_bytes,
            format="PNG",
        )
        image_bytes.seek(0)

        with patch.object(image_processor, "MAX_IMAGE_PIXELS", 199):
            with patch.object(Image, "MAX_IMAGE_PIXELS", 199):
                with self.assertWarns(Image.DecompressionBombWarning):
                    response = self.client.post(
                        "/api/upload",
                        data={"image": (image_bytes, "too-large.png")},
                        content_type="multipart/form-data",
                    )

        try:
            self.assertEqual(response.status_code, 400)
            self.assertEqual(
                response.get_json()["error"],
                "Image resolution 20 x 10 (200 pixels) exceeds the maximum "
                "allowed of 199 pixels.",
            )
        finally:
            response.close()

        self.assertEqual(os.listdir(self.temporary_directory.name), [])


if __name__ == "__main__":
    unittest.main()
