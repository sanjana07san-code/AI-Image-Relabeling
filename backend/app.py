
import os
import re
import uuid
import threading

import cv2
import numpy as np
import pytesseract
import easyocr

from PIL import (
    Image,
    ImageFilter,
    ImageDraw,
    ImageFont,
    ImageOps,
    ImageEnhance,
)

from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from config import UPLOAD_FOLDER, OUTPUT_FOLDER, MAX_CONTENT_LENGTH
from utils.image_processor import (
    ImagePixelLimitError,
    allowed_file,
    get_image_info,
    open_image,
)
from utils.illustration_inpainter import (
    LineartModelUnavailable,
    inpaint_illustration,
)


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MOBILE_SAM_PATH = os.path.join(BASE_DIR, "models", "mobile_sam.pt")
LAMA_PATH = os.path.join(BASE_DIR, "models", "lama", "big-lama.pt")
EASYOCR_MODEL_DIR = os.path.join(BASE_DIR, "models", "easyocr")

WINDOWS_FONT_DIR = r"C:\Windows\Fonts"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(EASYOCR_MODEL_DIR, exist_ok=True)

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

RESTORATION_MODES = ("photo", "illustration")

sam_predictor = None
lama_model = None
easyocr_reader = None

sam_lock = threading.Lock()
lama_lock = threading.Lock()
easyocr_lock = threading.Lock()


def parse_restoration_mode(data):
    mode = data.get("restoration_mode", "photo")

    if not isinstance(mode, str):
        return None

    mode = mode.strip().lower()
    return mode if mode in RESTORATION_MODES else None


# ==================================================
# MODEL LOADING
# ==================================================

def load_mobile_sam():
    global sam_predictor

    with sam_lock:
        if sam_predictor is None:
            if not os.path.isfile(MOBILE_SAM_PATH):
                raise FileNotFoundError(
                    f"MobileSAM model not found: {MOBILE_SAM_PATH}"
                )

            from mobile_sam import sam_model_registry, SamPredictor

            print("Loading MobileSAM on CPU...")

            model = sam_model_registry["vit_t"](
                checkpoint=MOBILE_SAM_PATH
            )

            model.to(device="cpu")
            model.eval()

            sam_predictor = SamPredictor(model)

            print("MobileSAM loaded successfully.")

    return sam_predictor


def load_lama():
    global lama_model

    with lama_lock:
        if lama_model is None:
            if not os.path.isfile(LAMA_PATH):
                raise FileNotFoundError(
                    f"LaMa model not found: {LAMA_PATH}"
                )

            os.environ["LAMA_MODEL"] = LAMA_PATH

            from simple_lama_inpainting import SimpleLama

            print("Loading LaMa on CPU...")

            lama_model = SimpleLama()

            print("LaMa loaded successfully.")

    return lama_model


def estimate_smooth_background(image, mask):
    source = np.asarray(image.convert("RGB"), dtype=np.float32)
    region = np.asarray(mask.convert("L"), dtype=np.uint8) > 0
    bbox = mask.getbbox()

    if bbox is None:
        return None, float("inf")

    left, top, right, bottom = bbox
    radius = min(32, max(8, max(right - left, bottom - top) // 4))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (radius * 2 + 1, radius * 2 + 1)
    )
    halo = cv2.dilate(region.astype(np.uint8), kernel) > 0
    distances = cv2.distanceTransform(
        (~region).astype(np.uint8),
        cv2.DIST_L2,
        5
    )
    ring = halo & ~region & (distances <= radius)
    sample_y, sample_x = np.nonzero(ring)

    if len(sample_x) < 24:
        return None, float("inf")

    if len(sample_x) > 50000:
        sample_indices = np.linspace(
            0,
            len(sample_x) - 1,
            50000,
            dtype=np.int32
        )
        sample_y = sample_y[sample_indices]
        sample_x = sample_x[sample_indices]

    region_y, region_x = np.nonzero(region)
    center_x = float(region_x.mean())
    center_y = float(region_y.mean())
    scale = float(max(right - left, bottom - top, 1))

    sample_u = (sample_x - center_x) / scale
    sample_v = (sample_y - center_y) / scale
    sample_features = np.column_stack((
        np.ones_like(sample_u),
        sample_u,
        sample_v,
        sample_u * sample_u,
        sample_u * sample_v,
        sample_v * sample_v
    ))
    weights = 1.0 / np.sqrt(1.0 + distances[sample_y, sample_x])
    weighted_features = sample_features * weights[:, None]
    coefficients = []

    for channel in range(3):
        channel_coefficients, _, rank, _ = np.linalg.lstsq(
            weighted_features,
            source[sample_y, sample_x, channel] * weights,
            rcond=None
        )

        if rank < sample_features.shape[1]:
            return None, float("inf")

        coefficients.append(channel_coefficients)

    border_prediction = np.column_stack([
        sample_features @ channel_coefficients
        for channel_coefficients in coefficients
    ])
    border_error = float(np.abs(
        border_prediction - source[sample_y, sample_x]
    ).mean())

    region_u = (region_x - center_x) / scale
    region_v = (region_y - center_y) / scale
    region_features = np.column_stack((
        np.ones_like(region_u),
        region_u,
        region_v,
        region_u * region_u,
        region_u * region_v,
        region_v * region_v
    ))
    region_prediction = np.column_stack([
        region_features @ channel_coefficients
        for channel_coefficients in coefficients
    ])

    result = source.copy()
    result[region] = np.clip(region_prediction, 0, 255)
    return Image.fromarray(result.astype(np.uint8)), border_error


def inpaint_background(
    image,
    mask,
    feather_radius=3,
    restoration_mode="photo"
):
    if feather_radius < 1:
        raise ValueError("Feather radius must be positive")

    if restoration_mode not in ("photo", "illustration"):
        raise ValueError("Unsupported restoration mode")

    if image.size != mask.size:
        raise ValueError(
            f"Image size {image.size} does not match mask size {mask.size}"
        )

    source = image.convert("RGB")
    binary_mask = mask.convert("L").point(
        lambda value: 255 if value > 0 else 0
    )
    bbox = binary_mask.getbbox()

    if bbox is None:
        raise ValueError("Inpainting mask is empty")

    left, top, right, bottom = bbox
    padding = max(64, max(right - left, bottom - top) // 2)
    crop_left = max(0, left - padding)
    crop_top = max(0, top - padding)
    crop_right = min(source.width, right + padding)
    crop_bottom = min(source.height, bottom + padding)
    crop_box = (crop_left, crop_top, crop_right, crop_bottom)

    cropped_image = source.crop(crop_box)
    cropped_mask = binary_mask.crop(crop_box)
    smooth_fill, border_error = estimate_smooth_background(
        cropped_image,
        cropped_mask
    )
    print(f"RESTORATION CHECK: smooth_fill={smooth_fill is not None}, border_error={border_error:.3f}")
    if smooth_fill is not None and border_error <= 1.5:
        inpainted_crop = smooth_fill
    elif restoration_mode == "illustration":
        inpainted_crop = inpaint_illustration(
            cropped_image,
            cropped_mask
        )
    else:
        lama = load_lama()

        with lama_lock:
            inpainted_crop = lama(cropped_image, cropped_mask)

    if inpainted_crop is None:
        raise RuntimeError("The inpainting backend returned no image")

    if not isinstance(inpainted_crop, Image.Image):
        inpainted_crop = Image.fromarray(np.asarray(inpainted_crop))

    inpainted_crop = inpainted_crop.convert("RGB")
    output_width, output_height = inpainted_crop.size
    crop_width, crop_height = cropped_image.size

    if (
        output_width < crop_width
        or output_height < crop_height
        or output_width - crop_width > 7
        or output_height - crop_height > 7
    ):
        raise ValueError(
            "Inpainting output dimensions do not match the input crop: "
            f"output={inpainted_crop.size}, input={cropped_image.size}"
        )

    if inpainted_crop.size != cropped_image.size:
        inpainted_crop = inpainted_crop.crop(
            (0, 0, crop_width, crop_height)
        )

    if feather_radius == 1:
        blend_mask = cropped_mask
    else:
        mask_array = np.asarray(cropped_mask, dtype=np.uint8)
        distances = cv2.distanceTransform(
            mask_array,
            cv2.DIST_L2,
            5
        )
        transition = np.clip(
            (distances - 1.0) / (feather_radius - 1.0),
            0.0,
            1.0
        )
        transition = transition * transition * (3.0 - 2.0 * transition)
        blend_mask = Image.fromarray(
            np.round(transition * 255).astype(np.uint8)
        )

    result = source.copy()
    result.paste(
        inpainted_crop,
        (crop_left, crop_top),
        blend_mask
    )
    return result


def load_easyocr_reader():
    global easyocr_reader

    with easyocr_lock:
        if easyocr_reader is None:
            print("Loading EasyOCR on CPU...")

            easyocr_reader = easyocr.Reader(
                ["en"],
                gpu=False,
                model_storage_directory=EASYOCR_MODEL_DIR,
                download_enabled=True
            )

            print("EasyOCR loaded successfully.")

    return easyocr_reader


# ==================================================
# SAFE FILE ACCESS
# ==================================================

def get_safe_upload_path(filename):
    if not filename or os.path.basename(filename) != filename:
        return None

    path = os.path.join(UPLOAD_FOLDER, filename)

    return path if os.path.isfile(path) else None


def get_safe_source_path(filename):
    if not filename or os.path.basename(filename) != filename:
        return None

    original_path = get_safe_upload_path(filename)

    if original_path:
        return original_path

    if filename.startswith("edited_") and filename.lower().endswith(".png"):
        edited_path = os.path.join(OUTPUT_FOLDER, filename)

        if os.path.isfile(edited_path):
            return edited_path

    return None


def get_safe_output_path(filename):
    if not filename or os.path.basename(filename) != filename:
        return None

    path = os.path.join(OUTPUT_FOLDER, filename)
    return path if os.path.isfile(path) else None


def get_requested_source(data):
    filename = data.get("source_filename") or data.get("filename")
    return filename, get_safe_source_path(filename)


# ==================================================
# OCR HELPERS
# ==================================================

def create_ocr_variants(image):
    original_width, original_height = image.size

    scale = 2 if max(original_width, original_height) < 1800 else 1

    if scale > 1:
        working = image.resize(
            (original_width * scale, original_height * scale),
            Image.Resampling.LANCZOS
        )
    else:
        working = image.copy()

    gray = ImageOps.grayscale(working)
    gray = ImageOps.autocontrast(gray, cutoff=1)
    gray = ImageEnhance.Contrast(gray).enhance(1.5)
    gray = gray.filter(
        ImageFilter.UnsharpMask(
            radius=1.5,
            percent=160,
            threshold=3
        )
    )

    return [
        (working, scale),
        (gray, scale),
        (ImageEnhance.Contrast(gray).enhance(1.4), scale)
    ]


def is_valid_ocr_word(word, confidence, width, height):
    word = str(word).strip()

    if not word or width <= 0 or height <= 0:
        return False

    cleaned = re.sub(r"\s+", "", word)

    if not cleaned:
        return False

    has_letter_or_number = any(c.isalnum() for c in cleaned)

    if not has_letter_or_number:
        return False

    return confidence >= 25 and height >= 4 and width >= 2


def recognize_text_crop(crop):
    try:
        variants = create_ocr_variants(crop)
        candidates = []

        for variant, scale in variants:
            data = pytesseract.image_to_data(
                variant,
                lang="eng",
                config="--oem 3 --psm 7",
                output_type=pytesseract.Output.DICT
            )

            words = []
            confidences = []

            for index, raw_text in enumerate(data["text"]):
                word = str(raw_text).strip()

                try:
                    confidence = float(data["conf"][index])
                except (ValueError, TypeError):
                    continue

                if confidence < 0 or not word:
                    continue

                word_width = int(data["width"][index] / scale)
                word_height = int(data["height"][index] / scale)

                if not is_valid_ocr_word(
                    word,
                    confidence,
                    word_width,
                    word_height
                ):
                    continue

                words.append(word)
                confidences.append(confidence)

            if words:
                candidates.append({
                    "text": " ".join(words),
                    "confidence": sum(confidences) / len(confidences)
                })

        if candidates:
            return max(
                candidates,
                key=lambda item: (
                    len(item["text"]) * 1.5 + item["confidence"]
                )
            )

    except Exception as error:
        app.logger.warning("Tesseract recognition failed: %s", error)

    return None


def box_from_easyocr(points, image_width, image_height):
    points = np.array(points, dtype=np.float32)

    x1 = max(0, int(np.floor(points[:, 0].min())))
    y1 = max(0, int(np.floor(points[:, 1].min())))
    x2 = min(image_width, int(np.ceil(points[:, 0].max())))
    y2 = min(image_height, int(np.ceil(points[:, 1].max())))

    return x1, y1, x2, y2


def intersection_over_smaller(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))

    return intersection / min(area_a, area_b)


def remove_duplicate_detections(detections):
    detections = sorted(
        detections,
        key=lambda item: (
            len(item["text"]),
            item["confidence"]
        ),
        reverse=True
    )

    unique = []

    for candidate in detections:
        candidate_box = (
            candidate["x"],
            candidate["y"],
            candidate["x"] + candidate["width"],
            candidate["y"] + candidate["height"]
        )

        duplicate_index = None

        for index, existing in enumerate(unique):
            existing_box = (
                existing["x"],
                existing["y"],
                existing["x"] + existing["width"],
                existing["y"] + existing["height"]
            )

            if intersection_over_smaller(
                candidate_box,
                existing_box
            ) >= 0.65:
                duplicate_index = index
                break

        if duplicate_index is None:
            unique.append(candidate)
        else:
            existing = unique[duplicate_index]

            candidate_score = (
                len(candidate["text"]) * 1.5
                + candidate["confidence"]
            )

            existing_score = (
                len(existing["text"]) * 1.5
                + existing["confidence"]
            )

            if candidate_score > existing_score:
                unique[duplicate_index] = candidate

    return unique


def run_ocr_passes(image):
    reader = load_easyocr_reader()

    image_width, image_height = image.size

    scale = 1
    working = image

    image_array = np.array(working.convert("RGB"))

    with easyocr_lock:
        results = reader.readtext(
          image_array,
          detail=1,
          paragraph=False,
          batch_size=1,
         text_threshold=0.45,
          low_text=0.25,
         link_threshold=0.25,
          canvas_size=1600,
         mag_ratio=1.5
        )

    detections = []

    for result in results:
        if len(result) < 3:
            continue

        points, easyocr_text, easyocr_confidence = result

        easyocr_text = str(easyocr_text).strip()

        if not easyocr_text:
            continue

        x1, y1, x2, y2 = box_from_easyocr(
            points,
            working.width,
            working.height
        )

        x = int(x1 / scale)
        y = int(y1 / scale)
        x2 = int(x2 / scale)
        y2 = int(y2 / scale)

        x = max(0, min(x, image_width - 1))
        y = max(0, min(y, image_height - 1))
        x2 = max(x + 1, min(x2, image_width))
        y2 = max(y + 1, min(y2, image_height))

        width = x2 - x
        height = y2 - y

        try:
            easyocr_confidence = float(easyocr_confidence) * 100
        except (TypeError, ValueError):
            continue

        if not is_valid_ocr_word(
            easyocr_text,
            easyocr_confidence,
            width,
            height
        ):
            continue

        crop_padding_x = max(2, int(width * 0.04))
        crop_padding_y = max(2, int(height * 0.08))

        crop_x1 = max(0, x - crop_padding_x)
        crop_y1 = max(0, y - crop_padding_y)
        crop_x2 = min(image_width, x2 + crop_padding_x)
        crop_y2 = min(image_height, y2 + crop_padding_y)

        crop = image.crop(
            (crop_x1, crop_y1, crop_x2, crop_y2)
        )

        tesseract_result = recognize_text_crop(crop)

        if tesseract_result:
            recognized_text = tesseract_result["text"]
            confidence = tesseract_result["confidence"]
        else:
            recognized_text = easyocr_text
            confidence = easyocr_confidence

        recognized_text = recognized_text.strip()

        if not is_valid_ocr_word(
            recognized_text,
            confidence,
            width,
            height
        ):
            continue

        alternatives = []

        if (
            easyocr_text.lower() != recognized_text.lower()
            and easyocr_text
        ):
            alternatives.append(easyocr_text)

        original_color = estimate_text_color(
            image, x, y, width, height
        )

        detections.append({
            "text": recognized_text,
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "confidence": round(float(confidence), 2),
            "alternatives": alternatives,
            "needs_review": float(confidence) < 55,
            "easyocr_text": easyocr_text,
            "original_color": "#{:02X}{:02X}{:02X}".format(*original_color)
        })

    return remove_duplicate_detections(detections)


# ==================================================
# MANUAL TEXT STYLE EDITOR
# ==================================================

FONT_FILES = {
    "Arial": {
        "normal": {
            "normal": "arial.ttf",
            "italic": "ariali.ttf",
            "oblique": "ariali.ttf"
        },
        "bold": {
            "normal": "arialbd.ttf",
            "italic": "arialbi.ttf",
            "oblique": "arialbi.ttf"
        },
        "extra-bold": {
            "normal": "arialbd.ttf",
            "italic": "arialbi.ttf",
            "oblique": "arialbi.ttf"
        }
    },
    "Calibri": {
        "normal": {
            "normal": "calibri.ttf",
            "italic": "calibrii.ttf",
            "oblique": "calibrii.ttf"
        },
        "bold": {
            "normal": "calibrib.ttf",
            "italic": "calibriz.ttf",
            "oblique": "calibriz.ttf"
        },
        "extra-bold": {
            "normal": "calibrib.ttf",
            "italic": "calibriz.ttf",
            "oblique": "calibriz.ttf"
        }
    },
    "Georgia": {
        "normal": {
            "normal": "georgia.ttf",
            "italic": "georgiai.ttf",
            "oblique": "georgiai.ttf"
        },
        "bold": {
            "normal": "georgiab.ttf",
            "italic": "georgiaz.ttf",
            "oblique": "georgiaz.ttf"
        },
        "extra-bold": {
            "normal": "georgiab.ttf",
            "italic": "georgiaz.ttf",
            "oblique": "georgiaz.ttf"
        }
    },
    "Times New Roman": {
        "normal": {
            "normal": "times.ttf",
            "italic": "timesi.ttf",
            "oblique": "timesi.ttf"
        },
        "bold": {
            "normal": "timesbd.ttf",
            "italic": "timesbi.ttf",
            "oblique": "timesbi.ttf"
        },
        "extra-bold": {
            "normal": "timesbd.ttf",
            "italic": "timesbi.ttf",
            "oblique": "timesbi.ttf"
        }
    },
    "Verdana": {
        "normal": {
            "normal": "verdana.ttf",
            "italic": "verdanai.ttf",
            "oblique": "verdanai.ttf"
        },
        "bold": {
            "normal": "verdanab.ttf",
            "italic": "verdanaz.ttf",
            "oblique": "verdanaz.ttf"
        },
        "extra-bold": {
            "normal": "verdanab.ttf",
            "italic": "verdanaz.ttf",
            "oblique": "verdanaz.ttf"
        }
    },
    "Impact": {
        "normal": {
            "normal": "impact.ttf",
            "italic": "impact.ttf",
            "oblique": "impact.ttf"
        },
        "bold": {
            "normal": "impact.ttf",
            "italic": "impact.ttf",
            "oblique": "impact.ttf"
        },
        "extra-bold": {
            "normal": "impact.ttf",
            "italic": "impact.ttf",
            "oblique": "impact.ttf"
        }
    },
    "Comic Sans MS": {
        "normal": {
            "normal": "comic.ttf",
            "italic": "comici.ttf",
            "oblique": "comici.ttf"
        },
        "bold": {
            "normal": "comicbd.ttf",
            "italic": "comicz.ttf",
            "oblique": "comicz.ttf"
        },
        "extra-bold": {
            "normal": "comicbd.ttf",
            "italic": "comicz.ttf",
            "oblique": "comicz.ttf"
        }
    },
    "Papyrus": {
        "normal": {
            "normal": "PAPYRUS.TTF",
            "italic": "PAPYRUS.TTF",
            "oblique": "PAPYRUS.TTF"
        },
        "bold": {
            "normal": "PAPYRUS.TTF",
            "italic": "PAPYRUS.TTF",
            "oblique": "PAPYRUS.TTF"
        },
        "extra-bold": {
            "normal": "PAPYRUS.TTF",
            "italic": "PAPYRUS.TTF",
            "oblique": "PAPYRUS.TTF"
        }
    },
    "Gabriola": {
        "normal": {
            "normal": "Gabriola.ttf",
            "italic": "Gabriola.ttf",
            "oblique": "Gabriola.ttf"
        },
        "bold": {
            "normal": "Gabriola.ttf",
            "italic": "Gabriola.ttf",
            "oblique": "Gabriola.ttf"
        },
        "extra-bold": {
            "normal": "Gabriola.ttf",
            "italic": "Gabriola.ttf",
            "oblique": "Gabriola.ttf"
        }
    },
    "Brush Script MT": {
        "normal": {
            "normal": "BRUSHSCI.TTF",
            "italic": "BRUSHSCI.TTF",
            "oblique": "BRUSHSCI.TTF"
        },
        "bold": {
            "normal": "BRUSHSCI.TTF",
            "italic": "BRUSHSCI.TTF",
            "oblique": "BRUSHSCI.TTF"
        },
        "extra-bold": {
            "normal": "BRUSHSCI.TTF",
            "italic": "BRUSHSCI.TTF",
            "oblique": "BRUSHSCI.TTF"
        }
    },
    "Chiller": {
        "normal": {
            "normal": "CHILLER.TTF",
            "italic": "CHILLER.TTF",
            "oblique": "CHILLER.TTF"
        },
        "bold": {
            "normal": "CHILLER.TTF",
            "italic": "CHILLER.TTF",
            "oblique": "CHILLER.TTF"
        },
        "extra-bold": {
            "normal": "CHILLER.TTF",
            "italic": "CHILLER.TTF",
            "oblique": "CHILLER.TTF"
        }
    }
}


def get_replacement_font(
    font_family,
    font_weight,
    font_style,
    font_size,
    strict=False
):
    if font_family not in FONT_FILES:
        if strict:
            raise ValueError("Unsupported font family")
        font_family = "Arial"

    if font_weight not in ("normal", "bold", "extra-bold"):
        if strict:
            raise ValueError("Unsupported font weight")
        font_weight = "normal"

    if font_style not in ("normal", "italic", "oblique"):
        if strict:
            raise ValueError("Unsupported font style")
        font_style = "normal"

    filename = FONT_FILES[font_family][font_weight][font_style]
    font_path = os.path.join(WINDOWS_FONT_DIR, filename)

    try:
        return ImageFont.truetype(font_path, font_size)
    except OSError:
        if strict:
            raise

        fallback = os.path.join(WINDOWS_FONT_DIR, "arial.ttf")

        try:
            return ImageFont.truetype(fallback, font_size)
        except OSError:
            return ImageFont.load_default()


def parse_hex_color(value, fallback):
    if not isinstance(value, str):
        return fallback

    value = value.strip()

    if not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        return fallback

    return tuple(
        int(value[index:index + 2], 16)
        for index in (1, 3, 5)
    )


def estimate_text_color(image, x, y, width, height):
    crop = image.crop(
        (x, y, x + width, y + height)
    ).convert("RGB")

    pixels = np.array(crop, dtype=np.uint8)

    if pixels.size == 0:
        return (0, 0, 0)

    gray = np.array(crop.convert("L"), dtype=np.uint8)

    background = float(np.median(gray))
    difference = np.abs(gray.astype(np.float32) - background)

    threshold = max(18, float(np.percentile(difference, 65)))
    mask = difference >= threshold

    if not np.any(mask):
        return (0, 0, 0)

    text_pixels = pixels[mask]

    quantized = (text_pixels // 16) * 16
    colors, counts = np.unique(
        quantized,
        axis=0,
        return_counts=True
    )

    dominant = colors[int(np.argmax(counts))]
    return tuple(int(min(255, value + 8)) for value in dominant)


def measure_tracked_line(draw, text, font, letter_spacing):
    if letter_spacing == 0:
        return max(0, draw.textlength(text, font=font))

    width = 0.0

    for index, character in enumerate(text):
        width += draw.textlength(character, font=font)

        if index < len(text) - 1:
            width += letter_spacing

    return max(0, width)


def draw_tracked_line(
    draw,
    text,
    x,
    y,
    font,
    fill,
    letter_spacing,
    stroke_width=0,
    stroke_fill=None
):
    if letter_spacing == 0:
        draw.text(
            (round(x), round(y)),
            text,
            font=font,
            fill=fill,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill
        )
        return

    cursor_x = float(x)

    for index, character in enumerate(text):
        draw.text(
            (round(cursor_x), round(y)),
            character,
            font=font,
            fill=fill,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill
        )

        cursor_x += draw.textlength(character, font=font)

        if index < len(text) - 1:
            cursor_x += letter_spacing


def measure_text_block(draw, lines, font, letter_spacing, line_spacing):
    widths = [
        measure_tracked_line(draw, line, font, letter_spacing)
        for line in lines
    ]

    ascent, descent = font.getmetrics()
    line_height = max(1, ascent + descent + line_spacing)

    return (
        max(widths, default=0),
        max(1, line_height * len(lines)),
        widths,
        line_height
    )


def measure_glyph_text_block(
    draw,
    lines,
    font,
    letter_spacing,
    line_spacing
):
    widths = []
    line_bounds = []
    line_heights = []

    for line in lines:
        if letter_spacing == 0:
            bounds = draw.textbbox((0, 0), line, font=font)
        else:
            cursor_x = 0
            bounds = None

            for index, character in enumerate(line):
                character_bounds = draw.textbbox(
                    (cursor_x, 0),
                    character,
                    font=font
                )

                if bounds is None:
                    bounds = character_bounds
                else:
                    bounds = (
                        min(bounds[0], character_bounds[0]),
                        min(bounds[1], character_bounds[1]),
                        max(bounds[2], character_bounds[2]),
                        max(bounds[3], character_bounds[3])
                    )

                cursor_x += draw.textlength(character, font=font)

                if index < len(line) - 1:
                    cursor_x += letter_spacing

            if bounds is None:
                bounds = (0, 0, 0, 1)

        widths.append(max(0, bounds[2] - bounds[0]))
        line_bounds.append(bounds)
        line_heights.append(max(1, bounds[3] - bounds[1]))

    block_height = (
        sum(line_heights)
        + line_spacing * max(0, len(lines) - 1)
    )

    return (
        max(widths, default=0),
        max(1, block_height),
        widths,
        line_bounds,
        line_heights
    )



def draw_styled_text(
    image,
    text,
    box,
    font,
    text_color,
    text_align,
    letter_spacing,
    text_effect,
    outline_color,
    outline_width,
    shadow_color,
    shadow_blur,
    font_weight,
    vertical_scale=100,
    fit_to_box=True,
    glyph_bounds=False,
    in_place=False
):
    x, y, box_width, box_height = box

    vertical_scale = max(50, min(200, int(vertical_scale)))
    lines = (text.splitlines() or [text])[:30]

    measure_image = Image.new("RGB", (1, 1))
    measure_draw = ImageDraw.Draw(measure_image)

    selected_font = None
    selected_measurements = None
    starting_size = max(1, int(getattr(font, "size", 20)))

    candidate_sizes = (
        range(starting_size, 0, -1)
        if fit_to_box else (starting_size,)
    )

    for size in candidate_sizes:
        try:
            if hasattr(font, "font_variant"):
                candidate_font = font.font_variant(size=size)
            else:
                candidate_font = get_replacement_font(
                    "Arial", font_weight, "normal", size
                )
        except Exception:
            candidate_font = get_replacement_font(
                "Arial", font_weight, "normal", size
            )

        line_spacing = max(1, int(size * 0.12))

        if glyph_bounds:
            (
                block_width,
                block_height,
                line_widths,
                line_bounds,
                line_heights
            ) = measure_glyph_text_block(
                measure_draw, lines, candidate_font,
                letter_spacing, line_spacing
            )
            line_height = None
        else:
            block_width, block_height, line_widths, line_height = (
                measure_text_block(
                    measure_draw, lines, candidate_font,
                    letter_spacing, line_spacing
                )
            )
            line_bounds = None
            line_heights = None

        scaled_height = int(block_height * vertical_scale / 100)

        extra_width = 0
        extra_height = 0

        if text_effect == "outline":
            extra_width = outline_width * 2
            extra_height = outline_width * 2
        elif font_weight == "extra-bold":
            extra_width = 2
            extra_height = 2

        if (
            block_width + extra_width <= box_width - 2
            and scaled_height + extra_height <= box_height - 2
        ):
            selected_font = candidate_font
            selected_measurements = (
                block_width, block_height, line_widths,
                line_height, line_spacing, line_bounds, line_heights
            )
            break

    if selected_font is None:
        if not fit_to_box:
            raise ValueError(
                "Replacement text does not fit at the preserved font size. "
                "Use shorter text or explicitly choose a smaller font size."
            )

        raise ValueError(
            "The replacement text is too long or too tall for this region. "
            "Use shorter text, reduce letter height, or select a larger region."
        )

    font = selected_font

    (
        block_width, block_height, line_widths,
        line_height, line_spacing, line_bounds, line_heights
    ) = selected_measurements

    start_y = y + (box_height - block_height) / 2
    line_origins = []
    line_y_offset = 0

    for index, line in enumerate(lines):
        line_width = line_widths[index]

        if glyph_bounds:
            line_left, line_top, line_right, _ = line_bounds[index]

            if text_align == "left":
                glyph_x = x
            elif text_align == "right":
                glyph_x = x + box_width - line_width
            else:
                glyph_x = x + (box_width - line_width) / 2

            line_x = glyph_x - line_left
            line_y = start_y + line_y_offset - line_top
            line_y_offset += line_heights[index] + line_spacing
        else:
            if text_align == "left":
                line_x = x
            elif text_align == "right":
                line_x = x + box_width - line_width
            else:
                line_x = x + (box_width - line_width) / 2

            line_y = start_y + index * line_height

        line_origins.append((line_x, line_y))

    margin = max(
        8,
        int(outline_width) + 4,
        int(shadow_blur) * 3 + 6
    )

    crop_left = max(0, int(x) - margin)
    crop_top = max(0, int(y) - margin)
    crop_right = min(image.width, int(x + box_width) + margin)
    crop_bottom = min(image.height, int(y + box_height) + margin)

    if crop_right <= crop_left or crop_bottom <= crop_top:
        raise ValueError("Invalid text drawing region.")

    crop_box = (crop_left, crop_top, crop_right, crop_bottom)

    base_crop = image.crop(crop_box).convert("RGBA")
    local_width, local_height = base_crop.size

    stroke_width = 1 if font_weight == "extra-bold" else 0
    stroke_fill = text_color

    if text_effect == "outline":
        stroke_width = outline_width
        stroke_fill = outline_color

    if text_effect == "shadow":
        shadow_layer = Image.new(
            "RGBA", (local_width, local_height), (0, 0, 0, 0)
        )
        shadow_draw = ImageDraw.Draw(shadow_layer)

        for index, line in enumerate(lines):
            line_x, line_y = line_origins[index]

            draw_tracked_line(
                shadow_draw,
                line,
                line_x - crop_left + 2,
                line_y - crop_top + 2,
                font,
                shadow_color,
                letter_spacing
            )

        if shadow_blur:
            shadow_layer = shadow_layer.filter(
                ImageFilter.GaussianBlur(shadow_blur)
            )

        base_crop = Image.alpha_composite(
            base_crop, shadow_layer
        )

        del shadow_layer

    text_layer = Image.new(
        "RGBA", (local_width, local_height), (0, 0, 0, 0)
    )
    text_draw = ImageDraw.Draw(text_layer)

    for index, line in enumerate(lines):
        line_x, line_y = line_origins[index]

        draw_tracked_line(
            text_draw,
            line,
            line_x - crop_left,
            line_y - crop_top,
            font,
            text_color,
            letter_spacing,
            stroke_width,
            stroke_fill
        )

    if vertical_scale != 100:
        alpha = text_layer.getchannel("A")
        bbox = alpha.getbbox()

        if bbox:
            text_crop = text_layer.crop(bbox)

            new_height = max(
                1,
                int(round(text_crop.height * vertical_scale / 100))
            )

            text_crop = text_crop.resize(
                (text_crop.width, new_height),
                Image.Resampling.LANCZOS
            )

            text_layer = Image.new(
                "RGBA",
                (local_width, local_height),
                (0, 0, 0, 0)
            )

            paste_x = bbox[0]
            paste_y = (
                int(y) - crop_top
                + (box_height - new_height) // 2
            )

            destination_x1 = max(0, paste_x)
            destination_y1 = max(0, paste_y)
            destination_x2 = min(
                local_width, paste_x + text_crop.width
            )
            destination_y2 = min(
                local_height, paste_y + text_crop.height
            )

            if (
                destination_x2 > destination_x1
                and destination_y2 > destination_y1
            ):
                clipped_crop = text_crop.crop((
                    destination_x1 - paste_x,
                    destination_y1 - paste_y,
                    destination_x2 - paste_x,
                    destination_y2 - paste_y
                ))

                text_layer.alpha_composite(
                    clipped_crop,
                    (destination_x1, destination_y1)
                )

    final_crop = Image.alpha_composite(
        base_crop, text_layer
    ).convert("RGB")

    result = image if in_place else image.copy()
    result.paste(final_crop, (crop_left, crop_top))

    return result

def render_inline_text(image, text, box, style, preserve_font_size=False):
    font = get_replacement_font(
        style["font_family"],
        style["font_weight"],
        style["font_style"],
        style["font_size"],
        strict=True
    )

    return draw_styled_text(
        image=image,
        text=text,
        box=box,
        font=font,
        text_color=parse_hex_color(style["font_color"], (34, 34, 34)),
        text_align=style["text_align"],
        letter_spacing=style["letter_spacing"],
        text_effect=style["text_effect"],
        outline_color=parse_hex_color(
            style["outline_color"],
            (255, 255, 255)
        ),
        outline_width=style["outline_width"],
        shadow_color=parse_hex_color(
            style["shadow_color"],
            (0, 0, 0)
        ),
        shadow_blur=style["shadow_blur"],
        font_weight=style["font_weight"],
        vertical_scale=style["vertical_scale"],
        fit_to_box=not preserve_font_size,
        glyph_bounds=True,
        in_place=True
    )


# ==================================================
# AUTOMATIC FONT ESTIMATION FOR INLINE EDITING
# ==================================================

def normalize_glyph_shape(mask):
    foreground = np.asarray(mask, dtype=bool)
    rows, columns = np.where(foreground)

    if not len(columns):
        return None, 0, 0

    left = int(columns.min())
    top = int(rows.min())
    right = int(columns.max()) + 1
    bottom = int(rows.max()) + 1
    tight_mask = foreground[top:bottom, left:right]
    normalized = Image.fromarray(
        tight_mask.astype(np.uint8) * 255,
        mode="L"
    ).resize((96, 48), Image.Resampling.BILINEAR)

    return (
        np.asarray(normalized, dtype=np.uint8) >= 128,
        right - left,
        bottom - top
    )


def estimate_matching_font(
    original,
    x,
    y,
    width,
    height,
    text_hint=None
):
    crop = original.crop(
        (x, y, x + width, y + height)
    ).convert("RGB")

    original_text = str(text_hint or "").strip()

    if not original_text:
        ocr_result = recognize_text_crop(crop)
        original_text = (
            str(ocr_result.get("text", "")).strip()
            if ocr_result
            else ""
        )

    if not original_text:
        raise ValueError(
            "Could not recognize the original text to estimate its font."
        )

    glyph_color = np.asarray(
        estimate_text_color(original, x, y, width, height),
        dtype=np.float32
    )
    crop_pixels = np.asarray(crop, dtype=np.float32)
    background_color = np.median(
        crop_pixels.reshape(-1, 3),
        axis=0
    )
    contrast = float(np.linalg.norm(glyph_color - background_color))
    observed_shape = None

    if contrast >= 30:
        color_distance = np.linalg.norm(
            crop_pixels - glyph_color,
            axis=2
        )
        foreground = color_distance <= max(
            18,
            min(96, contrast * 0.55)
        )
        foreground_ratio = float(np.mean(foreground))

        if 0.002 <= foreground_ratio <= 0.7:
            observed_shape, shape_width, shape_height = normalize_glyph_shape(
                foreground
            )

            if observed_shape is not None:
                measured_width = shape_width
                measured_height = shape_height

    try:
        ocr_data = pytesseract.image_to_data(
            crop,
            lang="eng",
            config="--oem 3 --psm 7",
            output_type=pytesseract.Output.DICT
        )

        text_boxes = []

        for index, word in enumerate(ocr_data["text"]):
            word = str(word).strip()

            if not word:
                continue

            try:
                confidence = float(ocr_data["conf"][index])
            except (ValueError, TypeError):
                continue

            if confidence < 0:
                continue

            left = int(ocr_data["left"][index])
            top = int(ocr_data["top"][index])
            right = left + int(ocr_data["width"][index])
            bottom = top + int(ocr_data["height"][index])

            text_boxes.append((left, top, right, bottom))

        if text_boxes:
            text_left = min(box[0] for box in text_boxes)
            text_top = min(box[1] for box in text_boxes)
            text_right = max(box[2] for box in text_boxes)
            text_bottom = max(box[3] for box in text_boxes)

            measured_width = max(1, text_right - text_left)
            measured_height = max(1, text_bottom - text_top)
        else:
            measured_width = max(1, int(width * 0.85))
            measured_height = max(1, int(height * 0.70))

    except Exception:
        measured_width = max(1, int(width * 0.85))
        measured_height = max(1, int(height * 0.70))

    if observed_shape is not None:
        measured_width = shape_width
        measured_height = shape_height

    measure_image = Image.new("RGB", (1, 1))
    draw = ImageDraw.Draw(measure_image)

    font_candidates = []

    for family in FONT_FILES:
        for weight in ("normal", "bold"):
            for style in ("normal", "italic"):
                best_size = max(8, min(300, int(measured_height * 1.25)))

                for size in range(
                    max(8, best_size - 12),
                    min(301, best_size + 13)
                ):
                    try:
                        candidate = get_replacement_font(
                            family,
                            weight,
                            style,
                            size,
                            strict=True
                        )
                    except OSError:
                        continue

                    bbox = draw.textbbox(
                        (0, 0),
                        original_text,
                        font=candidate
                    )

                    candidate_width = max(1, bbox[2] - bbox[0])
                    candidate_height = max(1, bbox[3] - bbox[1])

                    width_difference = abs(
                        candidate_width - measured_width
                    ) / measured_width

                    height_difference = abs(
                        candidate_height - measured_height
                    ) / measured_height

                    geometry_score = (
                        width_difference * 0.55
                        + height_difference * 0.45
                    )
                    score = geometry_score

                    if observed_shape is not None:
                        candidate_mask = Image.new(
                            "L",
                            (candidate_width, candidate_height),
                            0
                        )
                        ImageDraw.Draw(candidate_mask).text(
                            (-bbox[0], -bbox[1]),
                            original_text,
                            font=candidate,
                            fill=255
                        )
                        candidate_shape, _, _ = normalize_glyph_shape(
                            np.asarray(candidate_mask) >= 128
                        )

                        if candidate_shape is not None:
                            intersection = np.logical_and(
                                observed_shape,
                                candidate_shape
                            ).sum()
                            union = np.logical_or(
                                observed_shape,
                                candidate_shape
                            ).sum()
                            shape_difference = 1 - (
                                intersection / max(1, union)
                            )
                            score = (
                                geometry_score * 0.35
                                + shape_difference * 0.65
                            )

                    font_candidates.append({
                        "score": score,
                        "family": family,
                        "weight": weight,
                        "style": style,
                        "size": size
                    })

    if not font_candidates:
        raise ValueError(
            "No supported font files are available to estimate the original style."
        )

    best = min(
        font_candidates,
        key=lambda item: item["score"]
    )

    return (
        best["family"],
        best["weight"],
        best["style"],
        best["size"]
    )


# ==================================================
# HOME
# ==================================================

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "PixelMind API is running",
        "status": "success"
    })


# ==================================================
# IMAGE UPLOAD
# ==================================================

@app.route("/api/upload", methods=["POST"])
def upload_image():
    if "image" not in request.files:
        return jsonify({"error": "No image was provided"}), 400

    file = request.files["image"]

    if not file.filename:
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported image format"}), 400

    filename = secure_filename(file.filename)

    if not filename:
        return jsonify({"error": "Invalid filename"}), 400

    extension = os.path.splitext(filename)[1].lower()
    unique_id = uuid.uuid4().hex

    if extension in {".eps", ".tif", ".tiff"}:
        temporary_filename = f"{unique_id}{extension}"
        temporary_path = os.path.join(
            UPLOAD_FOLDER, temporary_filename
        )

        output_filename = f"{unique_id}.png"
        output_path = os.path.join(UPLOAD_FOLDER, output_filename)

        try:
            file.save(temporary_path)

            with open_image(temporary_path) as source:
                source.seek(0)
                converted_image = source.convert("RGB")
                converted_image.save(output_path, format="PNG")

            image_info = get_image_info(output_path)

            return jsonify({
                "status": "success",
                "message": (
                    f"{extension.upper()} image converted to PNG successfully"
                ),
                "filename": output_filename,
                "image_url": f"/api/uploads/{output_filename}",
                "image_info": image_info
            }), 201

        except ImagePixelLimitError as error:
            if os.path.exists(output_path):
                os.remove(output_path)

            return jsonify({"error": str(error)}), 400

        except Exception as error:
            if os.path.exists(output_path):
                os.remove(output_path)

            return jsonify({
                "error": (
                    "Image conversion failed. "
                    "For EPS files, check Ghostscript installation. "
                    f"Details: {str(error)}"
                )
            }), 400

        finally:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)

    unique_filename = f"{unique_id}{extension}"
    file_path = os.path.join(UPLOAD_FOLDER, unique_filename)

    try:
        file.save(file_path)
        image_info = get_image_info(file_path)

    except ImagePixelLimitError as error:
        if os.path.exists(file_path):
            os.remove(file_path)

        return jsonify({"error": str(error)}), 400

    except Exception:
        app.logger.exception(
            "Image upload failed while saving or validating %s",
            unique_filename
        )

        if os.path.exists(file_path):
            os.remove(file_path)

        return jsonify({"error": "Invalid image file"}), 400

    return jsonify({
        "status": "success",
        "message": "Image uploaded successfully",
        "filename": unique_filename,
        "image_url": f"/api/uploads/{unique_filename}",
        "image_info": image_info
    }), 201


@app.route("/api/uploads/<filename>", methods=["GET"])
def get_uploaded_image(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


# ==================================================
# OCR TEXT DETECTION
# ==================================================

@app.route("/api/preservation/detect", methods=["POST"])
def detect_text():
    data = request.get_json(silent=True) or {}
    filename = data.get("filename", "")

    file_path = get_safe_source_path(filename)

    if not file_path:
        return jsonify({"error": "Working image not found"}), 404

    try:
        with Image.open(file_path) as source:
            image = source.convert("RGB")

        image_width, image_height = image.size

        print("Running EasyOCR detection and Tesseract recognition...")

        detected_text = run_ocr_passes(image)

        detected_text.sort(
            key=lambda item: (item["y"], item["x"])
        )

        print(
            f"OCR completed. Detected {len(detected_text)} text regions."
        )

        return jsonify({
            "status": "success",
            "filename": filename,
            "image_width": image_width,
            "image_height": image_height,
            "text_count": len(detected_text),
            "detected_text": detected_text
        })

    except Exception as error:
        app.logger.exception("Text detection failed")

        return jsonify({
            "error": "Text detection failed",
            "details": str(error)
        }), 500


# ==================================================
# TEXT REPLACEMENT
# ==================================================

@app.route("/api/preservation/replace", methods=["POST"])
def replace_text():
    data = request.get_json(silent=True) or {}
    restoration_mode = parse_restoration_mode(data)

    if restoration_mode is None:
        return jsonify({"error": "Invalid restoration mode"}), 400

    filename = data.get("filename") or data.get("source_filename")
    replacement_text = str(
        data.get("replacement_text", "")
    ).strip()

    if not filename:
        return jsonify({"error": "Image filename is required"}), 400

    if not replacement_text:
        return jsonify({"error": "Replacement text cannot be empty"}), 400

    try:
        x = int(data.get("x"))
        y = int(data.get("y"))
        width = int(data.get("width"))
        height = int(data.get("height"))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid text region coordinates"}), 400

    if width <= 0 or height <= 0:
        return jsonify({"error": "Invalid text region dimensions"}), 400

    file_path = get_safe_source_path(filename)

    if not file_path:
        return jsonify({"error": "Working image not found"}), 404

    font_family = str(data.get("font_family", "Arial"))
    font_weight = str(data.get("font_weight", "normal"))
    font_style = str(data.get("font_style", "normal"))
    text_align = str(data.get("text_align", "center"))
    text_effect = str(data.get("text_effect", "none"))

    if font_family not in FONT_FILES:
        return jsonify({"error": "Unsupported font family"}), 400

    if font_weight not in ("normal", "bold", "extra-bold"):
        return jsonify({"error": "Invalid font weight"}), 400

    if font_style not in ("normal", "italic", "oblique"):
        return jsonify({"error": "Invalid font style"}), 400

    if text_align not in ("left", "center", "right"):
        return jsonify({"error": "Invalid text alignment"}), 400

    if text_effect not in ("none", "outline", "shadow"):
        return jsonify({"error": "Invalid text effect"}), 400

    try:
        requested_font_size = int(data.get("font_size", 0))
        letter_spacing = int(data.get("letter_spacing", 0))
        vertical_scale = int(data.get("vertical_scale", 100))
        outline_width = int(data.get("outline_width", 2))
        shadow_blur = int(data.get("shadow_blur", 3))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid text style values"}), 400

    if not 0 <= requested_font_size <= 300:
        return jsonify({"error": "Font size must be between 0 and 300"}), 400

    if not 50 <= vertical_scale <= 200:
        return jsonify({"error": "Letter height must be between 50 and 200"}), 400

    letter_spacing = max(-5, min(30, letter_spacing))
    outline_width = max(1, min(8, outline_width))
    shadow_blur = max(0, min(15, shadow_blur))

    try:
        with Image.open(file_path) as source:
            original = source.convert("RGB")

        image_width, image_height = original.size

        if (
            x < 0 or y < 0
            or x >= image_width or y >= image_height
        ):
            return jsonify({
                "error": "Text region is outside the image"
            }), 400

        x2 = min(image_width, x + width)
        y2 = min(image_height, y + height)

        box_width = x2 - x
        box_height = y2 - y

        if box_width <= 0 or box_height <= 0:
            return jsonify({"error": "Invalid text region"}), 400

        fallback_color = estimate_text_color(
            original,
            x,
            y,
            box_width,
            box_height
        )

        text_color = parse_hex_color(
            data.get("font_color"),
            fallback_color
        )

        outline_color = parse_hex_color(
            data.get("outline_color"),
            (255, 255, 255)
        )

        shadow_color = parse_hex_color(
            data.get("shadow_color"),
            (0, 0, 0)
        )

        padding_x = max(3, int(box_width * 0.06))
        padding_y = max(3, int(box_height * 0.18))

        mask = Image.new("L", original.size, 0)
        mask_draw = ImageDraw.Draw(mask)

        mask_draw.rectangle(
            (
                max(0, x - padding_x),
                max(0, y - padding_y),
                min(image_width, x2 + padding_x),
                min(image_height, y2 + padding_y)
            ),
            fill=255
        )

        print(f"Removing old text with {restoration_mode} restoration...")
        cleaned_image = inpaint_background(
            original,
            mask,
            restoration_mode=restoration_mode
        )

        if requested_font_size == 0:
            font_size = max(
                8,
                min(300, int(box_height * 0.85))
            )
        else:
            font_size = requested_font_size

        lines = (replacement_text.splitlines() or [replacement_text])[:30]

        measure_image = Image.new("RGB", (1, 1))
        measure_draw = ImageDraw.Draw(measure_image)

        selected_font = None
        selected_size = None

        for size in range(font_size, 0, -1):
            candidate = get_replacement_font(
                font_family,
                font_weight,
                font_style,
                size
            )

            candidate_line_spacing = max(1, int(size * 0.12))

            measured_width, measured_height, _, _ = measure_text_block(
                measure_draw,
                lines,
                candidate,
                letter_spacing,
                candidate_line_spacing
            )

            scaled_height = int(measured_height * vertical_scale / 100)

            effect_padding = 0

            if text_effect == "outline":
                effect_padding = outline_width * 2
            elif font_weight == "extra-bold":
                effect_padding = 2

            if (
                measured_width + effect_padding <= box_width - 2
                and scaled_height + effect_padding <= box_height - 2
            ):
                selected_font = candidate
                selected_size = size
                break

        if selected_font is None:
            return jsonify({
                "error": (
                    "The replacement text is too long or too tall for this region. "
                    "Use shorter text, reduce letter height, or select a larger region."
                )
            }), 400

        font = selected_font
        font_size = selected_size

        cleaned_image = draw_styled_text(
            image=cleaned_image,
            text=replacement_text,
            box=(x, y, box_width, box_height),
            font=font,
            text_color=text_color,
            text_align=text_align,
            letter_spacing=letter_spacing,
            text_effect=text_effect,
            outline_color=outline_color,
            outline_width=outline_width,
            shadow_color=shadow_color,
            shadow_blur=shadow_blur,
            font_weight=font_weight,
            vertical_scale=vertical_scale
        )

        output_filename = f"edited_{uuid.uuid4().hex}.png"
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)

        cleaned_image.save(output_path, format="PNG")

        output_url = f"/api/outputs/{output_filename}"

        return jsonify({
            "status": "success",
            "message": "Text replacement completed",
            "source_filename": filename,
            "edited_filename": output_filename,
            "edited_url": output_url,
            "output_filename": output_filename,
            "output_url": output_url,
            "applied_style": {
                "font_family": font_family,
                "font_size": font_size,
                "font_color": data.get("font_color"),
                "font_weight": font_weight,
                "font_style": font_style,
                "text_align": text_align,
                "letter_spacing": letter_spacing,
                "vertical_scale": vertical_scale,
                "text_effect": text_effect
            }
        })

    except LineartModelUnavailable as error:
        app.logger.warning("Illustration restoration unavailable: %s", error)
        return jsonify({"error": str(error)}), 503
    except Exception as error:
        app.logger.exception("Text replacement failed")

        return jsonify({
            "error": "Text replacement failed",
            "details": str(error)
        }), 500


# ==================================================
# ADD NEW TEXT WITHOUT REPLACING EXISTING CONTENT
# ==================================================

@app.route("/api/preservation/add-text", methods=["POST"])
def add_new_text():
    data = request.get_json(silent=True) or {}

    filename = data.get("filename")
    new_text = str(data.get("text", "")).strip()

    if not filename:
        return jsonify({"error": "Image filename is required"}), 400

    if not new_text:
        return jsonify({"error": "Text cannot be empty"}), 400

    try:
        x = int(data.get("x"))
        y = int(data.get("y"))
        width = int(data.get("width"))
        height = int(data.get("height"))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid text box coordinates"}), 400

    if width <= 0 or height <= 0:
        return jsonify({"error": "Invalid text box dimensions"}), 400

    file_path = get_safe_source_path(filename)

    if not file_path:
        return jsonify({"error": "Working image not found"}), 404

    font_family = str(data.get("font_family", "Arial"))
    font_weight = str(data.get("font_weight", "normal"))
    font_style = str(data.get("font_style", "normal"))
    text_align = str(data.get("text_align", "center"))
    text_effect = str(data.get("text_effect", "none"))

    if font_family not in FONT_FILES:
        return jsonify({"error": "Unsupported font family"}), 400

    if font_weight not in ("normal", "bold", "extra-bold"):
        return jsonify({"error": "Invalid font weight"}), 400

    if font_style not in ("normal", "italic", "oblique"):
        return jsonify({"error": "Invalid font style"}), 400

    if text_align not in ("left", "center", "right"):
        return jsonify({"error": "Invalid text alignment"}), 400

    if text_effect not in ("none", "outline", "shadow"):
        return jsonify({"error": "Invalid text effect"}), 400

    try:
        font_size = int(data.get("font_size", 40))
        letter_spacing = int(data.get("letter_spacing", 0))
        vertical_scale = int(data.get("vertical_scale", 100))
        outline_width = int(data.get("outline_width", 2))
        shadow_blur = int(data.get("shadow_blur", 3))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid text style values"}), 400

    if not 1 <= font_size <= 300:
        return jsonify({"error": "Font size must be between 1 and 300"}), 400

    if not 50 <= vertical_scale <= 200:
        return jsonify({"error": "Vertical scale must be between 50 and 200"}), 400

    letter_spacing = max(-5, min(30, letter_spacing))
    outline_width = max(1, min(8, outline_width))
    shadow_blur = max(0, min(15, shadow_blur))

    try:
        with Image.open(file_path) as source:
            original = source.convert("RGB")

        image_width, image_height = original.size

        if (
            x < 0 or y < 0
            or x >= image_width or y >= image_height
        ):
            return jsonify({"error": "Text box is outside the image"}), 400

        box_width = min(width, image_width - x)
        box_height = min(height, image_height - y)

        text_color = parse_hex_color(
            data.get("font_color"),
            (34, 34, 34)
        )

        outline_color = parse_hex_color(
            data.get("outline_color"),
            (255, 255, 255)
        )

        shadow_color = parse_hex_color(
            data.get("shadow_color"),
            (0, 0, 0)
        )

        font = get_replacement_font(
            font_family,
            font_weight,
            font_style,
            font_size
        )

        result_image = draw_styled_text(
            image=original,
            text=new_text,
            box=(x, y, box_width, box_height),
            font=font,
            text_color=text_color,
            text_align=text_align,
            letter_spacing=letter_spacing,
            text_effect=text_effect,
            outline_color=outline_color,
            outline_width=outline_width,
            shadow_color=shadow_color,
            shadow_blur=shadow_blur,
            font_weight=font_weight,
            vertical_scale=vertical_scale
        )

        output_filename = f"edited_{uuid.uuid4().hex}.png"
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)

        result_image.save(output_path, format="PNG")

        output_url = f"/api/outputs/{output_filename}"

        return jsonify({
            "status": "success",
            "message": "New text added successfully",
            "source_filename": filename,
            "edited_filename": output_filename,
            "edited_url": output_url,
            "output_filename": output_filename,
            "output_url": output_url
        })

    except Exception as error:
        app.logger.exception("Adding new text failed")

        return jsonify({
            "error": "Adding new text failed",
            "details": str(error)
        }), 500


# ==================================================
# INLINE TEXT EDITING AND HORIZONTAL MOVING
# ==================================================


def build_character_text_mask(image, x, y, width, height, padding=1):
    text_crop = image.crop((x, y, x + width, y + height))
    gray = np.asarray(text_crop.convert("L"), dtype=np.uint8)

    try:
        character_boxes = pytesseract.image_to_boxes(
            text_crop,
            lang="eng",
            config="--oem 3 --psm 6"
        )
        character_ocr_error = None
    except (
        pytesseract.TesseractNotFoundError,
        pytesseract.TesseractError
    ) as error:
        character_boxes = ""
        character_ocr_error = error

    movement_array = np.zeros(gray.shape, dtype=np.uint8)
    character_count = 0

    for line in character_boxes.splitlines():
        parts = line.split()

        if len(parts) < 5:
            continue

        try:
            left, bottom, right, top = map(int, parts[1:5])
        except ValueError:
            continue

        left = max(0, left)
        right = min(width, right)
        top = max(0, height - top)
        bottom = min(height, height - bottom)

        if right <= left or bottom <= top:
            continue

        char_crop = gray[top:bottom, left:right]

        if char_crop.size == 0:
            continue

        _, dark_mask = cv2.threshold(
            char_crop,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        _, light_mask = cv2.threshold(
            char_crop,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        border = np.concatenate((
            char_crop[0, :],
            char_crop[-1, :],
            char_crop[:, 0],
            char_crop[:, -1]
        ))

        background_value = float(np.median(border))
        center_value = float(np.median(char_crop))

        selected_mask = (
            dark_mask
            if center_value < background_value
            else light_mask
        )

        movement_array[top:bottom, left:right] = np.maximum(
            movement_array[top:bottom, left:right],
            selected_mask
        )

        character_count += 1

    movement_mask = Image.fromarray(movement_array, mode="L")

    if character_count == 0 or movement_mask.getbbox() is None:
        movement_mask = build_fallback_movement_mask(
            image, x, y, width, height
        )

        if movement_mask.getbbox() is None:
            if character_ocr_error:
                app.logger.warning(
                    "Character OCR failed: %s",
                    character_ocr_error
                )

            return movement_mask, 0

    restoration_mask = movement_mask.copy()

    if padding > 0:
        restoration_mask = restoration_mask.filter(
            ImageFilter.MaxFilter(padding * 2 + 1)
        )

    return movement_mask, character_count


def build_fallback_movement_mask(image, x, y, width, height):
    text_crop = image.crop((x, y, x + width, y + height))
    gray = np.array(text_crop.convert("L"), dtype=np.uint8)

    background = float(np.median(gray))
    difference = np.abs(gray.astype(np.float32) - background)
    threshold = max(18, float(np.percentile(difference, 65)))
    foreground = difference >= threshold

    if np.any(foreground):
        mask_crop = Image.fromarray(
            foreground.astype(np.uint8) * 255
        )
        mask_crop = mask_crop.filter(ImageFilter.MaxFilter(3))
    else:
        mask_crop = Image.new("L", text_crop.size, 0)

    return mask_crop
@app.route("/api/preservation/inline-edit", methods=["POST"])

def inline_edit_text():
    data = request.get_json(silent=True) or {}
    restoration_mode = parse_restoration_mode(data)
    preview_only = data.get("preview_only") is True
    move_only = data.get("move_only", False)
    auto_match_font = data.get("auto_match_font", False)
    preserve_font_size = data.get("preserve_font_size", False)
    background_filename = data.get("background_filename")
    style_overrides = data.get("style_overrides", {})

    if restoration_mode is None:
        return jsonify({"error": "Invalid restoration mode"}), 400

    if not isinstance(auto_match_font, bool):
        return jsonify({"error": "Invalid automatic font matching option"}), 400

    if not isinstance(move_only, bool):
        return jsonify({"error": "Invalid text movement option"}), 400

    if not isinstance(preserve_font_size, bool):
        return jsonify({"error": "Invalid font size preservation option"}), 400

    if move_only and preview_only:
        return jsonify({"error": "Text movement cannot be preview-only"}), 400

    if move_only and background_filename:
        return jsonify({"error": "Text movement cannot use a cleaned background"}), 400

    if move_only:
        auto_match_font = False

    if not isinstance(style_overrides, dict):
        return jsonify({"error": "Invalid text style overrides"}), 400

    style_overrides = dict(style_overrides)
    if move_only:
        style_overrides = {}

    for key in (
        "font_family",
        "font_weight",
        "font_style",
        "font_size",
        "font_color",
        "text_align",
        "letter_spacing",
        "vertical_scale",
        "text_effect",
        "outline_color",
        "outline_width",
        "shadow_color",
        "shadow_blur"
    ):
        if key in data and key not in style_overrides:
            style_overrides[key] = data[key]

    filename = data.get("filename") or data.get("source_filename")
    replacement_text = str(data.get("replacement_text", "")).strip()

    if not filename:
        return jsonify({"error": "Image filename is required"}), 400

    if not replacement_text and not preview_only:
        return jsonify({"error": "Text cannot be empty"}), 400

    try:
        x = int(data.get("x"))
        y = int(data.get("y"))
        width = int(data.get("width"))
        height = int(data.get("height"))
        target_x = int(data.get("target_x", x))
        target_y = int(data.get("target_y", y))

    except (TypeError, ValueError):
        return jsonify({"error": "Invalid text coordinates"}), 400

    if width <= 0 or height <= 0:
        return jsonify({"error": "Invalid text region dimensions"}), 400

    file_path = (
        get_safe_output_path(background_filename)
        if background_filename
        else get_safe_source_path(filename)
    )

    if not file_path:
        return jsonify({
            "error": (
                "Cleaned preview background not found"
                if background_filename
                else "Working image not found"
            )
        }), 404

    source = None
    original = None

    try:
        source = open_image(file_path)
        original = source
        if source.mode != "RGB":
            original = source.convert("RGB")
            source.close()
            source = None

        image_width, image_height = original.size

        if (
            x < 0 or y < 0
            or x + width > image_width
            or y + height > image_height
            or target_x < 0 or target_y < 0
            or target_x >= image_width
            or target_y >= image_height
        ):
            return jsonify({"error": "Text region is outside the image"}), 400

        target_width = min(width, image_width - target_x)
        target_height = min(height, image_height - target_y)
        source_region = (
            original.crop((x, y, x + target_width, y + target_height))
            if move_only
            else None
        )

        if move_only:
            fallback_color = parse_hex_color(
                data.get("original_color"),
                parse_hex_color(data.get("font_color"), (34, 34, 34))
            )
            font_color_value = data.get(
                "original_color",
                data.get("font_color")
            )
        else:
            fallback_color = parse_hex_color(
                data.get("original_color"),
                estimate_text_color(original, x, y, width, height)
            )
            font_color_value = style_overrides.get(
                "font_color",
                data.get("font_color")
            )

        for color_key in ("font_color", "outline_color", "shadow_color"):
            color_value = style_overrides.get(color_key)
            if color_value is not None and (
                not isinstance(color_value, str)
                or not re.fullmatch(r"#[0-9a-fA-F]{6}", color_value)
            ):
                return jsonify({"error": f"Invalid {color_key}"}), 400

        text_color = parse_hex_color(font_color_value, fallback_color)

        font_family = "Arial"
        font_weight = "normal"
        font_style = "normal"
        font_size = max(1, min(300, height))
        font_match_warning = None

        if auto_match_font:
            try:
                (
                    font_family,
                    font_weight,
                    font_style,
                    font_size
                ) = estimate_matching_font(
                    original,
                    x,
                    y,
                    width,
                    height,
                    text_hint=data.get("original_text")
                )
            except ValueError as error:
                app.logger.info(
                    "Automatic font matching unavailable: %s",
                    error
                )
                font_match_warning = (
                    "Automatic font matching was unavailable; "
                    "your selected font settings are being used."
                )

        detected_style = {
            "font_family": font_family,
            "font_weight": font_weight,
            "font_style": font_style,
            "font_size": font_size,
            "font_color": "#{:02X}{:02X}{:02X}".format(*fallback_color),
            "text_align": "left",
            "letter_spacing": 0,
            "vertical_scale": 100,
            "text_effect": "none",
            "outline_color": "#FFFFFF",
            "outline_width": 1,
            "shadow_color": "#000000",
            "shadow_blur": 0
        }

        if "font_family" in style_overrides:
            font_family = style_overrides["font_family"]
            if font_family not in FONT_FILES:
                return jsonify({"error": "Invalid font family"}), 400

        if "font_weight" in style_overrides:
            font_weight = style_overrides["font_weight"]
            if font_weight not in ("normal", "bold", "extra-bold"):
                return jsonify({"error": "Invalid font weight"}), 400

        if "font_style" in style_overrides:
            font_style = style_overrides["font_style"]
            if font_style not in ("normal", "italic", "oblique"):
                return jsonify({"error": "Invalid font style"}), 400

        applied_style = dict(detected_style)
        applied_style.update({
            "font_family": font_family,
            "font_weight": font_weight,
            "font_style": font_style,
            "font_size": font_size,
            "font_color": "#{:02X}{:02X}{:02X}".format(*text_color)
        })

        for key, minimum, maximum in (
            ("font_size", 0, 300),
            ("letter_spacing", -5, 30),
            ("vertical_scale", 50, 200),
            ("outline_width", 1, 8),
            ("shadow_blur", 0, 15)
        ):
            if key not in style_overrides:
                continue

            try:
                if key == "letter_spacing":
                    value = float(style_overrides[key])
                else:
                    value = int(style_overrides[key])
            except (TypeError, ValueError):
                return jsonify({"error": f"Invalid {key}"}), 400

            if not minimum <= value <= maximum:
                return jsonify({"error": f"Invalid {key}"}), 400

            if key == "font_size" and value == 0:
                continue

            applied_style[key] = value

        if "text_align" in style_overrides:
            text_align = style_overrides["text_align"]
            if text_align not in ("left", "center", "right"):
                return jsonify({"error": "Invalid text alignment"}), 400
            applied_style["text_align"] = text_align

        if "text_effect" in style_overrides:
            text_effect = style_overrides["text_effect"]
            if text_effect not in ("none", "outline", "shadow"):
                return jsonify({"error": "Invalid text effect"}), 400
            applied_style["text_effect"] = text_effect

        for key in ("outline_color", "shadow_color"):
            if key in style_overrides:
                applied_style[key] = style_overrides[key].upper()

        if style_overrides:
            applied_style["detection_method"] = "user-selected"


        mask = None
        movement_mask = None
        character_count = 0

        if background_filename:
            cleaned_image = original

        else:
            movement_mask, character_count = build_character_text_mask(
              original,
               x,
               y,
              width,
             height,
             padding=1
            )

            mask = movement_mask.copy()

            if mask.getbbox() is not None:
              mask = mask.filter(ImageFilter.MaxFilter(3))


            if mask.getbbox() is None:
                 if move_only:
                    return jsonify({
                        "error": "Could not identify text pixels to move."
                    }), 422

                 mask = Image.new("L", (width, height), 255)

            if character_count:
                print(
                    f"Removing {character_count} selected text characters "
                    f"with {restoration_mode} restoration..."
                )
            else:
                print(
                    f"Removing text from the selected region with "
                    f"{restoration_mode} restoration..."
                )

            # Create a smaller restoration crop with surrounding context.
            restore_padding = max(128, max(width, height))

            crop_left = max(0, x - restore_padding)
            crop_top = max(0, y - restore_padding)
            crop_right = min(
                image_width,
                x + width + restore_padding
            )
            crop_bottom = min(
                image_height,
                y + height + restore_padding
            )

            restore_crop = original.crop((
                crop_left,
                crop_top,
                crop_right,
                crop_bottom
            ))

            restore_mask = Image.new(
                "L",
                restore_crop.size,
                0
            )

            restore_mask.paste(
                mask,
                (x - crop_left, y - crop_top)
            )

            restored_crop = inpaint_background(
                restore_crop,
                restore_mask,
                feather_radius=2,
                restoration_mode=restoration_mode
            )

            cleaned_image = original

            cleaned_image.paste(
                restored_crop,
                (crop_left, crop_top)
            )

        if move_only:

            if movement_mask is None or movement_mask.getbbox() is None:
                return jsonify({
                    "error": "Could not identify text pixels to move."
                }), 422

            source_mask = movement_mask.crop((
                0,
                0,
                target_width,
                target_height
            ))

            cleaned_image.paste(
                source_region,
                (target_x, target_y),
                source_mask
            )


        elif preview_only and not background_filename:
            output_filename = f"edited_{uuid.uuid4().hex}.png"
            output_path = os.path.join(OUTPUT_FOLDER, output_filename)
            cleaned_image.save(output_path, format="PNG")
            output_url = f"/api/outputs/{output_filename}"

            response_data = {
                "status": "success",
                "message": "Cleaned text preview ready",
                "source_filename": filename,
                "edited_filename": output_filename,
                "edited_url": output_url,
                "output_filename": output_filename,
                "output_url": output_url,
                "preview_only": True,
                "detected_style": detected_style,
                "applied_style": applied_style
            }
            if font_match_warning:
                response_data["font_match_warning"] = font_match_warning

            return jsonify(response_data)

        else:
            cleaned_image = render_inline_text(
                cleaned_image,
                replacement_text,
                (target_x, target_y, target_width, target_height),
                applied_style,
                preserve_font_size=preserve_font_size
            )

            if preview_only:
                preview_path = os.path.join(
                    OUTPUT_FOLDER,
                    f"inline_preview_{uuid.uuid4().hex}.png"
                )

                def remove_preview_file():
                    try:
                        os.remove(preview_path)
                    except FileNotFoundError:
                        pass
                    except OSError as error:
                        app.logger.warning(
                            "Could not remove temporary inline preview %s: %s",
                            preview_path,
                            error
                        )

                try:
                    cleaned_image.save(preview_path, format="PNG")
                    response = send_file(
                        preview_path,
                        mimetype="image/png"
                    )
                except Exception:
                    remove_preview_file()
                    raise

                response.call_on_close(remove_preview_file)
                response.headers["Cache-Control"] = "no-store"
                return response

        output_filename = f"edited_{uuid.uuid4().hex}.png"
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)

        cleaned_image.save(output_path, format="PNG")

        output_url = f"/api/outputs/{output_filename}"

        response_data = {
            "status": "success",
            "message": (
                "Text moved successfully"
                if move_only
                else "Inline text edit completed"
            ),
            "source_filename": filename,
            "edited_filename": output_filename,
            "edited_url": output_url,
            "output_filename": output_filename,
            "output_url": output_url
        }
        if not move_only:
            response_data["applied_style"] = applied_style

        if font_match_warning:
            response_data["font_match_warning"] = font_match_warning

        return jsonify(response_data)

    except LineartModelUnavailable as error:
        app.logger.warning("Illustration restoration unavailable: %s", error)
        return jsonify({"error": str(error)}), 503
    except ValueError as error:
        app.logger.info("Inline text edit rejected: %s", error)
        return jsonify({"error": str(error)}), 400
    except Exception as error:
        app.logger.exception("Inline text editing failed")

        return jsonify({
            "error": "Inline text editing failed",
            "details": str(error)
        }), 500
    finally:
        if original is not None and original is not source:
            original.close()
        if source is not None:
            source.close()


# ==================================================
# DELETE TEXT
# ==================================================
# ==================================================
# DELETE TEXT
# ==================================================

@app.route("/api/preservation/delete-text", methods=["POST"])
def delete_text():
    try:
        data = request.get_json(silent=True) or {}
        restoration_mode = parse_restoration_mode(data)

        if restoration_mode is None:
            return jsonify({"error": "Invalid restoration mode"}), 400

        filename = data.get("source_filename") or data.get("filename")

        if not filename:
            return jsonify({"error": "Source filename is required"}), 400

        try:
            x = int(data.get("x"))
            y = int(data.get("y"))
            width = int(data.get("width"))
            height = int(data.get("height"))
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid text selection coordinates"}), 400

        if width <= 0 or height <= 0:
            return jsonify({"error": "Invalid text selection size"}), 400

        source_path = get_safe_source_path(filename)

        if not source_path:
            return jsonify({"error": "Source image not found"}), 404

        with Image.open(source_path) as source:
            original = source.convert("RGB")

        image_width, image_height = original.size

        if (
            x < 0 or y < 0
            or x + width > image_width
            or y + height > image_height
        ):
            return jsonify({"error": "Selected text is outside the image"}), 400

        text_crop = original.crop(
            (x, y, x + width, y + height)
        )

        character_boxes = ""
        mask_mode = "character_boxes"

        try:
            character_boxes = pytesseract.image_to_boxes(
                text_crop,
                lang="eng",
                config="--oem 3 --psm 6"
            )
        except (
            pytesseract.TesseractNotFoundError,
            pytesseract.TesseractError
        ) as error:
            app.logger.warning(
                "Character-level OCR failed; using the selected text region: %s",
                error
            )
            mask_mode = "selection_rectangle"

        context_x = max(100, width)
        context_y = max(100, height)

        crop_left = max(0, x - context_x)
        crop_top = max(0, y - context_y)
        crop_right = min(image_width, x + width + context_x)
        crop_bottom = min(image_height, y + height + context_y)

        cropped_image = original.crop(
            (crop_left, crop_top, crop_right, crop_bottom)
        ).convert("RGB")

        crop_size = cropped_image.size

        cropped_mask = Image.new("L", crop_size, 0)
        mask_draw = ImageDraw.Draw(cropped_mask)

        character_count = 0

        for line in character_boxes.splitlines():
            parts = line.split()

            if len(parts) < 5:
                continue

            try:
                _, left, bottom, right, top = parts[:5]

                left = int(left)
                bottom = int(bottom)
                right = int(right)
                top = int(top)

            except (TypeError, ValueError):
                continue

            char_left = x + left - crop_left
            char_right = x + right - crop_left
            char_top = y + (height - top) - crop_top
            char_bottom = y + (height - bottom) - crop_top

            char_left = max(0, min(char_left, crop_size[0]))
            char_right = max(0, min(char_right, crop_size[0]))
            char_top = max(0, min(char_top, crop_size[1]))
            char_bottom = max(0, min(char_bottom, crop_size[1]))

            if char_right <= char_left or char_bottom <= char_top:
                continue

            mask_draw.rectangle(
                (
                    char_left,
                    char_top,
                    char_right - 1,
                    char_bottom - 1
                ),
                fill=255
            )

            character_count += 1

        if character_count == 0:
            mask_mode = "selection_rectangle"
            mask_draw.rectangle(
                (
                    x - crop_left,
                    y - crop_top,
                    x + width - 1 - crop_left,
                    y + height - 1 - crop_top
                ),
                fill=255
            )
            app.logger.warning(
                "Character OCR found no boxes; using the selected text region"
            )
        else:
            cropped_mask = cropped_mask.filter(
                ImageFilter.MaxFilter(5)
            )

        cropped_mask = cropped_mask.convert("L")

        if cropped_mask.getbbox() is None:
            return jsonify({
                "error": "No text pixels were identified"
            }), 422

        print(
            f"Removing selected text with a {mask_mode} mask and "
            f"{restoration_mode} restoration..."
        )

        result_crop = inpaint_background(
            cropped_image,
            cropped_mask,
            feather_radius=2,
            restoration_mode=restoration_mode
        )

        result = original.copy()

        result.paste(
            result_crop,
            (crop_left, crop_top)
        )

        output_filename = f"edited_{uuid.uuid4().hex}.png"
        output_path = os.path.join(
            OUTPUT_FOLDER,
            output_filename
        )

        result.save(output_path, format="PNG")

        output_url = f"/api/outputs/{output_filename}"

        return jsonify({
            "status": "success",
            "message": "Text deleted successfully",
            "source_filename": filename,
            "edited_filename": output_filename,
            "edited_url": output_url,
            "output_filename": output_filename,
            "output_url": output_url,
            "mask_mode": mask_mode,
            "restoration_mode": restoration_mode
        })

    except LineartModelUnavailable as error:
        app.logger.warning("Illustration restoration unavailable: %s", error)
        return jsonify({"error": str(error)}), 503
    except Exception as error:
        app.logger.exception("Text deletion failed")

        return jsonify({
            "error": "Could not delete the selected text",
            "details": str(error)
        }), 500
# ==================================================
# OBJECT SELECTION WITH MOBILESAM
# ==================================================

@app.route("/api/object-removal/select", methods=["POST"])
def select_object():
    data = request.get_json(silent=True) or {}

    filename, file_path = get_requested_source(data)

    if not file_path:
        return jsonify({"error": "Working image not found"}), 404

    try:
        with Image.open(file_path) as source:
            image = source.convert("RGB")

        width, height = image.size
        image_array = np.array(image)

        predictor = load_mobile_sam()

        point = data.get("point")
        box = data.get("box")

        with sam_lock:
            predictor.set_image(image_array)

            if isinstance(point, list) and len(point) == 2:
                x = max(0, min(float(point[0]), width - 1))
                y = max(0, min(float(point[1]), height - 1))

                masks, scores, _ = predictor.predict(
                    point_coords=np.array(
                        [[x, y]],
                        dtype=np.float32
                    ),
                    point_labels=np.array([1], dtype=np.int32),
                    multimask_output=True
                )

            elif isinstance(box, list) and len(box) == 4:
                x1, y1, x2, y2 = [
                    float(value) for value in box
                ]

                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(0, min(x2, width - 1))
                y2 = max(0, min(y2, height - 1))

                if x2 <= x1 or y2 <= y1:
                    return jsonify({
                        "error": "Invalid selection area"
                    }), 400

                masks, scores, _ = predictor.predict(
                    box=np.array(
                        [x1, y1, x2, y2],
                        dtype=np.float32
                    ),
                    multimask_output=True
                )

            else:
                return jsonify({
                    "error": "Provide a click point [x, y] or selection box"
                }), 400

        best_index = int(np.argmax(scores))
        best_mask = masks[best_index]

        mask_image = Image.fromarray(
            best_mask.astype(np.uint8) * 255
        ).convert("L")

        mask_id = uuid.uuid4().hex

        mask_filename = f"mask_{mask_id}.png"
        preview_filename = f"preview_{mask_id}.png"

        mask_path = os.path.join(
            OUTPUT_FOLDER,
            mask_filename
        )

        preview_path = os.path.join(
            OUTPUT_FOLDER,
            preview_filename
        )

        mask_image.save(mask_path)

        red_pixels = np.zeros(
            (height, width, 4),
            dtype=np.uint8
        )

        red_pixels[best_mask] = [255, 0, 0, 115]

        overlay = Image.fromarray(
            red_pixels,
            mode="RGBA"
        )

        preview = Image.alpha_composite(
            image.convert("RGBA"),
            overlay
        )

        preview.save(preview_path)

        return jsonify({
            "status": "success",
            "message": "AI selection created",
            "source_filename": filename,
            "mask_filename": mask_filename,
            "mask_url": f"/api/outputs/{mask_filename}",
            "preview_url": f"/api/outputs/{preview_filename}",
            "image_width": width,
            "image_height": height,
            "confidence": float(scores[best_index])
        })

    except Exception as error:
        app.logger.exception(
            "MobileSAM selection failed"
        )

        return jsonify({
            "error": "AI object selection failed",
            "details": str(error)
        }), 500


# ==================================================
# OBJECT REMOVAL WITH LAMA
# ==================================================

@app.route("/api/object-removal/apply", methods=["POST"])
def remove_object():
    source_filename = (
        request.form.get("source_filename")
        or request.form.get("filename", "")
    )
    restoration_mode = parse_restoration_mode(request.form)

    if restoration_mode is None:
        return jsonify({"error": "Invalid restoration mode"}), 400

    file_path = get_safe_source_path(source_filename)

    if not file_path:
        return jsonify({"error": "Working image not found"}), 404

    if "mask" not in request.files:
        return jsonify({"error": "Selection mask is required"}), 400

    try:
        with Image.open(file_path) as source:
            original = source.convert("RGB")

        with Image.open(request.files["mask"].stream) as uploaded_mask:
            mask = uploaded_mask.convert("L")

        if mask.size != original.size:
            return jsonify({
                "error": "Selection mask dimensions do not match the working image"
            }), 400

        mask = mask.filter(ImageFilter.MaxFilter(7))
        mask = mask.point(lambda pixel: 255 if pixel > 20 else 0)

        if mask.getbbox() is None:
            return jsonify({"error": "Selection mask is empty"}), 400

        print(f"Removing selected object with {restoration_mode} restoration...")
        result = inpaint_background(
            original,
            mask,
            restoration_mode=restoration_mode
        )

        output_filename = f"edited_{uuid.uuid4().hex}.png"
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)

        result.convert("RGB").save(
            output_path,
            format="PNG"
        )

        output_url = f"/api/outputs/{output_filename}"

        return jsonify({
            "status": "success",
            "message": "Object removal completed",
            "source_filename": source_filename,
            "original_url": f"/api/uploads/{source_filename}",
            "edited_filename": output_filename,
            "edited_url": output_url,
            "output_filename": output_filename,
            "output_url": output_url,
            "restoration_mode": restoration_mode
        })

    except LineartModelUnavailable as error:
        app.logger.warning("Illustration restoration unavailable: %s", error)
        return jsonify({"error": str(error)}), 503
    except Exception as error:
        app.logger.exception("Object removal failed")

        return jsonify({
            "error": "Object removal failed",
            "details": str(error)
        }), 500


# ==================================================
# SERVE GENERATED OUTPUTS
# ==================================================

@app.route("/api/outputs/<filename>", methods=["GET"])
def get_output_image(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)


# ==================================================
# HEALTH CHECK
# ==================================================

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy"
    })


# ==================================================
# START SERVER
# ==================================================

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False
    )
