import os
import re
import uuid
import threading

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

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from config import UPLOAD_FOLDER, OUTPUT_FOLDER, MAX_CONTENT_LENGTH
from utils.image_processor import allowed_file, get_image_info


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

sam_predictor = None
lama_model = None
easyocr_reader = None

sam_lock = threading.Lock()
lama_lock = threading.Lock()
easyocr_lock = threading.Lock()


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

    if has_letter_or_number:
        return confidence >= 25 and height >= 4 and width >= 2

    return confidence >= 55 and height >= 8 and width >= 5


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

    scale = 2 if max(image_width, image_height) < 1800 else 1

    if scale > 1:
        working = image.resize(
            (image_width * scale, image_height * scale),
            Image.Resampling.LANCZOS
        )
    else:
        working = image.copy()

    image_array = np.array(working.convert("RGB"))

    with easyocr_lock:
        results = reader.readtext(
            image_array,
            detail=1,
            paragraph=False,
            text_threshold=0.5,
            low_text=0.3,
            link_threshold=0.3,
            canvas_size=2560,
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
            confidence = float(easyocr_confidence) * 100

        recognized_text = recognized_text.strip()

        if not recognized_text:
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
    font_size
):
    if font_family not in FONT_FILES:
        font_family = "Arial"

    if font_weight not in ("normal", "bold", "extra-bold"):
        font_weight = "normal"

    if font_style not in ("normal", "italic", "oblique"):
        font_style = "normal"

    filename = FONT_FILES[font_family][font_weight][font_style]
    font_path = os.path.join(WINDOWS_FONT_DIR, filename)

    try:
        return ImageFont.truetype(font_path, font_size)
    except OSError:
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
    vertical_scale=100
):
    x, y, box_width, box_height = box

    vertical_scale = max(50, min(200, int(vertical_scale)))

    lines = (text.splitlines() or [text])[:30]

    measure_image = Image.new("RGB", (1, 1))
    measure_draw = ImageDraw.Draw(measure_image)

    selected_font = None
    selected_measurements = None

    starting_size = max(1, int(getattr(font, "size", 20)))

    for size in range(starting_size, 0, -1):
        try:
            if hasattr(font, "font_variant"):
                candidate_font = font.font_variant(size=size)
            else:
                candidate_font = get_replacement_font(
                    "Arial",
                    font_weight,
                    "normal",
                    size
                )
        except Exception:
            candidate_font = get_replacement_font(
                "Arial",
                font_weight,
                "normal",
                size
            )

        line_spacing = max(1, int(size * 0.12))

        block_width, block_height, line_widths, line_height = (
            measure_text_block(
                measure_draw,
                lines,
                candidate_font,
                letter_spacing,
                line_spacing
            )
        )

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
                block_width,
                block_height,
                line_widths,
                line_height,
                line_spacing
            )
            break

    if selected_font is None:
        raise ValueError(
            "The replacement text is too long or too tall for this region. "
            "Use shorter text, reduce letter height, or select a larger region."
        )

    font = selected_font

    (
        block_width,
        block_height,
        line_widths,
        line_height,
        line_spacing
    ) = selected_measurements

    start_y = y + (box_height - block_height) / 2

    stroke_width = 1 if font_weight == "extra-bold" else 0
    stroke_fill = text_color

    if text_effect == "outline":
        stroke_width = outline_width
        stroke_fill = outline_color

    if text_effect == "shadow":
        shadow_layer = Image.new(
            "RGBA",
            image.size,
            (0, 0, 0, 0)
        )
        shadow_draw = ImageDraw.Draw(shadow_layer)

        for index, line in enumerate(lines):
            line_width = line_widths[index]

            if text_align == "left":
                line_x = x
            elif text_align == "right":
                line_x = x + box_width - line_width
            else:
                line_x = x + (box_width - line_width) / 2

            line_y = start_y + index * line_height

            draw_tracked_line(
                shadow_draw,
                line,
                line_x + 2,
                line_y + 2,
                font,
                shadow_color,
                letter_spacing
            )

        if shadow_blur:
            shadow_layer = shadow_layer.filter(
                ImageFilter.GaussianBlur(shadow_blur)
            )

        image = Image.alpha_composite(
            image.convert("RGBA"),
            shadow_layer
        ).convert("RGB")

    text_layer = Image.new(
        "RGBA",
        image.size,
        (0, 0, 0, 0)
    )

    text_draw = ImageDraw.Draw(text_layer)

    for index, line in enumerate(lines):
        line_width = line_widths[index]

        if text_align == "left":
            line_x = x
        elif text_align == "right":
            line_x = x + box_width - line_width
        else:
            line_x = x + (box_width - line_width) / 2

        line_y = start_y + index * line_height

        draw_tracked_line(
            text_draw,
            line,
            line_x,
            line_y,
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
                image.size,
                (0, 0, 0, 0)
            )

            paste_x = bbox[0]
            paste_y = y + (box_height - new_height) // 2

            destination_x1 = max(0, paste_x)
            destination_y1 = max(0, paste_y)
            destination_x2 = min(image.width, paste_x + text_crop.width)
            destination_y2 = min(image.height, paste_y + text_crop.height)

            if destination_x2 > destination_x1 and destination_y2 > destination_y1:
                source_x1 = destination_x1 - paste_x
                source_y1 = destination_y1 - paste_y
                source_x2 = source_x1 + (destination_x2 - destination_x1)
                source_y2 = source_y1 + (destination_y2 - destination_y1)

                clipped_crop = text_crop.crop(
                    (source_x1, source_y1, source_x2, source_y2)
                )

                text_layer.alpha_composite(
                    clipped_crop,
                    (destination_x1, destination_y1)
                )

    return Image.alpha_composite(
        image.convert("RGBA"),
        text_layer
    ).convert("RGB")


# ==================================================
# AUTOMATIC FONT ESTIMATION FOR INLINE EDITING
# ==================================================

def estimate_matching_font(original, x, y, width, height):
    crop = original.crop(
        (x, y, x + width, y + height)
    ).convert("RGB")

    ocr_result = recognize_text_crop(crop)

    if not ocr_result or not ocr_result.get("text"):
        return "Arial", "normal", "normal", max(8, int(height * 0.85))

    original_text = ocr_result["text"].strip()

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

    measure_image = Image.new("RGB", (1, 1))
    draw = ImageDraw.Draw(measure_image)

    font_candidates = []

    for family in FONT_FILES:
        for weight in ("normal", "bold"):
            for style in ("normal", "italic"):
                best_size = max(8, min(300, int(measured_height * 1.25)))

                for size in range(
                    max(8, best_size - 8),
                    min(300, best_size + 9)
                ):
                    candidate = get_replacement_font(
                        family,
                        weight,
                        style,
                        size
                    )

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

                    score = (
                        width_difference * 0.55
                        + height_difference * 0.45
                    )

                    font_candidates.append({
                        "score": score,
                        "family": family,
                        "weight": weight,
                        "style": style,
                        "size": size
                    })

    if not font_candidates:
        return "Arial", "normal", "normal", max(8, int(height * 0.85))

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

    # Convert EPS, TIF and TIFF into PNG
    if extension in {".eps", ".tif", ".tiff"}:
        temporary_filename = f"{unique_id}{extension}"
        temporary_path = os.path.join(
            UPLOAD_FOLDER, temporary_filename
        )

        output_filename = f"{unique_id}.png"
        output_path = os.path.join(UPLOAD_FOLDER, output_filename)

        try:
            file.save(temporary_path)

            with Image.open(temporary_path) as source:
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

    # Normal PNG, JPG, JPEG and WEBP upload
    unique_filename = f"{unique_id}{extension}"
    file_path = os.path.join(UPLOAD_FOLDER, unique_filename)

    try:
        file.save(file_path)
        image_info = get_image_info(file_path)

    except Exception:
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

        lama = load_lama()

        print("Removing old text with LaMa...")

        with lama_lock:
            cleaned_image = lama(original, mask)

        cleaned_image = cleaned_image.convert("RGB")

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

@app.route("/api/preservation/inline-edit", methods=["POST"])
def inline_edit_text():
    data = request.get_json(silent=True) or {}

    filename = data.get("filename") or data.get("source_filename")
    replacement_text = str(data.get("replacement_text", "")).strip()

    if not filename:
        return jsonify({"error": "Image filename is required"}), 400

    if not replacement_text:
        return jsonify({"error": "Text cannot be empty"}), 400

    try:
        x = int(data.get("x"))
        y = int(data.get("y"))
        width = int(data.get("width"))
        height = int(data.get("height"))
        target_x = int(data.get("target_x", x))

        # Keep detected text at its original vertical position.
        # Only horizontal movement is allowed.
        target_y = y

    except (TypeError, ValueError):
        return jsonify({"error": "Invalid text coordinates"}), 400

    if width <= 0 or height <= 0:
        return jsonify({"error": "Invalid text region dimensions"}), 400

    file_path = get_safe_source_path(filename)

    if not file_path:
        return jsonify({"error": "Working image not found"}), 404

    try:
        with Image.open(file_path) as source:
            original = source.convert("RGB")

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

        fallback_color = estimate_text_color(
            original,
            x,
            y,
            width,
            height
        )

        text_color = parse_hex_color(
            data.get("font_color"),
            fallback_color
        )

        requested_family = data.get("font_family")
        requested_weight = data.get("font_weight")
        requested_style = data.get("font_style")

        if (
            requested_family in FONT_FILES
            and requested_weight in ("normal", "bold", "extra-bold")
            and requested_style in ("normal", "italic", "oblique")
        ):
            font_family = requested_family
            font_weight = requested_weight
            font_style = requested_style
            font_size = max(8, min(300, int(height * 0.85)))
            detection_method = "user-selected"
        else:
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
                height
            )

            detection_method = "automatic-estimation"

        padding_x = max(3, int(width * 0.08))
        padding_y = max(3, int(height * 0.20))

        mask = Image.new("L", original.size, 0)
        mask_draw = ImageDraw.Draw(mask)

        mask_draw.rectangle(
            (
                max(0, x - padding_x),
                max(0, y - padding_y),
                min(image_width - 1, x + width + padding_x),
                min(image_height - 1, y + height + padding_y)
            ),
            fill=255
        )

        lama = load_lama()

        print("Removing original text for inline editing...")

        with lama_lock:
            cleaned_image = lama(original, mask)

        cleaned_image = cleaned_image.convert("RGB")

        font = get_replacement_font(
            font_family,
            font_weight,
            font_style,
            font_size
        )

        cleaned_image = draw_styled_text(
            image=cleaned_image,
            text=replacement_text,
            box=(target_x, target_y, target_width, target_height),
            font=font,
            text_color=text_color,
            text_align="left",
            letter_spacing=0,
            text_effect="none",
            outline_color=(255, 255, 255),
            outline_width=1,
            shadow_color=(0, 0, 0),
            shadow_blur=0,
            font_weight=font_weight,
            vertical_scale=100
        )

        output_filename = f"edited_{uuid.uuid4().hex}.png"
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)

        cleaned_image.save(output_path, format="PNG")

        output_url = f"/api/outputs/{output_filename}"

        return jsonify({
            "status": "success",
            "message": "Inline text edit completed",
            "source_filename": filename,
            "edited_filename": output_filename,
            "edited_url": output_url,
            "output_filename": output_filename,
            "output_url": output_url,
            "applied_style": {
                "font_family": font_family,
                "font_weight": font_weight,
                "font_style": font_style,
                "font_size": font_size,
                "detection_method": detection_method
            }
        })

    except Exception as error:
        app.logger.exception("Inline text editing failed")

        return jsonify({
            "error": "Inline text editing failed",
            "details": str(error)
        }), 500


# ==================================================
# OBJECT SELECTION WITH MOBILESAM
# ==================================================

@app.route("/api/preservation/delete-text", methods=["POST"])
def delete_text():
    try:
        data = request.get_json(silent=True) or {}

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
        if not source_path or not os.path.isfile(source_path):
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

        # Create a mask around the selected text.
        padding_x = max(3, int(width * 0.08))
        padding_y = max(3, int(height * 0.20))

        left = max(0, x - padding_x)
        top = max(0, y - padding_y)
        right = min(image_width, x + width + padding_x)
        bottom = min(image_height, y + height + padding_y)

        mask = Image.new("L", original.size, 0)
        draw = ImageDraw.Draw(mask)
        draw.rectangle((left, top, right, bottom), fill=255)

        # Remove the selected text using LaMa.
        lama = load_lama()
        with lama_lock:
            result = lama(original, mask)

        if result is None:
            return jsonify({"error": "Text removal failed"}), 500

        output_filename = f"edited_{uuid.uuid4().hex}.png"
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)
        result.convert("RGB").save(output_path, format="PNG")

        output_url = f"/api/outputs/{output_filename}"

        return jsonify({
            "status": "success",
            "message": "Text deleted successfully",
            "source_filename": filename,
            "edited_filename": output_filename,
            "edited_url": output_url,
            "output_filename": output_filename,
            "output_url": output_url
        })

    except Exception as error:
        app.logger.exception("Text deletion failed")
        return jsonify({
            "error": "Could not delete the selected text",
            "details": str(error)
        }), 500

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

        lama = load_lama()

        print("Removing selected object with LaMa...")

        with lama_lock:
            result = lama(original, mask)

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
            "output_url": output_url
        })

    except Exception as error:
        app.logger.exception("LaMa object removal failed")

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