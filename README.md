# AI Image Relabeling – PixelMind

An AI-powered image editing web application that detects text, allows users to edit or replace text, selects objects, and removes unwanted objects from images while preserving the surrounding background.

## Project Overview

PixelMind combines Optical Character Recognition (OCR), image segmentation, and AI-based image inpainting in one web application.

The application uses a React frontend and a Python Flask backend, with AI models running locally on the CPU.

## Features

### 1. OCR – Text Detection and Extraction
- Detects text regions inside uploaded images.
- Extracts text using EasyOCR and Tesseract OCR.
- Displays detected text and confidence scores.
- Identifies text regions that may need manual review.

### 2. Text Editing and Replacement
- Replace detected text with new text.
- Customize font family and font size.
- Change font weight and text style.
- Adjust text alignment and letter spacing.
- Apply text effects such as outlines and shadows.
- Edit text while preserving the surrounding image.

### 3. Object Selection
- Uses MobileSAM for AI-powered object segmentation.
- Selects objects using image prompts.
- Generates masks around selected objects.
- Prepares selected regions for object removal.

### 4. AI Object Removal
- Uses LaMa (Large Mask Inpainting) for image inpainting.
- Removes unwanted objects from selected image regions.
- Reconstructs missing areas using surrounding image information.
- Produces an edited image with a reconstructed background.

### 5. Image Management
- Upload images in PNG, JPG, JPEG, and WEBP formats.
- Preview uploaded and edited images.
- Download processed images.
- Supports uploads up to 20 MB and 225 million pixels by default.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| Flask | Backend API |
| React | Frontend development |
| Vite | Frontend build tool |
| PyTorch | Deep learning framework |
| MobileSAM | Object segmentation |
| LaMa | Image inpainting and object removal |
| EasyOCR | Text region detection and OCR |
| Tesseract OCR | Text recognition |
| OpenCV | Image processing |
| Pillow | Image manipulation |
| NumPy | Numerical and image operations |

## AI Models Used

| Model | Purpose | Model type |
|---|---|---|
| MobileSAM | Object selection and segmentation | Deep Learning |
| LaMa (Big-LaMa) | Object removal and image inpainting | Deep Learning |
| CRAFT | Text region detection through EasyOCR | Deep Learning |
| English G2 | English text recognition through EasyOCR | Deep Learning |
| Tesseract | Secondary text recognition | OCR engine |

---

# Installation Guide

Follow these instructions to download and run PixelMind on a new Windows computer.

## 1. Prerequisites

Install the following software:

1. **Python 3.10 or newer**
   - https://www.python.org/downloads/

2. **Node.js and npm**
   - https://nodejs.org/

3. **Git**
   - https://git-scm.com/downloads

4. **Tesseract OCR**
   - https://github.com/UB-Mannheim/tesseract/wiki

5. **Visual Studio Code** (recommended)
   - https://code.visualstudio.com/

Make sure Python, pip, Node.js, npm, and Git are available in PowerShell.

## 2. Download the Project

Open PowerShell and run:

```powershell
git clone https://github.com/sanjana07san-code/AI-Image-Relabeling.git
cd AI-Image-Relabeling
```

## 3. Download the AI Model Files

The AI model weights are not included in this GitHub repository because of their large file sizes.

Create the following folders:

```powershell
New-Item -ItemType Directory -Force models\easyocr
New-Item -ItemType Directory -Force models\lama
```

Download these four model files:

| Model file | Approximate size | Required location |
|---|---:|---|
| mobile_sam.pt | 40.7 MB | models/ |
| big-lama.pt | 205.8 MB | models/lama/ |
| craft_mlt_25k.pth | 83.2 MB | models/easyocr/ |
| english_g2.pth | 15.1 MB | models/easyocr/ |

### Model download links

**MobileSAM**
- Official project: https://github.com/ChaoningZhang/MobileSAM
- Download the `mobile_sam.pt` checkpoint from the project's `weights` folder.

**LaMa**
- Download `big-lama.pt`:
- https://huggingface.co/fashn-ai/LaMa/resolve/main/big-lama.pt

**CRAFT – EasyOCR text detection**
- Download `craft_mlt_25k.pth` from the official EasyOCR release:
- https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/craft_mlt_25k.zip

**English G2 – EasyOCR recognition**
- Download `english_g2.pth` from the official EasyOCR release:
- https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/english_g2.zip

Extract the two EasyOCR ZIP files and place the `.pth` files in `models/easyocr/`.

Your final model folder should look like this:

```text
AI-Image-Relabeling/
│
└── models/
    ├── mobile_sam.pt
    │
    ├── lama/
    │   └── big-lama.pt
    │
    └── easyocr/
        ├── craft_mlt_25k.pth
        └── english_g2.pth
```

Note: EasyOCR is configured to download missing model weights automatically. You can also supply the weights manually as described above.

## 4. Backend Installation

Open PowerShell in the project root.

Create a Python virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the backend requirements:

```powershell
pip install -r backend/requirements.txt
```

Install PyTorch CPU dependencies:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Install the AI libraries:

```powershell
pip install easyocr pytesseract simple-lama-inpainting
```

Install MobileSAM:

```powershell
pip install git+https://github.com/ChaoningZhang/MobileSAM.git
```

### Optional illustration restoration

Photo / texture mode remains the default and uses the existing LaMa workflow.
For illustrations and line art, install the optional dependencies:

```powershell
pip install -r backend\requirements-illustration.txt
```

Then choose **Illustration / line art** under **Background restoration** in
the editor. On first use, the backend downloads the Stable Diffusion inpainting
and Canny ControlNet models into the Hugging Face cache; this requires an
internet connection and several GB of storage. CPU inference is supported but
can be very slow. A CUDA-enabled PyTorch installation is used automatically
when available.

The selected models are `stable-diffusion-v1-5/stable-diffusion-inpainting`
and `lllyasviel/control_v11p_sd15_canny`; their revisions are pinned in
`backend/utils/illustration_inpainter.py`.

The illustration mode guides inpainting with surrounding Canny edges, clears
the selected region from that guide, and composites generated pixels only
inside the selected mask. It can invent plausible details where the original
content was hidden, so inspect results before using them. The model licenses
are CreativeML OpenRAIL-M and OpenRAIL; review their terms for your use case.

### Tesseract configuration

Install Tesseract OCR for Windows.

The backend currently expects Tesseract at:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

If you install it in another location, update the Tesseract executable path in `backend/app.py`.

## 5. Frontend Installation

Open a new PowerShell terminal:

```powershell
cd frontend
```

Install the frontend packages:

```powershell
npm install
```

Start the frontend:

```powershell
npm run dev
```

Vite will display the local frontend URL in the terminal, normally:

```text
http://localhost:5173
```

## 6. Run the Backend

Open another PowerShell terminal in the project root.

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Start the backend:

```powershell
cd backend
python app.py
```

The Flask backend runs at:

```text
http://127.0.0.1:5000
```

Health check:

```text
http://127.0.0.1:5000/api/health
```

Keep both backend and frontend terminals running while using the application.

---

## Project Structure

```text
AI-Image-Relabeling/
│
├── backend/
│   ├── app.py
│   ├── config.py
│   ├── requirements.txt
│   └── utils/
│       └── image_processor.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── api.js
│   │   ├── index.css
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
│
├── models/
│   ├── mobile_sam.pt
│   ├── lama/
│   │   └── big-lama.pt
│   └── easyocr/
│       ├── craft_mlt_25k.pth
│       └── english_g2.pth
│
├── tests/
├── cache/
├── uploads/
├── outputs/
├── .gitignore
└── README.md
```

## System Requirements

Recommended for local CPU execution:

- Windows 10 or Windows 11.
- Python 3.10 or newer.
- Node.js.
- Minimum 8 GB RAM; 16 GB recommended.
- Sufficient disk space for Python packages, model weights, and image processing.

Performance depends on the input image size and computer hardware.

## Important Notes

- All AI models are executed locally.
- GPU acceleration is not required by the current backend implementation.
- Model weights must be downloaded separately.
- Uploaded and processed images are stored in local folders.
- Set `PIXELMIND_MAX_IMAGE_PIXELS` to change the default 225-million-pixel
  ceiling; larger images are rejected without resizing.
- The application accepts uploads up to 20 MB.
- The English EasyOCR model is configured for English text recognition.
- Tesseract must be installed separately from Python packages.

## License and Acknowledgements

This project uses open-source technologies and pretrained models.

Please review the original licenses and usage conditions of MobileSAM, LaMa, EasyOCR, Tesseract, PyTorch, and other dependencies before redistributing or deploying them.

## Author

**Sanjana**

GitHub: https://github.com/sanjana07san-code

Project Repository: https://github.com/sanjana07san-code/AI-Image-Relabeling
