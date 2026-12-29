
import { Fragment, useEffect, useRef, useState } from "react";
import { uploadImage, getImageUrl } from "./api";
import "./App.css";

const API = "http://127.0.0.1:5000";

const FONT_OPTIONS = [
  "Arial", "Calibri", "Georgia", "Times New Roman", "Verdana",
  "Impact", "Comic Sans MS", "Papyrus", "Gabriola",
  "Brush Script MT", "Chiller",
];

function apiUrl(path) {
  if (!path) return "";
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${API}${path.startsWith("/") ? "" : "/"}${path}`;
}

function fitInlineTextFontSize(
  text,
  style,
  width,
  height,
  scale,
  fitToBox = true
) {
  const fontSize = Number(style?.font_size);
  const baseSize = fontSize * scale;

  if (!fitToBox) {
    return Math.max(1, baseSize);
  }

  if (!Number.isFinite(baseSize) || baseSize <= 0 || !text) {
    return Math.max(1, baseSize || 1);
  }

  const context = document.createElement("canvas").getContext("2d");

  if (!context) {
    return Math.max(1, baseSize);
  }

  const fontWeight =
    style.font_weight === "extra-bold" ? 900 : style.font_weight;
  context.font = `${style.font_style} ${fontWeight} ${baseSize}px "${style.font_family}"`;

  const metrics = context.measureText(text);
  const letterSpacing =
    Math.max(0, text.length - 1) *
    Number(style.letter_spacing || 0) *
    scale;
  const textWidth = metrics.width + letterSpacing;
  const textHeight =
    (metrics.actualBoundingBoxAscent || baseSize) +
    (metrics.actualBoundingBoxDescent || 0);
  const availableWidth = Math.max(1, width * scale - 2);
  const availableHeight = Math.max(1, height * scale - 2);
  const verticalScale = Number(style.vertical_scale || 100) / 100;
  const fitScale = Math.min(
    1,
    availableWidth / Math.max(1, textWidth),
    availableHeight / Math.max(1, textHeight * verticalScale)
  );

  return Math.max(1, baseSize * fitScale);
}

const DEFAULT_TEXT_STYLE = {
  font_family: "Arial",
  font_size: 0,
  font_color: "#222222",
  font_weight: "normal",
  font_style: "normal",
  text_align: "center",
  letter_spacing: 0,
  vertical_scale: 100,
  text_effect: "none",
  outline_color: "#ffffff",
  outline_width: 2,
  shadow_color: "#000000",
  shadow_blur: 3,
};

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [uploadedImage, setUploadedImage] = useState("");
  const [filename, setFilename] = useState("");

  const [history, setHistory] = useState([]);
  const [historyIndex, setHistoryIndex] = useState(0);

  const [tool, setTool] = useState("click");
  const [brushSize, setBrushSize] = useState(25);
  const [zoom, setZoom] = useState(100);
  const [colorTolerance, setColorTolerance] = useState(110);
  const [restorationMode, setRestorationMode] = useState("photo");

  const [detectedText, setDetectedText] = useState([]);
  const [ocrStatus, setOcrStatus] = useState("idle");
  const [selectedText, setSelectedText] = useState(null);
  const [replacement, setReplacement] = useState("");
  const [textStyle, setTextStyle] = useState(DEFAULT_TEXT_STYLE);
  const [autoMatchFont, setAutoMatchFont] = useState(false);
  const [imageDimensions, setImageDimensions] = useState({
    width: 0,
    height: 0,
  });
  const [imageDisplayScale, setImageDisplayScale] = useState(1);

  const [inlineEditor, setInlineEditor] = useState(null);
  const [editOptionItem, setEditOptionItem] = useState(null);
  const [newText, setNewText] = useState("New Text");
  const [newTextBox, setNewTextBox] = useState(null);
  const [newTextDragging, setNewTextDragging] = useState(false);

  const newTextDragRef = useRef(null);
  const inlineEditSnapshotRef = useRef(null);
  const inlineEditRequestRef = useRef(0);
  const inlinePreviewRequestRef = useRef(0);
  const inlinePreviewControllerRef = useRef(null);
  const inlinePreviewUrlRef = useRef("");
  const textStyleOverridesRef = useRef({});
  const ocrRequestRef = useRef({
    filename: "",
    status: "idle",
    token: 0,
  });

  const [loading, setLoading] = useState(false);
  const [drawing, setDrawing] = useState(false);
  const [compareValue, setCompareValue] = useState(50);
  const [showCompare, setShowCompare] = useState(false);
  const [message, setMessage] = useState("");
  const [downloadDialog, setDownloadDialog] = useState("");
  const [downloadFormat, setDownloadFormat] = useState("png");

  const imageRef = useRef(null);
  const maskCanvasRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const drawingRef = useRef(false);
  const lastPointRef = useRef(null);
  const clickPointRef = useRef(null);
  const textDragRef = useRef(null);
  const inlineInputRef = useRef(null);

  const currentVersion = history[historyIndex] || null;
  const currentImage = currentVersion?.url || uploadedImage;
  const currentFilename = currentVersion?.filename || filename;
  const originalImage = history[0]?.url || uploadedImage;

  const canUndo = historyIndex > 0;
  const canRedo = historyIndex < history.length - 1;

  useEffect(() => {
    return () => {
      if (preview?.startsWith("blob:")) {
        URL.revokeObjectURL(preview);
      }
    };
  }, [preview]);

  useEffect(() => {
    if (inlineEditor?.status === "ready") {
      requestAnimationFrame(() => {
        const input = inlineInputRef.current;
        if (!input) return;

        input.focus();
        const cursorPosition = input.value.length;
        input.setSelectionRange(cursorPosition, cursorPosition);
      });
    }
  }, [inlineEditor?.status, inlineEditor?.requestToken]);

  useEffect(() => {
    const image = imageRef.current;

    if (!image || !imageDimensions.width) return undefined;

    const measureScale = () => {
      const nextScale =
        image.getBoundingClientRect().width / imageDimensions.width;

      setImageDisplayScale((currentScale) =>
        Math.abs(currentScale - nextScale) < 0.001
          ? currentScale
          : nextScale
      );
    };

    const frame = requestAnimationFrame(measureScale);
    window.addEventListener("resize", measureScale);

    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("resize", measureScale);
    };
  }, [zoom, imageDimensions.width, currentImage]);

  useEffect(() => {
  const requestId = ++inlinePreviewRequestRef.current;
  const editor = inlineEditor;

  if (!editor || editor.status !== "ready") {
    if (inlinePreviewUrlRef.current) {
      URL.revokeObjectURL(inlinePreviewUrlRef.current);
      inlinePreviewUrlRef.current = "";
    }
    return undefined;
  }

  if (!editor.backgroundFilename || !currentFilename) {
    return undefined;
  }

  if (!editor.text.trim()) {
    if (inlinePreviewUrlRef.current) {
      URL.revokeObjectURL(inlinePreviewUrlRef.current);
      inlinePreviewUrlRef.current = "";
    }

    setInlineEditor(previous =>
      previous?.requestToken === editor.requestToken
        ? {
            ...previous,
            previewImageUrl: "",
            previewRendering: false,
          }
        : previous
    );

    return undefined;
  }

  let cancelled = false;
  const controller = new AbortController();
  inlinePreviewControllerRef.current = controller;

  setInlineEditor(previous =>
    previous?.requestToken === editor.requestToken
      ? { ...previous, previewRendering: true }
      : previous
  );

  const timeout = window.setTimeout(async () => {
    try {
      const response = await fetch(
        `${API}/api/preservation/inline-edit`,
        {
          method: "POST",
          signal: controller.signal,
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            filename: currentFilename,
            replacement_text: editor.text.trim(),
            original_text: editor.item.text || "",
            x: editor.item.x,
            y: editor.item.y,
            width: editor.item.width,
            height: editor.item.height,
            target_x: editor.targetX,
            target_y: editor.targetY,
            background_filename: editor.backgroundFilename,
            auto_match_font: false,
            style_overrides: editor.style,
            preserve_font_size: Object.prototype.hasOwnProperty.call(
              editor.styleOverrides || {},
              "font_size"
            ),
            restoration_mode: restorationMode,
            preview_only: true,
          }),
        }
      );

      if (!response.ok) {
        const result = await response.json();
        throw new Error(
          result.error || "Could not render the live text preview."
        );
      }

      const previewUrl = URL.createObjectURL(await response.blob());
      if (inlinePreviewControllerRef.current === controller) {
        inlinePreviewControllerRef.current = null;
      }

      if (
        cancelled ||
        inlinePreviewRequestRef.current !== requestId
      ) {
        URL.revokeObjectURL(previewUrl);
        return;
      }

      if (inlinePreviewUrlRef.current) {
        URL.revokeObjectURL(inlinePreviewUrlRef.current);
      }

      inlinePreviewUrlRef.current = previewUrl;

      setInlineEditor(previous =>
        previous?.requestToken === editor.requestToken
          ? {
              ...previous,
              previewImageUrl: previewUrl,
              previewRendering: false,
            }
          : previous
      );
    } catch (error) {
      if (inlinePreviewControllerRef.current === controller) {
        inlinePreviewControllerRef.current = null;
      }

      if (
        cancelled ||
        error.name === "AbortError" ||
        inlinePreviewRequestRef.current !== requestId
      ) {
        return;
      }

      setInlineEditor(previous =>
        previous?.requestToken === editor.requestToken
          ? {
              ...previous,
              previewRendering: false,
            }
          : previous
      );

      setMessage(
        error.message || "Could not render the live text preview."
      );
    }
  }, 500);

  return () => {
    cancelled = true;
    window.clearTimeout(timeout);
    controller.abort();
    if (inlinePreviewControllerRef.current === controller) {
      inlinePreviewControllerRef.current = null;
    }
  };
}, [
  inlineEditor?.text,
  inlineEditor?.style,
  inlineEditor?.styleOverrides,
  inlineEditor?.status,
  inlineEditor?.requestToken,
  inlineEditor?.backgroundFilename,
  currentFilename,
  restorationMode,
]);

  useEffect(
    () => () => {
      inlinePreviewRequestRef.current += 1;
      inlinePreviewControllerRef.current?.abort();
      inlinePreviewControllerRef.current = null;
      if (inlinePreviewUrlRef.current) {
        URL.revokeObjectURL(inlinePreviewUrlRef.current);
        inlinePreviewUrlRef.current = "";
      }
    },
    []
  );

  function updateTextStyle(key, value) {
    setTextStyle((previous) => ({ ...previous, [key]: value }));

    const styleOverrides = { ...textStyleOverridesRef.current };
    if (key === "font_size" && Number(value) === 0) {
      delete styleOverrides[key];
    } else {
      styleOverrides[key] = value;
    }
    textStyleOverridesRef.current = styleOverrides;

    setInlineEditor((previous) => {
      if (!previous) return previous;

      const detectedStyle =
        previous.detectedStyle || previous.style || {};
      const style = { ...detectedStyle, ...styleOverrides };

      if (key === "font_size" && Number(value) === 0) {
        style.font_size = detectedStyle.font_size;
      }

      return {
        ...previous,
        style,
        styleOverrides,
      };
    });
  }

  function adjustInlineFontSize(amount) {
    if (!inlineEditor?.style) return;

    const currentSize = Number(inlineEditor.style.font_size) || 1;
    updateTextStyle(
      "font_size",
      Math.max(1, Math.min(300, currentSize + amount))
    );
  }

  function placeNewText(point) {
    const width = Math.min(220, imageDimensions.width);
    const height = Math.min(70, imageDimensions.height);

    const x = Math.max(
      0,
      Math.min(imageDimensions.width - width, point.x)
    );

    const y = Math.max(
      0,
      Math.min(imageDimensions.height - height, point.y)
    );

    setNewTextBox({ x, y, width, height });
    setMessage(
      "Text box placed. Drag inside it to move, or drag a corner to resize."
    );
  }

  function handleNewTextDragStart(event) {
    if (!newTextBox || loading) return;

    const point = getImagePoint(event);
    if (!point) return;

    const handle = event.target.closest("[data-resize]")?.dataset.resize;

    newTextDragRef.current = {
      mode: handle ? "resize" : "move",
      handle,
      startX: point.x,
      startY: point.y,
      originalX: newTextBox.x,
      originalY: newTextBox.y,
      originalWidth: newTextBox.width,
      originalHeight: newTextBox.height,
    };

    event.preventDefault();
    event.stopPropagation();
    event.currentTarget.setPointerCapture(event.pointerId);
    setNewTextDragging(true);
  }

  function handleNewTextDragMove(event) {
    const drag = newTextDragRef.current;
    if (!drag || !newTextBox) return;

    const point = getImagePoint(event);
    if (!point) return;

    const dx = point.x - drag.startX;
    const dy = point.y - drag.startY;

    if (drag.mode === "move") {
      const x = Math.max(
        0,
        Math.min(
          imageDimensions.width - drag.originalWidth,
          drag.originalX + dx
        )
      );

      const y = Math.max(
        0,
        Math.min(
          imageDimensions.height - drag.originalHeight,
          drag.originalY + dy
        )
      );

      setNewTextBox((previous) => ({ ...previous, x, y }));
      return;
    }

    const minWidth = Math.min(35, imageDimensions.width);
    const minHeight = Math.min(25, imageDimensions.height);

    let left = drag.originalX;
    let top = drag.originalY;
    let right = drag.originalX + drag.originalWidth;
    let bottom = drag.originalY + drag.originalHeight;

    if (drag.handle.includes("e")) {
      right = Math.max(
        left + minWidth,
        Math.min(imageDimensions.width, right + dx)
      );
    }

    if (drag.handle.includes("w")) {
      left = Math.max(
        0,
        Math.min(right - minWidth, left + dx)
      );
    }

    if (drag.handle.includes("s")) {
      bottom = Math.max(
        top + minHeight,
        Math.min(imageDimensions.height, bottom + dy)
      );
    }

    if (drag.handle.includes("n")) {
      top = Math.max(
        0,
        Math.min(bottom - minHeight, top + dy)
      );
    }

    setNewTextBox({
      x: left,
      y: top,
      width: right - left,
      height: bottom - top,
    });
  }

  function handleNewTextDragEnd() {
    newTextDragRef.current = null;
    setNewTextDragging(false);
  }

  async function applyNewText() {
    if (!currentFilename || !newTextBox) {
      setMessage("Click the image to place a text box first.");
      return;
    }

    if (!newText.trim()) {
      setMessage("Enter the text you want to add.");
      return;
    }

    setLoading(true);
    setMessage("Adding new text to the image...");

    try {
      const response = await fetch(
        `${API}/api/preservation/add-text`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            filename: currentFilename,
            text: newText.trim(),
            ...newTextBox,
            ...textStyle,
            font_size: textStyle.font_size || 40,
          }),
        }
      );

      const result = await response.json();

      if (!response.ok) {
        throw new Error(result.error || "Could not add text.");
      }

      await addEditedVersion(result, "Added Text");

      setNewTextBox(null);
      setNewText("New Text");
      setMessage("New text added successfully.");
    } catch (error) {
      setMessage(error.message || "Adding text failed.");
    } finally {
      setLoading(false);
    }
  }

  function resetTextStyle() {
    textStyleOverridesRef.current = {};
    setTextStyle(DEFAULT_TEXT_STYLE);
    setInlineEditor((previous) =>
      previous
        ? {
            ...previous,
            styleOverrides: {},
            style: previous.detectedStyle || previous.style,
          }
        : previous
    );
  }

  function clearMask() {
    const mask = maskCanvasRef.current;
    const overlay = overlayCanvasRef.current;

    if (mask) {
      const ctx = mask.getContext("2d");
      ctx.clearRect(0, 0, mask.width, mask.height);
      ctx.fillStyle = "black";
      ctx.fillRect(0, 0, mask.width, mask.height);
    }

    if (overlay) {
      overlay
        .getContext("2d")
        .clearRect(0, 0, overlay.width, overlay.height);
    }
  }

  function prepareCanvases() {
    const image = imageRef.current;
    const mask = maskCanvasRef.current;
    const overlay = overlayCanvasRef.current;

    if (!image || !mask || !overlay || !image.naturalWidth) return;

    mask.width = image.naturalWidth;
    mask.height = image.naturalHeight;
    overlay.width = image.naturalWidth;
    overlay.height = image.naturalHeight;

    const ctx = mask.getContext("2d");
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, mask.width, mask.height);

    overlay
      .getContext("2d")
      .clearRect(0, 0, overlay.width, overlay.height);

    setImageDimensions({
      width: image.naturalWidth,
      height: image.naturalHeight,
    });
  }

  function renderOverlay() {
    const mask = maskCanvasRef.current;
    const overlay = overlayCanvasRef.current;

    if (!mask || !overlay || !mask.width || !mask.height) return;

    const pixels = mask
      .getContext("2d")
      .getImageData(0, 0, mask.width, mask.height);

    const ctx = overlay.getContext("2d");
    const output = ctx.createImageData(mask.width, mask.height);

    for (let i = 0; i < pixels.data.length; i += 4) {
      if (pixels.data[i] > 127) {
        output.data[i] = 255;
        output.data[i + 1] = 55;
        output.data[i + 2] = 55;
        output.data[i + 3] = 115;
      }
    }

    ctx.clearRect(0, 0, overlay.width, overlay.height);
    ctx.putImageData(output, 0, 0);
  }

  function getImagePoint(event) {
    const image = imageRef.current;
    if (!image) return null;

    const rect = image.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;

    return {
      x: Math.max(
        0,
        Math.min(
          image.naturalWidth - 1,
          Math.round(
            ((event.clientX - rect.left) / rect.width) *
              image.naturalWidth
          )
        )
      ),
      y: Math.max(
        0,
        Math.min(
          image.naturalHeight - 1,
          Math.round(
            ((event.clientY - rect.top) / rect.height) *
              image.naturalHeight
          )
        )
      ),
    };
  }

  function drawBrushLine(from, to) {
    const mask = maskCanvasRef.current;
    if (!mask || !from || !to) return;

    const ctx = mask.getContext("2d");
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.lineWidth = Number(brushSize);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = tool === "eraser" ? "black" : "white";
    ctx.stroke();

    renderOverlay();
  }

  function selectColor(point) {
    const image = imageRef.current;
    const mask = maskCanvasRef.current;

    if (!image || !mask || !mask.width) {
      setMessage("Image selection area is not ready.");
      return;
    }

    try {
      const sourceCanvas = document.createElement("canvas");
      sourceCanvas.width = image.naturalWidth;
      sourceCanvas.height = image.naturalHeight;

      const sourceCtx = sourceCanvas.getContext(
        "2d",
        { willReadFrequently: true }
      );

      sourceCtx.drawImage(image, 0, 0);

      const sourcePixels = sourceCtx.getImageData(
        0,
        0,
        sourceCanvas.width,
        sourceCanvas.height
      );

      const index =
        (point.y * sourceCanvas.width + point.x) * 4;

      const targetR = sourcePixels.data[index];
      const targetG = sourcePixels.data[index + 1];
      const targetB = sourcePixels.data[index + 2];

      const toleranceSquared = Number(colorTolerance) ** 2;

      const maskCtx = mask.getContext("2d");
      const maskPixels = maskCtx.getImageData(
        0,
        0,
        mask.width,
        mask.height
      );

      let count = 0;

      for (let i = 0; i < sourcePixels.data.length; i += 4) {
        const dr = sourcePixels.data[i] - targetR;
        const dg = sourcePixels.data[i + 1] - targetG;
        const db = sourcePixels.data[i + 2] - targetB;

        if (
          dr * dr + dg * dg + db * db <= toleranceSquared
        ) {
          maskPixels.data[i] = 255;
          maskPixels.data[i + 1] = 255;
          maskPixels.data[i + 2] = 255;
          maskPixels.data[i + 3] = 255;
          count++;
        }
      }

      maskCtx.putImageData(maskPixels, 0, 0);
      renderOverlay();

      setMessage(
        count
          ? `Smart Color Select selected ${count.toLocaleString()} pixels. Review the red selection before removing.`
          : "No matching pixels found. Try increasing Color Tolerance."
      );
    } catch (error) {
      console.error(error);
      setMessage("Color selection failed. Try Click Select.");
    }
  }

  function resetTextDetection() {
    ocrRequestRef.current = {
      filename: "",
      status: "idle",
      token: ocrRequestRef.current.token + 1,
    };
    setOcrStatus("idle");
  }

  function handleFileChange(selectedFile) {
    if (!selectedFile) return;
    inlineEditRequestRef.current += 1;
    setLoading(false);

    const extension = selectedFile.name
      .split(".")
      .pop()
      .toLowerCase();

    const supportedExtensions = [
      "png", "jpg", "jpeg", "webp", "gif",
      "bmp", "tif", "tiff", "eps",
    ];

    if (!supportedExtensions.includes(extension)) {
      setMessage("Please select a supported image file.");
      return;
    }

    if (preview?.startsWith("blob:")) {
      URL.revokeObjectURL(preview);
    }

    setFile(selectedFile);

    if (["tif", "tiff", "eps"].includes(extension)) {
      setPreview("");
      setMessage("This image will be previewed after uploading.");
    } else {
      setPreview(URL.createObjectURL(selectedFile));
      setMessage("");
    }

    setUploadedImage("");
    setFilename("");
    setHistory([]);
    setHistoryIndex(0);
    resetTextDetection();
    setSelectedText(null);
    setReplacement("");
    setInlineEditor(null);
    setEditOptionItem(null);
    inlineEditSnapshotRef.current = null;
    setNewTextBox(null);
    setNewText("New Text");
    resetTextStyle();
    setZoom(100);
    setShowCompare(false);
  }

  async function handleUpload() {
    if (!file) {
      setMessage("Choose an image first.");
      return;
    }

    setLoading(true);
    setMessage("Uploading and processing image...");

    try {
      const result = await uploadImage(file);

      if (!result?.filename) {
        throw new Error(result?.error || "Upload failed.");
      }

      const imageUrl = getImageUrl(result.filename);

      if (preview?.startsWith("blob:")) {
        URL.revokeObjectURL(preview);
      }

      setFilename(result.filename);
      setUploadedImage(imageUrl);
      setPreview(imageUrl);

      setHistory([
        {
          filename: result.filename,
          url: imageUrl,
          label: "Original",
        },
      ]);

      setHistoryIndex(0);
      resetTextDetection();
      setDetectedText([]);
      setSelectedText(null);
      setReplacement("");
      setInlineEditor(null);
      setEditOptionItem(null);
      inlineEditSnapshotRef.current = null;
      setMessage("Image uploaded. Click Detect Text to scan this image.");
    } catch (error) {
      setMessage(error.message || "Image upload failed.");
    } finally {
      setLoading(false);
    }

  }

  async function loadMaskImage(maskUrl) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.crossOrigin = "anonymous";
      image.onload = () => resolve(image);
      image.onerror = () =>
        reject(new Error("Could not load selection mask."));
      image.src = apiUrl(maskUrl);
    });
  }

  async function selectObject(point) {
    if (!currentFilename || loading) return;

    setLoading(true);
    setMessage("Selecting object with AI...");

    try {
      const response = await fetch(
        `${API}/api/object-removal/select`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            source_filename: currentFilename,
            point: [point.x, point.y],
          }),
        }
      );

      const result = await response.json();

      if (!response.ok) {
        throw new Error(result.error || "AI selection failed.");
      }

      const maskUrl =
        result.mask_url ||
        (result.mask_filename
          ? `/api/outputs/${encodeURIComponent(result.mask_filename)}`
          : "");

      if (!maskUrl) {
        throw new Error("The server did not return a selection mask.");
      }

      const maskImage = await loadMaskImage(maskUrl);
      const maskCanvas = maskCanvasRef.current;

      if (!maskCanvas) {
        throw new Error("Selection canvas is not ready.");
      }

      const ctx = maskCanvas.getContext("2d");
      const tempCanvas = document.createElement("canvas");

      tempCanvas.width = maskCanvas.width;
      tempCanvas.height = maskCanvas.height;

      tempCanvas
        .getContext("2d")
        .drawImage(
          maskImage,
          0,
          0,
          tempCanvas.width,
          tempCanvas.height
        );

      const existing = ctx.getImageData(
        0,
        0,
        maskCanvas.width,
        maskCanvas.height
      );

      const incoming = tempCanvas
        .getContext("2d")
        .getImageData(
          0,
          0,
          tempCanvas.width,
          tempCanvas.height
        );

      for (let i = 0; i < existing.data.length; i += 4) {
        const value =
          existing.data[i] > 127 || incoming.data[i] > 127
            ? 255
            : 0;

        existing.data[i] = value;
        existing.data[i + 1] = value;
        existing.data[i + 2] = value;
        existing.data[i + 3] = 255;
      }

      ctx.putImageData(existing, 0, 0);
      renderOverlay();

      setMessage(
        "Object selected. Refine the selection or remove it."
      );
    } catch (error) {
      setMessage(error.message || "Could not select that object.");
    } finally {
      setLoading(false);
    }
  }

  function handlePointerDown(event) {
    if (!currentImage || loading) return;

    const point = getImagePoint(event);
    if (!point) return;

    if (
      tool === "click" ||
      tool === "color" ||
      tool === "addText"
    ) {
      clickPointRef.current = point;
      return;
    }

    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);

    drawingRef.current = true;
    setDrawing(true);
    lastPointRef.current = point;

    drawBrushLine(point, point);
  }

  function handlePointerMove(event) {
    if (
      !drawingRef.current ||
      tool === "click" ||
      tool === "color"
    ) {
      return;
    }

    const point = getImagePoint(event);
    if (!point) return;

    drawBrushLine(lastPointRef.current, point);
    lastPointRef.current = point;
  }

  async function handlePointerUp() {
    if (clickPointRef.current) {
      const point = clickPointRef.current;
      clickPointRef.current = null;

      if (tool === "click") {
        await selectObject(point);
      } else if (tool === "color") {
        selectColor(point);
      } else if (tool === "addText") {
        placeNewText(point);
      }

      return;
    }

    drawingRef.current = false;
    setDrawing(false);
    lastPointRef.current = null;
  }

  function undo() {
    if (!canUndo) return;

    setHistoryIndex((index) => index - 1);
    setSelectedText(null);
    setReplacement("");
    setInlineEditor(null);
    inlineEditSnapshotRef.current = null;
    clearMask();
    setMessage("Undid the last edit.");
  }

  function redo() {
    if (!canRedo) return;

    setHistoryIndex((index) => index + 1);
    setSelectedText(null);
    setReplacement("");
    setInlineEditor(null);
    inlineEditSnapshotRef.current = null;
    clearMask();
    setMessage("Restored the next edit.");
  }

  function resetSelection() {
    clearMask();
    setMessage("Selection cleared.");
  }

  function resetAll() {
    if (!history.length) return;

    setHistoryIndex(0);
    setSelectedText(null);
    setReplacement("");
    setInlineEditor(null);
    inlineEditSnapshotRef.current = null;
    resetTextStyle();
    clearMask();
    setShowCompare(false);
    setMessage("Image restored to its original version.");
  }

  async function addEditedVersion(result, label) {
    const editedFilename =
      result.edited_filename || result.output_filename;

    const editedUrl =
      result.edited_url ||
      result.output_url ||
      (editedFilename
        ? `/api/outputs/${encodeURIComponent(editedFilename)}`
        : "");

    if (!editedFilename || !editedUrl) {
      throw new Error(
        "The backend did not return the edited image."
      );
    }

    const updatedHistory = history.slice(0, historyIndex + 1);

    updatedHistory.push({
      filename: editedFilename,
      url: apiUrl(editedUrl),
      label: `${label} ${historyIndex + 1}`,
    });

    setHistory(updatedHistory);
    setHistoryIndex(updatedHistory.length - 1);
    setSelectedText(null);
    setReplacement("");
    setInlineEditor(null);
    inlineEditSnapshotRef.current = null;
    setNewTextBox(null);
    setShowCompare(false);
  }

  function isSameDetectedRegion(region, target) {
    return (
      region === target ||
      (
        Number(region.x) === Number(target.x) &&
        Number(region.y) === Number(target.y) &&
        region.text === target.text
      )
    );
  }

  function updateDetectedRegion(target, changes) {
    setDetectedText((previous) =>
      previous.map((region) => {
        if (!isSameDetectedRegion(region, target)) return region;

        const updated = { ...region, ...changes };
        delete updated.displayX;
        delete updated.displayY;
        return updated;
      })
    );
  }

  async function removeObject() {
    const maskCanvas = maskCanvasRef.current;

    if (!currentFilename || !maskCanvas) {
      setMessage("Upload an image first.");
      return;
    }

    const pixels = maskCanvas
      .getContext("2d")
      .getImageData(
        0,
        0,
        maskCanvas.width,
        maskCanvas.height
      );

    let selectedPixels = 0;

    for (let i = 0; i < pixels.data.length; i += 4) {
      if (pixels.data[i] > 127) selectedPixels++;
    }

    if (!selectedPixels) {
      setMessage(
        "Select an object first using Click Select, Smart Color Select, or Brush."
      );
      return;
    }

    setLoading(true);
    setMessage(
      restorationMode === "illustration"
        ? "Restoring illustration lines. First use may download several GB of model files..."
        : "Removing object. Please wait..."
    );

    try {
      const blob = await new Promise((resolve, reject) => {
        maskCanvas.toBlob(
          (value) =>
            value
              ? resolve(value)
              : reject(
                  new Error("Could not prepare selection mask.")
                ),
          "image/png"
        );
      });

      const formData = new FormData();
      formData.append("source_filename", currentFilename);
      formData.append("mask", blob, "selection.png");
      formData.append("restoration_mode", restorationMode);

      const response = await fetch(
        `${API}/api/object-removal/apply`,
        {
          method: "POST",
          body: formData,
        }
      );

      const result = await response.json();

      if (!response.ok) {
        throw new Error(result.error || "Object removal failed.");
      }

      await addEditedVersion(result, "Edit");
      clearMask();

      setMessage(
        "Object removed successfully. You can select another object."
      );
    } catch (error) {
      setMessage(error.message || "Object removal failed.");
    } finally {
      setLoading(false);
    }
  }

  async function detectTextForFilename(targetFilename) {
    if (!targetFilename) {
      setMessage("Upload an image first.");
      return;
    }

    const currentRequest = ocrRequestRef.current;

    if (
      currentRequest.filename === targetFilename &&
      (
        currentRequest.status === "loading" ||
        currentRequest.status === "complete"
      )
    ) {
      return;
    }

    const requestToken = currentRequest.token + 1;
    ocrRequestRef.current = {
      filename: targetFilename,
      status: "loading",
      token: requestToken,
    };

    setOcrStatus("loading");
    setLoading(true);
    setMessage("Detecting text...");

    try {
      const response = await fetch(
        `${API}/api/preservation/detect`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ filename: targetFilename }),
        }
      );

      const result = await response.json();

      if (!response.ok) {
        throw new Error(result?.error || "Text detection failed.");
      }

      if (ocrRequestRef.current.token !== requestToken) return;

      const regions = Array.isArray(result?.detected_text)
        ? result.detected_text
        : Array.isArray(result?.results)
          ? result.results
          : null;

      if (!regions) {
        throw new Error("Text detection returned an invalid response.");
      }

      setDetectedText(regions);
      ocrRequestRef.current = {
        filename: targetFilename,
        status: "complete",
        token: requestToken,
      };
      setOcrStatus("complete");
      setTool("text");
      setSelectedText(null);
      setReplacement("");
      setInlineEditor(null);
      inlineEditSnapshotRef.current = null;

      setMessage(
        `Text detection completed. Found ${regions.length} regions.`
      );
    } catch (error) {
      if (ocrRequestRef.current.token === requestToken) {
        ocrRequestRef.current = {
          filename: targetFilename,
          status: "error",
          token: requestToken,
        };
        setOcrStatus("error");
        setMessage(error.message || "Text detection failed.");
      }
    } finally {
      if (ocrRequestRef.current.token === requestToken) {
        setLoading(false);
      }
    }
  }

  async function detectText() {
    await detectTextForFilename(filename);
  }

  async function applyReplacement() {
    if (!currentFilename || !selectedText) {
      setMessage("Select a detected text region first.");
      return;
    }

    if (!replacement.trim()) {
      setMessage("Enter the replacement text.");
      return;
    }

    setLoading(true);
    setMessage(
      "Removing old text and applying your selected style..."
    );

    try {
      const response = await fetch(
        `${API}/api/preservation/inline-edit`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            filename: currentFilename,
            replacement_text: replacement.trim(),
            original_text: selectedText.text || "",
            x: selectedText.x,
            y: selectedText.y,
            width: selectedText.width,
            height: selectedText.height,
            target_x: selectedText.x,
            target_y: selectedText.y,
            original_color: selectedText.original_color,
            style_overrides: { ...textStyleOverridesRef.current },
            restoration_mode: restorationMode,
          }),
        }
      );

      const result = await response.json();

      if (!response.ok) {
        throw new Error(
          result.error || "Text replacement failed."
        );
      }

      await addEditedVersion(result, "Text Edit");
      updateDetectedRegion(selectedText, {
        text: replacement.trim(),
      });
      setMessage(
        "Text replaced successfully using your selected style."
      );
    } catch (error) {
      setMessage(error.message || "Text replacement failed.");
    } finally {
      setLoading(false);
    }
  }

  async function deleteText() {
    if (!currentFilename || !selectedText) {
      setMessage("Select a detected text region first.");
      return;
    }

    setLoading(true);
    setMessage("Deleting selected text with AI. Please wait...");

    try {
      const response = await fetch(
        `${API}/api/preservation/delete-text`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            source_filename: currentFilename,
            x: selectedText.x,
            y: selectedText.y,
            width: selectedText.width,
            height: selectedText.height,
            restoration_mode: restorationMode,
          }),
        }
      );

      const result = await response.json();

      if (!response.ok) {
        throw new Error(
          result.error || "Text deletion failed."
        );
      }

      await addEditedVersion(result, "Text Delete");
      setDetectedText((previous) =>
        previous.map((region) =>
          isSameDetectedRegion(region, selectedText)
            ? { ...region, removed: true }
            : region
        )
      );
      setSelectedText(null);
      setReplacement("");
      setEditOptionItem(null);
      setMessage("Selected text deleted successfully.");
    } catch (error) {
      setMessage(error.message || "Text deletion failed.");
    } finally {
      setLoading(false);
    }
  }

  function selectTextRegion(item) {
    if (!item || item.removed) return;

    setEditOptionItem(null);
    setSelectedText(item);
    setReplacement(item.text || "");

    // Selecting OCR text must not modify the user's font settings.
    setMessage(
      "Text selected. You can use inline editing or the style editor."
    );
  }

  function showInlineEditOption(event, item) {
    event.preventDefault();
    event.stopPropagation();

    if (loading || !item || item.removed) return;

    setSelectedText(item);
    setReplacement(item.text || "");
    setEditOptionItem(item);
    setMessage("Click Edit to replace this text.");
  }

  async function openInlineEditor(item) {
    if (loading || !item || !currentFilename || inlineEditor) return;

    setEditOptionItem(null);

    // Save the current editor state so Cancel can restore it.
    inlineEditSnapshotRef.current = {
      selectedText,
      replacement,
    };

    const requestToken = inlineEditRequestRef.current + 1;
    inlineEditRequestRef.current = requestToken;
    const styleOverrides = { ...textStyleOverridesRef.current };

    setSelectedText(item);
    setReplacement(item.text || "");

    setInlineEditor({
      item,
      text: item.text || "",
      targetX: Number(item.x),
      targetY: Number(item.y),
      hasStartedReplacement: false,
      autoMatchFont,
      styleOverrides,
      status: "preparing",
      requestToken,
    });

    setLoading(true);
    setMessage("Restoring the text background for live editing...");

    try {
      const response = await fetch(
        `${API}/api/preservation/inline-edit`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            filename: currentFilename,
            replacement_text: item.text || "",
            original_text: item.text || "",
            x: item.x,
            y: item.y,
            width: item.width,
            height: item.height,
            target_x: item.x,
            target_y: item.y,
            original_color: item.original_color,
            auto_match_font: autoMatchFont,
            style_overrides: styleOverrides,
            restoration_mode: restorationMode,
            preview_only: true,
          }),
        }
      );

      const result = await response.json();

      if (!response.ok) {
        throw new Error(
          result.error || "Could not prepare the text preview."
        );
      }

      if (inlineEditRequestRef.current !== requestToken) return;

      if (result.preview_only !== true) {
        throw new Error(
          "The backend did not return a temporary text preview. Restart the backend and try again."
        );
      }

      const backgroundUrl = result.output_url || result.edited_url;

      if (!backgroundUrl) {
        throw new Error("The backend did not return a cleaned preview.");
      }

      if (!result.output_filename) {
        throw new Error("The backend did not return the cleaned background file.");
      }

      const responseAppliedStyle = result.applied_style || {};
      const responseDetectedStyle =
        result.detected_style || responseAppliedStyle;

      if (
        !responseDetectedStyle?.font_family ||
        !Number(responseDetectedStyle.font_size)
      ) {
        throw new Error(
          "The backend could not estimate the original text style."
        );
      }

      const detectedStyle = {
        ...DEFAULT_TEXT_STYLE,
        ...responseDetectedStyle,
        font_color:
          responseDetectedStyle.font_color ||
          item.original_color ||
          DEFAULT_TEXT_STYLE.font_color,
        outline_color:
          responseDetectedStyle.outline_color ||
          DEFAULT_TEXT_STYLE.outline_color,
        shadow_color:
          responseDetectedStyle.shadow_color ||
          DEFAULT_TEXT_STYLE.shadow_color,
      };
      const explicitFontSize = Number(styleOverrides.font_size);
      const appliedStyle = {
        ...detectedStyle,
        ...responseAppliedStyle,
        ...styleOverrides,
        font_family:
          styleOverrides.font_family ||
          responseAppliedStyle.font_family ||
          responseDetectedStyle.font_family,
        font_size:
          explicitFontSize > 0
            ? explicitFontSize
            : Number(
                responseAppliedStyle.font_size ||
                  responseDetectedStyle.font_size
              ),
        font_color:
          styleOverrides.font_color ||
          responseAppliedStyle.font_color ||
          responseDetectedStyle.font_color ||
          item.original_color ||
          DEFAULT_TEXT_STYLE.font_color,
        outline_color:
          styleOverrides.outline_color ||
          responseAppliedStyle.outline_color ||
          responseDetectedStyle.outline_color ||
          DEFAULT_TEXT_STYLE.outline_color,
        shadow_color:
          styleOverrides.shadow_color ||
          responseAppliedStyle.shadow_color ||
          responseDetectedStyle.shadow_color ||
          DEFAULT_TEXT_STYLE.shadow_color,
      };

      setInlineEditor((previous) =>
        previous?.requestToken === requestToken
          ? {
              ...previous,
              backgroundUrl: apiUrl(backgroundUrl),
              backgroundFilename: result.output_filename,
              detectedStyle,
              style: appliedStyle,
              fontMatchWarning: result.font_match_warning || "",
              status: "loading-preview",
            }
          : previous
      );
    } catch (error) {
      if (inlineEditRequestRef.current === requestToken) {
        cancelInlineEdit(
          error.message || "Could not prepare the text preview."
        );
      }
    }
  }

  function handleInlinePreviewLoaded(requestToken) {
    if (inlineEditRequestRef.current !== requestToken) return;

    setInlineEditor((previous) =>
      previous?.requestToken === requestToken
        ? { ...previous, status: "ready" }
        : previous
    );
    setLoading(false);
    setMessage(
      inlineEditor?.requestToken === requestToken &&
        inlineEditor.fontMatchWarning
        ? inlineEditor.fontMatchWarning
        : "Type directly on the image. Press Enter to apply or Escape to cancel."
    );
  }

  function handleInlinePreviewError(requestToken) {
    if (inlineEditRequestRef.current !== requestToken) return;

    cancelInlineEdit("Could not load the cleaned background preview.");
  }

  function cancelInlineEdit(
    statusMessage = "Inline editing cancelled. The image was not changed."
  ) {
    if (!inlineEditor && !inlineEditSnapshotRef.current) return;

    inlineEditRequestRef.current += 1;
    inlinePreviewRequestRef.current += 1;
    inlinePreviewControllerRef.current?.abort();
    inlinePreviewControllerRef.current = null;
    const snapshot = inlineEditSnapshotRef.current;

    setInlineEditor(null);
    setEditOptionItem(null);
    setLoading(false);

    if (snapshot) {
      setSelectedText(snapshot.selectedText);
      setReplacement(snapshot.replacement);
    }

    inlineEditSnapshotRef.current = null;
    setMessage(statusMessage);
  }

  function handleTextDragStart(event, item, index) {
    if (loading || inlineEditor) return;

    const point = getImagePoint(event);
    if (!point) return;

    textDragRef.current = {
      item,
      index,
      startX: point.x,
      startY: point.y,
      originalX: Number(item.x),
      originalY: Number(item.y),
      targetX: Number(item.x),
      targetY: Number(item.y),
      moved: false,
    };

    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
  }

  function handleTextDragMove(event) {
    const drag = textDragRef.current;
    if (!drag || loading) return;

    const point = getImagePoint(event);
    if (!point) return;

    const dx = point.x - drag.startX;
    const dy = point.y - drag.startY;

    if (Math.abs(dx) > 2 || Math.abs(dy) > 2) {
      drag.moved = true;
    }

    if (!drag.moved) return;

    const maxX = Math.max(
      0,
      imageDimensions.width - Number(drag.item.width)
    );
    const maxY = Math.max(
      0,
      imageDimensions.height - Number(drag.item.height)
    );

    drag.targetX = Math.max(
      0,
      Math.min(maxX, drag.originalX + dx)
    );
    drag.targetY = Math.max(
      0,
      Math.min(maxY, drag.originalY + dy)
    );

    setDetectedText((previous) =>
      previous.map((item, index) =>
        index === drag.index
          ? {
              ...item,
              displayX: drag.targetX,
              displayY: drag.targetY,
            }
          : item
      )
    );
  }

  async function handleTextDragEnd() {
    const drag = textDragRef.current;
    textDragRef.current = null;

    if (!drag || !drag.moved) return;

    const { item, index, targetX, targetY } = drag;

    if (
      Math.round(targetX) === Math.round(Number(item.x)) &&
      Math.round(targetY) === Math.round(Number(item.y))
    ) {
      setDetectedText((previous) =>
        previous.map((region, regionIndex) => {
          if (regionIndex !== index) return region;

          const restored = { ...region };
          delete restored.displayX;
          delete restored.displayY;
          return restored;
        })
      );

      return;
    }

    setLoading(true);
    setMessage("Moving text...");

    try {
      const response = await fetch(
        `${API}/api/preservation/inline-edit`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            filename: currentFilename,
            replacement_text: item.text,
            x: item.x,
            y: item.y,
            width: item.width,
            height: item.height,
            target_x: targetX,
            target_y: targetY,
            original_text: item.text || "",
            original_color: item.original_color,
            auto_match_font: false,
            move_only: true,
            restoration_mode: restorationMode,
          }),
        }
      );

      const result = await response.json();

      if (!response.ok) {
        throw new Error(
          result.error || "Could not move text."
        );
      }

      await addEditedVersion(result, "Text Move");
      setDetectedText((previous) =>
        previous.map((region, regionIndex) => {
          if (regionIndex !== index) return region;

          const updated = {
            ...region,
            x: targetX,
            y: targetY,
          };
          delete updated.displayX;
          delete updated.displayY;
          return updated;
        })
      );
      setMessage("Text moved successfully.");
    } catch (error) {
      setDetectedText((previous) =>
        previous.map((region, regionIndex) => {
          if (regionIndex !== index) return region;

          const restored = { ...region };
          delete restored.displayX;
          delete restored.displayY;
          return restored;
        })
      );

      setMessage(error.message || "Text movement failed.");
    } finally {
      setLoading(false);
    }
  }

  async function applyInlineEdit() {
    if (!inlineEditor || !currentFilename || loading) return;

    if (!inlineEditor.hasStartedReplacement) {
      setMessage("Type replacement text first. The original text is unchanged.");
      return;
    }

    const updatedText = inlineEditor.text.trim();

    if (!updatedText) {
      setMessage("Text cannot be empty.");
      return;
    }

    const item = inlineEditor.item;

    inlinePreviewRequestRef.current += 1;
    inlinePreviewControllerRef.current?.abort();
    inlinePreviewControllerRef.current = null;

    setLoading(true);
    setMessage("Applying inline text edit...");

    try {
      const response = await fetch(
        `${API}/api/preservation/inline-edit`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            filename: currentFilename,
            replacement_text: updatedText,
            x: item.x,
            y: item.y,
            width: item.width,
            height: item.height,
            target_x: inlineEditor.targetX,
            target_y: inlineEditor.targetY,
            original_text: item.text || "",
            original_color: item.original_color,
            background_filename: inlineEditor.backgroundFilename,
            auto_match_font: false,
            style_overrides: inlineEditor.style,
            preserve_font_size: Object.prototype.hasOwnProperty.call(
              inlineEditor.styleOverrides || {},
              "font_size"
            ),
            restoration_mode: restorationMode,
          }),
        }
      );

      const result = await response.json();

      if (!response.ok) {
        throw new Error(
          result.error || "Inline editing failed."
        );
      }

      await addEditedVersion(result, "Inline Text Edit");
      updateDetectedRegion(item, {
        text: updatedText,
        x: inlineEditor.targetX,
        y: inlineEditor.targetY,
      });
      setMessage(
        result.font_match_warning
          ? `Text updated successfully. ${result.font_match_warning}`
          : "Text updated successfully."
      );
    } catch (error) {
      setMessage(error.message || "Inline editing failed.");
    } finally {
      setLoading(false);
    }
  }

  function handleInlineKeyDown(event) {
    if (event.key === "Enter") {
      event.preventDefault();
      applyInlineEdit();
    }

    if (event.key === "Escape") {
      event.preventDefault();
      cancelInlineEdit();
    }
  }

  function openDownloadDialog(type) {
    if (!currentImage) {
      setMessage("No image is available to download.");
      return;
    }

    setDownloadFormat("png");
    setDownloadDialog(type);
  }

  async function handleDownload() {
    const extension = downloadFormat.toLowerCase();
    const mimeType = extension === "jpg" ? "image/jpeg" : "image/png";
    let sourceUrl = "";

    try {
      setDownloadDialog("");
      setLoading(true);
      setMessage("Preparing image download...");

      const response = await fetch(apiUrl(currentImage));

      if (!response.ok) {
        throw new Error("Could not download the image.");
      }

      const sourceBlob = await response.blob();
      sourceUrl = URL.createObjectURL(sourceBlob);

      const image = await new Promise((resolve, reject) => {
        const loadedImage = new Image();
        loadedImage.onload = () => resolve(loadedImage);
        loadedImage.onerror = () => reject(new Error("Could not read the image."));
        loadedImage.src = sourceUrl;
      });

      const canvas = document.createElement("canvas");
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;

      const context = canvas.getContext("2d");
      if (!context) {
        throw new Error("Could not prepare the image for download.");
      }

      if (extension !== "png") {
        context.fillStyle = "#ffffff";
        context.fillRect(0, 0, canvas.width, canvas.height);
      }
      context.drawImage(image, 0, 0);

      let downloadBlob;
      if (extension === "eps" || extension === "ai") {
        const { data } = context.getImageData(
          0,
          0,
          canvas.width,
          canvas.height
        );
        const byteToHex = Array.from(
          { length: 256 },
          (_, value) => value.toString(16).padStart(2, "0")
        );
        const hexChunks = [];
        let hexChunk = "";
        let linesInChunk = 0;
        for (let y = 0; y < canvas.height; y += 1) {
          for (let x = 0; x < canvas.width; x += 12) {
            let line = "";
            const lineEnd = Math.min(x + 12, canvas.width);
            for (let column = x; column < lineEnd; column += 1) {
              const pixel = (y * canvas.width + column) * 4;
              line +=
                byteToHex[data[pixel]] +
                byteToHex[data[pixel + 1]] +
                byteToHex[data[pixel + 2]];
            }
            hexChunk += `${line}\n`;
            linesInChunk += 1;
            if (linesInChunk === 256) {
              hexChunks.push(hexChunk);
              hexChunk = "";
              linesInChunk = 0;
            }
          }
        }
        if (hexChunk) {
          hexChunks.push(hexChunk);
        }

        const width = canvas.width;
        const height = canvas.height;
        downloadBlob = new Blob(
          [
            `%!PS-Adobe-3.0 EPSF-3.0\n`,
            `%%Creator: AI Image Relabeling\n`,
            `%%BoundingBox: 0 0 ${width} ${height}\n`,
            `%%LanguageLevel: 2\n`,
            `%%EndComments\n`,
            `gsave\n${width} ${height} scale\n`,
            `${width} ${height} 8 [${width} 0 0 -${height} 0 ${height}]\n`,
            `{ currentfile ${width * 3} string readhexstring pop }\n`,
            `false 3 colorimage\n`,
            ...hexChunks,
            "grestore\n%%EOF\n",
          ],
          { type: "application/postscript" }
        );
      } else {
        downloadBlob = await new Promise((resolve, reject) => {
          canvas.toBlob(
            (blob) => {
              if (blob) {
                resolve(blob);
              } else {
                reject(new Error("Could not convert the image."));
              }
            },
            mimeType,
            extension === "jpg" ? 0.92 : undefined
          );
        });
      }

      const objectUrl = URL.createObjectURL(downloadBlob);

      const link = document.createElement("a");
      link.href = objectUrl;
      const baseName = (currentFilename || "image")
        .split(/[\\/]/)
        .pop()
        .replace(/\.[^.]+$/, "");
      link.download = `${baseName || "image"}.${extension}`;

      document.body.appendChild(link);
      link.click();
      link.remove();

      window.setTimeout(
        () => URL.revokeObjectURL(objectUrl),
        1000
      );

      setMessage("Image downloaded successfully.");
      resetTextDetection();
      setDetectedText([]);
      setSelectedText(null);
      setReplacement("");
      setEditOptionItem(null);
    } catch (error) {
      setMessage(error.message || "Image download failed.");
    } finally {
      if (sourceUrl) {
        URL.revokeObjectURL(sourceUrl);
      }
      setLoading(false);
    }
  }

  function changeImage() {
    inlineEditRequestRef.current += 1;
    setLoading(false);

    if (preview?.startsWith("blob:")) {
      URL.revokeObjectURL(preview);
    }

    setFile(null);
    setPreview("");
    setUploadedImage("");
    setFilename("");
    setHistory([]);
    setHistoryIndex(0);
    resetTextDetection();
    setSelectedText(null);
    setReplacement("");
    setInlineEditor(null);
    setEditOptionItem(null);
    inlineEditSnapshotRef.current = null;
    setNewTextBox(null);
    setNewText("New Text");
    resetTextStyle();
    setImageDimensions({ width: 0, height: 0 });
    setShowCompare(false);
    clearMask();
    setMessage("Choose another image to begin.");
  }

  function renderDetectedBoxes() {
    if (
      !imageDimensions.width ||
      !imageDimensions.height ||
      !filename ||
      ocrStatus !== "complete"
    ) {
      return null;
    }

    return detectedText.map((item, index) => {
      if (item.removed) return null;

      const displayX = item.displayX ?? item.x;
      const displayY = item.displayY ?? item.y;

      const left =
        (Number(displayX || 0) / imageDimensions.width) * 100;

      const top =
        (Number(displayY || 0) / imageDimensions.height) * 100;

      const width =
        (Number(item.width || 0) / imageDimensions.width) * 100;

      const height =
        (Number(item.height || 0) / imageDimensions.height) * 100;

      const isSelected =
        selectedText === item ||
        (
          selectedText &&
          selectedText.x === item.x &&
          selectedText.y === item.y &&
          selectedText.text === item.text
        );

      const isEditing = inlineEditor?.item === item;
      const isEditOptionVisible =
        tool === "text" &&
        editOptionItem &&
        isSameDetectedRegion(editOptionItem, item);
      const editOptionBelow = top < 6;
      const editOptionTop = editOptionBelow
        ? top + height
        : top;

      if (isEditing) {
        const preserveFontSize = Object.prototype.hasOwnProperty.call(
          inlineEditor.styleOverrides || {},
          "font_size"
        );
        const editorFontSize = inlineEditor.style
          ? fitInlineTextFontSize(
              inlineEditor.text,
              inlineEditor.style,
              item.width,
              item.height,
              imageDisplayScale,
              !preserveFontSize
            )
          : 1;
        const editorHeight = item.height * imageDisplayScale;
        const showRenderedPreview = Boolean(
          inlineEditor.previewImageUrl &&
          !inlineEditor.previewRendering
        );

        return (
          <div
            key={index}
            className={`inline-image-editor ${inlineEditor.status}`}
            style={{
              position: "absolute",
              left: `${
                (Number(inlineEditor.targetX) / imageDimensions.width) * 100
              }%`,
              top: `${
                (Number(inlineEditor.targetY) / imageDimensions.height) * 100
              }%`,
              width: `${width}%`,
              height: `${height}%`,
              zIndex: 20,
            }}
          >
            {inlineEditor.status === "ready" && (
              <textarea
                ref={inlineInputRef}
                rows={1}
                value={inlineEditor.text}
                onChange={(event) => {
                  const text = event.target.value;
                  setInlineEditor((previous) =>
                    previous
                      ? {
                          ...previous,
                          text,
                          hasStartedReplacement: true,
                        }
                      : previous
                  );
                  setReplacement(text);
                }}
                onKeyDown={handleInlineKeyDown}
                aria-label="Edit detected text"
                disabled={loading}
                spellCheck={false}
                style={{
                  fontFamily: `"${inlineEditor.style.font_family}"`,
                  fontSize: `${editorFontSize}px`,
                  lineHeight: `${editorFontSize}px`,
                  paddingTop: `${Math.max(
                    0,
                    (editorHeight - editorFontSize) / 2
                  )}px`,
                  boxSizing: "border-box",
                  fontWeight:
                    inlineEditor.style.font_weight === "extra-bold"
                      ? 900
                      : inlineEditor.style.font_weight,
                  fontStyle: inlineEditor.style.font_style,
                  color: showRenderedPreview
                    ? "transparent"
                    : inlineEditor.style.font_color,
                  WebkitTextFillColor: showRenderedPreview
                    ? "transparent"
                    : inlineEditor.style.font_color,
                  caretColor: inlineEditor.style.font_color,
                  textAlign: inlineEditor.style.text_align,
                  letterSpacing: `${
                    inlineEditor.style.letter_spacing * imageDisplayScale
                  }px`,
                  textShadow:
                    !showRenderedPreview &&
                    inlineEditor.style.text_effect === "shadow"
                      ? `${
                          2 * imageDisplayScale
                        }px ${2 * imageDisplayScale}px ${
                          inlineEditor.style.shadow_blur * imageDisplayScale
                        }px ${inlineEditor.style.shadow_color}`
                      : "none",
                  WebkitTextStroke:
                    !showRenderedPreview &&
                    inlineEditor.style.text_effect === "outline"
                      ? `${
                          inlineEditor.style.outline_width * imageDisplayScale
                        }px ${inlineEditor.style.outline_color}`
                      : "0",
                  paintOrder: "stroke fill",
                  transform: `scaleY(${
                    inlineEditor.style.vertical_scale / 100
                  })`,
                  transformOrigin: "top left",
                }}
              />
            )}
          </div>
        );
      }

      return (
        <Fragment key={index}>
          <button
            type="button"
            className={`text-region ${isSelected ? "selected" : ""}`}
            title={`${item.text || "Detected text"} — double-click, then click Edit`}
            onClick={() => selectTextRegion(item)}
            onDoubleClick={(event) =>
              showInlineEditOption(event, item)
            }
            onPointerDown={(event) =>
              handleTextDragStart(event, item, index)
            }
            onPointerMove={handleTextDragMove}
            onPointerUp={handleTextDragEnd}
            onPointerCancel={handleTextDragEnd}
            style={{
              left: `${left}%`,
              top: `${top}%`,
              width: `${width}%`,
              height: `${height}%`,
              cursor: tool === "text" ? "move" : "default",
              pointerEvents: tool === "text" ? "auto" : "none",
              touchAction: "none",
            }}
          >
            <span>{index + 1}</span>
          </button>
          {isEditOptionVisible && (
            <button
              type="button"
              className="text-edit-option"
              disabled={loading}
              style={{
                left: `${Math.max(0, Math.min(left, 86))}%`,
                top: `${editOptionTop}%`,
                transform: editOptionBelow
                  ? "translateY(4px)"
                  : "translateY(calc(-100% - 4px))",
              }}
              onPointerDown={(event) => event.stopPropagation()}
              onClick={(event) => {
                event.stopPropagation();
                openInlineEditor(item);
              }}
            >
              Edit
            </button>
          )}
        </Fragment>
      );
    });
  }

  function getPreviewStyle() {
    const styleSource =
      tool === "text" && inlineEditor?.style
        ? inlineEditor.style
        : textStyle;
    const style = {
      fontFamily: `"${styleSource.font_family}"`,
      fontSize: `${
        styleSource.font_size > 0 ? styleSource.font_size : 30
      }px`,
      color: styleSource.font_color,
      fontWeight:
        styleSource.font_weight === "extra-bold"
          ? 900
          : styleSource.font_weight,
      fontStyle: styleSource.font_style,
      textAlign: styleSource.text_align,
      letterSpacing: `${styleSource.letter_spacing}px`,
      transform: `scaleY(${styleSource.vertical_scale / 100})`,
      transformOrigin: "center center",
    };

    if (styleSource.text_effect === "outline") {
      style.WebkitTextStroke =
        `${styleSource.outline_width}px ${styleSource.outline_color}`;
      style.paintOrder = "stroke fill";
    } else if (styleSource.text_effect === "shadow") {
      style.textShadow =
        `2px 2px ${styleSource.shadow_blur}px ${styleSource.shadow_color}`;
    }

    return style;
  }

  const activeTextStyle =
    tool === "text" && inlineEditor?.style
      ? inlineEditor.style
      : textStyle;
  const hasCurrentDetection =
    Boolean(filename) &&
    ocrStatus === "complete";

  return (
    <div className="app">
      <nav className="navbar">
        <div className="brand">
          <span className="brand-icon">✦</span>
          <span>PixelMind</span>
        </div>
        <span className="nav-label">AI IMAGE EDITOR</span>
      </nav>

      <main className="main-content">
        <section className="hero-section">
          <p className="eyebrow">AI POWERED IMAGE EDITING</p>
          <h1>Make your images better.</h1>
          <p>
            Remove unwanted objects and replace text in one simple workspace.
          </p>
        </section>

        <section className="editor-card">
          <div className="editor-heading">
            <div>
              <span className="step-label">UNIFIED IMAGE WORKSPACE</span>
              <h2>Edit your image</h2>
              <p>
                Choose a tool, select an area, and make your changes.
              </p>
            </div>

            {currentImage && (
              <button
                className="remove-button"
                onClick={changeImage}
                disabled={loading}
              >
                Change Image
              </button>
            )}
          </div>

          {!currentImage && (
            <div
              className="upload-area"
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => {
                event.preventDefault();
                handleFileChange(event.dataTransfer.files?.[0]);
              }}
            >
              {preview && (
                <img
                  className="preview-image"
                  src={preview}
                  alt="Selected preview"
                />
              )}

              <div className="upload-placeholder">
                <div className="upload-icon">＋</div>
                <h3>Upload your image</h3>
                <p>
                  Drag and drop an image here, or browse your files.
                </p>

                <label className="browse-button">
                  Browse Image
                  <input
                    type="file"
                    accept="image/*,.eps,.tif,.tiff"
                    hidden
                    onChange={(event) =>
                      handleFileChange(event.target.files?.[0])
                    }
                  />
                </label>

                {file && (
                  <p className="file-details">
                    Selected: {file.name}
                  </p>
                )}

                <button
                  className="upload-button"
                  onClick={handleUpload}
                  disabled={!file || loading}
                >
                  {loading ? "Uploading..." : "Upload Image"}
                </button>
              </div>
            </div>
          )}

          {currentImage && (
            <>
              <div className="unified-toolbar">
                <div className="tool-group">
                  <span className="toolbar-label">OBJECT TOOLS</span>

                  <div className="tool-buttons">
                    <button
                      className={`mode-button ${
                        tool === "click" ? "active" : ""
                      }`}
                      onClick={() => setTool("click")}
                    >
                      ✦ Click Select
                    </button>

                    <button
                      className={`mode-button ${
                        tool === "color" ? "active" : ""
                      }`}
                      onClick={() => setTool("color")}
                    >
                      🎨 Smart Color
                    </button>

                    <button
                      className={`mode-button ${
                        tool === "brush" ? "active" : ""
                      }`}
                      onClick={() => setTool("brush")}
                    >
                      Brush
                    </button>

                    <button
                      className={`mode-button ${
                        tool === "eraser" ? "active" : ""
                      }`}
                      onClick={() => setTool("eraser")}
                    >
                      Eraser
                    </button>
                  </div>
                </div>

                <div className="tool-group text-tool-group">
                  <span className="toolbar-label">TEXT TOOLS</span>

                  <div className="tool-buttons">
                    <button
                      className={`mode-button ${
                        tool === "text" ? "active" : ""
                      }`}
                      onClick={() => setTool("text")}
                    >
                      T Text Select
                    </button>

                    <button
                      className={`mode-button ${
                        tool === "addText" ? "active" : ""
                      }`}
                      onClick={() => {
                        setTool("addText");
                        setNewTextBox(null);
                        setMessage(
                          "Click anywhere on the image to place new text."
                        );
                      }}
                    >
                      + Add Text
                    </button>

                    <button
                      className="detect-button compact-button"
                      onClick={detectText}
                      disabled={
                        !filename ||
                        loading ||
                        ocrStatus === "loading" ||
                        ocrStatus === "complete"
                      }
                    >
                      {ocrStatus === "loading"
                        ? "Detecting text..."
                        : ocrStatus === "error"
                          ? "Retry Detection"
                          : ocrStatus === "complete"
                            ? "Text Detected"
                            : "Detect Text"}
                    </button>
                  </div>
                </div>
              </div>

              {tool !== "text" && (
                <div className="tool-settings">
                  {(tool === "brush" || tool === "eraser") && (
                    <label>
                      Brush size: <strong>{brushSize}px</strong>
                      <input
                        type="range"
                        min="5"
                        max="100"
                        value={brushSize}
                        onChange={(event) =>
                          setBrushSize(Number(event.target.value))
                        }
                      />
                    </label>
                  )}

                  {tool === "color" && (
                    <label>
                      Color tolerance: <strong>{colorTolerance}</strong>
                      <input
                        type="range"
                        min="30"
                        max="180"
                        step="5"
                        value={colorTolerance}
                        onChange={(event) =>
                          setColorTolerance(Number(event.target.value))
                        }
                      />
                    </label>
                  )}

                  <label>
                    Zoom: <strong>{zoom}%</strong>
                    <input
                      type="range"
                      min="100"
                      max="300"
                      step="10"
                      value={zoom}
                      onChange={(event) =>
                        setZoom(Number(event.target.value))
                      }
                    />
                  </label>
                </div>
              )}

              <label className="restoration-mode-control">
                <span>Background restoration</span>
                <select
                  value={restorationMode}
                  onChange={(event) =>
                    setRestorationMode(event.target.value)
                  }
                  disabled={loading || Boolean(inlineEditor)}
                >
                  <option value="photo">Photo / texture (LaMa)</option>
                  <option value="illustration">
                    Illustration / line art (edge-guided AI)
                  </option>
                </select>
              </label>
              {restorationMode === "illustration" && (
                <p className="restoration-mode-note">
                  Optional models download on first use (several GB). The AI
                  reconstructs hidden content, so review the result closely.
                </p>
              )}

              <p className="tool-instructions">
                {tool === "click" &&
                  "Click the object you want the AI to select."}
                {tool === "color" &&
                  "Click a colour to select matching pixels across the image."}
                {tool === "brush" &&
                  "Draw over areas to add them to the selection."}
                {tool === "eraser" &&
                  "Draw over selected areas to remove them from the selection."}
                {tool === "text" &&
                  "Click Detect Text to find text. Double-click a detected region, then click Edit to replace it. Drag a box in any direction to move its text."}
                {tool === "addText" &&
                  "Click anywhere on the image to place new text. Drag the blue text box to reposition it, then customize and apply your text below."}
              </p>

              <div className="workspace-heading">
                <div>
                  <h3>Image Canvas</h3>
                  <p>
                    {currentVersion?.label || "Original"} ·{" "}
                    {imageDimensions.width || "—"} ×{" "}
                    {imageDimensions.height || "—"}
                  </p>
                </div>

                <span className="preservation-tag">
                  {tool === "text"
                    ? "TEXT MODE"
                    : tool === "addText"
                      ? "ADD TEXT MODE"
                      : "OBJECT MODE"}
                </span>
              </div>

              <div className="canvas-viewport">
                <div
                  className="canvas-inner"
                  style={{ width: `${zoom}%` }}
                >
                  <div className="image-with-boxes">
                    <img
                      ref={imageRef}
                      src={currentImage}
                      alt="Image being edited"
                      crossOrigin="anonymous"
                      onLoad={prepareCanvases}
                      draggable="false"
                    />

                    {inlineEditor?.backgroundUrl &&
                      inlineEditor.status !== "ready" && (
                        <img
                          className="inline-clean-preloader"
                          src={inlineEditor.backgroundUrl}
                          alt=""
                          crossOrigin="anonymous"
                          onLoad={() =>
                            handleInlinePreviewLoaded(
                              inlineEditor.requestToken
                            )
                          }
                          onError={() =>
                            handleInlinePreviewError(
                              inlineEditor.requestToken
                            )
                          }
                        />
                      )}

                    {inlineEditor?.backgroundUrl &&
                      inlineEditor.status === "ready" && (
                        <img
                          className="inline-clean-preview"
                          src={
                            inlineEditor.previewImageUrl &&
                            !inlineEditor.previewRendering
                              ? inlineEditor.previewImageUrl
                              : inlineEditor.backgroundUrl
                          }
                          alt=""
                          crossOrigin="anonymous"
                          onError={() =>
                            handleInlinePreviewError(
                              inlineEditor.requestToken
                            )
                          }
                        />
                      )}

                    <canvas
                      ref={overlayCanvasRef}
                      className="selection-overlay"
                    />

                    {tool !== "text" && (
                      <canvas
                        onPointerDown={handlePointerDown}
                        onPointerMove={handlePointerMove}
                        onPointerUp={handlePointerUp}
                        onPointerCancel={handlePointerUp}
                        className="selection-input"
                        style={{
                          cursor:
                            tool === "click" || tool === "color"
                              ? "crosshair"
                              : tool === "eraser"
                                ? "not-allowed"
                                : "cell",
                        }}
                      />
                    )}

                    {tool === "addText" &&
                      newTextBox &&
                      imageDimensions.width > 0 &&
                      imageDimensions.height > 0 && (
                        <div
                          className="new-text-preview-box"
                          onPointerDown={handleNewTextDragStart}
                          onPointerMove={handleNewTextDragMove}
                          onPointerUp={handleNewTextDragEnd}
                          onPointerCancel={handleNewTextDragEnd}
                          style={{
                            position: "absolute",
                            left: `${
                              (newTextBox.x / imageDimensions.width) * 100
                            }%`,
                            top: `${
                              (newTextBox.y / imageDimensions.height) * 100
                            }%`,
                            width: `${
                              (newTextBox.width / imageDimensions.width) * 100
                            }%`,
                            height: `${
                              (newTextBox.height / imageDimensions.height) * 100
                            }%`,
                            boxSizing: "border-box",
                            border: "2px dashed #2563eb",
                            background: "rgba(37, 99, 235, 0.08)",
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "center",
                            overflow: "visible",
                            cursor: newTextDragging
                              ? "grabbing"
                              : "grab",
                            touchAction: "none",
                            zIndex: 15,
                          }}
                        >
                          <div
                            className="live-preview-text"
                            style={{
                              ...getPreviewStyle(),
                              width: "100%",
                              overflowWrap: "anywhere",
                              userSelect: "none",
                              pointerEvents: "none",
                            }}
                          >
                            {newText || "Your new text"}
                          </div>

                          {["nw", "ne", "sw", "se"].map((corner) => (
                            <span
                              key={corner}
                              data-resize={corner}
                              title="Drag to resize"
                              style={{
                                position: "absolute",
                                width: 12,
                                height: 12,
                                border: "2px solid #ffffff",
                                borderRadius: 3,
                                background: "#2563eb",
                                boxShadow: "0 0 0 1px #1d4ed8",
                                zIndex: 2,
                                touchAction: "none",
                                ...(corner.includes("n")
                                  ? { top: -7 }
                                  : { bottom: -7 }),
                                ...(corner.includes("w")
                                  ? { left: -7 }
                                  : { right: -7 }),
                                cursor:
                                  corner === "nw" || corner === "se"
                                    ? "nwse-resize"
                                    : "nesw-resize",
                              }}
                            />
                          ))}
                        </div>
                      )}

                    {renderDetectedBoxes()}
                  </div>
                </div>
              </div>

              <canvas
                ref={maskCanvasRef}
                style={{ display: "none" }}
              />

              {tool === "addText" && (
                <div className="text-edit-panel add-text-panel">
                  <div className="panel-heading">
                    <div>
                      <h3>Add New Text</h3>
                      <p>
                        This adds text to the image without removing or
                        replacing existing content.
                      </p>
                    </div>
                    <span className="preservation-tag">NEW TEXT</span>
                  </div>

                  <label className="style-field">
                    <span>Text to add</span>
                    <textarea
                      rows="3"
                      value={newText}
                      onChange={(event) =>
                        setNewText(event.target.value)
                      }
                      placeholder="Type your new text..."
                      disabled={loading}
                    />
                  </label>

                  <div className="style-controls-grid">
                    <label className="style-field">
                      <span>Font family</span>
                      <select
                        value={textStyle.font_family}
                        onChange={(event) =>
                          updateTextStyle("font_family", event.target.value)
                        }
                        disabled={loading}
                      >
                        {FONT_OPTIONS.map((font) => (
                          <option key={font} value={font}>
                            {font}
                          </option>
                        ))}
                      </select>
                    </label>

                    <label className="style-field">
                      <span>Font size (px)</span>
                      <input
                        type="number"
                        min="1"
                        max="300"
                        value={textStyle.font_size || 40}
                        onChange={(event) =>
                          updateTextStyle(
                            "font_size",
                            Math.max(
                              1,
                              Math.min(
                                300,
                                Number(event.target.value) || 1
                              )
                            )
                          )
                        }
                        disabled={loading}
                      />
                    </label>

                    <label className="style-field color-field">
                      <span>Font colour</span>
                      <div className="color-input-wrap">
                        <input
                          type="color"
                          value={textStyle.font_color}
                          onChange={(event) =>
                            updateTextStyle("font_color", event.target.value)
                          }
                          disabled={loading}
                        />
                        <code>{textStyle.font_color.toUpperCase()}</code>
                      </div>
                    </label>

                    <label className="style-field">
                      <span>Font weight</span>
                      <select
                        value={textStyle.font_weight}
                        onChange={(event) =>
                          updateTextStyle("font_weight", event.target.value)
                        }
                        disabled={loading}
                      >
                        <option value="normal">Normal</option>
                        <option value="bold">Bold</option>
                        <option value="extra-bold">Extra Bold</option>
                      </select>
                    </label>

                    <label className="style-field">
                      <span>Font style</span>
                      <select
                        value={textStyle.font_style}
                        onChange={(event) =>
                          updateTextStyle("font_style", event.target.value)
                        }
                        disabled={loading}
                      >
                        <option value="normal">Normal</option>
                        <option value="italic">Italic</option>
                        <option value="oblique">Oblique</option>
                      </select>
                    </label>

                    <label className="style-field">
                      <span>Text alignment</span>
                      <select
                        value={textStyle.text_align}
                        onChange={(event) =>
                          updateTextStyle("text_align", event.target.value)
                        }
                        disabled={loading}
                      >
                        <option value="left">Left</option>
                        <option value="center">Center</option>
                        <option value="right">Right</option>
                      </select>
                    </label>

                    <label className="style-field">
                      <span>
                        Letter spacing: {textStyle.letter_spacing}px
                      </span>
                      <input
                        type="range"
                        min="-5"
                        max="30"
                        value={textStyle.letter_spacing}
                        onChange={(event) =>
                          updateTextStyle(
                            "letter_spacing",
                            Number(event.target.value)
                          )
                        }
                        disabled={loading}
                      />
                    </label>

                    <label className="style-field">
                      <span>
                        Letter height: {textStyle.vertical_scale}%
                      </span>
                      <input
                        type="range"
                        min="50"
                        max="200"
                        step="5"
                        value={textStyle.vertical_scale}
                        onChange={(event) =>
                          updateTextStyle(
                            "vertical_scale",
                            Number(event.target.value)
                          )
                        }
                        disabled={loading}
                      />
                    </label>

                    <label className="style-field">
                      <span>Text effect</span>
                      <select
                        value={textStyle.text_effect}
                        onChange={(event) =>
                          updateTextStyle("text_effect", event.target.value)
                        }
                        disabled={loading}
                      >
                        <option value="none">None</option>
                        <option value="outline">Outline</option>
                        <option value="shadow">Shadow</option>
                      </select>
                    </label>

                    {textStyle.text_effect === "outline" && (
                      <>
                        <label className="style-field color-field">
                          <span>Outline colour</span>
                          <div className="color-input-wrap">
                            <input
                              type="color"
                              value={textStyle.outline_color}
                              onChange={(event) =>
                                updateTextStyle(
                                  "outline_color",
                                  event.target.value
                                )
                              }
                              disabled={loading}
                            />
                            <code>
                              {textStyle.outline_color.toUpperCase()}
                            </code>
                          </div>
                        </label>

                        <label className="style-field">
                          <span>
                            Outline width: {textStyle.outline_width}px
                          </span>
                          <input
                            type="range"
                            min="1"
                            max="8"
                            value={textStyle.outline_width}
                            onChange={(event) =>
                              updateTextStyle(
                                "outline_width",
                                Number(event.target.value)
                              )
                            }
                            disabled={loading}
                          />
                        </label>
                      </>
                    )}

                    {textStyle.text_effect === "shadow" && (
                      <>
                        <label className="style-field color-field">
                          <span>Shadow colour</span>
                          <div className="color-input-wrap">
                            <input
                              type="color"
                              value={textStyle.shadow_color}
                              onChange={(event) =>
                                updateTextStyle(
                                  "shadow_color",
                                  event.target.value
                                )
                              }
                              disabled={loading}
                            />
                            <code>
                              {textStyle.shadow_color.toUpperCase()}
                            </code>
                          </div>
                        </label>

                        <label className="style-field">
                          <span>
                            Shadow blur: {textStyle.shadow_blur}px
                          </span>
                          <input
                            type="range"
                            min="0"
                            max="15"
                            value={textStyle.shadow_blur}
                            onChange={(event) =>
                              updateTextStyle(
                                "shadow_blur",
                                Number(event.target.value)
                              )
                            }
                            disabled={loading}
                          />
                        </label>
                      </>
                    )}
                  </div>

                  <div className="live-preview-section">
                    <div className="live-preview-heading">
                      <h4>Live Preview</h4>
                      <span>Approximate preview</span>
                    </div>

                    <div className="live-preview-box">
                      <div
                        className="live-preview-text"
                        style={getPreviewStyle()}
                      >
                        {newText || "Your new text"}
                      </div>
                    </div>
                  </div>

                  <div className="action-buttons">
                    <button
                      className="detect-button apply-text-button"
                      onClick={applyNewText}
                      disabled={
                        loading || !newText.trim() || !newTextBox
                      }
                    >
                      {loading ? "Applying..." : "Apply New Text"}
                    </button>

                    <button
                      className="remove-button"
                      onClick={() => setNewTextBox(null)}
                      disabled={loading || !newTextBox}
                    >
                      Remove Text Box
                    </button>
                  </div>
                </div>
              )}

              {tool === "text" && (
                <div className="text-edit-panel">
                  {inlineEditor && (
                    <>
                      <p className="inline-editing-indicator" role="status">
                        Editing: {inlineEditor.item.text || "selected text"}
                      </p>
                      {inlineEditor.style && (
                        <div
                          className="inline-font-size-controls"
                          role="group"
                          aria-label="Live font size controls"
                        >
                          <span>Live font size (image pixels)</span>
                          <button
                            type="button"
                            className="remove-button"
                            aria-label="Decrease font size"
                            onClick={() => adjustInlineFontSize(-1)}
                            disabled={
                              loading ||
                              Number(inlineEditor.style.font_size) <= 1
                            }
                          >
                            −
                          </button>
                          <input
                            type="number"
                            min="1"
                            max="300"
                            aria-label="Live font size"
                            value={inlineEditor.style.font_size}
                            onChange={(event) => {
                              const size = Number(event.target.value);
                              if (Number.isFinite(size) && size > 0) {
                                updateTextStyle(
                                  "font_size",
                                  Math.min(300, Math.round(size))
                                );
                              }
                            }}
                            disabled={loading}
                          />
                          <button
                            type="button"
                            className="remove-button"
                            aria-label="Increase font size"
                            onClick={() => adjustInlineFontSize(1)}
                            disabled={
                              loading ||
                              Number(inlineEditor.style.font_size) >= 300
                            }
                          >
                            +
                          </button>
                          <small>
                            The on-image preview updates as you type or change
                            size; zoom scales the preview without changing the
                            image-space font size.
                          </small>
                        </div>
                      )}
                    </>
                  )}

                  <div className="panel-heading">
                    <div>
                      <h3>Text Replacement</h3>
                      <p>
                        {selectedText
                          ? `Selected: ${selectedText.text || "Text region"}`
                          : "Select a highlighted text region on the image."}
                      </p>
                    </div>
                    <span className="preservation-tag">OCR</span>
                  </div>

                  {hasCurrentDetection && detectedText.length > 0 && (
                    <div className="detected-list">
                      {detectedText.map((item, index) => (
                        <button
                          key={index}
                          className={`detected-item ${
                            selectedText === item ? "chosen" : ""
                          }`}
                          disabled={Boolean(item.removed)}
                          title={
                            item.removed
                              ? "This detected text was deleted from the image."
                              : ""
                          }
                          onClick={() => selectTextRegion(item)}
                        >
                          <span className="region-number">
                            {index + 1}
                          </span>
                          <span className="region-text">
                            {item.text || "Detected text"}
                          </span>
                          <span className="region-confidence">
                            {item.removed
                              ? "Deleted"
                              : item.confidence != null
                              ? `${Math.round(item.confidence)}%`
                              : ""}
                          </span>
                        </button>
                      ))}
                    </div>
                  )}

                  {selectedText && (
                    <>
                      <div className="inline-replacement">
                        <label htmlFor="replacement-input">
                          Replacement text
                        </label>
                        <input
                          id="replacement-input"
                          value={replacement}
                          onChange={(event) => {
                            const text = event.target.value;
                            setReplacement(text);
                            setInlineEditor((previous) =>
                              previous
                                ? {
                                    ...previous,
                                    text,
                                    hasStartedReplacement: true,
                                  }
                                : previous
                            );
                          }}
                          placeholder="Type replacement text..."
                          disabled={loading}
                        />
                      </div>

                      <div className="style-editor">
                        <div className="style-editor-heading">
                          <div>
                            <h3>Text Style Editor</h3>
                            <p>
                              Choose how your replacement text should look.
                            </p>
                          </div>

                          <button
                            className="remove-button"
                            onClick={resetTextStyle}
                            disabled={loading}
                          >
                            Reset Style
                          </button>
                        </div>

                        <label className="font-match-toggle">
                          <input
                            type="checkbox"
                            checked={autoMatchFont}
                            onChange={(event) =>
                              setAutoMatchFont(event.target.checked)
                            }
                            disabled={loading || Boolean(inlineEditor)}
                          />
                          <span>
                            Try to match the original font automatically
                            <small>
                              If matching is unavailable, your selected font
                              settings will be used.
                            </small>
                          </span>
                        </label>

                        <div className="style-controls-grid">
                          <label className="style-field">
                            <span>Font family</span>
                            <select
                              value={activeTextStyle.font_family}
                              onChange={(event) =>
                                updateTextStyle(
                                  "font_family",
                                  event.target.value
                                )
                              }
                              disabled={loading}
                            >
                              {FONT_OPTIONS.map((font) => (
                                <option key={font} value={font}>
                                  {font}
                                </option>
                              ))}
                            </select>
                          </label>

                          <label className="style-field">
                            <span>Font size (px)</span>
                            <input
                              type="number"
                              min="0"
                              max="300"
                              value={activeTextStyle.font_size}
                              onChange={(event) =>
                                updateTextStyle(
                                  "font_size",
                                  Math.max(
                                    0,
                                    Math.min(
                                      300,
                                      Number(event.target.value) || 0
                                    )
                                  )
                                )
                              }
                              disabled={loading}
                            />
                            <small>
                              0 = automatically fit inside the detected region.
                            </small>
                          </label>

                          <label className="style-field color-field">
                            <span>Font colour</span>
                            <div className="color-input-wrap">
                              <input
                                type="color"
                                value={activeTextStyle.font_color}
                                onChange={(event) =>
                                  updateTextStyle(
                                    "font_color",
                                    event.target.value
                                  )
                                }
                                disabled={loading}
                              />
                              <code>
                                {activeTextStyle.font_color.toUpperCase()}
                              </code>
                            </div>
                          </label>

                          <label className="style-field">
                            <span>Font weight</span>
                            <select
                              value={activeTextStyle.font_weight}
                              onChange={(event) =>
                                updateTextStyle(
                                  "font_weight",
                                  event.target.value
                                )
                              }
                              disabled={loading}
                            >
                              <option value="normal">Normal</option>
                              <option value="bold">Bold</option>
                              <option value="extra-bold">Extra Bold</option>
                            </select>
                          </label>

                          <label className="style-field">
                            <span>Font style</span>
                            <select
                              value={activeTextStyle.font_style}
                              onChange={(event) =>
                                updateTextStyle(
                                  "font_style",
                                  event.target.value
                                )
                              }
                              disabled={loading}
                            >
                              <option value="normal">Normal</option>
                              <option value="italic">Italic</option>
                              <option value="oblique">Oblique</option>
                            </select>
                          </label>

                          <label className="style-field">
                            <span>Text alignment</span>
                            <select
                              value={activeTextStyle.text_align}
                              onChange={(event) =>
                                updateTextStyle(
                                  "text_align",
                                  event.target.value
                                )
                              }
                              disabled={loading}
                            >
                              <option value="left">Left</option>
                              <option value="center">Center</option>
                              <option value="right">Right</option>
                            </select>
                          </label>

                          <label className="style-field">
                            <span>
                              Letter spacing: {activeTextStyle.letter_spacing}px
                            </span>
                            <input
                              type="range"
                              min="-5"
                              max="30"
                              step="1"
                              value={activeTextStyle.letter_spacing}
                              onChange={(event) =>
                                updateTextStyle(
                                  "letter_spacing",
                                  Number(event.target.value)
                                )
                              }
                              disabled={loading}
                            />
                          </label>

                          <label className="style-field">
                            <span>
                              Letter height: {activeTextStyle.vertical_scale}%
                            </span>
                            <input
                              type="range"
                              min="50"
                              max="200"
                              step="5"
                              value={activeTextStyle.vertical_scale}
                              onChange={(event) =>
                                updateTextStyle(
                                  "vertical_scale",
                                  Number(event.target.value)
                                )
                              }
                              disabled={loading}
                            />
                            <small>
                              100% is normal. Increase to make letters taller
                              without making them thicker.
                            </small>
                          </label>

                          <label className="style-field">
                            <span>Text effect</span>
                            <select
                              value={activeTextStyle.text_effect}
                              onChange={(event) =>
                                updateTextStyle(
                                  "text_effect",
                                  event.target.value
                                )
                              }
                              disabled={loading}
                            >
                              <option value="none">None</option>
                              <option value="outline">Outline</option>
                              <option value="shadow">Shadow</option>
                            </select>
                          </label>

                          {activeTextStyle.text_effect === "outline" && (
                            <>
                              <label className="style-field color-field">
                                <span>Outline colour</span>
                                <div className="color-input-wrap">
                                  <input
                                    type="color"
                                    value={activeTextStyle.outline_color}
                                    onChange={(event) =>
                                      updateTextStyle(
                                        "outline_color",
                                        event.target.value
                                      )
                                    }
                                    disabled={loading}
                                  />
                                  <code>
                                    {activeTextStyle.outline_color.toUpperCase()}
                                  </code>
                                </div>
                              </label>

                              <label className="style-field">
                                <span>
                                  Outline width: {activeTextStyle.outline_width}px
                                </span>
                                <input
                                  type="range"
                                  min="1"
                                  max="8"
                                  value={activeTextStyle.outline_width}
                                  onChange={(event) =>
                                    updateTextStyle(
                                      "outline_width",
                                      Number(event.target.value)
                                    )
                                  }
                                  disabled={loading}
                                />
                              </label>
                            </>
                          )}

                          {activeTextStyle.text_effect === "shadow" && (
                            <>
                              <label className="style-field color-field">
                                <span>Shadow colour</span>
                                <div className="color-input-wrap">
                                  <input
                                    type="color"
                                    value={activeTextStyle.shadow_color}
                                    onChange={(event) =>
                                      updateTextStyle(
                                        "shadow_color",
                                        event.target.value
                                      )
                                    }
                                    disabled={loading}
                                  />
                                  <code>
                                    {activeTextStyle.shadow_color.toUpperCase()}
                                  </code>
                                </div>
                              </label>

                              <label className="style-field">
                                <span>
                                  Shadow blur: {activeTextStyle.shadow_blur}px
                                </span>
                                <input
                                  type="range"
                                  min="0"
                                  max="15"
                                  value={activeTextStyle.shadow_blur}
                                  onChange={(event) =>
                                    updateTextStyle(
                                      "shadow_blur",
                                      Number(event.target.value)
                                    )
                                  }
                                  disabled={loading}
                                />
                              </label>
                            </>
                          )}
                        </div>

                        <div className="live-preview-section">
                          <div className="live-preview-heading">
                            <h4>Live Preview</h4>
                            <span>Approximate preview</span>
                          </div>

                          <div className="live-preview-box">
                            <div
                              className="live-preview-text"
                              style={getPreviewStyle()}
                            >
                              {replacement || "Your replacement text"}
                            </div>
                          </div>
                        </div>

                        <button
                          className="detect-button apply-text-button"
                          onClick={applyReplacement}
                          disabled={loading || !replacement.trim()}
                        >
                          {loading
                            ? "Applying..."
                            : "Remove Old Text & Apply New Style"}
                        </button>

                        <button
                          type="button"
                          className="remove-button"
                          onClick={deleteText}
                          disabled={loading}
                        >
                          {loading ? "Deleting..." : "Delete Text"}
                        </button>
                      </div>
                    </>
                  )}

                  {ocrStatus === "loading" && (
                    <p className="ocr-status" role="status">
                      Detecting text...
                    </p>
                  )}

                  {ocrStatus === "error" && (
                    <p className="ocr-status error" role="alert">
                      Text detection failed. Use Retry Detection to try again.
                    </p>
                  )}

                  {(!hasCurrentDetection || !detectedText.length) &&
                    ocrStatus !== "loading" &&
                    ocrStatus !== "error" && (
                      <p className="image-hint">
                        {hasCurrentDetection
                          ? "No text regions were found in this image."
                          : "Click Detect Text to scan this image."}
                      </p>
                    )}
                </div>
              )}

              {tool !== "text" && (
                <div className="action-buttons">
                  <button
                    className="detect-button"
                    onClick={removeObject}
                    disabled={loading}
                  >
                    {loading
                      ? "Processing..."
                      : "Remove Selected Object"}
                  </button>

                  <button
                    className="remove-button"
                    onClick={resetSelection}
                    disabled={loading}
                  >
                    Clear Selection
                  </button>
                </div>
              )}

              <div className="action-buttons history-actions">
                <button
                  className="remove-button"
                  onClick={undo}
                  disabled={!canUndo || loading}
                >
                  ↶ Undo
                </button>

                <button
                  className="remove-button"
                  onClick={redo}
                  disabled={!canRedo || loading}
                >
                  ↷ Redo
                </button>

                <button
                  className="remove-button"
                  onClick={resetAll}
                  disabled={!canUndo || loading}
                >
                  Reset Original
                </button>

                {historyIndex > 0 && (
                  <button
                    className="download-button"
                    onClick={() => openDownloadDialog("edited")}
                    disabled={loading}
                  >
                    Download Edited
                  </button>
                )}
              </div>

              {historyIndex > 0 && (
                <div className="comparison-panel">
                  <button
                    className="remove-button"
                    onClick={() =>
                      setShowCompare((value) => !value)
                    }
                  >
                    {showCompare
                      ? "Hide Comparison"
                      : "Compare Original & Edited"}
                  </button>

                  {showCompare && (
                    <div className="comparison-images">
                      <div className="image-comparison">
                        <img src={originalImage} alt="Original" />

                        <img
                          src={currentImage}
                          alt="Edited comparison"
                          style={{
                            clipPath: `inset(0 0 0 ${compareValue}%)`,
                          }}
                        />

                        <div
                          className="comparison-divider"
                          style={{ left: `${compareValue}%` }}
                        />
                      </div>

                      <label>
                        Move slider to compare
                        <input
                          type="range"
                          min="0"
                          max="100"
                          value={compareValue}
                          onChange={(event) =>
                            setCompareValue(Number(event.target.value))
                          }
                        />
                      </label>
                    </div>
                  )}
                </div>
              )}

              <div className="original-download">
                <button
                  className="download-button"
                  onClick={() => openDownloadDialog("current")}
                  disabled={loading}
                >
                  Download Current Image
                </button>
              </div>
            </>
          )}

          {message && (
            <p className="status-message" role="status">
              {message}
            </p>
          )}

          {downloadDialog && (
            <div className="download-dialog-backdrop">
              <form
                className="download-dialog"
                role="dialog"
                aria-modal="true"
                aria-labelledby="download-dialog-title"
                onSubmit={(event) => {
                  event.preventDefault();
                  handleDownload();
                }}
              >
                <h3 id="download-dialog-title">
                  Download {downloadDialog === "edited" ? "Edited" : "Current"} Image
                </h3>

                <label className="download-format-field">
                  File format
                  <select
                    value={downloadFormat}
                    onChange={(event) => setDownloadFormat(event.target.value)}
                  >
                    <option value="eps">EPS</option>
                    <option value="ai">AI</option>
                    <option value="png">PNG</option>
                    <option value="jpg">JPG</option>
                  </select>
                </label>

                <p className="download-format-note">
                  EPS and AI files contain a raster image in an Illustrator-compatible
                  PostScript format.
                </p>

                <div className="download-dialog-actions">
                  <button
                    className="remove-button"
                    type="button"
                    onClick={() => setDownloadDialog("")}
                  >
                    Cancel
                  </button>
                  <button className="download-button" type="submit">
                    OK
                  </button>
                </div>
              </form>
            </div>
          )}
        </section>

        <section className="features">
          <h2>Everything in one workspace</h2>

          <div className="feature-grid">
            <div className="feature-card">
              <span>✦</span>
              <h3>AI Object Selection</h3>
              <p>Click an object to select it with MobileSAM.</p>
            </div>

            <div className="feature-card">
              <span>🎨</span>
              <h3>Smart Color Selection</h3>
              <p>
                Select matching colours without manually painting every
                pixel.
              </p>
            </div>

            <div className="feature-card">
              <span>⌁</span>
              <h3>Precise Refinement</h3>
              <p>Use brush and eraser tools to refine the selection.</p>
            </div>

            <div className="feature-card">
              <span>T</span>
              <h3>Manual Text Styling</h3>
              <p>
                Choose fonts, colours, spacing, alignment, letter height,
                and text effects.
              </p>
            </div>
          </div>
        </section>
      </main>

      <footer className="footer">
        PixelMind — AI Image Editing
      </footer>
    </div>
  );
}
