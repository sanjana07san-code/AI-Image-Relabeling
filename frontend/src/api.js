
const API_BASE_URL = "http://127.0.0.1:5000";

export async function checkBackend() {
    const response = await fetch(`${API_BASE_URL}/api/health`);

    if (!response.ok) {
        throw new Error("Backend connection failed");
    }

    return response.json();
}

export async function uploadImage(file) {
    const formData = new FormData();
    formData.append("image", file);

    const response = await fetch(`${API_BASE_URL}/api/upload`, {
        method: "POST",
        body: formData
    });

    const result = await response.json();

    if (!response.ok) {
        throw new Error(result.error || "Image upload failed");
    }

    return result;
}

export function getImageUrl(filename) {
    return `${API_BASE_URL}/api/uploads/${encodeURIComponent(filename)}`;
}
