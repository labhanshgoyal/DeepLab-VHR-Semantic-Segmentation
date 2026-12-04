import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image

CLASS_NAMES = [
    "Airplane", "Ship", "Storage Tank", "Baseball Diamond",
    "Tennis Court", "Basketball Court", "Ground Track Field",
    "Harbor", "Bridge", "Vehicle"
]

COLORS = [
    [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0],
    [255, 0, 255], [0, 255, 255], [128, 0, 0], [0, 128, 0],
    [0, 0, 128], [128, 128, 0]
]

CLASS_EMOJIS = ["✈️", "🚢", "🛢️", "⚾", "🎾", "🏀", "🏟️", "⚓", "🌉", "🚗"]

DEFAULT_ONNX_PATH = "checkpoints/deeplabv3plus.onnx"
DEFAULT_MODEL_URL = (
    "https://github.com/labhanshgoyal/DeepLab-VHR-Semantic-Segmentation/"
    "releases/download/v1.0.0/deeplabv3plus.onnx"
)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def get_model_url():
    try:
        if "MODEL_URL" in st.secrets:
            return st.secrets["MODEL_URL"]
    except Exception:
        pass
    return os.environ.get("MODEL_URL", DEFAULT_MODEL_URL)


def download_model(url, dest_path):
    """Stream-download model weights to a temp file before moving into place."""
    os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
    tmp_path = f"{dest_path}.part"
    req = urllib.request.Request(url, headers={"User-Agent": "DeepLab-Streamlit/1.0"})
    progress = st.progress(0.0, text="Downloading DeepLabV3+ ONNX weights...")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            chunk_size = 1024 * 1024
            with open(tmp_path, "wb") as f:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = min(downloaded / total, 1.0)
                        mb_done = downloaded / (1024 * 1024)
                        mb_tot = total / (1024 * 1024)
                        progress.progress(
                            pct,
                            text=f"Downloading DeepLabV3+ ONNX weights... {mb_done:.1f} / {mb_tot:.1f} MB",
                        )
        os.replace(tmp_path, dest_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    finally:
        progress.empty()


# ---------- model loading (cached so it only loads once) ----------
@st.cache_resource
def load_onnx_session(onnx_path):
    providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(onnx_path, providers=providers)
    return session


@st.cache_resource
def load_pytorch_model(checkpoint_path, model_name="deeplabv3plus", num_classes=10):
    import torch
    from models import get_model
    from utils.checkpoint import load_model_for_inference

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(model_name, n_classes=num_classes)
    model, metadata = load_model_for_inference(checkpoint_path, model, device)
    return model, device, metadata


def preprocess_numpy(image, image_size=512):
    resized = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1)[None, ...].astype(np.float32)


def predict_onnx(session, image, threshold=0.5):
    input_tensor = preprocess_numpy(image)
    input_name = session.get_inputs()[0].name
    logits = session.run(None, {input_name: input_tensor})[0][0]
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    mask = probs > threshold
    return mask, probs


def predict_pytorch(model, device, image, threshold=0.5):
    import torch

    input_np = preprocess_numpy(image)
    tensor = torch.from_numpy(input_np).to(device)
    with torch.no_grad():
        output = model(tensor)
        probs = torch.sigmoid(output).cpu().numpy()[0]
    mask = probs > threshold
    return mask, probs


def create_overlay(image_np, mask, alpha=0.5):
    overlay = image_np.copy()
    for cls_idx in range(mask.shape[0]):
        if mask[cls_idx].any():
            color = COLORS[cls_idx % len(COLORS)]
            for c in range(3):
                overlay[:, :, c] = np.where(
                    mask[cls_idx],
                    overlay[:, :, c] * (1 - alpha) + color[c] * alpha,
                    overlay[:, :, c]
                )
    return overlay.astype(np.uint8)


def main():
    st.set_page_config(
        page_title="DeepLab Satellite Segmentation",
        page_icon="🛰️",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .main-header h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        border: 1px solid #2a2a4a;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #888;
        margin-top: 4px;
    }
    .detection-chip {
        display: inline-block;
        padding: 6px 14px;
        margin: 4px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    </style>
    """, unsafe_allow_html=True)

    # header
    st.markdown("""
    <div class="main-header">
        <h1>🛰️ DeepLab Satellite Segmentation</h1>
        <p style="color: #888; font-size: 1.1rem;">
            Multi-class semantic segmentation on VHR remote sensing imagery
        </p>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("## ⚙️ Settings")

        checkpoint_path = st.text_input(
            "Model / Checkpoint path",
            value=DEFAULT_ONNX_PATH,
            help="Use .onnx for fast cloud/CPU deployment, or a local .pth checkpoint."
        )
        is_onnx = checkpoint_path.strip().lower().endswith(".onnx")

        model_name = "deeplabv3plus"
        if not is_onnx:
            model_name = st.selectbox(
                "Model", ["deeplabv3plus", "deeplabv3", "deeplabv2", "deeplabv1"]
            )

        threshold = st.slider(
            "Confidence threshold", 0.1, 0.9, 0.5, 0.05,
            help="Lower = more detections, Higher = more confident"
        )
        alpha = st.slider(
            "Overlay opacity", 0.1, 0.9, 0.5, 0.05,
            help="Transparency of the color overlay"
        )

        st.markdown("---")
        st.markdown("### 🎨 Class Colors")
        for i, (name, emoji) in enumerate(zip(CLASS_NAMES, CLASS_EMOJIS)):
            color = COLORS[i]
            st.markdown(
                f'<span style="color: rgb({color[0]},{color[1]},{color[2]})">'
                f'■</span> {emoji} {name}',
                unsafe_allow_html=True
            )

        st.markdown("---")
        st.markdown(
            "Built with [DeepLabV3+](https://arxiv.org/abs/1802.02611) "
            "on NWPU VHR-10 dataset (49.5% Val mIoU)"
        )

    # ---------- model loading ----------
    if is_onnx:
        if not os.path.exists(checkpoint_path):
            model_url = get_model_url()
            st.info(f"Model file `{checkpoint_path}` not found locally — downloading from release...")
            try:
                download_model(model_url, checkpoint_path)
            except (urllib.error.URLError, urllib.error.HTTPError, OSError) as exc:
                st.error(
                    f"⚠️ Could not download ONNX model from `{model_url}` ({exc}).\n\n"
                    "Make sure GitHub Release `v1.0.0` exists with `deeplabv3plus.onnx` attached, "
                    "or set `MODEL_URL` in Streamlit Secrets / environment variables."
                )
                return

        with st.spinner("Loading ONNX model..."):
            session = load_onnx_session(checkpoint_path)
        st.sidebar.success("✅ ONNX model ready (CPU)")
    else:
        if not os.path.exists(checkpoint_path):
            st.warning(
                f"⚠️ Checkpoint not found: `{checkpoint_path}`\n\n"
                "Provide a valid `.pth` path or switch back to `checkpoints/deeplabv3plus.onnx`."
            )
            return
        try:
            with st.spinner("Loading PyTorch model..."):
                pt_model, device, _ = load_pytorch_model(checkpoint_path, model_name)
            st.sidebar.success(f"✅ PyTorch model loaded on **{device}**")
        except ImportError:
            st.error(
                "⚠️ PyTorch is not installed in this deployment. "
                "Please use `checkpoints/deeplabv3plus.onnx` for ONNX Runtime inference."
            )
            return

    # ---------- image input ----------
    uploaded = st.file_uploader(
        "Upload a satellite image",
        type=["jpg", "jpeg", "png", "tif"],
        help="Upload a VHR satellite or aerial image"
    )

    sample_dir = "samples"
    dataset_dir = "NWPU VHR-10 dataset/positive image set"
    has_samples = os.path.exists(sample_dir) and any(
        f.lower().endswith((".jpg", ".jpeg", ".png")) for f in os.listdir(sample_dir)
    )
    has_dataset = os.path.exists(dataset_dir)

    use_sample = st.checkbox(
        "Use sample image",
        value=(uploaded is None and (has_samples or has_dataset)),
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
    elif use_sample:
        active_dir = sample_dir
        if has_dataset and (not has_samples or st.checkbox("Browse full local dataset (650 images)")):
            active_dir = dataset_dir

        if os.path.exists(active_dir):
            samples = sorted(
                f for f in os.listdir(active_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            )
            if active_dir == dataset_dir:
                samples = samples[:50]
            selected = st.selectbox("Select sample", samples)
            image = Image.open(os.path.join(active_dir, selected)).convert("RGB")
        else:
            st.error("No sample images found.")
            return
    else:
        st.info("👆 Upload an image or check **Use sample image** to get started")
        return

    # run prediction
    with st.spinner("🔍 Running prediction..."):
        if is_onnx:
            mask, probs = predict_onnx(session, image, threshold)
        else:
            mask, probs = predict_pytorch(pt_model, device, image, threshold)

    # resize image to match mask
    image_resized = np.array(image.resize((mask.shape[2], mask.shape[1])))

    # detected classes
    detected = []
    for i in range(mask.shape[0]):
        if mask[i].any():
            conf = float(probs[i][mask[i]].mean())
            pixel_pct = float(mask[i].sum() / mask[i].size * 100)
            detected.append({
                "class": CLASS_NAMES[i],
                "emoji": CLASS_EMOJIS[i],
                "confidence": conf,
                "pixel_pct": pixel_pct,
                "idx": i,
                "color": COLORS[i]
            })

    # ---------- results display ----------

    # metric cards
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(detected)}</div>
            <div class="metric-label">Classes Detected</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        avg_conf = np.mean([d["confidence"] for d in detected]) if detected else 0
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{avg_conf:.1%}</div>
            <div class="metric-label">Avg Confidence</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        total_pct = sum(d["pixel_pct"] for d in detected)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{total_pct:.1f}%</div>
            <div class="metric-label">Pixels Segmented</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # images side by side
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("### 📷 Original Image")
        st.image(image_resized, width="stretch")
    with col_right:
        st.markdown("### 🎯 Segmentation Result")
        overlay = create_overlay(image_resized, mask, alpha)
        st.image(overlay, width="stretch")

    # detected classes chips
    if detected:
        st.markdown("### 🏷️ Detected Objects")
        chips_html = ""
        for d in sorted(detected, key=lambda x: x["confidence"], reverse=True):
            r, g, b = d["color"]
            chips_html += (
                f'<span class="detection-chip" '
                f'style="background: rgba({r},{g},{b},0.2); '
                f'border: 2px solid rgb({r},{g},{b}); '
                f'color: rgb({r},{g},{b});">'
                f'{d["emoji"]} {d["class"]} ({d["confidence"]:.0%})'
                f'</span>'
            )
        st.markdown(chips_html, unsafe_allow_html=True)

    # individual class masks
    if detected:
        st.markdown("### 🔬 Per-Class Masks")
        cols = st.columns(min(len(detected), 4))
        for i, d in enumerate(detected[:4]):
            with cols[i]:
                colored = np.zeros((*mask[d["idx"]].shape, 3), dtype=np.uint8)
                colored[mask[d["idx"]] > 0] = d["color"]
                st.image(colored, caption=f'{d["emoji"]} {d["class"]}',
                         width="stretch")
                st.caption(f"Confidence: {d['confidence']:.1%} | Coverage: {d['pixel_pct']:.1f}%")


if __name__ == "__main__":
    main()
