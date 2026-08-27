"""
Brain Tumor Detection — Streamlit App
Model: Custom CNN loaded from best_model_final.h5 (PyTorch weights stored via h5py)
"""

import io
import os
import h5py
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms

import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Brain Tumor Detector",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Dark gradient background ── */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2a 50%, #0a1628 100%);
    color: #e2e8f0;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2a 0%, #0a1628 100%);
    border-right: 1px solid rgba(99, 179, 237, 0.15);
}
section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

/* ── Hero banner ── */
.hero-banner {
    background: linear-gradient(135deg, #1a237e 0%, #0d47a1 40%, #006064 100%);
    border-radius: 20px;
    padding: 40px 48px;
    margin-bottom: 32px;
    border: 1px solid rgba(99, 179, 237, 0.25);
    box-shadow: 0 20px 60px rgba(0, 0, 0, 0.5);
    text-align: center;
}
.hero-banner h1 {
    font-size: 2.6rem;
    font-weight: 800;
    color: #ffffff;
    margin: 0 0 8px 0;
    letter-spacing: -0.5px;
}
.hero-banner p {
    font-size: 1.05rem;
    color: rgba(255,255,255,0.75);
    margin: 0;
}

/* ── Section cards ── */
.glass-card {
    background: rgba(255, 255, 255, 0.04);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(99, 179, 237, 0.15);
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 24px;
}

/* ── Metric tiles ── */
.metric-row {
    display: flex;
    gap: 16px;
    flex-wrap: wrap;
    margin-bottom: 24px;
}
.metric-tile {
    flex: 1;
    min-width: 130px;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(99,179,237,0.18);
    border-radius: 14px;
    padding: 20px 16px;
    text-align: center;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.metric-tile:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 30px rgba(99,179,237,0.15);
}
.metric-tile .value {
    font-size: 1.8rem;
    font-weight: 700;
    color: #63b3ed;
    line-height: 1;
}
.metric-tile .label {
    font-size: 0.78rem;
    color: #94a3b8;
    margin-top: 6px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* ── Result boxes ── */
.result-positive {
    background: linear-gradient(135deg, rgba(239,68,68,0.15), rgba(185,28,28,0.1));
    border: 1.5px solid rgba(239,68,68,0.5);
    border-radius: 16px;
    padding: 28px 32px;
    text-align: center;
}
.result-negative {
    background: linear-gradient(135deg, rgba(34,197,94,0.12), rgba(21,128,61,0.08));
    border: 1.5px solid rgba(34,197,94,0.45);
    border-radius: 16px;
    padding: 28px 32px;
    text-align: center;
}
.result-label {
    font-size: 1.05rem;
    font-weight: 500;
    color: #94a3b8;
    margin-bottom: 8px;
    text-transform: uppercase;
    letter-spacing: 1px;
}
.result-class {
    font-size: 2.1rem;
    font-weight: 800;
    margin: 4px 0 12px 0;
}
.result-confidence {
    font-size: 1rem;
    color: #94a3b8;
}
.confidence-highlight {
    font-weight: 700;
    font-size: 1.3rem;
}

/* ── Progress bar override ── */
.stProgress > div > div > div { border-radius: 6px; }

/* ── Upload zone ── */
.upload-hint {
    text-align: center;
    color: #64748b;
    font-size: 0.88rem;
    margin-top: 10px;
}

/* ── Info pills ── */
.pill {
    display: inline-block;
    background: rgba(99,179,237,0.12);
    border: 1px solid rgba(99,179,237,0.3);
    border-radius: 999px;
    padding: 4px 14px;
    font-size: 0.82rem;
    color: #93c5fd;
    margin: 3px;
}

/* ── Class color dots ── */
.dot-glioma       { color: #f87171; }
.dot-meningioma   { color: #fb923c; }
.dot-no-tumor     { color: #4ade80; }
.dot-pituitary    { color: #818cf8; }

/* ── Sidebar section header ── */
.sidebar-header {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #64748b !important;
    margin: 20px 0 6px 0;
}

/* ── Disclaimer ── */
.disclaimer {
    background: rgba(251,191,36,0.07);
    border: 1px solid rgba(251,191,36,0.25);
    border-radius: 12px;
    padding: 16px 20px;
    font-size: 0.82rem;
    color: #fbbf24;
    margin-top: 24px;
}

/* ── Divider ── */
hr { border-color: rgba(99,179,237,0.1) !important; }

/* ── Button ── */
.stButton > button {
    background: linear-gradient(135deg, #1d4ed8, #0891b2);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 28px;
    font-weight: 600;
    font-size: 0.95rem;
    transition: opacity 0.2s, transform 0.2s;
    width: 100%;
}
.stButton > button:hover {
    opacity: 0.88;
    transform: translateY(-1px);
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH   = os.path.join(os.path.dirname(__file__), "best_model_final.h5")
IMAGE_SIZE   = 224
NUM_CLASSES  = 4
CLASS_NAMES  = ["glioma", "meningioma", "no_tumor", "pituitary"]

CLASS_META = {
    "glioma": {
        "icon": "🔴",
        "color": "#f87171",
        "desc": "Glioma is a tumor that starts in the glial cells of the brain or spine. "
                "It is the most common type of primary brain tumor.",
        "severity": "High",
    },
    "meningioma": {
        "icon": "🟠",
        "color": "#fb923c",
        "desc": "Meningioma arises from the meninges (membranes surrounding the brain and spinal cord). "
                "Most are benign and slow-growing.",
        "severity": "Medium",
    },
    "no_tumor": {
        "icon": "🟢",
        "color": "#4ade80",
        "desc": "No tumor detected. The MRI scan appears normal with no signs of a brain tumor.",
        "severity": "None",
    },
    "pituitary": {
        "icon": "🔵",
        "color": "#818cf8",
        "desc": "Pituitary tumors develop in the pituitary gland. "
                "Most are non-cancerous and affect hormone production.",
        "severity": "Medium",
    },
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ─────────────────────────────────────────────────────────────────────────────
# MODEL DEFINITION  (Custom CNN — must match training architecture exactly)
# ─────────────────────────────────────────────────────────────────────────────
class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.conv1   = nn.Conv2d(3, 32, kernel_size=4)
        self.pool1   = nn.MaxPool2d(kernel_size=3)
        self.conv2   = nn.Conv2d(32, 64, kernel_size=4)
        self.pool2   = nn.MaxPool2d(kernel_size=3)
        self.conv3   = nn.Conv2d(64, 128, kernel_size=4)
        self.pool3   = nn.MaxPool2d(kernel_size=3)
        self.conv4   = nn.Conv2d(128, 128, kernel_size=4)
        self.flatten = nn.Flatten()
        self.fc1     = nn.Linear(128 * 3 * 3, 512)
        self.dropout = nn.Dropout(0.5)
        self.fc2     = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv1(x)); x = self.pool1(x)
        x = torch.relu(self.conv2(x)); x = self.pool2(x)
        x = torch.relu(self.conv3(x)); x = self.pool3(x)
        x = torch.relu(self.conv4(x))
        x = self.flatten(x)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL  (cached — runs only once per session)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model weights …")
def load_model(path: str) -> nn.Module:
    model = CustomCNN(num_classes=NUM_CLASSES)
    with h5py.File(path, "r") as f:
        state_dict = {}
        for key in f.keys():
            if isinstance(f[key], h5py.Dataset):
                state_dict[key] = torch.tensor(np.array(f[key]))
    model.load_state_dict(state_dict)
    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def preprocess(image: Image.Image) -> torch.Tensor:
    if image.mode != "RGB":
        image = image.convert("RGB")
    return _transform(image).unsqueeze(0)   # (1, 3, 224, 224)


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
def predict(model: nn.Module, image: Image.Image):
    tensor = preprocess(image)
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze().numpy()
    pred_idx   = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])
    return pred_class, confidence, probs


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div style="text-align:center; padding: 16px 0 8px;">'
                '<span style="font-size:2.5rem;">🧠</span>'
                '<h2 style="margin:8px 0 4px; font-size:1.25rem; font-weight:700; '
                'color:#e2e8f0;">Brain Tumor Detector</h2>'
                '<p style="color:#64748b; font-size:0.82rem; margin:0;">AI-Powered MRI Analysis</p>'
                '</div>', unsafe_allow_html=True)

    st.markdown("---")

    st.markdown('<p class="sidebar-header">Model Information</p>', unsafe_allow_html=True)
    st.markdown("""
<div class="pill">Custom CNN</div>
<div class="pill">PyTorch</div>
<div class="pill">224 × 224</div>
<div class="pill">Val F1: 94.96%</div>
""", unsafe_allow_html=True)

    st.markdown('<p class="sidebar-header" style="margin-top:20px;">Detectable Conditions</p>',
                unsafe_allow_html=True)
    for cls, meta in CLASS_META.items():
        st.markdown(
            f'<div style="display:flex; align-items:center; gap:10px; '
            f'margin:8px 0; padding:8px 12px; '
            f'background:rgba(255,255,255,0.03); border-radius:8px; '
            f'border-left:3px solid {meta["color"]};">'
            f'<span style="font-size:1.1rem;">{meta["icon"]}</span>'
            f'<span style="font-size:0.88rem; color:#cbd5e1;">'
            f'{cls.replace("_", " ").title()}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown('<p class="sidebar-header">Upload Tips</p>', unsafe_allow_html=True)
    st.markdown("""
<ul style="color:#64748b; font-size:0.82rem; padding-left:18px; line-height:1.7;">
  <li>Use MRI brain scans</li>
  <li>JPG, PNG, WEBP accepted</li>
  <li>Best results with axial/coronal views</li>
  <li>Clear, high-contrast images preferred</li>
</ul>
""", unsafe_allow_html=True)

    st.markdown('<div class="disclaimer">⚠️ <strong>Disclaimer:</strong> This tool is for '
                'educational purposes only and is <strong>not</strong> a substitute for '
                'professional medical diagnosis.</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HERO BANNER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <h1>🧠 Brain Tumor Detection</h1>
  <p>Upload an MRI scan — our AI model classifies it into one of four categories in seconds</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# QUICK STATS ROW
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="metric-row">
  <div class="metric-tile">
    <div class="value">94.96%</div>
    <div class="label">Val F1-Score</div>
  </div>
  <div class="metric-tile">
    <div class="value">4</div>
    <div class="label">Tumor Classes</div>
  </div>
  <div class="metric-tile">
    <div class="value">224px</div>
    <div class="label">Input Size</div>
  </div>
  <div class="metric-tile">
    <div class="value">CNN</div>
    <div class="label">Architecture</div>
  </div>
  <div class="metric-tile">
    <div class="value">PyTorch</div>
    <div class="label">Framework</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────
try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"❌ Failed to load model: {exc}")
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN LAYOUT: upload | result
# ─────────────────────────────────────────────────────────────────────────────
col_upload, col_result = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### 📤 Upload MRI Scan")
    uploaded = st.file_uploader(
        label="Drop your MRI image here",
        type=["jpg", "jpeg", "png", "bmp", "webp", "tiff"],
        help="Supports JPG, PNG, BMP, WEBP, TIFF",
        label_visibility="collapsed",
    )
    st.markdown('<p class="upload-hint">Supports JPG · PNG · BMP · WEBP · TIFF</p>',
                unsafe_allow_html=True)

    if uploaded:
        image = Image.open(uploaded)
        st.image(
            image,
            caption=f"📷 {uploaded.name}  ({image.size[0]}×{image.size[1]} px)",
            use_container_width=True,
        )
        analyze_btn = st.button("🔍  Analyze MRI Scan", use_container_width=True)
    else:
        analyze_btn = False
        st.markdown("""
<div style="text-align:center; padding:60px 20px; color:#334155;
     border:2px dashed rgba(99,179,237,0.2); border-radius:12px; margin-top:16px;">
  <div style="font-size:3rem; margin-bottom:12px;">🩻</div>
  <div style="font-size:0.95rem; color:#475569;">Upload an MRI scan to get started</div>
</div>
""", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


with col_result:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### 📊 Analysis Result")

    if uploaded and analyze_btn:
        with st.spinner("Analyzing …"):
            pred_class, confidence, probs = predict(model, image)

        meta = CLASS_META[pred_class]
        is_tumor = pred_class != "no_tumor"
        box_cls  = "result-positive" if is_tumor else "result-negative"

        # ── Main result box ──────────────────────────────────────────────────
        st.markdown(f"""
<div class="{box_cls}">
  <div class="result-label">Prediction</div>
  <div class="result-class" style="color:{meta['color']};">
    {meta['icon']}  {pred_class.replace("_", " ").title()}
  </div>
  <div class="result-confidence">
    Confidence: <span class="confidence-highlight" style="color:{meta['color']};">
      {confidence*100:.1f}%
    </span>
  </div>
</div>
""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── About the condition ───────────────────────────────────────────────
        sev_color = {"High": "#f87171", "Medium": "#fb923c",
                     "None": "#4ade80"}.get(meta["severity"], "#94a3b8")
        st.markdown(f"""
<div style="background:rgba(255,255,255,0.03); border-radius:12px;
     padding:16px 20px; border:1px solid rgba(255,255,255,0.07); margin-bottom:20px;">
  <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:1px;
       color:#64748b; margin-bottom:8px;">About this condition</div>
  <div style="font-size:0.9rem; color:#cbd5e1; line-height:1.65;">{meta['desc']}</div>
  <div style="margin-top:12px;">
    <span style="font-size:0.78rem; color:#64748b;">Severity: </span>
    <span style="font-size:0.88rem; font-weight:600; color:{sev_color};">
      {meta['severity']}
    </span>
  </div>
</div>
""", unsafe_allow_html=True)

        # ── Class probability bars ────────────────────────────────────────────
        st.markdown('<div style="font-size:0.85rem; color:#64748b; '
                    'text-transform:uppercase; letter-spacing:0.8px; '
                    'margin-bottom:12px;">Class Probabilities</div>',
                    unsafe_allow_html=True)

        for cls_name, prob in zip(CLASS_NAMES, probs):
            m   = CLASS_META[cls_name]
            pct = float(prob) * 100
            is_pred = cls_name == pred_class
            weight  = "700" if is_pred else "400"
            alpha   = "1.0" if is_pred else "0.55"

            st.markdown(
                f'<div style="display:flex; align-items:center; gap:10px; '
                f'margin-bottom:8px; opacity:{alpha};">'
                f'<span style="width:100px; font-size:0.83rem; font-weight:{weight}; '
                f'color:{m["color"]};">{m["icon"]} {cls_name.replace("_"," ").title()}</span>'
                f'<div style="flex:1; background:rgba(255,255,255,0.07); '
                f'border-radius:6px; height:10px; overflow:hidden;">'
                f'<div style="width:{pct:.1f}%; height:100%; '
                f'background:{m["color"]}; border-radius:6px; '
                f'transition:width 0.6s ease;"></div></div>'
                f'<span style="width:48px; text-align:right; font-size:0.83rem; '
                f'font-weight:{weight}; color:{m["color"]};">{pct:.1f}%</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

    elif uploaded and not analyze_btn:
        st.markdown("""
<div style="text-align:center; padding:80px 20px; color:#334155;">
  <div style="font-size:3rem; margin-bottom:12px;">👆</div>
  <div style="font-size:0.95rem; color:#475569;">
    Click <strong style="color:#63b3ed;">Analyze MRI Scan</strong> to see results
  </div>
</div>
""", unsafe_allow_html=True)
    else:
        st.markdown("""
<div style="text-align:center; padding:80px 20px;">
  <div style="font-size:3rem; margin-bottom:12px; opacity:0.3;">📊</div>
  <div style="font-size:0.95rem; color:#334155;">Results will appear here</div>
</div>
""", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# CLASS REFERENCE TABLE
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("#### 📋 Tumor Class Reference")

cols = st.columns(4)
for col, (cls_name, meta) in zip(cols, CLASS_META.items()):
    with col:
        st.markdown(f"""
<div class="glass-card" style="border-top:3px solid {meta['color']}; padding:20px; margin:0;">
  <div style="font-size:1.8rem; margin-bottom:8px;">{meta['icon']}</div>
  <div style="font-size:0.95rem; font-weight:700; color:{meta['color']}; margin-bottom:6px;">
    {cls_name.replace('_', ' ').title()}
  </div>
  <div style="font-size:0.8rem; color:#64748b; line-height:1.5;">{meta['desc']}</div>
  <div style="margin-top:12px;">
    <span style="font-size:0.72rem; background:rgba(255,255,255,0.07);
         border-radius:6px; padding:3px 10px; color:{meta['color']};">
      Severity: {meta['severity']}
    </span>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#334155; font-size:0.82rem; padding:16px 0 8px;">
  Built with <strong style="color:#63b3ed;">PyTorch</strong> &
  <strong style="color:#63b3ed;">Streamlit</strong> ·
  Custom CNN trained on Brain Tumor MRI Dataset ·
  <span style="color:#475569;">For educational use only</span>
</div>
""", unsafe_allow_html=True)
