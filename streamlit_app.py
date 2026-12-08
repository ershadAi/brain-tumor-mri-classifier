import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import streamlit as st
from PIL import Image
from torchvision import transforms
from matplotlib import colormaps

class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
class_colors = {'glioma': '#e74c3c', 'meningioma': '#e67e22',
                'notumor': '#2ecc71', 'pituitary': '#9b59b6'}
class_info = {
    'glioma': 'Tumor of glial cells inside the brain tissue.',
    'meningioma': 'Tumor of the meninges, the membranes around the brain.',
    'notumor': 'No tumor pattern detected.',
    'pituitary': 'Tumor of the pituitary gland at the base of the brain.'
}

class MRICNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 4)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

@st.cache_resource
def load_model():
    m = MRICNN()
    m.load_state_dict(torch.load("mri_cnn_v2.pth", map_location="cpu", weights_only=True))
    m.eval()
    return m

model = load_model()

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

def grad_cam(img_tensor):
    acts, grads = [], []
    layer = model.features[-4]
    h1 = layer.register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    out = model(img_tensor.unsqueeze(0))
    idx = out.argmax(1).item()
    model.zero_grad()
    out[0, idx].backward()
    h1.remove()
    h2.remove()
    w = grads[0].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * acts[0]).sum(1))
    cam = F.interpolate(cam.unsqueeze(0), size=(128, 128), mode="bilinear", align_corners=False)
    cam = cam.squeeze().detach().numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam, F.softmax(out, 1)[0].detach().numpy()

st.set_page_config(page_title="Brain Tumor MRI Classifier", page_icon="🧠", layout="centered")

with st.sidebar:
    st.header("About")
    st.write("A CNN (PyTorch) that classifies brain MRI slices into 4 classes "
             "and explains its decision with Grad-CAM.")
    st.metric("Test accuracy", "94%")
    st.caption("Dataset: Brain Tumor MRI (Kaggle), 7,200 images, 4 classes.")
    st.subheader("Limitations")
    st.write("- Weakest class: glioma (recall ~80%)")
    st.write("- Works only on brain MRI slices")
    st.write("- Heatmap shows influential regions, not exact tumor location")
    st.error("Educational project. Not a medical diagnosis tool.")

st.title("🧠 Brain Tumor MRI Classifier")
st.caption("Upload a brain MRI slice or try a sample image.")

samples = {
    "Glioma": "glioma_1.jpg",
    "Meningioma": "meningioma_1.jpg",
    "No tumor": "notumor_1.jpg",
    "Pituitary": "pituitary_1.jpg"
}

if "sample" not in st.session_state:
    st.session_state.sample = None

st.write("**Try a sample:**")
cols = st.columns(4)
for col, (label, path) in zip(cols, samples.items()):
    if col.button(label, use_container_width=True):
        st.session_state.sample = path

file = st.file_uploader("Or upload your own image", type=["jpg", "jpeg", "png"])

source = None
if file is not None:
    source = file
    st.session_state.sample = None
elif st.session_state.sample:
    source = st.session_state.sample

if source is not None:
    pil_img = Image.open(source).convert("RGB")
    img = transform(pil_img)
    cam, probs = grad_cam(img)

    gray = img.squeeze().numpy() * 0.5 + 0.5
    base = np.uint8(np.stack([gray] * 3, axis=-1) * 255)
    heat = np.uint8(colormaps["jet"](cam)[..., :3] * 255)
    overlay = np.uint8(0.6 * base + 0.4 * heat)

    pred = int(probs.argmax())
    name = class_names[pred]
    color = class_colors[name]

    st.markdown(
        f"<div style='background:{color};padding:18px;border-radius:12px;"
        f"text-align:center;color:white;'>"
        f"<div style='font-size:28px;font-weight:700;'>{name.upper()}</div>"
        f"<div style='font-size:18px;'>Confidence: {probs[pred]*100:.1f}%</div>"
        f"</div>",
        unsafe_allow_html=True
    )
    st.caption(class_info[name])

    c1, c2 = st.columns(2)
    c1.image(base, caption="Input", use_container_width=True)
    c2.image(overlay, caption="Grad-CAM heatmap", use_container_width=True)

    st.subheader("Class probabilities")
    for i in range(4):
        st.write(f"{class_names[i]}: {probs[i]*100:.1f}%")
        st.progress(float(probs[i]))

    st.caption("The heatmap shows regions influencing the model's decision, "
               "not the exact tumor location.")
