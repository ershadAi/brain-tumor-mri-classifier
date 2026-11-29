import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import streamlit as st
from PIL import Image
from torchvision import transforms

class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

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
    h1.remove(); h2.remove()
    w = grads[0].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * acts[0]).sum(1)).squeeze()
    cam = cam / (cam.max() + 1e-8)
    cam = cv2.resize(cam.detach().numpy(), (128, 128))
    return cam, F.softmax(out, 1)[0].detach().numpy()

st.set_page_config(page_title="Brain Tumor MRI Classifier", page_icon="🧠")
st.title("🧠 Brain Tumor MRI Classifier")
st.warning("Educational project only. Not a substitute for medical diagnosis. "
           "Works only on brain MRI slices.")

file = st.file_uploader("Upload a brain MRI image", type=["jpg", "jpeg", "png"])

if file:
    pil_img = Image.open(file).convert("RGB")
    img = transform(pil_img)
    cam, probs = grad_cam(img)

    gray = img.squeeze().numpy() * 0.5 + 0.5
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    base = np.uint8(np.stack([gray] * 3, axis=-1) * 255)
    overlay = cv2.addWeighted(base, 0.6, heat, 0.4, 0)

    pred = int(probs.argmax())
    st.subheader(f"Prediction: {class_names[pred]} ({probs[pred]*100:.1f}%)")

    c1, c2 = st.columns(2)
    c1.image(base, caption="Input (128x128)", use_container_width=True)
    c2.image(overlay, caption="Grad-CAM heatmap", use_container_width=True)

    st.bar_chart({class_names[i]: float(probs[i]) for i in range(4)})
    st.caption("The heatmap shows regions influencing the model's decision, not the exact tumor location.")
