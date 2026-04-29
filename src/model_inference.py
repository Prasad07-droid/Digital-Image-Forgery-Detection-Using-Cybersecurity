"""
model_inference.py
EfficientNet-B4 inference + Grad-CAM visualization.
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms
from efficientnet_pytorch import EfficientNet
from typing import Tuple

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE   = 160
MODEL_PATH = MODEL_PATH = r"C:\Users\Dattaprasad\Downloads\image_forgery_detection\models\efficientnet_b4_best.pth"
DROPOUT    = 0.3


# ─── MODEL BUILD (same as training) ──────────────────────────────────────────
def build_model():
    model = EfficientNet.from_name('efficientnet-b4')
    in_features = model._fc.in_features
    model._fc = nn.Sequential(
        nn.Dropout(DROPOUT),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(DROPOUT / 2),
        nn.Linear(256, 2)
    )
    return model


def load_model(model_path: str = MODEL_PATH) -> nn.Module:
    """Loads pre-trained model weights for inference."""
    model = build_model()
    state = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(state)
    model = model.to(DEVICE)
    model.eval()
    return model


# ─── PREPROCESSING ────────────────────────────────────────────────────────────
_preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def preprocess_image(img: Image.Image) -> torch.Tensor:
    return _preprocess(img.convert("RGB")).unsqueeze(0).to(DEVICE)


# ─── INFERENCE ────────────────────────────────────────────────────────────────
def predict(model: nn.Module, img: Image.Image) -> Tuple[str, float]:
    """
    Returns:
        label: "REAL" or "FAKE"
        confidence: float 0–1 (probability of predicted class)
    """
    tensor = preprocess_image(img)
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0]
    fake_prob = probs[0].item()   # index 0 = fake class (alphabetical: fake < real)
    real_prob = probs[1].item()   # index 1 = real class

    if fake_prob >= 0.7:        # high threshold to reduce false positives on real images
        return "FAKE", fake_prob
    else:
        return "REAL", real_prob


# ─── GRAD-CAM ────────────────────────────────────────────────────────────────
class GradCAM:
    """
    Generates Grad-CAM saliency maps from the final convolutional head.
    Target layer: _conv_head (terminal convolutional layer before global pooling)
    """
    def __init__(self, model: nn.Module):
        self.model      = model
        self.gradients  = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        # EfficientNet-B4 ka last conv layer
        target_layer = self.model._conv_head

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    def generate(self, img: Image.Image, class_idx: int = 0) -> np.ndarray:
        """
        Args:
            img: PIL Image
            class_idx: 0=fake, 1=real (alphabetical ImageFolder order)
        Returns:
            heatmap: numpy array [0,255] uint8
        """
        tensor = preprocess_image(img)
        self.model.zero_grad()

        # Forward pass (gradients enable karo)
        tensor.requires_grad_(True)
        output = self.model(tensor)

        # Target class ke liye backward pass
        score = output[0, class_idx]
        score.backward()

        # Gradients aur activations se CAM compute karo
        grads = self.gradients[0]           # [C, H, W]
        acts  = self.activations[0]         # [C, H, W]
        weights = grads.mean(dim=(1, 2))    # Global average pooling

        cam = torch.zeros(acts.shape[1:], dtype=torch.float32, device=acts.device)
        for i, w in enumerate(weights):
            cam += w * acts[i]

        cam = torch.relu(cam).cpu().numpy()

        # Normalize aur resize karo original image size pe
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        orig_w, orig_h = img.size
        cam_resized = cv2.resize(cam, (orig_w, orig_h))
        heatmap = (cam_resized * 255).astype(np.uint8)
        return heatmap


def overlay_gradcam(orig_img: Image.Image, heatmap: np.ndarray) -> Image.Image:
    """
    Overlays normalized Grad-CAM saliency map onto the original evidentiary image.
    Returns: Blended PIL Image for visual assessment.
    """
    orig_np  = np.array(orig_img.convert("RGB"))
    colored  = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)  # BGR
    colored  = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlaid = cv2.addWeighted(orig_np, 0.5, colored, 0.5, 0)
    return Image.fromarray(overlaid)