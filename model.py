import os
import urllib.request
import torch
import timm

NUM_CLASSES = 621  # adjust if needed

BASE_DIR = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

# ✅ Your Hugging Face links
resnet_url = "https://huggingface.co/Rameshst/kannada-ocr-model/resolve/main/resnet50_kannada.pth"
swin_url = "https://huggingface.co/Rameshst/kannada-ocr-model/resolve/main/swin_kannada.pth"

resnet_path = os.path.join(MODEL_DIR, "resnet50_kannada.pth")
swin_path = os.path.join(MODEL_DIR, "swin_kannada.pth")

# ⬇ Download models if not present
if not os.path.exists(resnet_path):
    print("Downloading ResNet...")
    urllib.request.urlretrieve(resnet_url, resnet_path)

if not os.path.exists(swin_path):
    print("Downloading Swin...")
    urllib.request.urlretrieve(swin_url, swin_path)

def load_models():
    resnet = timm.create_model('resnet50', pretrained=False, num_classes=NUM_CLASSES)
    resnet.load_state_dict(torch.load(resnet_path, map_location="cpu"))
    resnet.eval()

    swin = timm.create_model('swin_tiny_patch4_window7_224', pretrained=False, num_classes=NUM_CLASSES)
    swin.load_state_dict(torch.load(swin_path, map_location="cpu"))
    swin.eval()

    return resnet, swin