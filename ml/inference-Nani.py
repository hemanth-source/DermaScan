import torch
from torchvision import transforms
from PIL import Image
import numpy as np
from ml.model import SkinClassifier
from ml.dataset import CLASS_MAP, CLASS_TO_IDX, get_transforms
import os

IDX_TO_LABEL = {v: k for k, v in CLASS_TO_IDX.items()}

def load_model(path, device=None):
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")

    checkpoint = torch.load(path, map_location=device)

    model = SkinClassifier(
        backbone_name='convnext_base',
        num_classes=len(CLASS_MAP),
        pretrained=False
    )

    # ✅ IMPORTANT FIX
    model.load_state_dict(checkpoint['model_state'], strict=False)

    model.to(device).eval()
    return model, device

def preprocess_image(pil_img, img_size=224):
    transform = get_transforms(img_size=img_size, train=False)
    return transform(pil_img).unsqueeze(0)  # 1,C,H,W

def predict(model, device, pil_img):
    tensor = preprocess_image(pil_img).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        cls_idx = int(np.argmax(probs))
        cls_key = IDX_TO_LABEL[cls_idx]
        cls_name = CLASS_MAP[cls_key]
        confidence = float(probs[cls_idx])
        malignant_labels = {'mel', 'bcc', 'akiec'}
        malignancy_risk = float(sum([probs[CLASS_TO_IDX[lbl]] if lbl in CLASS_TO_IDX else 0.0 for lbl in malignant_labels]))
    return {
        'pred_label_key': cls_key,
        'pred_label_name': cls_name,
        'confidence': confidence,
        'malignancy_risk': malignancy_risk,
        'probs': { CLASS_MAP[k]: float(probs[v]) for k,v in CLASS_TO_IDX.items() }
    }
