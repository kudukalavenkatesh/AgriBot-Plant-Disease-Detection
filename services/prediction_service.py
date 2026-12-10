import os
from pathlib import Path
import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image, UnidentifiedImageError
import CNN

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "plant_disease_model_1_latest.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MIN_IMAGE_DIMENSION = 80
BLUR_VARIANCE_THRESHOLD = float(os.getenv("BLUR_VARIANCE_THRESHOLD", "75.0"))


def measure_blur_variance(image: Image.Image) -> float:
    """Return Laplacian variance of an RGB PIL image as a sharpness indicator."""
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class PredictionService:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Pretrained model not found at {MODEL_PATH}. Copy the supplied .pt file into Flask Deployed App."
            )
        self.model = CNN.CNN(39).to(DEVICE)
        try:
            state = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
        except TypeError:  # compatibility with older supported PyTorch releases
            state = torch.load(MODEL_PATH, map_location=DEVICE)
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, image_path):
        try:
            with Image.open(image_path) as source:
                source.verify()
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                if image.width < MIN_IMAGE_DIMENSION or image.height < MIN_IMAGE_DIMENSION:
                    raise ValueError("Image is too small. Please upload a clearer leaf image.")
                blur_variance = measure_blur_variance(image)
                if blur_variance < BLUR_VARIANCE_THRESHOLD:
                    raise ValueError("Image appears blurry. Please upload a clearer image.")
                resized = image.resize((224, 224))
                tensor = TF.to_tensor(resized).unsqueeze(0).to(DEVICE)
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("This image could not be read. Please upload a JPG or PNG leaf image.") from exc

        logits = self.model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        confidence, class_index = torch.max(probabilities, dim=0)
        return {
            "class_index": int(class_index.item()),
            "confidence": round(float(confidence.item()) * 100, 2),
            "blur_variance": round(blur_variance, 2),
        }
