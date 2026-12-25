import torch
from .model import UNet
from .preprocessing import preprocess_image
from .postprocessing import clean_mask, make_overlay


def load_model(weights_path, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device)
    state = torch.load(weights_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model, device


def predict_array(image, model, device, threshold=0.8):
    image_norm, image_tensor = preprocess_image(image)
    with torch.no_grad():
        probability = (
            model(image_tensor.to(device)).detach().cpu().squeeze().numpy()
        )
    mask = clean_mask(probability, threshold=threshold)
    overlay = make_overlay(image_norm, mask)
    return image_norm, probability, mask, overlay
