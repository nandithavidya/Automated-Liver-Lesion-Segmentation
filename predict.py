import argparse
from pathlib import Path
import cv2

from src.preprocessing import read_grayscale_image
from src.inference import load_model, predict_array


def main():
    parser = argparse.ArgumentParser(description="Segment lesions in one CT image.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--weights", default="models/unet.pth")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    image = read_grayscale_image(args.image)
    model, device = load_model(args.weights)
    image_norm, probability, mask, overlay = predict_array(
        image, model, device, threshold=args.threshold
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "probability.png"),
                (probability * 255).clip(0, 255).astype("uint8"))
    cv2.imwrite(str(output_dir / "mask.png"), mask * 255)
    cv2.imwrite(str(output_dir / "overlay.png"),
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print(f"Prediction outputs saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
