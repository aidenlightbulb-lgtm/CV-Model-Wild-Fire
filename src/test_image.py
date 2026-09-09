import os
import io
import argparse
import urllib.request
import numpy as np
import torch
from PIL import Image

from model import build_model
from dataset import letterbox_image

def load_image(source: str):
    """
    Efficiently loads an image from either a web URL or a local file path.
    Uses PIL to automatically handle formats (JPEG, PNG, WEBP, etc.) and convert to RGB.
    Returns a numpy array of shape (H, W, 3) with uint8 RGB values.
    """
    source = source.strip().strip('"').strip("'")
    if not source:
        return None

    try:
        if source.startswith(('http://', 'https://')):
            print(f"Fetching: {source[:80]}...")
            req = urllib.request.Request(source, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=10) as response:
                img_bytes = response.read()
            pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        else:
            if not os.path.exists(source):
                print(f"❌ File not found: {source}")
                return None
            pil_img = Image.open(source).convert("RGB")
            
        return np.array(pil_img)
    except Exception as e:
        print(f"❌ Error loading image: {e}")
        return None

def preprocess_image(rgb: np.ndarray):
    """
    Prepares the RGB image for the 4-channel EarlyFusionResNet18:
    1. Letterboxes RGB directly to (512, 640).
    2. Pre-allocates a 4-channel tensor where the 4th channel (dummy thermal) is zeroed out.
    Avoids redundant resizing/letterboxing of empty dummy channels.
    """
    # Resize & pad RGB to target size (512, 640)
    rgb_letterboxed = letterbox_image(rgb, target_size=(512, 640))
    
    # Pre-allocate 4-channel float32 buffer directly with zeros
    # Channel 0, 1, 2 = RGB (normalized 0.0 - 1.0), Channel 3 = Thermal (0.0)
    image_4c = np.zeros((512, 640, 4), dtype=np.float32)
    image_4c[:, :, :3] = rgb_letterboxed.astype(np.float32) / 255.0
    
    # Transpose HWC (512, 640, 4) -> CHW (4, 512, 640) and add batch dimension -> (1, 4, 512, 640)
    tensor = torch.from_numpy(image_4c.transpose(2, 0, 1)).unsqueeze(0)
    return tensor

def predict(model, device, image_source: str):
    """Loads image, runs inference, and displays results."""
    rgb = load_image(image_source)
    if rgb is None:
        return

    input_tensor = preprocess_image(rgb).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.sigmoid(output).item()
        pred = (prob > 0.5)

    print("\n" + "=" * 45)
    print(f"  Probability of Fire: {prob * 100:.2f}%")
    if pred:
        print("  Prediction: 🔥 FIRE DETECTED 🔥")
    else:
        print("  Prediction: 🌲 NO FIRE 🌲")
    print("=" * 45 + "\n")

def main():
    parser = argparse.ArgumentParser(description="Test wildfire model on an image from the web or local disk.")
    parser.add_argument("source", nargs="?", default=None, help="Image URL or local file path (optional)")
    parser.add_argument("--weights", type=str, default="../weights/best_model.pt", help="Path to model weights")
    args = parser.parse_args()

    # Locate weights relative to this script
    current_dir = os.path.dirname(os.path.abspath(__file__))
    weights_path = os.path.normpath(os.path.join(current_dir, args.weights))
    
    if not os.path.exists(weights_path):
        print(f"❌ Error: Weights not found at {weights_path}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Model ONCE into memory
    print("Loading model...")
    model = build_model(pretrained=False)
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    print("Model loaded successfully!\n")

    # Mode 1: Single command-line argument passed
    if args.source:
        predict(model, device, args.source)
        return

    # Mode 2: Interactive loop (keeps model in memory, tests multiple images instantly)
    print("Enter an image URL or local file path to test (or type 'q' or 'exit' to quit):")
    while True:
        try:
            user_input = input("Image URL / Path > ").strip()
            if not user_input:
                continue
            if user_input.lower() in ('q', 'quit', 'exit'):
                print("Exiting.")
                break
            predict(model, device, user_input)
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

if __name__ == "__main__":
    main()
