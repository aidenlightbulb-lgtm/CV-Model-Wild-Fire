import os
import io
import sys
import ssl
import argparse
import urllib.request
import urllib.error
import numpy as np
import torch
from PIL import Image

# Ensure stdout and stderr handle unicode safely on Windows terminals
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from model import build_model
from dataset import letterbox_image
from uv_validation import UVSensorMonitor, verify_fire_detections

def create_ssl_context():
    """Create a permissive SSL context to prevent certificate failures on some networks."""
    try:
        ctx = ssl.create_default_context()
        return ctx
    except Exception:
        ctx = ssl._create_unverified_context()
        return ctx

def load_image(source: str):
    """
    Loads an image from either a web URL or a local file path.
    Uses PIL to automatically handle formats (JPEG, PNG, WEBP, etc.) and convert to RGB.
    Returns a numpy array of shape (H, W, 3) with uint8 RGB values, or None if failed.
    """
    source = source.strip().strip('"').strip("'")
    if not source:
        return None

    try:
        if source.startswith(('http://', 'https://')):
            print(f"Fetching: {source}")
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Accept': 'image/avif,image/webp,image/apng,image/*,*/*;q=0.8',
            }
            req = urllib.request.Request(source, headers=headers)
            
            # First try with default SSL context, fallback to unverified if certificate error occurs
            try:
                resp = urllib.request.urlopen(req, timeout=15)
            except urllib.error.URLError as e:
                if "CERTIFICATE_VERIFY_FAILED" in str(e):
                    unverified_ctx = ssl._create_unverified_context()
                    resp = urllib.request.urlopen(req, context=unverified_ctx, timeout=15)
                else:
                    raise e
                    
            with resp:
                img_bytes = resp.read()
                
            if not img_bytes:
                print("[ERROR] Received empty response from URL.")
                return None

            try:
                pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            except Exception:
                print("[ERROR] Could not decode image data. Please ensure the URL links directly to an image file (e.g., .jpg, .png), not a webpage.")
                return None
        else:
            if not os.path.exists(source):
                print(f"[ERROR] Local file not found: {source}")
                return None
            pil_img = Image.open(source).convert("RGB")
            
        return np.array(pil_img)

    except urllib.error.HTTPError as e:
        print(f"[ERROR] HTTP {e.code}: {e.reason}. Make sure the link is publicly accessible.")
        return None
    except urllib.error.URLError as e:
        print(f"[ERROR] Network error: {e.reason}")
        return None
    except Exception as e:
        print(f"[ERROR] Failed to load image: {e}")
        return None

def preprocess_image(rgb: np.ndarray):
    """
    Prepares RGB image for the 4-channel EarlyFusionResNet18:
    1. Letterboxes RGB directly to (512, 640).
    2. Pre-allocates a 4-channel tensor where the 4th channel (thermal) is zeroed.
    """
    # Resize & pad RGB to target size (512, 640)
    rgb_letterboxed = letterbox_image(rgb, target_size=(512, 640))
    
    # Pre-allocate 4-channel float32 buffer with zeros
    # Channel 0, 1, 2 = RGB (normalized 0.0 - 1.0), Channel 3 = Thermal (0.0)
    image_4c = np.zeros((512, 640, 4), dtype=np.float32)
    image_4c[:, :, :3] = rgb_letterboxed.astype(np.float32) / 255.0
    
    # Transpose HWC (512, 640, 4) -> CHW (4, 512, 640) and add batch dimension -> (1, 4, 512, 640)
    tensor = torch.from_numpy(image_4c.transpose(2, 0, 1)).unsqueeze(0)
    return tensor

def predict(model, device, image_source: str, uv_monitor=None, args=None):
    """Loads image, runs inference, and displays results."""
    rgb = load_image(image_source)
    if rgb is None:
        return

    input_tensor = preprocess_image(rgb).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        prob = torch.sigmoid(output).item()

    print("\n" + "=" * 55)
    print(f"  Raw CV Probability: {prob * 100:.2f}%")
    
    if uv_monitor and args:
        uv_status = uv_monitor.get_uv_status()
        detections = [{'label': 'fire', 'confidence': prob, 'bbox': None}]
        
        fused = verify_fire_detections(
            detections=detections,
            uv_status=uv_status,
            cv_conf_threshold=args.uv_conf_thresh,
            uv_pulse_threshold=args.uv_pulse_thresh,
            suppress_unverified=False
        )
        
        d = fused[0]
        print(f"  UV Sensor Status  : {uv_status['raw_pulse_count']} pulses/window (score: {uv_status['uv_score']:.2f})")
        print(f"  Fusion Status     : {d['fusion_status']}")
        print(f"  Final Probability : {d['confidence'] * 100:.2f}%")
        
        if d['fusion_status'] == 'VERIFIED_FLAME':
            print("  Prediction        : [!] VERIFIED FIRE DETECTED")
        elif d['fusion_status'] == 'UNVERIFIED_CANDIDATE':
            print("  Prediction        : [?] UNVERIFIED FIRE (Possible False Positive)")
        else:
            pred = d['confidence'] > args.uv_conf_thresh
            print(f"  Prediction        : {'[!] FIRE DETECTED' if pred else '[OK] NO FIRE'}")
    else:
        pred = (prob > 0.5)
        if pred:
            print("  Prediction        : [!] FIRE DETECTED")
        else:
            print("  Prediction        : [OK] NO FIRE")
    print("=" * 55 + "\n")

def find_weights_path(weights_arg: str):
    """Search for weights file in common project directories."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.normpath(os.path.join(script_dir, '..'))

    candidates = [
        weights_arg,
        os.path.join(script_dir, weights_arg),
        os.path.join(project_root, weights_arg),
        os.path.join(project_root, 'weights', 'best_model.pt'),
        os.path.join(script_dir, 'weights', 'best_model.pt'),
        os.path.join(os.getcwd(), weights_arg),
        os.path.join(os.getcwd(), 'weights', 'best_model.pt'),
    ]

    for path in candidates:
        if path and os.path.exists(path):
            return os.path.abspath(path)
    return None

def main():
    parser = argparse.ArgumentParser(description="Test wildfire model on an image from the web or local disk.")
    parser.add_argument("source", nargs="?", default=None, help="Image URL or local file path (optional)")
    parser.add_argument("--weights", type=str, default="weights/best_model.pt", help="Path to model weights")
    
    # UV Sensor Fusion Arguments
    parser.add_argument("--uv-pin", type=int, default=18, help="GPIO pin for UV sensor")
    parser.add_argument("--uv-window", type=int, default=500, help="Sliding window duration in ms")
    parser.add_argument("--uv-conf-thresh", type=float, default=0.50, help="Minimum CV confidence to verify")
    parser.add_argument("--uv-pulse-thresh", type=int, default=3, help="Minimum UV pulses in window to verify")
    parser.add_argument("--mock-uv", action="store_true", help="Force mock mode for UV sensor (default: auto-detect)")
    
    args = parser.parse_args()

    weights_path = find_weights_path(args.weights)
    if not weights_path:
        print("[ERROR] Model weights could not be found.")
        print("Checked default locations such as 'weights/best_model.pt'.")
        print("Please train the model first or specify --weights <path>.")
        return

    print(f"Loading weights from: {weights_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Model ONCE into memory
    print("Loading model architecture...")
    model = build_model(pretrained=False)
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    print("Model loaded successfully!\n")

    # Initialize UV Sensor Monitor
    print("Initializing UV Sensor Monitor...")
    uv_monitor = UVSensorMonitor(
        pin=args.uv_pin, 
        mock_mode=args.mock_uv, 
        window_duration_ms=args.uv_window
    )

    try:
        # Mode 1: Single argument passed
        if args.source:
            predict(model, device, args.source, uv_monitor=uv_monitor, args=args)
            return

        # Mode 2: Interactive loop (keeps model in memory for fast testing)
        print("Enter an image URL or local file path to test (or type 'q' or 'exit' to quit):")
        while True:
            try:
                user_input = input("Image URL / Path > ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ('q', 'quit', 'exit'):
                    print("Exiting.")
                    break
                predict(model, device, user_input, uv_monitor=uv_monitor, args=args)
            except (KeyboardInterrupt, EOFError):
                print("\nExiting.")
                break
            except Exception as err:
                print(f"[ERROR] An unexpected error occurred: {err}")
    finally:
        uv_monitor.cleanup()

if __name__ == "__main__":
    main()
