import os  # File path operations
import io  # In-memory byte streams for downloaded images
import sys  # System/terminal configuration
import ssl  # HTTPS certificate handling
import argparse  # Command-line argument parsing
import urllib.request  # Downloading images from web URLs
import urllib.error  # Catching HTTP and network errors
import numpy as np  # Array manipulation
import tifffile  # Reading 16-bit/32-bit radiometric thermal TIFF images
import torch  # PyTorch model inference
from PIL import Image  # Loading and decoding image files

# Ensure stdout and stderr handle unicode safely on Windows terminals
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass  # Ignore if terminal does not support reconfiguring

from model import build_model  # Builds the 4-channel YOLOv7-tiny architecture
from dataset import letterbox_image  # Resizes and pads images to (512, 640)
from uv_validation import UVSensorMonitor, verify_fire_detections  # Hardware UV sensor fusion

def create_ssl_context():
    """Create a permissive SSL context to prevent certificate failures on some networks."""
    try:
        ctx = ssl.create_default_context()  # Try standard secure SSL context first
        return ctx
    except Exception:
        ctx = ssl._create_unverified_context()  # Fall back to unverified SSL if needed
        return ctx

def load_image(source: str):
    """
    Loads an image from either a web URL or a local file path.
    Uses PIL to automatically handle formats (JPEG, PNG, WEBP, etc.) and convert to RGB.
    Returns a numpy array of shape (H, W, 3) with uint8 RGB values, or None if failed.
    """
    # Strip extra spaces or quotes around the file path or URL
    source = source.strip().strip('"').strip("'")
    if not source:
        return None

    try:
        # Case 1: Source is a web URL
        if source.startswith(('http://', 'https://')):
            print(f"Fetching: {source}")
            # Spoof a standard browser User-Agent so websites don't block the download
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
                    
            # Read raw image bytes from the HTTP response
            with resp:
                img_bytes = resp.read()
                
            if not img_bytes:
                print("[ERROR] Received empty response from URL.")
                return None

            # Decode raw bytes into a 3-channel RGB PIL image
            try:
                pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            except Exception:
                print("[ERROR] Could not decode image data. Please ensure the URL links directly to an image file (e.g., .jpg, .png), not a webpage.")
                return None
        # Case 2: Source is a local file path on disk
        else:
            if not os.path.exists(source):
                print(f"[ERROR] Local file not found: {source}")
                return None
            pil_img = Image.open(source).convert("RGB")  # Open local file and convert to RGB
            
        return np.array(pil_img)  # Convert PIL image to a NumPy array (H, W, 3)

    except urllib.error.HTTPError as e:
        print(f"[ERROR] HTTP {e.code}: {e.reason}. Make sure the link is publicly accessible.")
        return None
    except urllib.error.URLError as e:
        print(f"[ERROR] Network error: {e.reason}")
        return None
    except Exception as e:
        print(f"[ERROR] Failed to load image: {e}")
        return None

def find_matching_thermal_tiff(rgb_source: str):
    """If rgb_source is a local FLAME 3 RGB image, automatically locate its paired Celsius TIFF."""
    if not rgb_source or rgb_source.startswith(('http://', 'https://')):
        return None
    source_path = os.path.abspath(rgb_source.strip().strip('"').strip("'"))
    if not os.path.exists(source_path):
        return None

    stem = os.path.splitext(os.path.basename(source_path))[0]
    curr = os.path.dirname(source_path)
    for _ in range(3):
        candidate_dir = os.path.join(curr, 'Thermal', 'Celsius TIFF')
        for ext in ('.TIFF', '.tiff', '.tif', '.TIF'):
            candidate = os.path.join(candidate_dir, stem + ext)
            if os.path.exists(candidate):
                return candidate
        curr = os.path.dirname(curr)
    return None

def load_thermal(thermal_path: str):
    """Loads a radiometric Celsius TIFF file and returns raw Celsius float32 array."""
    if not thermal_path:
        return None
    thermal_path = thermal_path.strip().strip('"').strip("'")
    if not os.path.exists(thermal_path):
        print(f"[WARNING] Thermal TIFF file not found: {thermal_path}. Proceeding with zeroed thermal channel.")
        return None
    try:
        return tifffile.imread(thermal_path).astype(np.float32)
    except Exception as e:
        print(f"[WARNING] Failed to read thermal TIFF ({e}). Proceeding with zeroed thermal channel.")
        return None

def preprocess_image(rgb: np.ndarray, thermal_celsius: np.ndarray = None):
    """
    Prepares RGB (+ optional Thermal Celsius TIFF) for the 4-channel EarlyFusionYOLOv7Tiny:
    1. Letterboxes RGB to (512, 640) and normalizes to [0.0, 1.0].
    2. If thermal_celsius is provided, clips to [0, 500]C, normalizes to [0.0, 1.0], and letterboxes.
       Otherwise, fills the 4th channel with zeros.
    """
    rgb_letterboxed = letterbox_image(rgb, target_size=(512, 640))
    image_4c = np.zeros((512, 640, 4), dtype=np.float32)
    image_4c[:, :, :3] = rgb_letterboxed.astype(np.float32) / 255.0

    if thermal_celsius is not None:
        thermal_norm = np.clip(thermal_celsius, 0.0, 500.0) / 500.0
        if len(thermal_norm.shape) == 2:
            thermal_norm = np.expand_dims(thermal_norm, axis=-1)
        thermal_letterboxed = letterbox_image(thermal_norm, target_size=(512, 640))
        image_4c[:, :, 3] = thermal_letterboxed[:, :, 0]
    
    tensor = torch.from_numpy(image_4c.transpose(2, 0, 1)).unsqueeze(0)
    return tensor

def predict(model, device, image_source: str, thermal_source: str = None, uv_monitor=None, args=None):
    """Loads RGB (and optional Thermal TIFF), runs 4-channel inference, and displays results."""
    if thermal_source is None and "|" in image_source:
        parts = image_source.split("|", 1)
        image_source, thermal_source = parts[0].strip(), parts[1].strip()

    rgb = load_image(image_source)  # Load image from URL or file path
    if rgb is None:
        return

    if thermal_source is None and (args is None or not getattr(args, 'no_auto_thermal', False)):
        thermal_source = find_matching_thermal_tiff(image_source)

    thermal_celsius = load_thermal(thermal_source) if thermal_source else None

    # Prepare 4-channel input tensor and send to GPU/CPU
    input_tensor = preprocess_image(rgb, thermal_celsius=thermal_celsius).to(device)

    # Run model inference without tracking gradients
    with torch.no_grad():
        output = model(input_tensor)  # Raw logit score
        prob = torch.sigmoid(output).item()  # Convert logit to probability (0.0 to 1.0)

    print("\n" + "=" * 60)
    if thermal_celsius is not None:
        print(f"  Input Modality    : 4-Channel (RGB + Radiometric Thermal TIFF)")
        print(f"  Thermal File      : {os.path.basename(thermal_source)}")
        print(f"  Thermal Temp Range: {thermal_celsius.min():.1f} C to {thermal_celsius.max():.1f} C")
    else:
        print(f"  Input Modality    : 3-Channel RGB (Thermal Channel Zeroed)")
    print(f"  Raw CV Probability: {prob * 100:.2f}%")
    
    # If UV sensor monitor is active, combine camera prediction with UV pulse data
    if uv_monitor and args:
        uv_status = uv_monitor.get_uv_status()  # Read current UV pulse count and score
        detections = [{'label': 'fire', 'confidence': prob, 'bbox': None}]
        
        # Verify the camera's fire prediction against UV sensor activity
        fused = verify_fire_detections(
            detections=detections,
            uv_status=uv_status,
            cv_conf_threshold=args.uv_conf_thresh,
            uv_pulse_threshold=args.uv_pulse_thresh,
            suppress_unverified=False
        )
        
        d = fused[0]  # Extract the fused result
        print(f"  UV Sensor Status  : {uv_status['raw_pulse_count']} pulses/window (score: {uv_status['uv_score']:.2f})")
        print(f"  Fusion Status     : {d['fusion_status']}")
        print(f"  Final Probability : {d['confidence'] * 100:.2f}%")
        
        # Print final human-readable alert based on fusion status
        if d['fusion_status'] == 'VERIFIED_FLAME':
            print("  Prediction        : [!] VERIFIED FIRE DETECTED")
        elif d['fusion_status'] == 'UNVERIFIED_CANDIDATE':
            print("  Prediction        : [?] UNVERIFIED FIRE (Possible False Positive - 0 UV Pulses)")
        elif d['fusion_status'] == 'PARTIAL_VERIFICATION':
            print("  Prediction        : [!] FIRE DETECTED (Partial UV Confirmation)")
        else:
            pred = d['confidence'] > args.uv_conf_thresh
            print(f"  Prediction        : {'[!] FIRE DETECTED' if pred else '[OK] NO FIRE'}")
    else:
        # Camera-only prediction (50% probability cutoff)
        pred = (prob > 0.5)
        if pred:
            print("  Prediction        : [!] FIRE DETECTED")
        else:
            print("  Prediction        : [OK] NO FIRE")
    print("=" * 60 + "\n")

def find_weights_path(weights_arg: str):
    """Search for weights file in common project directories."""
    script_dir = os.path.dirname(os.path.abspath(__file__))  # Folder containing this script (src/)
    project_root = os.path.normpath(os.path.join(script_dir, '..'))  # Parent project folder

    # List of possible locations where best_model.pt might live
    candidates = [
        weights_arg,
        os.path.join(script_dir, weights_arg),
        os.path.join(project_root, weights_arg),
        os.path.join(project_root, 'weights', 'best_model.pt'),
        os.path.join(script_dir, 'weights', 'best_model.pt'),
        os.path.join(os.getcwd(), weights_arg),
        os.path.join(os.getcwd(), 'weights', 'best_model.pt'),
    ]

    # Return the first path that actually exists on disk
    for path in candidates:
        if path and os.path.exists(path):
            return os.path.abspath(path)
    return None

def main():
    # Define command-line arguments
    parser = argparse.ArgumentParser(description="Test wildfire model on an image from the web or local disk.")
    parser.add_argument("source", nargs="?", default=None, help="Image URL or local file path (optional)")
    parser.add_argument("--thermal", type=str, default=None, help="Optional path to radiometric Thermal .TIFF image")
    parser.add_argument("--no-auto-thermal", action="store_true", help="Disable auto-pairing FLAME 3 RGB images with their Thermal TIFF")
    parser.add_argument("--weights", type=str, default="weights/best_model.pt", help="Path to model weights")
    
    # UV Sensor Fusion Arguments
    parser.add_argument("--uv-pin", type=int, default=18, help="GPIO pin for UV sensor")
    parser.add_argument("--uv-window", type=int, default=500, help="Sliding window duration in ms")
    parser.add_argument("--uv-conf-thresh", type=float, default=0.50, help="Minimum CV confidence to verify")
    parser.add_argument("--uv-pulse-thresh", type=int, default=3, help="Minimum UV pulses in window to verify")
    parser.add_argument("--mock-uv", action="store_true", help="Force mock mode for UV sensor (default: auto-detect)")
    parser.add_argument("--no-uv", action="store_true", help="Disable UV sensor fusion and run CV+Thermal only")
    
    args = parser.parse_args()  # Parse arguments from terminal

    # Locate the trained model checkpoint file
    weights_path = find_weights_path(args.weights)
    if not weights_path:
        print("[ERROR] Model weights could not be found.")
        print("Checked default locations such as 'weights/best_model.pt'.")
        print("Please train the model first or specify --weights <path>.")
        return

    print(f"Loading weights from: {weights_path}")
    # Select GPU if available, otherwise CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Model ONCE into memory
    print("Loading model architecture...")
    model = build_model(pretrained=False)  # Create empty model structure
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)  # Load saved checkpoint
    model.load_state_dict(checkpoint['model_state_dict'])  # Load learned weights into model
    model.to(device)  # Move model to GPU/CPU
    model.eval()  # Set to evaluation mode
    print("Model loaded successfully!\n")

    # Initialize UV Sensor Monitor (unless --no-uv is specified)
    uv_monitor = None
    if not args.no_uv:
        print("Initializing UV Sensor Monitor...")
        uv_monitor = UVSensorMonitor(
            pin=args.uv_pin, 
            mock_mode=args.mock_uv, 
            window_duration_ms=args.uv_window
        )

    try:
        # Mode 1: Single argument passed on command line -> run once and exit
        if args.source:
            predict(model, device, args.source, thermal_source=args.thermal, uv_monitor=uv_monitor, args=args)
            return

        # Mode 2: Interactive loop (keeps model in memory for fast testing)
        print("Enter an image URL or local file path to test (or 'rgb_path | thermal_tiff_path', or 'q' to quit):")
        while True:
            try:
                user_input = input("Image URL / Path > ").strip()
                if not user_input:
                    continue  # Skip empty Enter presses
                if user_input.lower() in ('q', 'quit', 'exit'):
                    print("Exiting.")
                    break
                predict(model, device, user_input, thermal_source=args.thermal, uv_monitor=uv_monitor, args=args)
            except (KeyboardInterrupt, EOFError):
                print("\nExiting.")
                break
            except Exception as err:
                print(f"[ERROR] An unexpected error occurred: {err}")
    finally:
        if uv_monitor is not None:
            uv_monitor.cleanup()  # Always stop the UV monitor thread or release GPIO pins on exit

if __name__ == "__main__":
    main()  # Run main() when executed from the command line
