import time  # Time tracking and delays
import threading  # Background threads and thread locks
from collections import deque  # Fast queue for storing recent pulse timestamps
from typing import List, Dict, Any  # Type hints for cleaner code
import random  # Random number generation for mock sensor mode

class UVSensorMonitor:
    """
    A thread-safe background monitor that tracks digital pulses from a UV phototube
    (e.g., Hamamatsu UVtron R2868). Uses a sliding time window to compute pulse rate
    and a normalized UV presence confidence score.
    """
    def __init__(self, 
                 pin: int = 18, 
                 mock_mode: bool = False,
                 window_duration_ms: int = 500,
                 saturation_pulses_per_sec: float = 20.0):
        self.pin = pin  # GPIO pin number connected to the UV sensor
        self.mock_mode = mock_mode  # True = simulate pulses in software; False = use real hardware
        self.window_duration_sec = window_duration_ms / 1000.0  # Convert window from ms to seconds
        self.saturation_pps = saturation_pulses_per_sec  # Pulse rate that equals 100% UV confidence
        
        self.pulse_timestamps = deque()  # Queue to hold timestamps of recent UV pulses
        self.lock = threading.Lock()  # Thread lock to safely read/write pulses from multiple threads
        
        # Set up real Raspberry Pi GPIO hardware if not in mock mode
        if not self.mock_mode:
            try:
                import RPi.GPIO as GPIO  # Raspberry Pi GPIO library
                self.GPIO = GPIO
                self.GPIO.setmode(self.GPIO.BCM)  # Use Broadcom SOC channel pin numbering
                self.GPIO.setup(self.pin, self.GPIO.IN, pull_up_down=self.GPIO.PUD_DOWN)  # Set pin as input (default LOW)
                self.GPIO.add_event_detect(self.pin, self.GPIO.RISING, callback=self._edge_callback)  # Trigger callback on rising pulse
            except ImportError:
                # Fall back to simulated pulses if not running on a Raspberry Pi
                print("Warning: RPi.GPIO not found. Falling back to mock mode.")
                self.mock_mode = True
                
        # Start a background thread to generate fake UV pulses when in mock mode
        if self.mock_mode:
            self._mock_thread = threading.Thread(target=self._mock_pulse_generator, daemon=True)
            self._mock_active = True  # Flag to keep the simulation thread running
            self._mock_thread.start()  # Launch the background thread

    def _edge_callback(self, channel):
        # Triggered automatically by hardware interrupt when a UV pulse arrives
        self.add_pulse()

    def add_pulse(self):
        """Manually add a pulse, called by edge interrupt or mock generator."""
        now = time.time()  # Record current time in seconds
        with self.lock:  # Lock queue so other threads don't clash
            self.pulse_timestamps.append(now)  # Save the pulse timestamp
            
    def _mock_pulse_generator(self):
        """Simulates digital pulses for development without hardware."""
        while self._mock_active:  # Loop until cleanup() stops the mock sensor
            # Simulate periods of activity (flame) and inactivity
            if random.random() > 0.7:  # 30% chance to simulate a flame state
                # Generate a burst of pulses
                burst_time = random.uniform(0.5, 2.0)  # Random flame duration (0.5 to 2.0 sec)
                end_time = time.time() + burst_time  # Time when this burst ends
                while time.time() < end_time and self._mock_active:
                    self.add_pulse()  # Record a simulated UV pulse
                    # 10 to 30 pulses per second
                    time.sleep(random.uniform(0.03, 0.1))  # Short wait between pulses
            else:
                time.sleep(0.5)  # No flame: wait 0.5 seconds before checking again

    def _clean_old_pulses(self, now: float):
        """Removes pulses that fall outside the sliding window."""
        cutoff = now - self.window_duration_sec  # Oldest timestamp we care about
        # Remove any pulse from the left of the queue that is older than the cutoff
        while self.pulse_timestamps and self.pulse_timestamps[0] < cutoff:
            self.pulse_timestamps.popleft()

    def get_uv_status(self) -> Dict[str, Any]:
        """
        Returns the raw pulse count and a normalized confidence metric (uv_score)
        within the current sliding window.
        """
        now = time.time()  # Get current time
        with self.lock:  # Safely access the pulse queue
            self._clean_old_pulses(now)  # Drop pulses older than the time window
            raw_count = len(self.pulse_timestamps)  # Count remaining recent pulses
            
        pulses_per_sec = raw_count / self.window_duration_sec  # Compute pulse rate (Hz)
        # Normalize score between 0.0 and 1.0 based on saturation threshold
        uv_score = min(1.0, pulses_per_sec / self.saturation_pps)
        
        # Return summary dictionary of current UV activity
        return {
            "raw_pulse_count": raw_count,
            "pulses_per_sec": pulses_per_sec,
            "uv_score": uv_score
        }

    def cleanup(self):
        """Stops the mock thread or cleans up GPIO resources."""
        if self.mock_mode:
            self._mock_active = False  # Tell the mock loop to stop
            if hasattr(self, '_mock_thread'):
                self._mock_thread.join(timeout=1.0)  # Wait up to 1 second for thread to close
        else:
            if hasattr(self, 'GPIO'):
                self.GPIO.cleanup(self.pin)  # Release Raspberry Pi GPIO pin resources


def verify_fire_detections(detections: List[Dict[str, Any]], 
                           uv_status: Dict[str, Any], 
                           cv_conf_threshold: float = 0.50, 
                           uv_pulse_threshold: int = 3,
                           uv_boost_factor: float = 1.15,
                           uv_penalty_factor: float = 0.70,
                           suppress_unverified: bool = False) -> List[Dict[str, Any]]:
    """
    Fuses candidate fire predictions from the vision model with UV-C phototube sensor data
    to reduce false positives (e.g. hot rocks, sun glare, autumn foliage).
    
    Args:
        detections: List of detection dicts. Example:
                    {'label': 'fire', 'confidence': 0.65, 'bbox': None}
        uv_status: Output dict from UVSensorMonitor.get_uv_status()
        cv_conf_threshold: Minimum CV confidence needed to apply fusion rules.
        uv_pulse_threshold: Minimum raw pulses in the time window to verify a flame.
        uv_boost_factor: Multiplier to boost the CV confidence of UV-verified flames.
        uv_penalty_factor: Multiplier to penalize CV confidence when UV sensor sees 0 pulses.
        suppress_unverified: If True, completely filters out unverified candidates.
        
    Returns:
        List of updated detections with fused status metadata and adjusted confidences.
    """
    processed_detections = []  # Final list of checked detections
    
    for det in detections:  # Check each prediction from the camera model
        label = det.get('label', '').lower()  # Class name (e.g., 'fire')
        conf = det.get('confidence', 0.0)  # Camera model confidence (0.0 to 1.0)
        
        # Create a new dict to avoid mutating original inputs unintentionally
        fused_det = det.copy()
        
        # Add metadata for debugging and logging
        fused_det['raw_cv_confidence'] = conf
        fused_det['uv_pulse_count'] = uv_status['raw_pulse_count']
        fused_det['uv_score'] = uv_status['uv_score']
        
        # Only verify detections labeled as fire/flame that meet the minimum camera confidence
        if label in ['fire', 'flame'] and conf >= cv_conf_threshold:
            if uv_status['raw_pulse_count'] >= uv_pulse_threshold:
                # Both camera and UV sensor agree there is an active flame
                fused_det['fusion_status'] = "VERIFIED_FLAME"
                # Boost confidence, maxing out at 1.0
                fused_det['confidence'] = min(1.0, conf * uv_boost_factor)
            elif uv_status['raw_pulse_count'] == 0:
                # Camera sees fire, but UV sensor sees zero UV pulses (possible sun glare / false alarm)
                fused_det['fusion_status'] = "UNVERIFIED_CANDIDATE"
                # Penalize confidence because zero UV-C photons were detected
                fused_det['confidence'] = conf * uv_penalty_factor
                if suppress_unverified:
                    continue  # Filter out this unverified candidate
            else:
                # Camera sees fire and UV sensor has weak activity (1 to uv_pulse_threshold-1 pulses)
                fused_det['fusion_status'] = "PARTIAL_VERIFICATION"
                fused_det['confidence'] = min(1.0, conf * 1.05)
        else:
            # Non-fire class or CV confidence below threshold
            fused_det['fusion_status'] = "NOT_EVALUATED"
            
        processed_detections.append(fused_det)  # Add updated detection to results
        
    return processed_detections  # Return all kept detections

# ====================================================================
# Example usage / Integration snippet
# ====================================================================
if __name__ == "__main__":
    # 1. Initialize background monitor (automatically handles mock mode if GPIO not found)
    monitor = UVSensorMonitor(pin=18, mock_mode=True, window_duration_ms=500)
    
    print("Starting simulation... waiting for initial pulses.")
    time.sleep(1)  # Give the mock generator 1 second to produce some initial pulses
    
    try:
        for _ in range(5):  # Run 5 test cycles
            # 2. Get real-time sensor status
            status = monitor.get_uv_status()
            
            # 3. Dummy CV detections from your object detection model
            raw_detections = [
                {"label": "fire", "confidence": 0.85, "bbox": [10, 10, 100, 100]}, # Strong CV
                {"label": "fire", "confidence": 0.55, "bbox": [50, 50, 80, 80]},   # Weak CV
                {"label": "person", "confidence": 0.90, "bbox": [0, 0, 20, 50]}    # Ignored class
            ]
            
            # 4. Fuse the CV inferences with the hardware UV data
            fused = verify_fire_detections(
                detections=raw_detections,
                uv_status=status,
                cv_conf_threshold=0.50,
                uv_pulse_threshold=3,
                suppress_unverified=False
            )
            
            # Print current UV sensor readings and fused detection results
            print(f"\nSensor Status: {status}")
            print("Detections:")
            for d in fused:
                print(f"  {d['label']} (conf: {d['confidence']:.2f}) -> {d['fusion_status']}")
                
            time.sleep(0.5)  # Wait 0.5 seconds before next test cycle
            
    except KeyboardInterrupt:
        pass  # Allow clean exit on Ctrl+C
    finally:
        monitor.cleanup()  # Always stop the background thread or release GPIO pins
