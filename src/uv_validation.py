import time
import threading
from collections import deque
from typing import List, Dict, Any
import random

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
        self.pin = pin
        self.mock_mode = mock_mode
        self.window_duration_sec = window_duration_ms / 1000.0
        self.saturation_pps = saturation_pulses_per_sec
        
        self.pulse_timestamps = deque()
        self.lock = threading.Lock()
        
        if not self.mock_mode:
            try:
                import RPi.GPIO as GPIO
                self.GPIO = GPIO
                self.GPIO.setmode(self.GPIO.BCM)
                self.GPIO.setup(self.pin, self.GPIO.IN, pull_up_down=self.GPIO.PUD_DOWN)
                self.GPIO.add_event_detect(self.pin, self.GPIO.RISING, callback=self._edge_callback)
            except ImportError:
                print("Warning: RPi.GPIO not found. Falling back to mock mode.")
                self.mock_mode = True
                
        if self.mock_mode:
            self._mock_thread = threading.Thread(target=self._mock_pulse_generator, daemon=True)
            self._mock_active = True
            self._mock_thread.start()

    def _edge_callback(self, channel):
        self.add_pulse()

    def add_pulse(self):
        """Manually add a pulse, called by edge interrupt or mock generator."""
        now = time.time()
        with self.lock:
            self.pulse_timestamps.append(now)
            
    def _mock_pulse_generator(self):
        """Simulates digital pulses for development without hardware."""
        while self._mock_active:
            # Simulate periods of activity (flame) and inactivity
            if random.random() > 0.7:  # 30% chance to simulate a flame state
                # Generate a burst of pulses
                burst_time = random.uniform(0.5, 2.0)
                end_time = time.time() + burst_time
                while time.time() < end_time and self._mock_active:
                    self.add_pulse()
                    # 10 to 30 pulses per second
                    time.sleep(random.uniform(0.03, 0.1))
            else:
                time.sleep(0.5)

    def _clean_old_pulses(self, now: float):
        """Removes pulses that fall outside the sliding window."""
        cutoff = now - self.window_duration_sec
        while self.pulse_timestamps and self.pulse_timestamps[0] < cutoff:
            self.pulse_timestamps.popleft()

    def get_uv_status(self) -> Dict[str, Any]:
        """
        Returns the raw pulse count and a normalized confidence metric (uv_score)
        within the current sliding window.
        """
        now = time.time()
        with self.lock:
            self._clean_old_pulses(now)
            raw_count = len(self.pulse_timestamps)
            
        pulses_per_sec = raw_count / self.window_duration_sec
        # Normalize score between 0.0 and 1.0 based on saturation threshold
        uv_score = min(1.0, pulses_per_sec / self.saturation_pps)
        
        return {
            "raw_pulse_count": raw_count,
            "pulses_per_sec": pulses_per_sec,
            "uv_score": uv_score
        }

    def cleanup(self):
        """Stops the mock thread or cleans up GPIO resources."""
        if self.mock_mode:
            self._mock_active = False
            if hasattr(self, '_mock_thread'):
                self._mock_thread.join(timeout=1.0)
        else:
            if hasattr(self, 'GPIO'):
                self.GPIO.cleanup(self.pin)


def verify_fire_detections(detections: List[Dict[str, Any]], 
                           uv_status: Dict[str, Any], 
                           cv_conf_threshold: float = 0.50, 
                           uv_pulse_threshold: int = 3,
                           uv_boost_factor: float = 1.15,
                           suppress_unverified: bool = False) -> List[Dict[str, Any]]:
    """
    Fuses candidate bounding boxes from the vision model with UV sensor data to 
    reduce false positives (e.g. hot rocks, sun glare).
    
    Args:
        detections: List of detection dicts. Example:
                    {'label': 'fire', 'confidence': 0.65, 'bbox': [x1, y1, x2, y2]}
        uv_status: Output dict from UVSensorMonitor.get_uv_status()
        cv_conf_threshold: Minimum CV confidence needed to apply fusion rules.
        uv_pulse_threshold: Minimum raw pulses in the time window to verify a flame.
        uv_boost_factor: Multiplier to boost the CV confidence of verified flames.
        suppress_unverified: If True, completely filters out unverified candidates.
        
    Returns:
        List of updated detections with fused status metadata and adjusted confidences.
    """
    processed_detections = []
    
    for det in detections:
        label = det.get('label', '').lower()
        conf = det.get('confidence', 0.0)
        
        # Create a new dict to avoid mutating original inputs unintentionally
        fused_det = det.copy()
        
        # Add metadata for debugging and logging
        fused_det['uv_pulse_count'] = uv_status['raw_pulse_count']
        fused_det['uv_score'] = uv_status['uv_score']
        
        if label in ['fire', 'flame'] and conf >= cv_conf_threshold:
            if uv_status['raw_pulse_count'] >= uv_pulse_threshold:
                fused_det['fusion_status'] = "VERIFIED_FLAME"
                # Boost confidence, maxing out at 1.0
                fused_det['confidence'] = min(1.0, conf * uv_boost_factor)
            elif uv_status['raw_pulse_count'] == 0:
                fused_det['fusion_status'] = "UNVERIFIED_CANDIDATE"
                # Optional penalization could be applied here
                if suppress_unverified:
                    continue  # Filter out this false positive
            else:
                fused_det['fusion_status'] = "PARTIAL_VERIFICATION"
        else:
            fused_det['fusion_status'] = "NOT_EVALUATED"
            
        processed_detections.append(fused_det)
        
    return processed_detections

# ====================================================================
# Example usage / Integration snippet
# ====================================================================
if __name__ == "__main__":
    # 1. Initialize background monitor (automatically handles mock mode if GPIO not found)
    monitor = UVSensorMonitor(pin=18, mock_mode=True, window_duration_ms=500)
    
    print("Starting simulation... waiting for initial pulses.")
    time.sleep(1)
    
    try:
        for _ in range(5):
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
            
            print(f"\\nSensor Status: {status}")
            print("Detections:")
            for d in fused:
                print(f"  {d['label']} (conf: {d['confidence']:.2f}) -> {d['fusion_status']}")
                
            time.sleep(0.5)
            
    except KeyboardInterrupt:
        pass
    finally:
        monitor.cleanup()
