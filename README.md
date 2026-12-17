# Multi-Modal Drone Wildfire Detection System (RGB + Radiometric Thermal + UV-C Sensor Fusion)

A low-power, multi-modal computer vision and hardware sensor-fusion pipeline designed for early wildfire detection on autonomous unmanned aerial vehicles (UAVs).

---

## 1. Engineering Goal & Motivation

Conventional RGB-only wildfire classification models suffer from two major failure modes in aerial drone deployment:
1. **High False Positive Rates (FPR)** triggered by atmospheric sun glare, lens flare, sunset hues, red/orange autumn canopy, and morning fog.
2. **Missed Sub-Canopy / Smoke-Obscured Hotspots (False Negatives)** when dense smoke or darkness hides visible orange flames while high-temperature combustion is occurring below.

To solve both problems within the compute budget of an edge computer (e.g., Raspberry Pi / Jetson), this project implements a **two-stage multi-modal architecture**:
* **Stage 1 — Early-Fusion 4-Channel CNN (`EarlyFusionYOLOv7Tiny`):** Adapts the COCO-pretrained YOLOv7-tiny ELAN-tiny backbone + SPPCSPC-tiny spatial pyramid pooling neck (~3.12M parameters) to accept 4 spatially aligned channels `[Red, Green, Blue, Thermal_Celsius]` at `640×512` resolution, feeding Global Avg + Max pooling into a binary fire classification head.
* **Stage 2 — Hardware UV-C Phototube Verification (`UVSensorMonitor`):** Integrates digital pulse streams from a solar-blind UV-C phototube (Hamamatsu UVtron R2868, sensitive to $185\text{–}260\text{ nm}$ hydrocarbon flame emission) over a sliding time window (`500 ms`) to verify or penalize candidate visual detections.

---

## 2. Project Structure

```text
CV Model Wild Fire/
├── src/
│   ├── model.py           # 4-Channel EarlyFusionYOLOv7Tiny architecture (ELAN-tiny + SPPCSPC-tiny)
│   ├── dataset.py         # Unified multi-modal loader, letterboxing, glare/fog augmentations & modality dropout
│   ├── train.py           # Training pipeline with class-balanced Focal Loss & chronological sequence splitting
│   ├── test_image.py      # Interactive & CLI inference script supporting URLs, local RGB, and Thermal .TIFFs
│   ├── evaluate.py        # GCRSEF evaluation suite: held-out test metrics, modality ablation & FPS benchmark
│   └── uv_validation.py   # Thread-safe GPIO / Mock UV-C phototube pulse monitor and decision fusion
├── weights/
│   └── best_model.pt      # Trained model checkpoint
├── FLAME 3 CV Dataset (Sycan Marsh)/
├── the_wildfire_dataset_2n_version/
└── requirements.txt
```

---

## 3. Datasets & Preprocessing

1. **FLAME 3 CV Dataset (Sycan Marsh):**
   * **622 Fire** and **116 No-Fire** spatially aligned drone image pairs (`RGB/Corrected FOV/*.JPG` paired with radiometric 32-bit float `Thermal/Celsius TIFF/*.TIFF`).
   * Split **chronologically by contiguous flight sequence** (first 80% train, final 20% validation) to prevent temporal video-frame leakage.
   * Radiometric thermal arrays (in $^\circ\text{C}$) are clipped to $[0^\circ\text{C}, 500^\circ\text{C}]$ and normalized to $[0.0, 1.0]$.
2. **The Wildfire Dataset (v2):**
   * Large-scale RGB-only dataset (`1,887` train, `402` validation, `410` held-out test images) covering diverse forest, smoke, glare, and non-fire backgrounds.
3. **Symmetric Modality Dropout & Atmospheric Augmentations:**
   * **Photometric Augmentations (RGB-only, applied pre-letterbox):** `RandomSunFlare`, `RandomFog`, `ColorJitter`, and `RandomBrightnessContrast`.
   * **Thermal Dropout (25%):** Randomly zeroes the thermal channel during FLAME 3 training so the network retains high accuracy when deployed with RGB-only feeds.
   * **RGB Occlusion Dropout (20%):** Heavily dims RGB during FLAME 3 training so `stem0`'s 4th channel weights learn to detect high-temperature thermal hotspots even when visible flames are obscured.

---

## 4. Usage Instructions

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run Full GCRSEF Evaluation & Ablation Suite
Evaluates `weights/best_model.pt` on the held-out test set (`N=410`), runs the FLAME 3 modality ablation study, and benchmarks single-frame latency (ms/frame and FPS):
```bash
python src/evaluate.py
```

### Test on Any Image (Local File, FLAME 3 Pair, or Web URL)
```bash
# Test on a FLAME 3 image (automatically pairs with its matching Thermal Celsius .TIFF)
python src/test_image.py "FLAME 3 CV Dataset (Sycan Marsh)/Fire/RGB/Corrected FOV/00550.JPG"

# Test with an explicit Thermal .TIFF file
python src/test_image.py "FLAME 3 CV Dataset (Sycan Marsh)/Fire/RGB/Corrected FOV/00550.JPG" --thermal "FLAME 3 CV Dataset (Sycan Marsh)/Fire/Thermal/Celsius TIFF/00550.TIFF"

# Interactive mode
python src/test_image.py
```

### Train the Model
```bash
python src/train.py
```

