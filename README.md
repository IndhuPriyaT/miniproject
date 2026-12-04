# Continuous Device Re-Authentication Using Server-Trained CNNs on SRAM PUF Images

A hardware-level IoT cybersecurity prototype that continuously verifies the physical identity of an embedded microcontroller (**Arduino Uno / ATmega328P**) using **Static RAM Physically Unclonable Functions (SRAM PUF)** and a **server-trained Convolutional Neural Network (CNN)**.

---

## 1. Abstract & Motivation
Resource-constrained embedded devices often lack dedicated hardware secure elements (TPMs) to safely store cryptographic keys. Storing secret keys in non-volatile flash memory exposes them to physical extraction and cloning attacks.

This project eliminates static key storage by turning the microcontroller's own SRAM into an unclonable hardware fingerprint:
1. **Silicon Fingerprinting:** When an SRAM array powers up without prior initialization, microscopic manufacturing variations in CMOS transistors cause each bit cell to settle into a repeatable `0` or `1` state.
2. **2D Image Mapping:** 512 bytes (4,096 bits) of uninitialized SRAM are extracted prior to C runtime memory wiping and mapped into a `64 × 64` binary grayscale image.
3. **Noise-Tolerant CNN Classification:** Physical SRAM exhibits ~5–10% bit-flip noise across temperature and voltage variations. Instead of heavy on-device Error Correction Codes (ECC), a lightweight CNN trained on the server learns to recognize each chip's spatial PUF signature directly from noisy `32 × 32` sub-patches.
4. **Continuous Session Verification:** During active operation, the server periodically challenges the device with a fresh random XOR nonce and evaluates random spatial crops of the SRAM PUF image, immediately terminating the session if an unauthorized or swapped device is detected.

---

## 2. System Architecture

```text
+-----------------------------------+                       +--------------------------------------+
|   EMBEDDED DEVICE (Arduino Uno)   |                       |       VERIFICATION SERVER (PC)       |
|                                   |                       |                                      |
|  1. Power-On Reset                |                       |  1. Generate random Nonce (1–254)    |
|  2. .init3 hook reads 512B raw    | <--- "CHAL:<nonce>" --|  2. Unmask & reshape to 64x64 image  |
|     SRAM (0x0500–0x06FF) before   |                       |  3. Extract random 32x32 sub-patch   |
|     .bss/.data zero-initialization| --- "RESP:<hex>" ---->|  4. CNN Inference (sram_puf_cnn.keras)|
|  3. XOR-masks bytes with Nonce    |                       |  5. Authenticate or Terminate Session|
+-----------------------------------+                       +--------------------------------------+
```

---

## 3. Repository Structure (`sram_puf_images/`)

```text
sram_puf_images/
├── dataset/
│   ├── board_1/                  # 15 raw 64x64 SRAM PUF captures from Legitimate Arduino Uno
│   │   ├── puf_1.png
│   │   └── ... (up to puf_15.png)
│   └── board_2/                  # 15 raw 64x64 SRAM PUF captures from Impostor Arduino Uno
│       ├── puf_1.png
│       └── ... (up to puf_15.png)
├── 1_collect_data.py.py          # Serial data collection & 64x64 PUF image reconstruction
├── 2_train_cnn.py.py             # Spatial crop + bit-flip noise augmentation & CNN training
├── 3_continuous_auth.py.py       # Live continuous re-authentication & tamper detection loop
├── visualize_puf.py              # Side-by-side PUF visualization & Hamming similarity calculator
├── sram_puf_cnn.keras            # Trained TensorFlow/Keras CNN model
├── puf_comparison.png            # High-res comparison figure (Intra-chip vs. Inter-chip)
└── README.md                     # Project documentation
```

---

## 4. Hardware & Software Requirements

### Hardware
* **2 × Arduino Uno R3 (ATmega328P)** — 2 KB SRAM (`0x0100` to `0x08FF`), 16 MHz clock (`board_1` as enrolled legitimate device, `board_2` as unauthorized impostor device).
* **USB Type-B Data Cable** for UART Serial communication (`115200 baud`).

### Software
* **Arduino IDE** (v2.x)
* **Python 3.10+** with the following packages:
  ```bash
  pip install pyserial numpy tensorflow pillow scikit-learn matplotlib
  ```

---

## 5. Implementation Details

### A. Early-Boot SRAM Extraction (Arduino C/C++)
Standard `avr-libc` startup routines clear `.bss` and initialize `.data` before `setup()` executes, erasing raw SRAM startup states. To preserve the physical fingerprint:
* A 512-byte array `puf_buffer[512]` is placed in the `.noinit` memory section so the compiler does not overwrite it on reset.
* A `naked` function `capture_sram_puf()` is placed in the **`.init3` linker section**, executing immediately upon hardware reset to copy raw bytes from SRAM address `0x0500`–`0x06FF` into `puf_buffer`.
* Upon receiving `CHAL:<nonce>` over UART, the firmware XOR-masks each PUF byte with the 8-bit nonce and transmits the 1,024-character hex payload (`RESP:<hex>`).

### B. Server CNN Architecture & Augmentation (`2_train_cnn.py.py`)
* **Dataset:** 30 physical captures total (15 from `board_1`, 15 from `board_2`).
* **Augmentation (40× per image = 1,200 training patches):**
  * Random `32 × 32` spatial cropping (simulating partial memory-region queries).
  * Synthetic `4%` random bit-flip injection (simulating thermal/voltage drift).
* **Network Layers:**
  * `Input(32, 32, 1)`
  * `Conv2D(16, 3×3, ReLU)` → `MaxPooling2D(2×2)`
  * `Conv2D(32, 3×3, ReLU)` → `MaxPooling2D(2×2)`
  * `Flatten()` → `Dense(64, ReLU)` → `Dropout(0.3)` → `Dense(2, Softmax)`

---

## 6. Step-by-Step Execution Guide

### Step 1: Flash Firmware to Both Arduino Boards
1. Open the Arduino `.init3` firmware sketch in **Arduino IDE**.
2. Select **Board:** `Arduino Uno` and the corresponding **COM Port**.
3. Upload the firmware to both `board_1` and `board_2`. *(Close Arduino Serial Monitor before running Python scripts).*

### Step 2: Collect Physical SRAM PUF Dataset
1. Set `DEVICE_ID = "board_1"` and the active `PORT` in `1_collect_data.py.py`.
2. Run:
   ```bash
   python 1_collect_data.py.py
   ```
3. **Important:** Unplug the Arduino USB cable for **10 seconds** between captures to allow internal decoupling capacitors to discharge completely so a fresh physical power-up state is recorded. Repeat 15 times.
4. Repeat the 15-sample capture for `DEVICE_ID = "board_2"`.

### Step 3: Train the CNN Model
```bash
python 2_train_cnn.py.py
```
Trains for 15 epochs and exports `sram_puf_cnn.keras`.

### Step 4: Visualize Fingerprints & Compute Similarity Metrics
```bash
python visualize_puf.py
```
Generates `puf_comparison.png` comparing two separate power-ups of `board_1` against `board_2`.

### Step 5: Run Live Continuous Re-Authentication
```bash
python 3_continuous_auth.py.py
```
* Automatically detects the connected Arduino COM port.
* Challenges the board every **3 seconds** with a fresh random nonce and evaluates a random `32 × 32` patch against `EXPECTED_DEVICE = "board_1"` (`CONFIDENCE_THRESHOLD = 0.90`).

---

## 7. Experimental Results

| Metric | Measured Result | Interpretation |
| :--- | :---: | :--- |
| **Intra-Chip Pixel Match** (`board_1` Boot #1 vs Boot #2) | **90.43%** | High repeatability across power cycles (~9.57% natural bit-flip noise) |
| **Inter-Chip Pixel Match** (`board_1` vs `board_2`) | **39.14%** | Strong uniqueness; distinct silicon bias across physical chips |
| **CNN Validation Accuracy** (15 Epochs) | **100.00%** | Model reliably generalizes across noisy `32 × 32` spatial patches |
| **Legitimate Device Auth (`board_1` on `COM4`)** | **100.00% Confidence** | Continuous session maintained across changing nonces and patches |
| **Impostor Swap Detection (`board_2` on `COM5`)** | **Rejected on Cycle 1** | Immediate session termination upon hardware substitution |

---

## 8. Security Properties & Limitations
* **Keyless Security:** No cryptographic keys or templates are stored on the Arduino; the identity is derived dynamically from physical transistor mismatches.
* **Replay Resistance:** Every challenge includes a fresh random nonce combined with randomized `32 × 32` spatial patch selection.
* **Hardware Limitation & Future Scope:** Because the ATmega328P features a single contiguous 2 KB SRAM block without independent bank power-gating, raw PUF entropy is generated at boot and queried via sub-patches during runtime. Future work can port this pipeline to dual-bank or power-gated SRAM microcontrollers (e.g., **STM32** or **ESP32**) to perform true mid-session SRAM power-cycling without rebooting.