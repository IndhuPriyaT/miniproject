import serial
import serial.tools.list_ports
import time
import numpy as np
import tensorflow as tf
import random

BAUD = 115200
CLASSES = ["board_1", "board_2"]
EXPECTED_DEVICE = "board_1"
CONFIDENCE_THRESHOLD = 0.90

def find_arduino_port():
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        if "Arduino" in p.description or "CH340" in p.description or "USB Serial" in p.description or "COM" in p.device:
            return p.device
    return None

port = find_arduino_port()
if not port:
    print("Error: No Arduino detected! Plug in an Arduino Uno and run again.")
    exit()

print(f"Auto-detected Arduino on {port}")
print("Loading trained CNN model...")
model = tf.keras.models.load_model("sram_puf_cnn.keras")

ser = serial.Serial(port, BAUD, timeout=2)
time.sleep(2)  # Wait for Arduino reset

print(f"\n--- Starting Continuous Re-Authentication for [{EXPECTED_DEVICE}] ---\n")

try:
    cycle = 1
    while True:
        nonce = random.randint(1, 254)
        ser.write(f"CHAL:{nonce}\n".encode())
        line = ser.readline().decode().strip()

        if line.startswith("RESP:"):
            raw_bytes = bytes.fromhex(line.split(":")[1])
            unmasked = np.frombuffer(raw_bytes, dtype=np.uint8) ^ nonce
            full_img = np.unpackbits(unmasked).reshape((64, 64)).astype(np.float32)

            # Extract random 32x32 sub-region for this authentication cycle
            top = random.randint(0, 32)
            left = random.randint(0, 32)
            patch = full_img[top:top+32, left:left+32].reshape((1, 32, 32, 1))

            preds = model.predict(patch, verbose=0)[0]
            pred_idx = np.argmax(preds)
            confidence = preds[pred_idx]
            detected_device = CLASSES[pred_idx]

            if detected_device == EXPECTED_DEVICE and confidence >= CONFIDENCE_THRESHOLD:
                print(f"[Cycle {cycle:02d}] AUTHENTICATED | Device: {detected_device} | Confidence: {confidence*100:.2f}% | Nonce: {nonce:3d} | Patch: ({top:2d},{left:2d})")
            else:
                print(f"\n[Cycle {cycle:02d}] ALERT! AUTH FAILED | Detected: {detected_device} ({confidence*100:.2f}%) -> SESSION TERMINATED!")
                break
        else:
            print(f"[Cycle {cycle:02d}] Warning: No valid response from device.")

        cycle += 1
        time.sleep(3)

except serial.SerialException:
    print("\n[DISCONNECTED] Physical hardware unplugged! Session halted.")
except KeyboardInterrupt:
    print("\nStopped by user.")
finally:
    if ser.is_open:
        ser.close()