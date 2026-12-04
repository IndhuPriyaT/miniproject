import serial
import time
import numpy as np
from PIL import Image
import os
import random

PORT = "COM5"        # Change to '/dev/ttyACM0' on Linux/Mac
BAUD = 115200
DEVICE_ID = "board_2"  # Change to "board_2" when collecting impostor boards!
SAVE_DIR = f"dataset/{DEVICE_ID}"

os.makedirs(SAVE_DIR, exist_ok=True)

def capture_puf_image(sample_idx):
    ser = serial.Serial(PORT, BAUD, timeout=2)
    time.sleep(2)  # Wait for Arduino auto-reset on serial open
    
    nonce = random.randint(1, 254)
    ser.write(f"CHAL:{nonce}\n".encode())
    
    line = ser.readline().decode().strip()
    ser.close()
    
    if not line.startswith("RESP:"):
        print("Error: Invalid response:", line)
        return
    
    hex_data = line.split(":")[1]
    raw_bytes = bytes.fromhex(hex_data)
    
    # Unmask nonce and convert 512 bytes -> 4096 bits -> 64x64 binary image
    unmasked = np.frombuffer(raw_bytes, dtype=np.uint8) ^ nonce
    bits = np.unpackbits(unmasked)  # Shape: (4096,)
    img_array = (bits.reshape((64, 64)) * 255).astype(np.uint8)
    
    img = Image.fromarray(img_array, mode='L')
    filename = f"{SAVE_DIR}/puf_{sample_idx}.png"
    img.save(filename)
    print(f"Saved {filename}")

if __name__ == "__main__":
    sample_num = len(os.listdir(SAVE_DIR)) + 1
    print(f"Collecting sample #{sample_num} for {DEVICE_ID}...")
    capture_puf_image(sample_num)
