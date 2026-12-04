import serial
import serial.tools.list_ports
import time
import numpy as np
import tensorflow as tf
import random
import matplotlib.pyplot as plt
import matplotlib.patches as patches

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
model = tf.keras.models.load_model("sram_puf_cnn.keras")

ser = serial.Serial(port, BAUD, timeout=2)
time.sleep(2)

# Setup Live Matplotlib Dashboard
plt.ion()
fig, (ax_img, ax_plot) = plt.subplots(1, 2, figsize=(11, 5))
fig.canvas.manager.set_window_title("SRAM PUF Continuous Re-Authentication Monitor")

cycles_hist = []
conf_hist = []

try:
    cycle = 1
    while plt.fignum_exists(fig.number):
        nonce = random.randint(1, 254)
        ser.write(f"CHAL:{nonce}\n".encode())
        line = ser.readline().decode().strip()

        if line.startswith("RESP:"):
            raw_bytes = bytes.fromhex(line.split(":")[1])
            unmasked = np.frombuffer(raw_bytes, dtype=np.uint8) ^ nonce
            full_img = np.unpackbits(unmasked).reshape((64, 64)).astype(np.float32)

            # Random 32x32 spatial patch
            top = random.randint(0, 32)
            left = random.randint(0, 32)
            patch = full_img[top:top+32, left:left+32].reshape((1, 32, 32, 1))

            preds = model.predict(patch, verbose=0)[0]
            pred_idx = np.argmax(preds)
            confidence = preds[pred_idx] * 100
            detected_device = CLASSES[pred_idx]

            is_valid = (detected_device == EXPECTED_DEVICE) and (preds[pred_idx] >= CONFIDENCE_THRESHOLD)
            status_color = "green" if is_valid else "red"
            status_text = f"AUTHENTICATED ({detected_device})" if is_valid else f"ALERT! IMPOSTOR ({detected_device})"

            # Update Terminal
            print(f"[Cycle {cycle:02d}] {status_text} | Conf: {confidence:.2f}% | Nonce: {nonce}")

            # 1. Update Left Panel: Live 64x64 SRAM PUF + Highlighted 32x32 Patch
            ax_img.clear()
            ax_img.imshow(full_img, cmap="gray", interpolation="nearest")
            rect = patches.Rectangle((left - 0.5, top - 0.5), 32, 32, linewidth=2.5, edgecolor=status_color, facecolor="none")
            ax_img.add_patch(rect)
            ax_img.set_title(f"Live SRAM PUF (Port: {port})\nActive 32x32 Patch at ({top},{left}) | Nonce: {nonce}", fontsize=10)
            ax_img.axis("off")

            # 2. Update Right Panel: Live Confidence History & Status Banner
            cycles_hist.append(cycle)
            conf_hist.append(confidence if is_valid else 0.0)

            ax_plot.clear()
            ax_plot.plot(cycles_hist, conf_hist, marker="o", color=status_color, linewidth=2)
            ax_plot.axhline(CONFIDENCE_THRESHOLD * 100, color="orange", linestyle="--", label="90% Auth Threshold")
            ax_plot.set_ylim(-5, 108)
            ax_plot.set_xlabel("Authentication Cycle")
            ax_plot.set_ylabel("Legitimate Device Confidence (%)")
            ax_plot.set_title(f"STATUS: {status_text}", color=status_color, fontweight="bold", fontsize=12)
            ax_plot.grid(True, linestyle=":", alpha=0.6)
            ax_plot.legend(loc="lower left")

            plt.tight_layout()
            plt.pause(0.1)

            if not is_valid:
                print("\nSESSION TERMINATED DUE TO HARDWARE MISMATCH!")
                plt.ioff()
                plt.show()  # Keep red alert screen open for demo!
                break

        cycle += 1
        plt.pause(2.9)  # Wait ~3 seconds before next challenge

except serial.SerialException:
    print("\n[DISCONNECTED] Physical hardware unplugged!")
except KeyboardInterrupt:
    print("\nStopped by user.")
finally:
    if ser.is_open:
        ser.close()