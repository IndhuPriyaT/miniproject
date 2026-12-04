import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Load two boots from Board 1 and one boot from Board 2
img1_b1 = np.array(Image.open("dataset/board_1/puf_1.png"))
img2_b1 = np.array(Image.open("dataset/board_1/puf_2.png"))
img1_b2 = np.array(Image.open("dataset/board_2/puf_1.png"))

# Calculate exact % pixel similarity
intra_match = np.mean(img1_b1 == img2_b1) * 100  # Same board (Intra-chip)
inter_match = np.mean(img1_b1 == img1_b2) * 100  # Different board (Inter-chip)

print(f"Intra-Chip Match (Board 1 Boot 1 vs Boot 2): {intra_match:.2f}%")
print(f"Inter-Chip Match (Board 1 vs Board 2):        {inter_match:.2f}%")

# Plot side-by-side comparison
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(img1_b1, cmap="gray", interpolation="nearest")
axes[0].set_title("Board 1 - Boot #1")
axes[0].axis("off")

axes[1].imshow(img2_b1, cmap="gray", interpolation="nearest")
axes[1].set_title(f"Board 1 - Boot #2\n({intra_match:.2f}% match with Boot #1)")
axes[1].axis("off")

axes[2].imshow(img1_b2, cmap="gray", interpolation="nearest")
axes[2].set_title(f"Board 2 - Boot #1\n({inter_match:.2f}% match with Board 1)")
axes[2].axis("off")

plt.tight_layout()
plt.savefig("puf_comparison.png", dpi=300)
plt.show()