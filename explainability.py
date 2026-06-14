import numpy as np
import cv2
from PIL import Image

def generate_demo_heatmap(image: Image.Image):
    """
    Lightweight Grad-CAM-style visual explanation.
    For actual Grad-CAM, connect this to the final convolutional layer of your trained model.
    """
    img = np.array(image.convert("RGB").resize((224, 224)))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    blur = cv2.GaussianBlur(gray, (31, 31), 0)
    heat = cv2.normalize(blur, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(img, 0.55, cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB), 0.45, 0)
    return Image.fromarray(overlay), heat

def estimate_tumor_burden(heatmap):
    threshold = np.percentile(heatmap, 80)
    burden = (heatmap > threshold).sum() / heatmap.size * 100
    return round(float(burden), 2)

def severity_from_burden(burden):
    if burden < 10:
        return "Mild"
    if burden < 25:
        return "Moderate"
    return "Severe"

def quadrant_density_grid(heatmap, grid_size=4):
    h, w = heatmap.shape
    cell_h, cell_w = h // grid_size, w // grid_size
    grid = []
    for i in range(grid_size):
        row = []
        for j in range(grid_size):
            cell = heatmap[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
            row.append(round(float(cell.mean()), 2))
        grid.append(row)
    return grid

def dominant_region(grid):
    arr = np.array(grid)
    idx = np.unravel_index(np.argmax(arr), arr.shape)
    vertical = "Top" if idx[0] < 2 else "Bottom"
    horizontal = "Left" if idx[1] < 2 else "Right"
    return f"{vertical}-{horizontal}"
