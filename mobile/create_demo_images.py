import subprocess
import sys

# We use PIL to create demo plant leaf images programmatically
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import numpy as np
import os

OUT_DIR = "/home/logiclocus/HarshalPrivate/Projects/collegeProjects/FrontendOfCropguardModularOne/assets/images"
MASK_DIR = "/home/logiclocus/HarshalPrivate/Projects/collegeProjects/FrontendOfCropguardModularOne/assets/masks"
HEAT_DIR = "/home/logiclocus/HarshalPrivate/Projects/collegeProjects/FrontendOfCropguardModularOne/assets/heatmaps"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MASK_DIR, exist_ok=True)
os.makedirs(HEAT_DIR, exist_ok=True)

def generate_leaf(base_color=(75, 140, 50), shape="oval"):
    """Generate a base leaf image."""
    img = Image.new("RGB", (400, 400), (245, 245, 240))
    draw = ImageDraw.Draw(img)
    cx, cy = 200, 200
    # Leaf shape
    if shape == "oval":
        draw.ellipse([cx-120, cy-60, cx+120, cy+60], fill=base_color, outline=(40, 90, 30), width=3)
    elif shape == "elongated":
        draw.ellipse([cx-80, cy-100, cx+80, cy+100], fill=base_color, outline=(40, 90, 30), width=3)
    # Midrib
    draw.line([(cx, cy-60), (cx, cy+60)], fill=(50, 100, 40), width=4)
    # Side veins
    for i in range(-3, 4):
        y = cy + i * 15
        draw.line([(cx-40, y), (cx-15, y)], fill=(50, 100, 40), width=2)
        draw.line([(cx+40, y), (cx+15, y)], fill=(50, 100, 40), width=2)
    return img

def add_spots(img, spots, color, radius_range=(15, 30)):
    """Add disease spots to the leaf."""
    draw = ImageDraw.Draw(img)
    cx, cy = 200, 200
    for _ in range(spots):
        angle = np.random.uniform(0, 2*np.pi)
        r = np.random.uniform(30, 80)
        sx = cx + r * np.cos(angle)
        sy = cy + r * np.sin(angle)
        rad = np.random.randint(radius_range[0], radius_range[1])
        # Halo around spot
        draw.ellipse([sx-rad-5, sy-rad-5, sx+rad+5, sy+rad+5], fill=color[:3] + (60,), outline=color, width=2)
        draw.ellipse([sx-rad, sy-rad, sx+rad, sy+rad], fill=color, outline=color, width=1)
    return img

def add_coordinates(img):
    """Add a coordinate overlay for segmentation mask."""
    draw = ImageDraw.Draw(img)
    # Draw bounding boxes for detected regions
    boxes = [
        (120, 100, 240, 170),  # region 1
        (220, 150, 320, 230),  # region 2
    ]
    for box in boxes:
        draw.rectangle(box, outline=(255, 0, 0), width=3)
        draw.text((box[0]+4, box[1]-18), f"Region", fill=(255, 0, 0))
    return img

# ---- LATE BLIGHT ----
# Symptoms: dark lesions with concentric rings, white sporulation on undersides
late_green = (60, 130, 45)
img = generate_leaf(late_green)
img = add_spots(img, 5, (80, 30, 30), radius_range=(18, 35))
# Add concentric rings (target-like) for some spots
draw = ImageDraw.Draw(img)
for _ in range(3):
    draw.ellipse([150, 110, 220, 180], outline=(120, 20, 20), width=2)
    draw.ellipse([155, 115, 215, 175], outline=(160, 50, 50), width=1)
img.save(f"{OUT_DIR}/demo_late_blight.jpg", quality=88)
print(f"Created: demo_late_blight.jpg")

# ---- EARLY BLIGHT ----
# Symptoms: target-like concentric rings, smaller spots
early_green = (70, 135, 50)
img = generate_leaf(early_green, shape="oval")
img = add_spots(img, 7, (90, 50, 10), radius_range=(12, 25))
# Concentric rings
draw = ImageDraw.Draw(img)
for _ in range(2):
    draw.ellipse([170, 130, 230, 190], outline=(100, 40, 0), width=2)
    draw.ellipse([175, 135, 225, 185], outline=(140, 60, 10), width=1)
img.save(f"{OUT_DIR}/demo_early_blight.jpg", quality=88)
print(f"Created: demo_early_blight.jpg")

# ---- HEALTHY ----
healthy_green = (75, 145, 50)
img = generate_leaf(healthy_green)
# Add slight natural variation
draw = ImageDraw.Draw(img)
for _ in range(10):
    x, y = np.random.randint(100, 300), np.random.randint(80, 320)
    draw.ellipse([x, y, x+3, y+3], fill=(85, 155, 55))
img.save(f"{OUT_DIR}/demo_healthy.jpg", quality=88)
print(f"Created: demo_healthy.jpg")

# ---- BACTERIAL SPOT ----
# Symptoms: small, water-soaked lesions, angular/correct margins
bact_green = (68, 132, 48)
img = generate_leaf(bact_green, shape="elongated")
img = add_spots(img, 10, (40, 80, 50), radius_range=(8, 18))
# Angular lesions
draw = ImageDraw.Draw(img)
for _ in range(4):
    x, y = np.random.randint(140, 260), np.random.randint(120, 280)
    draw.polygon([(x, y), (x+15, y-5), (x+10, y+10), (x-5, y+5)], fill=(50, 100, 55), outline=(30, 70, 40))
img.save(f"{OUT_DIR}/demo_bacterial_spot.jpg", quality=88)
print(f"Created: demo_bacterial_spot.jpg")

print("\nAll demo images created successfully!")
