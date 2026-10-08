from PIL import Image, ImageDraw
import numpy as np
import os

MASK_DIR = "/home/logiclocus/HarshalPrivate/Projects/collegeProjects/FrontendOfCropguardModularOne/assets/masks"
HEAT_DIR = "/home/logiclocus/HarshalPrivate/Projects/collegeProjects/FrontendOfCropguardModularOne/assets/heatmaps"
os.makedirs(MASK_DIR, exist_ok=True)
os.makedirs(HEAT_DIR, exist_ok=True)

def make_mask(name, regions, size=(400, 400)):
    """Create a binary segmentation mask where lesions are white (255) and background is black (0)."""
    mask = Image.new("L", size, 0)  # 'L' = grayscale
    draw = ImageDraw.Draw(mask)
    for region in regions:
        x1, y1, x2, y2 = region['box']
        # Fill the lesion area
        draw.ellipse([x1, y1, x2, y2], fill=255)
        # Add some irregularity to the mask
        if region.get('irregular'):
            for _ in range(3):
                dx, dy = np.random.randint(-5, 6), np.random.randint(-5, 6)
                draw.ellipse([x1+dx, y1+dy, x2+dx, y2+dy], fill=200)
    mask.save(f"{MASK_DIR}/{name}")
    print(f"Created mask: {name}")

def make_heatmap(name, regions, size=(400, 400)):
    """Create a LayerCAM-style heatmap: red-highlighted areas overlaid on a semi-transparent image."""
    # Create base heatmap (dark background)
    heatmap = Image.new("RGB", size, (0, 0, 0))
    draw = ImageDraw.Draw(heatmap)
    
    # For each region, draw a red-to-yellow gradient overlay
    for region in regions:
        x1, y1, x2, y2 = region['box']
        confidence = region.get('confidence', 0.8)
        # Red (high) to yellow (medium) to green (low) based on confidence
        if confidence > 0.85:
            color = (220, 30, 30)
        elif confidence > 0.7:
            color = (230, 160, 20)
        else:
            color = (230, 200, 30)
        
        # Draw filled ellipse with alpha-like effect (simulate heatmap)
        draw.ellipse([x1-5, y1-5, x2+5, y2+5], fill=color)
        # Inner glow
        draw.ellipse([x1+10, y1+10, x2-10, y2-10], fill=(color[0], color[1], color[2], 128) if hasattr(Image, 'ANTIALIAS') else color)
    
    heatmap.save(f"{HEAT_DIR}/{name}")
    print(f"Created heatmap: {name}")

# Late Blight regions
late_regions = [
    {'box': (120, 100, 240, 170), 'confidence': 0.91, 'name': 'Region 1'},
    {'box': (220, 150, 320, 230), 'confidence': 0.87, 'name': 'Region 2'},
]
make_mask("late_blight_mask.png", late_regions)
make_heatmap("late_blight_heatmap.png", late_regions)

# Early Blight regions
early_regions = [
    {'box': (130, 120, 230, 190), 'confidence': 0.89, 'name': 'Region 1'},
    {'box': (180, 160, 280, 240), 'confidence': 0.82, 'name': 'Region 2'},
    {'box': (150, 80, 200, 130), 'confidence': 0.76, 'name': 'Region 3'},
]
make_mask("early_blight_mask.png", early_regions)
make_heatmap("early_blight_heatmap.png", early_regions)

# Healthy (no lesions - small spots only)
healthy_regions = [
    {'box': (280, 300, 320, 330), 'confidence': 0.95, 'name': 'Normal spot'},
]
make_mask("healthy_mask.png", healthy_regions)
make_heatmap("healthy_heatmap.png", healthy_regions)

# Bacterial Spot regions
bact_regions = [
    {'box': (140, 130, 170, 160), 'confidence': 0.88, 'name': 'Lesion 1'},
    {'box': (200, 180, 225, 205), 'confidence': 0.84, 'name': 'Lesion 2'},
    {'box': (260, 160, 285, 185), 'confidence': 0.80, 'name': 'Lesion 3'},
    {'box': (170, 240, 195, 265), 'confidence': 0.78, 'name': 'Lesion 4'},
    {'box': (220, 120, 245, 145), 'confidence': 0.75, 'name': 'Lesion 5'},
]
make_mask("bacterial_spot_mask.png", bact_regions)
make_heatmap("bacterial_spot_heatmap.png", bact_regions)

# Also create empty mask for healthy full
make_mask("empty_mask.png", [])
make_heatmap("empty_heatmap.png", [])

print("\nAll masks and heatmaps created!")
