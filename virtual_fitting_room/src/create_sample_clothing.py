#!/usr/bin/env python3
"""
Create sample clothing images for testing
"""

import cv2
import numpy as np
import os


def create_tshirt(color, name, size=(400, 350)):
    """Create a simple t-shirt image"""
    h, w = size
    image = np.zeros((h, w, 4), dtype=np.uint8)

    # T-shirt body
    body_color = list(color) + [255]

    # Main body (rectangle)
    cv2.rectangle(image, (50, 80), (w-50, h-50), body_color, -1)

    # Sleeves
    # Left sleeve
    cv2.ellipse(image, (50, 130), (60, 40), 0, 0, 180, body_color, -1)

    # Right sleeve
    cv2.ellipse(image, (w-50, 130), (60, 40), 0, 0, 180, body_color, -1)

    # Neckline
    cv2.ellipse(image, (w//2, 80), (40, 25), 0, 0, 180, (0, 0, 0, 0), -1)

    # Add some shading for depth
    overlay = image.copy()
    # Left shading
    cv2.rectangle(overlay, (50, 80), (80, h-50), (0, 0, 0, 50), -1)
    # Right highlight
    cv2.rectangle(overlay, (w-80, 80), (w-50, h-50), (255, 255, 255, 30), -1)

    image = cv2.addWeighted(image, 0.9, overlay, 0.1, 0)

    return image


def create_hoodie(color, name, size=(400, 380)):
    """Create a hoodie image"""
    h, w = size
    image = np.zeros((h, w, 4), dtype=np.uint8)

    body_color = list(color) + [255]

    # Main body
    cv2.rectangle(image, (50, 100), (w-50, h-50), body_color, -1)

    # Hood
    hood_points = np.array([
        [w//2 - 80, 50],
        [w//2 - 100, 100],
        [w//2 + 100, 100],
        [w//2 + 80, 50]
    ])
    cv2.fillPoly(image, [hood_points], body_color)

    # Sleeves
    cv2.ellipse(image, (50, 150), (60, 45), 0, 0, 180, body_color, -1)
    cv2.ellipse(image, (w-50, 150), (60, 45), 0, 0, 180, body_color, -1)

    # Kangaroo pocket
    pocket_color = [max(0, c - 30) for c in color] + [255]
    cv2.rectangle(image, (w//2 - 60, h//2), (w//2 + 60, h//2 + 60), pocket_color, -1)

    # Drawstrings
    cv2.line(image, (w//2 - 20, 90), (w//2 - 15, 120), (200, 200, 200, 255), 3)
    cv2.line(image, (w//2 + 20, 90), (w//2 + 15, 120), (200, 200, 200, 255), 3)

    return image


def create_jacket(color, name, size=(400, 400)):
    """Create a jacket image"""
    h, w = size
    image = np.zeros((h, w, 4), dtype=np.uint8)

    body_color = list(color) + [255]

    # Left and right panels
    cv2.rectangle(image, (50, 80), (w//2 - 5, h-50), body_color, -1)
    cv2.rectangle(image, (w//2 + 5, 80), (w-50, h-50), body_color, -1)

    # Sleeves
    cv2.ellipse(image, (50, 130), (60, 45), 0, 0, 180, body_color, -1)
    cv2.ellipse(image, (w-50, 130), (60, 45), 0, 0, 180, body_color, -1)

    # Collar
    collar_color = [max(0, c - 20) for c in color] + [255]
    collar_points = np.array([
        [w//2 - 40, 80],
        [w//2 - 60, 50],
        [w//2 + 60, 50],
        [w//2 + 40, 80]
    ])
    cv2.fillPoly(image, [collar_points], collar_color)

    # Zipper
    cv2.line(image, (w//2, 80), (w//2, h-50), (150, 150, 150, 255), 4)

    # Pockets
    pocket_color = [max(0, c - 30) for c in color] + [255]
    cv2.rectangle(image, (70, h//2 + 20), (130, h//2 + 80), pocket_color, -1)
    cv2.rectangle(image, (w-130, h//2 + 20), (w-70, h//2 + 80), pocket_color, -1)

    return image


def main():
    """Create sample clothing images"""
    print("Creating sample clothing images...")

    # Create output directory
    output_dir = "../assets/clothing"
    os.makedirs(output_dir, exist_ok=True)

    # Define clothing items
    items = [
        # T-shirts
        ("tshirt_blue", create_tshirt, (100, 150, 200)),
        ("tshirt_red", create_tshirt, (50, 50, 200)),
        ("tshirt_green", create_tshirt, (100, 200, 100)),
        ("tshirt_white", create_tshirt, (240, 240, 240)),
        ("tshirt_black", create_tshirt, (40, 40, 40)),

        # Hoodies
        ("hoodie_gray", create_hoodie, (150, 150, 150)),
        ("hoodie_navy", create_hoodie, (100, 80, 50)),
        ("hoodie_red", create_hoodie, (50, 50, 180)),

        # Jackets
        ("jacket_black", create_jacket, (40, 40, 40)),
        ("jacket_brown", create_jacket, (60, 100, 150)),
        ("jacket_green", create_jacket, (80, 140, 80)),
    ]

    # Create images
    for name, create_func, color in items:
        print(f"Creating {name}...")
        image = create_func(color, name)

        # Save
        output_path = os.path.join(output_dir, f"{name}.png")
        cv2.imwrite(output_path, image)
        print(f"  Saved: {output_path}")

    print(f"\n✓ Created {len(items)} sample clothing items")
    print(f"  Location: {output_dir}/")
    print("\nYou can now run the main application:")
    print("  python src/main.py")


if __name__ == "__main__":
    main()
