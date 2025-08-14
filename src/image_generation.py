"""
Generate placeholder images for HeatScape cap performance analysis.
Creates synthetic images for CNN training and testing.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
import zipfile

def create_cap_performance_image(width=224, height=224, performance_type='effective'):
    """
    Create a placeholder cap performance image.
    
    Args:
        width (int): Image width
        height (int): Image height
        performance_type (str): 'effective' or 'ineffective'
    
    Returns:
        PIL.Image: Generated image
    """
    # Create base image
    if performance_type == 'effective':
        # Green-tinted image for effective caps
        base_color = (100, 150, 100)
        indicator_color = (0, 255, 0)
    else:
        # Red-tinted image for ineffective caps
        base_color = (150, 100, 100)
        indicator_color = (255, 0, 0)
    
    # Create image with noise to simulate real testing environment
    noise = np.random.randint(-30, 30, (height, width, 3))
    base_array = np.full((height, width, 3), base_color, dtype=np.int16)
    image_array = np.clip(base_array + noise, 0, 255).astype(np.uint8)
    
    img = Image.fromarray(image_array)
    draw = ImageDraw.Draw(img)
    
    # Add some geometric shapes to simulate cap structure
    # Cap outline (circle)
    center_x, center_y = width // 2, height // 2
    radius = min(width, height) // 3
    
    draw.ellipse([center_x - radius, center_y - radius, 
                  center_x + radius, center_y + radius], 
                 outline=indicator_color, width=3)
    
    # Add some test indicators
    if performance_type == 'effective':
        # Checkmark pattern
        draw.line([center_x - 20, center_y, center_x - 5, center_y + 15], 
                  fill=indicator_color, width=4)
        draw.line([center_x - 5, center_y + 15, center_x + 20, center_y - 10], 
                  fill=indicator_color, width=4)
    else:
        # X pattern
        draw.line([center_x - 15, center_y - 15, center_x + 15, center_y + 15], 
                  fill=indicator_color, width=4)
        draw.line([center_x - 15, center_y + 15, center_x + 15, center_y - 15], 
                  fill=indicator_color, width=4)
    
    # Add some random test marks
    for _ in range(5):
        x = np.random.randint(10, width - 10)
        y = np.random.randint(10, height - 10)
        draw.ellipse([x-3, y-3, x+3, y+3], fill=indicator_color)
    
    return img

def generate_image_dataset(n_images=1200, output_dir='../data/cap_images'):
    """
    Generate a dataset of placeholder cap performance images.
    
    Args:
        n_images (int): Total number of images to generate
        output_dir (str): Directory to save images
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/effective", exist_ok=True)
    os.makedirs(f"{output_dir}/ineffective", exist_ok=True)
    
    labels = []
    
    # Generate effective cap images (70% of dataset to simulate real performance)
    n_effective = int(n_images * 0.7)
    for i in range(n_effective):
        img = create_cap_performance_image(performance_type='effective')
        filename = f"cap_effective_{i+1:04d}.jpg"
        img.save(f"{output_dir}/effective/{filename}")
        labels.append({'filename': f"effective/{filename}", 'label': 'effective', 'label_encoded': 1})
    
    # Generate ineffective cap images
    n_ineffective = n_images - n_effective
    for i in range(n_ineffective):
        img = create_cap_performance_image(performance_type='ineffective')
        filename = f"cap_ineffective_{i+1:04d}.jpg"
        img.save(f"{output_dir}/ineffective/{filename}")
        labels.append({'filename': f"ineffective/{filename}", 'label': 'ineffective', 'label_encoded': 0})
    
    # Save labels
    import pandas as pd
    labels_df = pd.DataFrame(labels)
    labels_df.to_csv(f"{output_dir}/image_labels.csv", index=False)
    
    # Create ZIP file for easier distribution
    zip_path = '../data/cap_images.zip'
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(output_dir):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, output_dir)
                zipf.write(file_path, arcname)
    
    return len(labels), zip_path

def main():
    """Generate placeholder image dataset."""
    print("Generating HeatScape cap performance image dataset...")
    
    n_images, zip_path = generate_image_dataset(1200)
    
    print(f"Generated {n_images} placeholder images")
    print(f"Images saved to: ../data/cap_images/")
    print(f"Compressed archive: {zip_path}")
    print(f"Effective caps: {int(n_images * 0.7)}")
    print(f"Ineffective caps: {n_images - int(n_images * 0.7)}")

if __name__ == "__main__":
    main()