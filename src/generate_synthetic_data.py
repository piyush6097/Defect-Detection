"""
Synthetic Data Generator for MVTec AD format.
Generates realistic synthetic images for training the defect detection models
when the real MVTec AD dataset is not available.
"""
import os
import cv2
import numpy as np
import random

def create_base_texture(size=256, texture_type="smooth"):
    """Create various base textures that mimic manufacturing surfaces."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    
    if texture_type == "metal":
        # Metallic surface: grey with subtle gradient noise
        base_color = random.randint(140, 200)
        img[:] = [base_color, base_color, base_color]
        noise = np.random.normal(0, 8, (size, size, 3)).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        # Add subtle horizontal lines (machining marks)
        for y in range(0, size, random.randint(3, 8)):
            brightness = random.randint(-10, 10)
            img[y:y+1, :] = np.clip(img[y:y+1, :].astype(np.int16) + brightness, 0, 255).astype(np.uint8)
    
    elif texture_type == "tile":
        # Tile/ceramic surface: warm tones with slight texture
        base = [random.randint(160, 220), random.randint(140, 190), random.randint(120, 170)]
        img[:] = base
        noise = np.random.normal(0, 5, (size, size, 3)).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (3, 3), 1)

    elif texture_type == "carpet":
        # Carpet: fibrous texture
        base = [random.randint(80, 150), random.randint(60, 130), random.randint(50, 120)]
        img[:] = base
        noise = np.random.normal(0, 15, (size, size, 3)).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        # Fiber-like pattern
        for _ in range(200):
            x, y = random.randint(0, size-1), random.randint(0, size-1)
            length = random.randint(3, 12)
            angle = random.uniform(0, np.pi)
            x2 = int(x + length * np.cos(angle))
            y2 = int(y + length * np.sin(angle))
            color_var = random.randint(-20, 20)
            c = [min(255, max(0, base[i] + color_var)) for i in range(3)]
            cv2.line(img, (x, y), (x2, y2), c, 1)
    
    elif texture_type == "leather":
        # Leather: warm brown with grain
        base = [random.randint(60, 100), random.randint(40, 80), random.randint(30, 60)]
        img[:] = base
        noise = np.random.normal(0, 10, (size, size, 3)).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (5, 5), 2)
        # Grain pattern
        grain = np.random.normal(0, 8, (size, size)).astype(np.int16)
        for c in range(3):
            img[:, :, c] = np.clip(img[:, :, c].astype(np.int16) + grain, 0, 255).astype(np.uint8)
    
    else:  # screw / smooth metal
        base_color = random.randint(160, 210)
        img[:] = [base_color, base_color, base_color]
        noise = np.random.normal(0, 5, (size, size, 3)).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        # Circular machining marks for screw
        center = (size // 2, size // 2)
        for r in range(10, size // 2, 5):
            cv2.circle(img, center, r, 
                      [base_color + random.randint(-5, 5)] * 3, 1)

    return img


def add_defect(img, defect_type="scratch"):
    """Add synthetic defects to images. Returns (defective_img, mask)."""
    size = img.shape[0]
    defective = img.copy()
    mask = np.zeros((size, size), dtype=np.uint8)
    
    if defect_type == "scratch":
        # Long thin line defects
        num_scratches = random.randint(1, 3)
        for _ in range(num_scratches):
            x1, y1 = random.randint(0, size), random.randint(0, size)
            angle = random.uniform(0, np.pi)
            length = random.randint(size // 4, size // 2)
            x2 = int(x1 + length * np.cos(angle))
            y2 = int(y1 + length * np.sin(angle))
            thickness = random.randint(1, 3)
            color = [random.randint(20, 80)] * 3
            cv2.line(defective, (x1, y1), (x2, y2), color, thickness)
            cv2.line(mask, (x1, y1), (x2, y2), 255, thickness + 2)
    
    elif defect_type == "dent":
        # Circular depressions
        num_dents = random.randint(1, 3)
        for _ in range(num_dents):
            cx, cy = random.randint(size//4, 3*size//4), random.randint(size//4, 3*size//4)
            radius = random.randint(10, 30)
            # Darken the dented area
            cv2.circle(defective, (cx, cy), radius, 
                      [max(0, int(defective[cy, cx][i]) - 40) for i in range(3)], -1)
            cv2.circle(defective, (cx, cy), radius + 2,
                      [max(0, int(defective[cy, cx][i]) - 20) for i in range(3)], 2)
            cv2.circle(mask, (cx, cy), radius, 255, -1)
    
    elif defect_type == "hole":
        # Dark circular holes
        num_holes = random.randint(1, 2)
        for _ in range(num_holes):
            cx, cy = random.randint(size//4, 3*size//4), random.randint(size//4, 3*size//4)
            radius = random.randint(5, 20)
            cv2.circle(defective, (cx, cy), radius, [10, 10, 10], -1)
            cv2.circle(mask, (cx, cy), radius, 255, -1)
    
    elif defect_type == "crack":
        # Irregular branching lines
        start_x, start_y = random.randint(size//4, 3*size//4), random.randint(size//4, 3*size//4)
        points = [(start_x, start_y)]
        for _ in range(random.randint(5, 15)):
            last = points[-1]
            dx = random.randint(-20, 20)
            dy = random.randint(-20, 20)
            new_point = (max(0, min(size-1, last[0] + dx)), max(0, min(size-1, last[1] + dy)))
            points.append(new_point)
        
        for i in range(len(points) - 1):
            thickness = random.randint(1, 2)
            color = [random.randint(10, 60)] * 3
            cv2.line(defective, points[i], points[i+1], color, thickness)
            cv2.line(mask, points[i], points[i+1], 255, thickness + 2)
            # Occasional branches
            if random.random() > 0.6:
                branch_end = (points[i][0] + random.randint(-15, 15), 
                            points[i][1] + random.randint(-15, 15))
                branch_end = (max(0, min(size-1, branch_end[0])), max(0, min(size-1, branch_end[1])))
                cv2.line(defective, points[i], branch_end, color, 1)
                cv2.line(mask, points[i], branch_end, 255, 3)

    return defective, mask


def generate_mvtec_structure(output_dir, num_good=50, num_defective_per_type=15):
    """Generate synthetic data in MVTec AD directory format."""
    
    categories = {
        "metal_nut": "metal",
        "screw": "smooth",
        "tile": "tile",
        "carpet": "carpet",
        "leather": "leather"
    }
    defect_types = ["scratch", "dent", "hole", "crack"]
    
    for category, texture in categories.items():
        print(f"Generating data for category: {category}")
        
        # ---- GOOD (Train) ----
        train_good_dir = os.path.join(output_dir, category, "train", "good")
        os.makedirs(train_good_dir, exist_ok=True)
        for i in range(num_good):
            img = create_base_texture(256, texture)
            cv2.imwrite(os.path.join(train_good_dir, f"{i:03d}.png"), img)
        
        # ---- GOOD (Test) ----
        test_good_dir = os.path.join(output_dir, category, "test", "good")
        os.makedirs(test_good_dir, exist_ok=True)
        for i in range(num_good // 4):
            img = create_base_texture(256, texture)
            cv2.imwrite(os.path.join(test_good_dir, f"{i:03d}.png"), img)
        
        # ---- DEFECTIVE (Test) + Ground Truth Masks ----
        for defect_type in defect_types:
            test_defect_dir = os.path.join(output_dir, category, "test", defect_type)
            gt_defect_dir = os.path.join(output_dir, category, "ground_truth", defect_type)
            os.makedirs(test_defect_dir, exist_ok=True)
            os.makedirs(gt_defect_dir, exist_ok=True)
            
            for i in range(num_defective_per_type):
                base = create_base_texture(256, texture)
                defective, mask = add_defect(base, defect_type)
                cv2.imwrite(os.path.join(test_defect_dir, f"{i:03d}.png"), defective)
                cv2.imwrite(os.path.join(gt_defect_dir, f"{i:03d}_mask.png"), mask)
    
    print(f"\n✅ Synthetic MVTec dataset generated at: {output_dir}")
    total_good = num_good * len(categories) + (num_good // 4) * len(categories)
    total_defective = num_defective_per_type * len(defect_types) * len(categories)
    print(f"   Good images: {total_good}")
    print(f"   Defective images: {total_defective}")
    print(f"   Total: {total_good + total_defective}")


if __name__ == "__main__":
    output_dir = os.path.join(os.path.dirname(__file__), "..", "data", "mvtec")
    generate_mvtec_structure(output_dir, num_good=50, num_defective_per_type=15)
