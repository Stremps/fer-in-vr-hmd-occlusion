import os
import argparse
import pandas as pd
import numpy as np
import cv2
from tqdm import tqdm

UNIVERSAL_EMOTIONS = ["Surprise", "Fear", "Disgust", "Happiness", "Sadness", "Anger", "Neutral"]

def parse_arguments():
    parser = argparse.ArgumentParser(description="Render VR HMD occlusion variants with Real + Synthetic Eyes.")
    parser.add_argument("--meta-dir", type=str, default=r"../../data_meta",
                        help="Directory where the geometry CSV is stored.")
    parser.add_argument("--output-dir", type=str, default=r"../../processed_datasets",
                        help="Root directory to output processed datasets.")
    parser.add_argument("--assets-dir", type=str, default=r"../../assets",
                        help="Directory containing synthetic image files (e.g., Neutral_left.png).")
    parser.add_argument("--dataset", type=str, default="rafdb", choices=["rafdb", "affectnet"],
                        help="Target dataset prefix (rafdb or affectnet).")
    parser.add_argument("--split", type=str, default="test", choices=["test", "train", "val", "all"],
                        help="Target split to render (defaults to 'test').")
    parser.add_argument("--synthetic-side", type=str, default="both", choices=["right", "left", "both"],
                        help="Which eye should be artificially rendered from software assets.")
    parser.add_argument("--synthetic-emotion", type=str, default="Neutral",
                        help="Prefix of the asset (e.g., 'Neutral'). Use 'all' to generate all 7 standard emotions at once.")
    parser.add_argument("--only-baseline", action="store_true",
                        help="Skip HMD/VR rendering and ONLY copy the original images to the Baseline folder.")
    return parser.parse_args()

def load_multiple_assets(assets_dir, emotions_list):
    """Loads left and right assets for a list of emotions."""
    assets_cache = {}
    if not os.path.exists(assets_dir):
        print(f"[WARNING] Assets folder not found: {assets_dir}")
        return assets_cache

    for emo in emotions_list:
        assets = {"left": None, "right": None}
        for side in ["left", "right"]:
            for ext in [".png", ".jpg", ".jpeg"]:
                path = os.path.join(assets_dir, f"{emo}_{side}{ext}")
                if os.path.exists(path):
                    assets[side] = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                    break
                    
        if assets["left"] is None or assets["right"] is None:
            print(f"[WARNING] Missing some assets for '{emo}' in {assets_dir}! (Fallback to real eyes will be used)")
        else:
            print(f"[INFO] Loaded synthetic assets for: {emo}")
            
        assets_cache[emo] = assets
        
    return assets_cache

def draw_hmd_mask(img_shape, geom):
    """Draws the solid black HMD occlusion box."""
    mask = np.zeros(img_shape[:2], dtype=np.uint8)
    rect = ((geom["center_x"], geom["center_y"]), 
            (geom["hmd_width"], geom["hmd_height"]), geom["hmd_angle"])
    box = np.intp(cv2.boxPoints(rect))
    cv2.fillPoly(mask, [box], color=255)
    return mask

def overlay_realistic_synthetic_eye(base_img, eye_asset, pupil_x, pupil_y, target_width, angle):
    """Draws the specific VR eye asset, geometrically transformed."""
    if eye_asset is None or target_width <= 0:
        return base_img
        
    img_h, img_w = base_img.shape[:2]
    eye_h, eye_w = eye_asset.shape[:2]
    target_height = max(10, int(target_width * (eye_h / eye_w)))
    
    resized = cv2.resize(eye_asset, (target_width, target_height), interpolation=cv2.INTER_AREA)
    
    if resized.shape[2] == 4: # PNG with alpha
        alpha = resized[:, :, 3].astype(np.float32) / 255.0
        eye_rgb = resized[:, :, :3]
    else: # JPG or RGB PNG
        alpha = np.zeros((target_height, target_width), dtype=np.float32)
        cv2.ellipse(alpha, (target_width//2, target_height//2), 
                    (target_width//2, target_height//2), 0, 0, 360, 1.0, -1)
        alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
        eye_rgb = resized
        
    full_eye = np.zeros((img_h, img_w, 3), dtype=np.uint8)
    full_alpha = np.zeros((img_h, img_w), dtype=np.float32)
    
    x1, y1 = int(pupil_x - target_width // 2), int(pupil_y - target_height // 2)
    x2, y2 = x1 + target_width, y1 + target_height
    
    start_x, start_y = max(0, x1), max(0, y1)
    end_x, end_y = min(img_w, x2), min(img_h, y2)
    
    asset_sx, asset_sy = start_x - x1, start_y - y1
    asset_ex, asset_ey = asset_sx + (end_x - start_x), asset_sy + (end_y - start_y)
    
    if end_x > start_x and end_y > start_y:
        full_eye[start_y:end_y, start_x:end_x] = eye_rgb[asset_sy:asset_ey, asset_sx:asset_ex]
        full_alpha[start_y:end_y, start_x:end_x] = alpha[asset_sy:asset_ey, asset_sx:asset_ex]
        
    M = cv2.getRotationMatrix2D((pupil_x, pupil_y), angle, 1.0)
    rotated_eye = cv2.warpAffine(full_eye, M, (img_w, img_h), flags=cv2.INTER_LINEAR)
    rotated_alpha = cv2.warpAffine(full_alpha, M, (img_w, img_h), flags=cv2.INTER_LINEAR)
    
    alpha_3c = rotated_alpha[:, :, np.newaxis]
    blended = (base_img.astype(np.float32) * (1.0 - alpha_3c)) + (rotated_eye.astype(np.float32) * alpha_3c)
    return np.clip(blended, 0, 255).astype(np.uint8)

def apply_real_eye_from_photo(target_img, source_img, geom, is_left_eye=True):
    """Extracts the real eye from the original photograph and smoothly blends it onto the target image."""
    is_occluded = geom.get("left_eye_occluded", 0) if is_left_eye else geom.get("right_eye_occluded", 0)
    if is_occluded != 0:
        return target_img
        
    img_h, img_w = target_img.shape[:2]
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    
    pupil_x = geom["pupil_left_x"] if is_left_eye else geom["pupil_right_x"]
    pupil_y = geom["pupil_left_y"] if is_left_eye else geom["pupil_right_y"]
    eye_w = geom["left_eye_width"] if is_left_eye else geom["right_eye_width"]
    eye_h = int(eye_w * 0.55)
    
    eye_angle = geom.get("left_eye_angle", geom["hmd_angle"]) if is_left_eye else geom.get("right_eye_angle", geom["hmd_angle"])
    
    cv2.ellipse(mask, (int(pupil_x), int(pupil_y)), (int(eye_w // 2), int(eye_h // 2)), eye_angle, 0, 360, 255, -1)
    
    blur_kernel = max(3, int(eye_w * 0.25))
    if blur_kernel % 2 == 0: blur_kernel += 1
    mask_blurred = cv2.GaussianBlur(mask, (blur_kernel, blur_kernel), 0)
    
    alpha = (mask_blurred.astype(np.float32) / 255.0)[:, :, np.newaxis]
    blended = (source_img.astype(np.float32) * alpha) + (target_img.astype(np.float32) * (1.0 - alpha))
    return np.clip(blended, 0, 255).astype(np.uint8)

def render_all_variants(img, geom, assets_cache, synthetic_side):
    """Gera HMD, Real_Eyes e todos os VR_Eye de uma única vez."""
    img_h, img_w = img.shape[:2]
    
    # 1. HMD Mask
    hmd_mask = draw_hmd_mask((img_h, img_w), geom)
    img_hmd = img.copy()
    img_hmd[hmd_mask == 255] = (0, 0, 0)
    
    use_synth_left = synthetic_side in ["left", "both"]
    use_synth_right = synthetic_side in ["right", "both"]
    
    # 2. Real Eyes
    img_real_eyes = img_hmd.copy()
    img_real_eyes = apply_real_eye_from_photo(img_real_eyes, img, geom, is_left_eye=True)
    img_real_eyes = apply_real_eye_from_photo(img_real_eyes, img, geom, is_left_eye=False)
                                             
    # 3. VR Eyes (Loop dinâmico para todas as emoções carregadas)
    vr_variants = {}
    
    for emo_name, assets in assets_cache.items():
        img_vr_eyes = img_hmd.copy()
        
        # Left Eye Rendering
        if use_synth_left and geom.get("left_eye_occluded", 0) == 0:
            asset_l = assets.get("left")
            if asset_l is not None:
                img_vr_eyes = overlay_realistic_synthetic_eye(img_vr_eyes, asset_l, geom["pupil_left_x"], geom["pupil_left_y"], geom["left_eye_width"], geom.get("left_eye_angle", geom["hmd_angle"]))
            else:
                img_vr_eyes = apply_real_eye_from_photo(img_vr_eyes, img, geom, is_left_eye=True)
        else:
            img_vr_eyes = apply_real_eye_from_photo(img_vr_eyes, img, geom, is_left_eye=True)
            
        # Right Eye Rendering
        if use_synth_right and geom.get("right_eye_occluded", 0) == 0:
            asset_r = assets.get("right")
            if asset_r is not None:
                img_vr_eyes = overlay_realistic_synthetic_eye(img_vr_eyes, asset_r, geom["pupil_right_x"], geom["pupil_right_y"], geom["right_eye_width"], geom.get("right_eye_angle", geom["hmd_angle"]))
            else:
                img_vr_eyes = apply_real_eye_from_photo(img_vr_eyes, img, geom, is_left_eye=False)
        else:
            img_vr_eyes = apply_real_eye_from_photo(img_vr_eyes, img, geom, is_left_eye=False)
            
        # O nome da pasta final terá o prefixo e a emoção: Ex: VR_Eye_Anger
        vr_variants[f"VR_Eyes_{emo_name}"] = img_vr_eyes
                                                  
    return img_hmd, img_real_eyes, vr_variants

def run_pipeline():
    args = parse_arguments()
    meta_dir = os.path.abspath(args.meta_dir)
    output_dir = os.path.abspath(args.output_dir)
    assets_dir = os.path.abspath(args.assets_dir)
    csv_file = os.path.join(meta_dir, f"landmarks_{args.dataset}_{args.split}.csv")
    
    if not os.path.exists(csv_file):
        print(f"[FATAL ERROR] Geometry CSV not found: {csv_file}")
        return
        
    print(f"\n{'='*60}")
    print(f"--- RENDERING SCENARIOS ({args.dataset.upper()} - {args.split.upper()}) ---")
    print(f"{'='*60}")
    print(f"[CONFIG] Input Metadata   : {csv_file}")
    print(f"[CONFIG] Output Root      : {output_dir}")
    
    if args.only_baseline:
        print("[CONFIG] Mode             : ONLY BASELINE")
        assets_cache = None
    else:
        print(f"[CONFIG] Synthetic Side   : {args.synthetic_side.upper()} EYE")
        if args.synthetic_emotion.lower() == "all":
            target_emotions = UNIVERSAL_EMOTIONS
            print(f"[CONFIG] Mode             : ALL 7 SYNTHETIC EMOTIONS BATCH")
        else:
            target_emotions = [args.synthetic_emotion]
            print(f"[CONFIG] Synthetic Emotion: {args.synthetic_emotion}")
            
        assets_cache = load_multiple_assets(assets_dir, target_emotions)
        
    df = pd.read_csv(csv_file)
    df_valid = df[df['status'].isin(["SUCCESS", "MANUAL_SUCCESS", "AUDITED"])]
    
    total_to_process = len(df_valid)
    print(f"[INFO] Rendering {total_to_process} images...\n")
    
    dataset_name = "RAF-DB" if args.dataset == "rafdb" else "AffectNet"
    count_success = 0
    total_files_generated = 0
    
    for _, row in tqdm(df_valid.iterrows(), total=total_to_process, desc="Rendering Variants"):
        img_path = row['image_path']
        if not os.path.exists(img_path): continue
        img = cv2.imread(img_path)
        if img is None: continue
            
        geom = {c: row[c] for c in df.columns if c not in ['image_name', 'split', 'emotion_label', 'image_path', 'status']}
        emotion_original = row['emotion_label']
        
        if args.only_baseline:
            variants_map = {"Baseline": img}
        else:
            img_hmd, img_real_eyes, vr_variants = render_all_variants(img, geom, assets_cache, args.synthetic_side)
            variants_map = {
                "Baseline": img, 
                "HMD": img_hmd,
                "Real_Eyes": img_real_eyes
            }
            variants_map.update(vr_variants)
        
        for var_name, var_img in variants_map.items():
            save_dir = os.path.join(output_dir, dataset_name, var_name, row['split'], emotion_original)
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, row['image_name']), var_img)
            total_files_generated += 1
            
        count_success += 1

    print(f"\n{'='*60}")
    print("--- RENDER COMPLETED ---")
    print(f"Total processed: {count_success} images ({total_files_generated} files generated).")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    run_pipeline()