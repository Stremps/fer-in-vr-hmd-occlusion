import os
import math
import argparse
import json
import pandas as pd
import numpy as np
import cv2
import mediapipe as mp
from tqdm import tqdm

# --- UNIVERSAL EMOTION MAPPING (AffectNet 7-Class Benchmark) ---
# Maps official AffectNet+ numerical IDs (0 to 6) to standardized English strings
AFFECTNET_EMOTION_MAP = {
    0: 'Neutral',
    1: 'Happiness', 
    2: 'Sadness',   
    3: 'Surprise',
    4: 'Fear',
    5: 'Disgust',
    6: 'Anger'
}

def parse_arguments():
    parser = argparse.ArgumentParser(description="Extract facial landmarks for OFFICIAL AffectNet+.")
    
    # Relative paths starting from the scripts/generation/ folder
    parser.add_argument("--input-dir", type=str, default=r"../../dataset/AffectNet+",
                        help="Root directory of the raw official AffectNet+ dataset.")
    parser.add_argument("--output-dir", type=str, default=r"../../processed_datasets/AffectNet",
                        help="Root directory where the Baseline images will be saved.")
    parser.add_argument("--meta-dir", type=str, default=r"../../data_meta",
                        help="Directory to save the generated CSV and failure logs.")
    parser.add_argument("--confidence", type=float, default=0.5,
                        help="MediaPipe face detection minimum confidence threshold.")
    
    # Validation is the standard benchmark split for AffectNet
    parser.add_argument("--split", type=str, default="val", choices=["val", "train"],
                        help="Dataset split to process: 'val' (benchmark default) or 'train'.")
    
    return parser.parse_args()

def calculate_geometry(landmarks, img_w, img_h):
    """Calculates HMD occlusion box and realistic eye scaling parameters."""
    pt_left, pt_right, pt_center = landmarks[234], landmarks[454], landmarks[168]
    
    x_left, y_left = int(pt_left.x * img_w), int(pt_left.y * img_h)
    x_right, y_right = int(pt_right.x * img_w), int(pt_right.y * img_h)
    x_center, y_center = int(pt_center.x * img_w), int(pt_center.y * img_h)
    
    skull_dist = math.hypot(x_right - x_left, y_right - y_left)
    hmd_width = int(skull_dist * 1.30)
    hmd_height = int(skull_dist * 0.70)
    hmd_angle = math.degrees(math.atan2(y_right - y_left, x_right - x_left))
    
    pupil_left_x, pupil_left_y = int(landmarks[468].x * img_w), int(landmarks[468].y * img_h)
    pupil_right_x, pupil_right_y = int(landmarks[473].x * img_w), int(landmarks[473].y * img_h)
    
    dist_eye_left = math.hypot((landmarks[133].x - landmarks[33].x) * img_w, 
                               (landmarks[133].y - landmarks[33].y) * img_h)
    dist_eye_right = math.hypot((landmarks[263].x - landmarks[362].x) * img_w, 
                                (landmarks[263].y - landmarks[362].y) * img_h)
    
    return {
        "center_x": x_center, "center_y": y_center,
        "hmd_width": hmd_width, "hmd_height": hmd_height, "hmd_angle": round(hmd_angle, 2),
        "pupil_left_x": pupil_left_x, "pupil_left_y": pupil_left_y,
        "pupil_right_x": pupil_right_x, "pupil_right_y": pupil_right_y,
        "left_eye_width": int(dist_eye_left * 1.3), "right_eye_width": int(dist_eye_right * 1.3)
    }

def find_affectnet_folders(input_dir, split):
    """Smartly locates 'images' and 'annotations' folders in the dataset tree."""
    split_keywords = ["validation", "val"] if split == "val" else ["train"]
    
    images_dir = None
    annotations_dir = None
    
    for root, dirs, files in os.walk(input_dir):
        lower_root = root.lower()
        if any(k in lower_root for k in split_keywords):
            if "images" in [d.lower() for d in dirs]:
                images_dir = os.path.join(root, "images")
            if "annotations" in [d.lower() for d in dirs]:
                annotations_dir = os.path.join(root, "annotations")
                
        if images_dir and annotations_dir:
            break
            
    return images_dir, annotations_dir

def run_extraction():
    args = parse_arguments()
    
    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir)
    meta_dir = os.path.abspath(args.meta_dir)
    
    os.makedirs(meta_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("--- STARTING LANDMARK EXTRACTION: OFFICIAL AFFECTNET+ ---")
    print(f"{'='*60}")
    print(f"[CONFIG] Input Dataset : {input_dir}")
    print(f"[CONFIG] Target Split  : {args.split.upper()}")
    
    images_dir, annotations_dir = find_affectnet_folders(input_dir, args.split)
    
    if not images_dir or not annotations_dir:
        print(f"[FATAL ERROR] Could not find 'images' and 'annotations' folders for split '{args.split}' inside {input_dir}.")
        return
        
    print(f"[INFO] Images found at     : {images_dir}")
    print(f"[INFO] Annotations found at: {annotations_dir}")

    mp_face_mesh = mp.solutions.face_mesh
    dataset_records = []
    failed_images = []
    
    total_success = 0
    total_failed = 0
    total_ignored = 0
    
    json_files = [f for f in os.listdir(annotations_dir) if f.endswith('.json')]
    print(f"\n[INFO] Found {len(json_files)} annotation files. Starting extraction...")

    with mp_face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=args.confidence
    ) as face_mesh:

        for json_name in tqdm(json_files, desc=f"Extracting AffectNet+ ({args.split})"):
            json_path = os.path.join(annotations_dir, json_name)
            
            with open(json_path, 'r', encoding='utf-8') as f:
                try:
                    data = json.load(f)
                except Exception:
                    continue
            
            # AffectNet+ keys can be uppercase or lowercase depending on the batch
            label_id = data.get("Human-Label", data.get("human-label", data.get("human_label")))
            
            if label_id is None or int(label_id) not in AFFECTNET_EMOTION_MAP:
                total_ignored += 1
                continue
                
            label_id = int(label_id)
            emotion_name = AFFECTNET_EMOTION_MAP[label_id]
            
            # Match JSON file to Image file
            base_image_name = json_name.replace('.json', '.jpg')
            img_path = os.path.join(images_dir, base_image_name)
            
            if not os.path.exists(img_path):
                # Fallback to PNG if JPG not found, just in case
                base_image_name = json_name.replace('.json', '.png')
                img_path = os.path.join(images_dir, base_image_name)
                if not os.path.exists(img_path):
                    continue
                
            img = cv2.imread(img_path)
            if img is None:
                continue
            
            img_h, img_w, _ = img.shape
            
            # Save untouched original image to Baseline
            baseline_save_dir = os.path.join(output_dir, "Baseline", args.split, emotion_name)
            os.makedirs(baseline_save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(baseline_save_dir, base_image_name), img)
            
            # Process MediaPipe
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(img_rgb)
            
            record = {
                "image_name": base_image_name,
                "split": args.split,
                "emotion_label": emotion_name,
                "image_path": img_path,
                "status": "FAILED",
                "center_x": -1, "center_y": -1,
                "hmd_width": -1, "hmd_height": -1, "hmd_angle": -1.0,
                "pupil_left_x": -1, "pupil_left_y": -1,
                "pupil_right_x": -1, "pupil_right_y": -1,
                "left_eye_width": -1, "right_eye_width": -1
            }
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                geom = calculate_geometry(landmarks, img_w, img_h)
                record.update(geom)
                record["status"] = "SUCCESS"
                total_success += 1
            else:
                total_failed += 1
                failed_images.append(f"{args.split},{emotion_name},{base_image_name},{img_path}")
            
            dataset_records.append(record)

    # Export Universal CSV
    df_results = pd.DataFrame(dataset_records)
    csv_output_path = os.path.join(meta_dir, f"landmarks_affectnet_{args.split}.csv")
    df_results.to_csv(csv_output_path, index=False)
    print(f"\n[OUTPUT] Consolidated geometry CSV saved to: {csv_output_path}")
    
    # Export Failure Log
    failure_log_path = os.path.join(meta_dir, f"failed_detections_affectnet_{args.split}.txt")
    with open(failure_log_path, "w", encoding="utf-8") as f:
        f.write("split,emotion,image_name,image_path\n")
        for line in failed_images:
            f.write(line + "\n")

    # Summary
    print(f"\n{'='*60}")
    print(f"--- EXTRACTION SUMMARY (OFFICIAL AFFECTNET+ - {args.split.upper()}) ---")
    print(f"{'='*60}")
    print(f"Successfully Detected (SUCCESS)      : {total_success}")
    print(f"Detection Failures (FAILED)          : {total_failed} -> Ready for Audit Studio!")
    print(f"Ignored (Classes 8, 9, 10)           : {total_ignored}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    run_extraction()