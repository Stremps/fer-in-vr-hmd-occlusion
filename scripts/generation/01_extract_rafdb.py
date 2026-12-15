import os
import math
import argparse
import pandas as pd
import numpy as np
import cv2
import mediapipe as mp
from tqdm import tqdm

# --- UNIVERSAL EMOTION MAPPING (Aligned with RAF-DB Official README) ---
# Maps official RAF-DB numerical IDs (1 to 7) directly to standardized English strings
RAFDB_EMOTION_MAP = {
    1: 'Surprise',
    2: 'Fear',
    3: 'Disgust',
    4: 'Happiness',
    5: 'Sadness',
    6: 'Anger',
    7: 'Neutral'
}

def parse_arguments():
    parser = argparse.ArgumentParser(description="Extract facial landmarks and geometric HMD parameters for OFFICIAL RAF-DB.")
    
    # Relative paths starting from the scripts/generation/ folder
    parser.add_argument("--input-dir", type=str, default=r"../../dataset/RAF-DB",
                        help="Root directory of the raw official RAF-DB dataset.")
    parser.add_argument("--output-dir", type=str, default=r"../../processed_datasets/RAF-DB",
                        help="Root directory where the Baseline images will be saved.")
    parser.add_argument("--meta-dir", type=str, default=r"../../data_meta",
                        help="Directory to save the generated CSV and failure logs.")
    parser.add_argument("--confidence", type=float, default=0.5,
                        help="MediaPipe face detection minimum confidence threshold.")
    
    parser.add_argument("--split", type=str, default="test", choices=["test", "train", "all"],
                        help="Dataset split to process: 'test' (benchmark default), 'train', or 'all'.")
    
    # NEW: Handle official RAF-DB image versions (Original vs Aligned)
    parser.add_argument("--image-type", type=str, default="aligned", choices=["aligned", "original"],
                        help="Which image set to use from the official RAF-DB 'Image' folder.")
    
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

def run_extraction():
    args = parse_arguments()
    
    input_dir = os.path.abspath(args.input_dir)
    output_dir = os.path.abspath(args.output_dir)
    meta_dir = os.path.abspath(args.meta_dir)
    
    os.makedirs(meta_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print("--- STARTING LANDMARK EXTRACTION: OFFICIAL RAF-DB ---")
    print(f"{'='*60}")
    print(f"[CONFIG] Input Dataset : {input_dir}")
    print(f"[CONFIG] Target Split  : {args.split.upper()}")
    print(f"[CONFIG] Image Type    : {args.image_type.upper()}")
    
    # Locate official label file
    label_file = os.path.join(input_dir, "EmoLabel", "list_partition_label.txt")
    if not os.path.exists(label_file):
        print(f"[FATAL ERROR] Official label file not found at: {label_file}")
        return

    # Load labels
    try:
        # File format: "image_name.jpg label" (separated by space)
        df_labels = pd.read_csv(label_file, sep=' ', header=None, names=['image', 'label'])
    except Exception as e:
        print(f"[ERROR] Could not read {label_file}: {e}")
        return

    # Filter split based on filename prefix (e.g., 'train_' or 'test_')
    if args.split != "all":
        df_labels = df_labels[df_labels['image'].str.startswith(args.split + "_")]

    mp_face_mesh = mp.solutions.face_mesh
    dataset_records = []
    failed_images = []
    
    total_success = 0
    total_failed = 0
    total_missing = 0

    # Determine image subfolder path based on user choice
    image_subfolder = os.path.join(input_dir, "Image", args.image_type)

    with mp_face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=args.confidence
    ) as face_mesh:

        for _, row in tqdm(df_labels.iterrows(), total=df_labels.shape[0], desc=f"Extracting RAF-DB"):
            base_image_name = row['image']
            label_id = int(row['label'])
            emotion_name = RAFDB_EMOTION_MAP.get(label_id, 'Unknown')
            
            # Identify split from filename ('test' or 'train')
            current_split = "test" if base_image_name.startswith("test_") else "train"
            
            # Format filename based on official README specification
            if args.image_type == "aligned":
                # official aligned images append '_aligned' before extension
                target_image_name = base_image_name.replace(".jpg", "_aligned.jpg")
            else:
                target_image_name = base_image_name
                
            img_path = os.path.join(image_subfolder, target_image_name)
            
            if not os.path.exists(img_path):
                total_missing += 1
                continue
                
            img = cv2.imread(img_path)
            if img is None:
                total_missing += 1
                continue
            
            img_h, img_w, _ = img.shape
            
            # Save untouched original image to Baseline
            baseline_save_dir = os.path.join(output_dir, "Baseline", current_split, emotion_name)
            os.makedirs(baseline_save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(baseline_save_dir, base_image_name), img)
            
            # Process MediaPipe
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(img_rgb)
            
            record = {
                "image_name": base_image_name, # Always store base name for consistency in output
                "split": current_split,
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
                failed_images.append(f"{current_split},{emotion_name},{base_image_name},{img_path}")
            
            dataset_records.append(record)

    # Export Universal CSV
    df_results = pd.DataFrame(dataset_records)
    csv_output_path = os.path.join(meta_dir, f"landmarks_rafdb_{args.split}.csv")
    df_results.to_csv(csv_output_path, index=False)
    print(f"\n[OUTPUT] Consolidated geometry CSV saved to: {csv_output_path}")
    
    # Export Failure Log
    failure_log_path = os.path.join(meta_dir, f"failed_detections_rafdb_{args.split}.txt")
    with open(failure_log_path, "w", encoding="utf-8") as f:
        f.write("split,emotion,image_name,image_path\n")
        for line in failed_images:
            f.write(line + "\n")

    # Summary
    print(f"\n{'='*60}")
    print(f"--- EXTRACTION SUMMARY (OFFICIAL RAF-DB - {args.split.upper()}) ---")
    print(f"{'='*60}")
    print(f"Successfully Detected (SUCCESS): {total_success}")
    print(f"Detection Failures (FAILED)    : {total_failed} -> Ready for Audit Studio!")
    print(f"Missing Files on Disk          : {total_missing}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    run_extraction()