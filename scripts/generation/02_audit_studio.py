import os
import math
import argparse
import pandas as pd
import numpy as np
import cv2

# --- GLOBAL STATE ---
clicked_points = []
state = "AUDIT" # States: 'AUDIT' or 'CLICKING'
geom = {}

def parse_arguments():
    parser = argparse.ArgumentParser(description="Interactive Audit Studio for HMD Occlusion.")
    parser.add_argument("--meta-dir", type=str, default=r"../../data_meta",
                        help="Directory where the extraction CSV is saved.")
    parser.add_argument("--dataset", type=str, default="rafdb", choices=["rafdb", "affectnet"],
                        help="Target dataset prefix (rafdb or affectnet).")
    parser.add_argument("--split", type=str, default="test", choices=["test", "train", "val", "all"],
                        help="Target split to annotate (defaults to 'test').")
    parser.add_argument("--only-failures", action="store_true",
                        help="Skip successful detections and only audit/fix FAILED images.")
    return parser.parse_args()

def calculate_manual_geometry(points):
    """Computes basic geometry from 4 clicks."""
    pt_left, pt_right, pt_pupil_l, pt_pupil_r = points
    
    x_left, y_left = pt_left['x'], pt_left['y']
    x_right, y_right = pt_right['x'], pt_right['y']
    
    x_center = int((x_left + x_right) / 2.0)
    y_center = int((y_left + y_right) / 2.0)
    
    skull_dist = math.hypot(x_right - x_left, y_right - y_left)
    hmd_width = int(skull_dist * 1.30)
    hmd_height = int(skull_dist * 0.70)
    
    angle_rad = math.atan2(y_right - y_left, x_right - x_left)
    hmd_angle = math.degrees(angle_rad)
    
    pupil_left_x, pupil_left_y = pt_pupil_l['x'], pt_pupil_l['y']
    pupil_right_x, pupil_right_y = pt_pupil_r['x'], pt_pupil_r['y']
    
    left_occluded = 1 if pt_pupil_l['occluded'] else 0
    right_occluded = 1 if pt_pupil_r['occluded'] else 0
    
    estimated_eye_width = int(skull_dist * 0.28)
    
    return {
        "center_x": x_center, "center_y": y_center,
        "hmd_width": hmd_width, "hmd_height": hmd_height,
        "hmd_angle": round(hmd_angle, 2),
        "pupil_left_x": pupil_left_x, "pupil_left_y": pupil_left_y,
        "pupil_right_x": pupil_right_x, "pupil_right_y": pupil_right_y,
        "left_eye_width": estimated_eye_width, "right_eye_width": estimated_eye_width,
        "left_eye_occluded": left_occluded, "right_eye_occluded": right_occluded,
        "left_eye_angle": round(hmd_angle, 2), 
        "right_eye_angle": round(hmd_angle, 2) 
    }

def draw_hud(canvas, img_name, emotion, current_idx, total_imgs, status, x_offset):
    """Draws the fixed text panel on the right side of the canvas."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    cv2.putText(canvas, f"Image: {current_idx}/{total_imgs}", (x_offset, 30), font, 0.7, (255, 255, 255), 2)
    cv2.putText(canvas, f"File : {img_name}", (x_offset, 60), font, 0.5, (200, 200, 200), 1)
    cv2.putText(canvas, f"Emot : {emotion}", (x_offset, 90), font, 0.6, (0, 255, 255), 2)
    
    status_color = (0, 255, 0) if "SUCCESS" in status else (0, 0, 255)
    cv2.putText(canvas, f"State: {status}", (x_offset, 120), font, 0.6, status_color, 2)
    
    if state == "AUDIT":
        cv2.putText(canvas, "--- AUDIT MODE (FINE TUNING) ---", (x_offset, 160), font, 0.6, (255, 100, 100), 2)
        cv2.putText(canvas, "[SPACE] Accept | [C] Clear | [S] Skip", (x_offset, 190), font, 0.5, (255, 255, 255), 1)
        cv2.putText(canvas, "[I/K/J/L] Move Entire Template", (x_offset, 220), font, 0.5, (255, 255, 255), 1)
        
        cv2.putText(canvas, "[W / X]   Scale HMD Box", (x_offset, 260), font, 0.5, (0, 255, 255), 1)
        cv2.putText(canvas, "[E / D]   Scale LEFT Eye", (x_offset, 290), font, 0.5, (0, 165, 255), 1)
        cv2.putText(canvas, "[R / F]   Scale RIGHT Eye", (x_offset, 315), font, 0.5, (0, 165, 255), 1)
        cv2.putText(canvas, "[T / G]   Rotate LEFT Eye", (x_offset, 345), font, 0.5, (255, 150, 255), 1)
        cv2.putText(canvas, "[Y / H]   Rotate RIGHT Eye", (x_offset, 370), font, 0.5, (255, 150, 255), 1)
        
    elif state == "CLICKING":
        cv2.putText(canvas, "--- CLICKING MODE ---", (x_offset, 180), font, 0.6, (0, 165, 255), 2)
        steps = ["1. Left Temple", "2. Right Temple", "3. Left Pupil", "4. Right Pupil"]
        for i, s in enumerate(steps):
            c = (0, 255, 0) if len(clicked_points) > i else (150, 150, 150)
            c = (0, 255, 255) if len(clicked_points) == i else c
            cv2.putText(canvas, s, (x_offset, 220 + (i*25)), font, 0.5, c, 1 if len(clicked_points) != i else 2)
        
        cv2.putText(canvas, "[L-Click] Normal Eye", (x_offset, 340), font, 0.5, (200, 200, 200), 1)
        cv2.putText(canvas, "[R-Click] Occluded Eye (Manual)", (x_offset, 365), font, 0.5, (200, 200, 200), 1)
        cv2.putText(canvas, "[O Key]   Skip Eye completely", (x_offset, 390), font, 0.5, (200, 200, 200), 1)
        
    cv2.putText(canvas, "[Q] Save and Quit", (x_offset, 450), font, 0.6, (0, 0, 255), 2)

def draw_canvas(original_img, img_name, emotion, current_idx, total_imgs, status, scale):
    """Creates a dynamically sized canvas based on the scaled image."""
    img_h, img_w = original_img.shape[:2]
    scaled_h, scaled_w = int(img_h * scale), int(img_w * scale)
    
    # Cálculos Dinâmicos de Janela
    canvas_y_offset = 40
    canvas_x_offset = 40
    hud_width = 450
    
    canvas_h = max(520, scaled_h + (canvas_y_offset * 2))
    canvas_w = scaled_w + canvas_x_offset + hud_width
    
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    scaled_img = cv2.resize(original_img, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
    
    if state == "AUDIT" and geom.get("center_x", -1) != -1:
        overlay = scaled_img.copy()
        
        cx = float(geom["center_x"] * scale)
        cy = float(geom["center_y"] * scale)
        hw = float(geom["hmd_width"] * scale)
        hh = float(geom["hmd_height"] * scale)
        hmd_angle = float(geom["hmd_angle"])
        
        # 1. Translucent HMD (Tarja Preta)
        rect = ((cx, cy), (hw, hh), hmd_angle)
        box = np.intp(cv2.boxPoints(rect))
        cv2.fillPoly(overlay, [box], (0, 0, 0))
        
        # 2. Translucent Eyes
        left_angle = float(geom.get("left_eye_angle", geom["hmd_angle"]))
        right_angle = float(geom.get("right_eye_angle", geom["hmd_angle"]))
        
        for side in ["left", "right"]:
            is_occluded = int(geom.get(f"{side}_eye_occluded", 0))
            px = int(geom[f"pupil_{side}_x"] * scale)
            py = int(geom[f"pupil_{side}_y"] * scale)
            pw = int(geom[f"{side}_eye_width"] * scale)
            ph = int(pw * 0.55)
            
            eye_angle = left_angle if side == "left" else right_angle
            
            if is_occluded == 0:
                cv2.ellipse(overlay, (px, py), (max(1, pw//2), max(1, ph//2)), eye_angle, 0, 360, (255, 255, 255), -1)
                cv2.circle(overlay, (px, py), max(2, int(pw*0.16)), (0, 0, 0), -1)
                cv2.circle(overlay, (px, py), 4, (0, 0, 255), -1)
            elif px > 0 and py > 0:
                cv2.circle(overlay, (px, py), 4, (255, 0, 255), -1)
            
        cv2.addWeighted(overlay, 0.5, scaled_img, 0.5, 0, scaled_img)
        
    elif state == "CLICKING":
        for i, pt in enumerate(clicked_points):
            if pt['x'] == -1 and pt['y'] == -1:
                continue
                
            color = (0, 255, 255) if i < 2 else ((255, 0, 255) if pt['occluded'] else (0, 0, 255))
            pt_x, pt_y = int(pt['x']*scale), int(pt['y']*scale)
            cv2.circle(scaled_img, (pt_x, pt_y), 4, color, -1)
            
            if i == 1:
                pt0_x, pt0_y = int(clicked_points[0]['x']*scale), int(clicked_points[0]['y']*scale)
                cv2.line(scaled_img, (pt0_x, pt0_y), (pt_x, pt_y), (0, 255, 255), 1)

    canvas[canvas_y_offset:canvas_y_offset+scaled_h, canvas_x_offset:canvas_x_offset+scaled_w] = scaled_img
    
    hud_x_start = canvas_x_offset + scaled_w + 30
    draw_hud(canvas, img_name, emotion, current_idx, total_imgs, status, hud_x_start)
    return canvas

def mouse_callback(event, x, y, flags, param):
    global clicked_points, state, geom
    
    if state != "CLICKING" or len(clicked_points) >= 4:
        return
        
    scale = param['scale']
    canvas_x_offset = param['offset_x']
    canvas_y_offset = param['offset_y']
    img_w, img_h = param['img_w'], param['img_h']
    
    real_x = int((x - canvas_x_offset) / scale)
    real_y = int((y - canvas_y_offset) / scale)
    
    if real_x < 0 or real_x >= img_w or real_y < 0 or real_y >= img_h:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append({'x': real_x, 'y': real_y, 'occluded': False})
    elif event == cv2.EVENT_RBUTTONDOWN:
        if len(clicked_points) >= 2:
            clicked_points.append({'x': real_x, 'y': real_y, 'occluded': True})
            
    if len(clicked_points) == 4:
        geom = calculate_manual_geometry(clicked_points)
        state = "AUDIT"

def run_studio():
    global state, clicked_points, geom
    args = parse_arguments()
    
    csv_file = os.path.join(args.meta_dir, f"landmarks_{args.dataset}_{args.split}.csv")
    if not os.path.exists(csv_file):
        print(f"[FATAL ERROR] CSV file not found: {csv_file}")
        return
        
    df = pd.read_csv(csv_file)
    
    if 'left_eye_occluded' not in df.columns: df['left_eye_occluded'] = 0
    if 'right_eye_occluded' not in df.columns: df['right_eye_occluded'] = 0
    if 'left_eye_angle' not in df.columns: df['left_eye_angle'] = df['hmd_angle']
    if 'right_eye_angle' not in df.columns: df['right_eye_angle'] = df['hmd_angle']
    
    if args.only_failures:
        indices_to_visit = df[df['status'] == 'FAILED'].index.tolist()
    else:
        indices_to_visit = df.index.tolist()

    total_imgs = len(indices_to_visit)
    print(f"\n[INFO] Audit Studio starting. {total_imgs} images loaded for auditing.")
    
    if total_imgs == 0:
        print("[CONGRATULATIONS] No images found for the selected criteria! Everything is audited.")
        return
    
    cv2.namedWindow("Audit Studio", cv2.WINDOW_AUTOSIZE)
    
    list_pos = 0
    while list_pos < total_imgs:
        idx = indices_to_visit[list_pos]
        row = df.loc[idx]
        img_path = row['image_path']
        img_name = row['image_name']
        emotion = row['emotion_label']
        status = row['status']
        
        if not os.path.exists(img_path):
            df.at[idx, 'status'] = 'MISSING'
            list_pos += 1
            continue
            
        original_img = cv2.imread(img_path)
        img_h, img_w = original_img.shape[:2]
        
        # Zoom Automático Flexível: RAF-DB(100) -> 4x | AffectNet+(224) -> 2x | HighRes(>450) -> 1x
        scale = max(1, int(450 / max(img_w, img_h)))
        
        cv2.setMouseCallback("Audit Studio", mouse_callback, param={
            'img_w': img_w, 'img_h': img_h, 
            'scale': scale, 'offset_x': 40, 'offset_y': 40
        })
        
        geom = {c: row[c] for c in df.columns if c not in ['image_name', 'split', 'emotion_label', 'image_path', 'status']}
        
        state = "CLICKING" if status == 'FAILED' else "AUDIT"
        clicked_points = []
        
        while True:
            canvas = draw_canvas(original_img, img_name, emotion, list_pos+1, total_imgs, status, scale)
            cv2.imshow("Audit Studio", canvas)
            
            key = cv2.waitKey(20) & 0xFF
            
            if key == 32: # SPACE
                if state == "AUDIT" and geom.get("center_x", -1) != -1:
                    for col, val in geom.items(): df.at[idx, col] = val
                    df.at[idx, 'status'] = 'MANUAL_SUCCESS' if status == 'FAILED' else 'AUDITED'
                    df.to_csv(csv_file, index=False)
                    list_pos += 1
                    break
                    
            elif key in [ord('c'), ord('C')]:
                state = "CLICKING"
                clicked_points = []
                geom = {"center_x": -1}
                
            elif key in [ord('s'), ord('S')] and key != 32: # SKIP
                df.at[idx, 'status'] = 'IGNORED'
                df.to_csv(csv_file, index=False)
                list_pos += 1
                break
                
            elif key in [ord('q'), ord('Q'), 27]: # QUIT
                df.to_csv(csv_file, index=False)
                cv2.destroyAllWindows()
                print("\n[SYSTEM] Progress saved. Studio closed.")
                return
                
            if state == "CLICKING":
                if key in [ord('o'), ord('O')]:
                    if len(clicked_points) == 2 or len(clicked_points) == 3:
                        clicked_points.append({'x': -1, 'y': -1, 'occluded': 1})
                        if len(clicked_points) == 4:
                            geom = calculate_manual_geometry(clicked_points)
                            state = "AUDIT"

            elif state == "AUDIT":
                if key in [ord('i'), ord('I')]: 
                    geom['center_y'] -= 1; geom['pupil_left_y'] -= 1; geom['pupil_right_y'] -= 1
                elif key in [ord('k'), ord('K')]: 
                    geom['center_y'] += 1; geom['pupil_left_y'] += 1; geom['pupil_right_y'] += 1
                elif key in [ord('j'), ord('J')]: 
                    geom['center_x'] -= 1; geom['pupil_left_x'] -= 1; geom['pupil_right_x'] -= 1
                elif key in [ord('l'), ord('L')]: 
                    geom['center_x'] += 1; geom['pupil_left_x'] += 1; geom['pupil_right_x'] += 1
                
                elif key in [ord('w'), ord('W')]: 
                    geom['hmd_width'] += 2; geom['hmd_height'] += 2
                elif key in [ord('x'), ord('X')]: 
                    geom['hmd_width'] = max(10, geom['hmd_width'] - 2); geom['hmd_height'] = max(10, geom['hmd_height'] - 2)
                    
                elif key in [ord('e'), ord('E')]: 
                    geom['left_eye_width'] += 1
                elif key in [ord('d'), ord('D')]: 
                    geom['left_eye_width'] = max(2, geom['left_eye_width'] - 1)

                elif key in [ord('r'), ord('R')]: 
                    geom['right_eye_width'] += 1
                elif key in [ord('f'), ord('F')]: 
                    geom['right_eye_width'] = max(2, geom['right_eye_width'] - 1)
                    
                elif key in [ord('t'), ord('T')]: 
                    geom['left_eye_angle'] -= 2.0
                elif key in [ord('g'), ord('G')]: 
                    geom['left_eye_angle'] += 2.0

                elif key in [ord('y'), ord('Y')]: 
                    geom['right_eye_angle'] -= 2.0
                elif key in [ord('h'), ord('H')]: 
                    geom['right_eye_angle'] += 2.0

    cv2.destroyAllWindows()
    print("\n[SUMMARY] Audit completed for all images!")

if __name__ == "__main__":
    run_studio()