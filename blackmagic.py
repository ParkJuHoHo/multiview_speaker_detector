import cv2
import math
import json
import os
import sys
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque

CONFIG_FILE = 'config.json'
MODEL_FILE = 'face_landmarker.task'

default_config = {
    "cam_index": 0,
    "rois": [
       {"name": "CAM 1", "y": [540, 810], "x": [0, 480]},
               {"name": "CAM 2", "y": [540, 810], "x": [480, 960]},
               {"name": "CAM 3", "y": [540, 810], "x": [960, 1440]},
               {"name": "CAM 4", "y": [540, 810], "x": [1440, 1920]}
    ],
    "params": {
        "MAX_MISSING": 15,
        "SPEAKING_THRESHOLD": 2.5,
        "LIP_BUFFER_SIZE": 4,
        "SPEAKING_HOLD_FRAMES": 10, 
        "min_dist": 250
    }
}

def load_config():
    print("⚙️  Loading configuration...")
    if not os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(default_config, f, indent=4)
        print("✅ Created new config.json with default settings.")
        return default_config
    with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
        config = json.load(f)
        if "SPEAKING_HOLD_FRAMES" not in config["params"]:
            config["params"]["SPEAKING_HOLD_FRAMES"] = 10
        print("✅ Configuration loaded successfully.")
        return config

def save_config(config):
    with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4)
    print("💾 Settings saved to config.json!")

print("\n" + "="*60)
print(" 🎙️ AI SPEAKING DETECTOR - INITIALIZATION SEQUENCE")
print("="*60)

config = load_config()

print("\n🔍 Scanning for available video devices...")
available_cams = []
for i in range(6):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap.isOpened():
        available_cams.append(i)
        cap.release()

if available_cams:
    print(f"✅ Found available devices: {available_cams}")
else:
    print("❌ No cameras or capture boards found. Please check connections.")

print(f"\nCurrent Camera Index is [{config['cam_index']}].")
user_input = input("👉 Enter new number to change (or press Enter to keep): ")

if user_input.strip().isdigit():
    config["cam_index"] = int(user_input.strip())
    save_config(config)
    print(f"✅ Camera Index changed to {config['cam_index']}.")
else:
    print(f"✅ Proceeding with Camera Index {config['cam_index']}.")

print("\n" + "="*60)
print("🧠 CHECKING AI MODEL")
print("="*60)

if not os.path.exists(MODEL_FILE):
    print(f"❌ ERROR: Model file '{MODEL_FILE}' is missing!")
    print("   Please ensure the .task file is in the same folder as this .exe")
    input("\nPress Enter to exit...")
    sys.exit(1)
else:
    print(f"✅ Found model file: {MODEL_FILE}")

print("⏳ Loading AI Model into memory (This may take a few seconds)...")
base_options = python.BaseOptions(model_asset_path=MODEL_FILE)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=5, 
    min_face_detection_confidence=0.5, 
    min_face_presence_confidence=0.5)

detector = vision.FaceLandmarker.create_from_options(options)
print("✅ AI Model loaded successfully!")

print("\n" + "="*60)
print(f"🎥 STARTING CAMERA CAPTURE (INDEX: {config['cam_index']})")
print("="*60)

cap = cv2.VideoCapture(config["cam_index"])
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print(f"❌ ERROR: Cannot receive live signal from Camera {config['cam_index']}.")
    print("   The device might be in use by another program (e.g., OBS, Zoom).")
    input("\nPress Enter to exit...")
    sys.exit(1)

print("✅ Camera started! Launching UI window...")

cam_rois = config["rois"]
tracks = {i: {} for i in range(4)}
next_track_id = {i: 0 for i in range(4)}

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print(f"❌ Camera signal lost unexpectedly.")
        break
        
    for i, roi in enumerate(cam_rois):
        start_y, end_y = roi["y"]
        start_x, end_x = roi["x"]
        
        cv2.rectangle(frame, (start_x, start_y), (end_x, end_y), (255, 0, 0), 2)
        
        pip_frame = frame[start_y:end_y, start_x:end_x]
        pip_h, pip_w = pip_frame.shape[:2]

        if pip_h <= 0 or pip_w <= 0:
            continue

        scale_factor = 2.0
        scaled_pip = cv2.resize(pip_frame, (0, 0), fx=scale_factor, fy=scale_factor)
        sc_h, sc_w = scaled_pip.shape[:2]

        rgb_pip = cv2.cvtColor(scaled_pip, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_pip)
        
        detection_result = detector.detect(mp_image)
        current_detections = []
        
        if detection_result.face_landmarks:
            for face_landmarks in detection_result.face_landmarks:
                upper_lip = face_landmarks[13]
                lower_lip = face_landmarks[14]
                
                ux = int((upper_lip.x * sc_w) / scale_factor)
                uy = int((upper_lip.y * sc_h) / scale_factor)
                lx = int((lower_lip.x * sc_w) / scale_factor)
                ly = int((lower_lip.y * sc_h) / scale_factor)
                
                current_distance = math.hypot(lx - ux, ly - uy)
                
                x_min = int((min([lm.x for lm in face_landmarks]) * sc_w) / scale_factor)
                y_min = int((min([lm.y for lm in face_landmarks]) * sc_h) / scale_factor)
                x_max = int((max([lm.x for lm in face_landmarks]) * sc_w) / scale_factor)
                y_max = int((max([lm.y for lm in face_landmarks]) * sc_h) / scale_factor)

                box_w = x_max - x_min
                box_h = y_max - y_min
                pad_x = int(box_w * 0.18)
                pad_y = int(box_h * 0.18)

                x_min = max(0, x_min - pad_x)
                y_min = max(0, y_min - pad_y)
                x_max = min(pip_w, x_max + pad_x)
                y_max = min(pip_h, y_max + pad_y)

                abs_x_min = x_min + start_x
                abs_y_min = y_min + start_y
                abs_x_max = x_max + start_x
                abs_y_max = y_max + start_y
                
                current_detections.append( ((abs_x_min, abs_y_min, abs_x_max, abs_y_max), current_distance) )

        matched_track_ids = set()
        threshold = config["params"]["SPEAKING_THRESHOLD"]
        spk_hold_max = config["params"]["SPEAKING_HOLD_FRAMES"]
        
        for det_bbox, det_lip in current_detections:
            det_cx = (det_bbox[0] + det_bbox[2]) / 2
            det_cy = (det_bbox[1] + det_bbox[3]) / 2
            
            best_id = None
            min_dist = config["params"]["min_dist"]
            
            for tid, track in tracks[i].items():
                if tid in matched_track_ids:
                    continue
                
                tb = track['bbox']
                tcx = (tb[0] + tb[2]) / 2
                tcy = (tb[1] + tb[3]) / 2
                dist = math.hypot(det_cx - tcx, det_cy - tcy)
                
                if dist < min_dist:
                    min_dist = dist
                    best_id = tid
                    
            if best_id is not None:
                matched_track_ids.add(best_id)
                tracks[i][best_id]['bbox'] = det_bbox
                tracks[i][best_id]['lip'].append(det_lip)
                tracks[i][best_id]['missing'] = 0
                
                if len(tracks[i][best_id]['lip']) == tracks[i][best_id]['lip'].maxlen:
                    delta = max(tracks[i][best_id]['lip']) - min(tracks[i][best_id]['lip'])
                    tracks[i][best_id]['delta'] = delta
                    
                    if delta > threshold:
                        tracks[i][best_id]['spk_hold'] = spk_hold_max
                        tracks[i][best_id]['speaking'] = True
                    else:
                        if tracks[i][best_id]['spk_hold'] > 0:
                            tracks[i][best_id]['spk_hold'] -= 1
                            tracks[i][best_id]['speaking'] = True
                        else:
                            tracks[i][best_id]['speaking'] = False
            else:
                new_id = next_track_id[i]
                tracks[i][new_id] = {
                    'bbox': det_bbox,
                    'lip': deque([det_lip], maxlen=config["params"]["LIP_BUFFER_SIZE"]), 
                    'missing': 0,
                    'speaking': False,
                    'spk_hold': 0, 
                    'delta': 0.0
                }
                matched_track_ids.add(new_id)
                next_track_id[i] += 1
                
        for tid in list(tracks[i].keys()):
            if tid not in matched_track_ids:
                tracks[i][tid]['missing'] += 1
                tracks[i][tid]['speaking'] = False 
                tracks[i][tid]['spk_hold'] = 0
                tracks[i][tid]['delta'] = 0.0
                
                if tracks[i][tid]['missing'] > config["params"]["MAX_MISSING"]:
                    del tracks[i][tid]
                    
        for tid, track in tracks[i].items():
            x1, y1, x2, y2 = track['bbox']
            is_speaking = track['speaking']
            val_delta = track.get('delta', 0.0)
            
            box_color = (0, 255, 0) if is_speaking else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 4 if is_speaking else 2)
            
            bar_w = x2 - x1
            bar_h = 10
            bar_y = y2 + 8
            
            max_vis = max(10.0, threshold * 2.0)
            
            cv2.rectangle(frame, (x1, bar_y), (x2, bar_y + bar_h), (50, 50, 50), -1)
            fill_w = int(bar_w * (min(val_delta / max_vis, 1.0) if max_vis > 0 else 0))
            cv2.rectangle(frame, (x1, bar_y), (x1 + fill_w, bar_y + bar_h), (0, 255, 255), -1) 
            
            thr_w = int(bar_w * (threshold / max_vis))
            thr_x = x1 + thr_w
            cv2.line(frame, (thr_x, bar_y - 2), (thr_x, bar_y + bar_h + 2), (0, 0, 255), 2)
            
            status_text = f"Mov: {val_delta:.1f} | Thr: {threshold:.1f}"
            cv2.putText(frame, status_text, (x1, bar_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color, 1)

    title_text = "AI SPEAKING DETECTOR"
    title_font = cv2.FONT_HERSHEY_DUPLEX
    title_scale = 1.3
    title_thick = 2
    (title_w, title_h), _ = cv2.getTextSize(title_text, title_font, title_scale, title_thick)
    title_x = (1920 - title_w) // 2
    
    cv2.putText(frame, title_text, (title_x, 45), title_font, title_scale, (0, 0, 0), title_thick + 3)
    cv2.putText(frame, title_text, (title_x, 45), title_font, title_scale, (255, 255, 255), title_thick)

    ui_text = (f"Sens(W/S): {config['params']['SPEAKING_THRESHOLD']:.1f} | "
               f"Spk Hold(Z/X): {config['params']['SPEAKING_HOLD_FRAMES']} | "
               f"Box Hold(A/D): {config['params']['MAX_MISSING']} | "
               f"Save(K)")
    ui_font = cv2.FONT_HERSHEY_SIMPLEX
    ui_scale = 0.8
    ui_thick = 2
    (ui_w, ui_h), _ = cv2.getTextSize(ui_text, ui_font, ui_scale, ui_thick)
    ui_x = (1920 - ui_w) // 2
    
    cv2.putText(frame, ui_text, (ui_x, 85), ui_font, ui_scale, (0, 0, 0), ui_thick + 3)
    cv2.putText(frame, ui_text, (ui_x, 85), ui_font, ui_scale, (0, 255, 255), ui_thick)

    cv2.imshow('Live Multiview Assistant (Multi-Face)', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('w'):
        config["params"]["SPEAKING_THRESHOLD"] += 0.1
    elif key == ord('s'):
        config["params"]["SPEAKING_THRESHOLD"] = max(0.1, config["params"]["SPEAKING_THRESHOLD"] - 0.1)
    elif key == ord('x'):
        config["params"]["SPEAKING_HOLD_FRAMES"] += 1
    elif key == ord('z'):
        config["params"]["SPEAKING_HOLD_FRAMES"] = max(0, config["params"]["SPEAKING_HOLD_FRAMES"] - 1)
    elif key == ord('d'):
        config["params"]["MAX_MISSING"] += 1
    elif key == ord('a'):
        config["params"]["MAX_MISSING"] = max(1, config["params"]["MAX_MISSING"] - 1)
    elif key == ord('k'):
        save_config(config)

print("\n" + "="*60)
print("🛑 PROGRAM SHUTDOWN")
print("="*60)
cap.release()
cv2.destroyAllWindows()
