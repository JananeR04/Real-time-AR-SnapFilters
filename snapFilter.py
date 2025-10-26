
import cv2
import mediapipe as mp
import numpy as np
import sys 

# Initialize mediapipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1, 
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)

# ----------------- 1. LOAD ALL ASSETS WITH ERROR CHECKING -----------------
glasses = cv2.imread("glasses.png", cv2.IMREAD_UNCHANGED)
hat = cv2.imread("cap.png", cv2.IMREAD_UNCHANGED) 
beard = cv2.imread("beard.png", cv2.IMREAD_UNCHANGED) 

# Print warnings if assets are missing
if glasses is None:
    print("WARNING: Could not load 'glasses.png'. Filter 1 will be unavailable.")
if hat is None:
    print("WARNING: Could not load 'cap.png'. Filter 2 will be unavailable.")
if beard is None:
    print("WARNING: Could not load 'beard.png'. Filter 3 will be unavailable.")

# --- INITIALIZATION: Start with Filter 0 (No Filter) ---
current_filter_index = 0 

# ----------------- 2. OPTIMIZED AND CORRECTED OVERLAY FUNCTION -----------------
def overlay_image(bg, fg, x, y, w, h):
    """
    Overlays a transparent foreground image (fg) onto a background image (bg)
    at position (x, y) with size (w, h). Includes CV_64F error fix.
    """
    if fg is None:
        return bg
        
    fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_AREA)

    y1, y2 = max(0, y), min(bg.shape[0], y + h)
    x1, x2 = max(0, x), min(bg.shape[1], x + w)
    
    fg_y1 = max(0, -y)
    fg_y2 = fg_y1 + (y2 - y1)
    fg_x1 = max(0, -x)
    fg_x2 = fg_x1 + (x2 - x1)
    
    if y2 <= y1 or x2 <= x1:
        return bg

    roi = bg[y1:y2, x1:x2]
    
    if fg.shape[2] != 4:
        bg[y1:y2, x1:x2] = fg[fg_y1:fg_y2, fg_x1:fg_x2, :3]
        return bg

    fg_bgr = fg[fg_y1:fg_y2, fg_x1:fg_x2, :3]
    alpha = (fg[fg_y1:fg_y2, fg_x1:fg_x2, 3] / 255.0).astype(np.float32) 
    alpha_bgr = cv2.cvtColor(alpha, cv2.COLOR_GRAY2BGR)

    blended_roi = roi.astype(np.float32) * (1 - alpha_bgr) + fg_bgr.astype(np.float32) * alpha_bgr
    bg[y1:y2, x1:x2] = blended_roi.astype(np.uint8)
    
    return bg

# Start webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    sys.exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1) 
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        face_landmarks = result.multi_face_landmarks[0]
        h, w, c = frame.shape
        
        # Landmarks for eyes (33: Left Eye, 263: Right Eye)
        left_eye = face_landmarks.landmark[33]
        right_eye = face_landmarks.landmark[263]

        x1, y1 = int(left_eye.x * w), int(left_eye.y * h)
        x2, y2 = int(right_eye.x * w), int(right_eye.y * h)
        
        eye_distance = abs(x2 - x1)

        # ----------------- 3. CONDITIONAL FILTER PLACEMENT LOGIC -----------------
        
        if current_filter_index == 1 and glasses is not None:
            # --- FILTER 1: GLASSES LOGIC ---
            overlay_w = int(2.0 * eye_distance) 
            overlay_h = int(overlay_w * glasses.shape[0] / glasses.shape[1])
            x = int((x1 + x2) / 2 - overlay_w / 2)
            y = int((y1 + y2) / 2 - overlay_h * 0.35) 
            frame = overlay_image(frame, glasses, x, y, overlay_w, overlay_h)
            
        elif current_filter_index == 2 and hat is not None: 
            # --- FILTER 2: CAP LOGIC ---
            top_head = face_landmarks.landmark[10] 
            top_x, top_y = int(top_head.x * w), int(top_head.y * h)
            
            overlay_w = int(3.0 * eye_distance) 
            overlay_h = int(overlay_w * hat.shape[0] / hat.shape[1]) 
            
            x = int(top_x - overlay_w / 2)
            y = int(top_y - overlay_h * 0.9) 
            frame = overlay_image(frame, hat, x, y, overlay_w, overlay_h) 
            
        elif current_filter_index == 3 and beard is not None: 
            # --- FILTER 3: BEARD LOGIC (AGGRESSIVE UNIVERSAL SCALING & PERFECT PLACEMENT) ---
            
            # 1. Calculate Face Width (Universal Scaling Base)
            left_face_side = face_landmarks.landmark[361]
            right_face_side = face_landmarks.landmark[132]
            
            x_face_left = int(left_face_side.x * w)
            x_face_right = int(right_face_side.x * w)
            face_width = abs(x_face_right - x_face_left)
            
            # 2. Set width: AGGRESSIVELY INCREASED to 2.0x face width for maximum coverage
            overlay_w = int(2.0 * face_width) # <-- Extreme scaling for broad fit
            overlay_h = int(overlay_w * beard.shape[0] / beard.shape[1])
            
            # 3. Anchor to Landmark 17 (Bottom Lip Center)
            bottom_lip = face_landmarks.landmark[17]
            lip_x, lip_y = int(bottom_lip.x * w), int(bottom_lip.y * h)
            
            # X: Center the beard using the lip's X-coordinate
            x = int(lip_x - overlay_w / 2)
            
            # Y: Final Vertical Position (45% lift for correct height under the lip)
            y = int(lip_y - overlay_h * 0.45) 
            
            frame = overlay_image(frame, beard, x, y, overlay_w, overlay_h)
    
    # Display the resulting frame
    cv2.imshow(f"SnapFilter - Active: {current_filter_index}", frame)
    
    # Check for key presses
    key = cv2.waitKey(1) & 0xFF
    
    if key == 27: # ESC key
        break
    
    # --- KEY PRESS FILTER SWITCHING LOGIC ---
    elif key == ord('1'):
        current_filter_index = 1
        print("Switched to Filter 1: Glasses")
    elif key == ord('2'):
        current_filter_index = 2
        print("Switched to Filter 2: Cap")
    elif key == ord('3'):
        current_filter_index = 3
        print("Switched to Filter 3: Beard")
    elif key == ord('0'): 
        current_filter_index = 0
        print("Switched to Filter 0: No Filter")

# Cleanup
cap.release()
cv2.destroyAllWindows()