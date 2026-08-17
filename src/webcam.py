# ═══════════════════════════════════════════════════════════
# REAL-TIME STUDENT ATTENTIVENESS DETECTION — WEBCAM DEMO
# ═══════════════════════════════════════════════════════════

import cv2
import numpy as np
import torch
import torch.nn as nn
import time
import os
import sys
import warnings
warnings.filterwarnings('ignore')

from torchvision import transforms
from PIL import Image as PILImage
from skimage.feature import local_binary_pattern
from facenet_pytorch import InceptionResnetV1
import dlib
from imutils import face_utils
from scipy.spatial import distance as dist
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler



BASE = os.path.dirname(os.path.abspath(__file__))
EMOTION_MODEL_PATH = f"{BASE}/emotion_best_v3.pth"
XGBOOST_MODEL_PATH = f"{BASE}/attention_model.json"
SCALER_MEAN_PATH   = f"{BASE}/scaler_mean.npy"
SCALER_SCALE_PATH  = f"{BASE}/scaler_scale.npy"
LANDMARK_PATH      = f"{BASE}/shape_predictor_68_face_landmarks.dat"
# ════════════════════════════════════════════════════════════

DEVICE   = torch.device("cpu")  # use CPU for stability on Mac
IMG_SIZE = 112
CLASSES  = ['angry','disgust','fear','happy','neutral','sad','surprise']
EAR_THRESHOLD = 0.20
YAR_THRESHOLD = 0.80
ATTENTION_LABELS = {
    0: ("NOT ATTENTIVE",    (0,   0,   255)),
    1: ("MODERATE",         (0,   165, 255)),
    2: ("HIGHLY ATTENTIVE", (0,   200, 0  )),
}

# ════════════════════════════════════════════════════════════
# MODEL DEFINITION
# ════════════════════════════════════════════════════════════
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels//reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels//reduction, channels, 1, bias=False))
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        return x * self.sigmoid(
            self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))

class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv    = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg  = x.mean(dim=1, keepdim=True)
        mx,_ = x.max(dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))

class EmotionModel(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        face_net_raw = InceptionResnetV1(pretrained='vggface2')
        face_net_lbp = InceptionResnetV1(pretrained='vggface2')
        def make_stream(fn):
            return nn.Sequential(
                fn.conv2d_1a, fn.conv2d_2a, fn.conv2d_2b,
                fn.maxpool_3a, fn.conv2d_3b, fn.conv2d_4a,
                fn.conv2d_4b, fn.repeat_1,  fn.mixed_6a,
                fn.repeat_2,  fn.mixed_7a,  fn.repeat_3,
                fn.block8,    fn.avgpool_1a)
        self.raw_stream = make_stream(face_net_raw)
        self.lbp_stream = make_stream(face_net_lbp)
        C = 1792
        self.fusion = nn.Sequential(
            nn.Flatten(), nn.Linear(C*2,C),
            nn.ReLU(inplace=True), nn.BatchNorm1d(C))
        self.attention_fc = nn.Sequential(
            nn.Linear(C,C//16), nn.ReLU(),
            nn.Linear(C//16,C), nn.Sigmoid())
        self.classifier = nn.Sequential(
            nn.Dropout(0.45), nn.Linear(C,768),
            nn.ReLU(inplace=True), nn.BatchNorm1d(768),
            nn.Dropout(0.35), nn.Linear(768,256),
            nn.ReLU(inplace=True), nn.BatchNorm1d(256),
            nn.Dropout(0.2),  nn.Linear(256, num_classes))
    def forward(self, raw_img, lbp_img):
        f1 = self.raw_stream(raw_img).view(raw_img.size(0), -1)
        f2 = self.lbp_stream(lbp_img).view(lbp_img.size(0), -1)
        fused = self.fusion(torch.cat([f1, f2], dim=1))
        return self.classifier(fused * self.attention_fc(fused))

# ════════════════════════════════════════════════════════════
# LOAD MODELS
# ════════════════════════════════════════════════════════════
def load_all_models():
    print("Loading models...")

    # Check all files
    for path, name in [
        (EMOTION_MODEL_PATH, "Emotion model (.pth)"),
        (XGBOOST_MODEL_PATH, "XGBoost model (.json)"),
        (SCALER_MEAN_PATH,   "Scaler mean (.npy)"),
        (SCALER_SCALE_PATH,  "Scaler scale (.npy)"),
        (LANDMARK_PATH,      "dlib landmarks (.dat)"),
    ]:
        if not os.path.exists(path):
            print(f"❌ {name} not found: {path}")
            sys.exit(1)
        else:
            print(f"  ✓ Found: {os.path.basename(path)}")

    # Emotion model
    print("\n  Loading emotion model...")
    emotion_model = EmotionModel(num_classes=7).to(DEVICE)
    ckpt = torch.load(EMOTION_MODEL_PATH, map_location=DEVICE)
    emotion_model.load_state_dict(ckpt["model_state"])
    emotion_model.eval()
    print(f"  ✅ Emotion model | Accuracy: {ckpt['best_acc']:.2f}%")

    # XGBoost
    print("  Loading XGBoost model...")
    att_model = XGBClassifier()
    att_model.load_model(XGBOOST_MODEL_PATH)
    print("  ✅ XGBoost loaded")

    # Scaler
    print("  Loading scaler...")
    scaler        = StandardScaler()
    scaler.mean_  = np.load(SCALER_MEAN_PATH)
    scaler.scale_ = np.load(SCALER_SCALE_PATH)
    print("  ✅ Scaler loaded")

    # dlib
    print("  Loading dlib...")
    detector  = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(LANDMARK_PATH)
    print("  ✅ dlib loaded")

    print("\n✅ All models ready!\n")
    return emotion_model, att_model, scaler, detector, predictor

# ════════════════════════════════════════════════════════════
# TRANSFORMS
# ════════════════════════════════════════════════════════════
base_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3,[0.5]*3)])

def lbp_to_tensor(pil_img):
    img_np = np.array(pil_img.resize((IMG_SIZE,IMG_SIZE)).convert("RGB"))
    gray   = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    lbp    = local_binary_pattern(gray.astype(np.uint8), 8, 1, method='uniform')
    mx     = lbp.max()
    lbp    = ((lbp/mx)*255).astype(np.uint8) if mx>0 else lbp.astype(np.uint8)
    t      = torch.from_numpy(
        np.stack([lbp]*3,2).astype(np.float32)/255.0).permute(2,0,1)
    return transforms.Normalize([0.5]*3,[0.5]*3)(t)

def get_emotion_scores(emotion_model, face_bgr):
    """Get 7 emotion scores — returns default neutral if fails"""
    default = {c: 0.0 for c in CLASSES}
    default['neutral'] = 1.0

    if face_bgr is None or face_bgr.size == 0:
        return default
    try:
        # Ensure minimum size
        if face_bgr.shape[0] < 20 or face_bgr.shape[1] < 20:
            return default
        # Resize to standard size
        face_resized = cv2.resize(face_bgr, (112, 112))
        pil_img      = PILImage.fromarray(
            cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB))
        raw_tensor   = base_tf(pil_img).unsqueeze(0).to(DEVICE)
        lbp_tensor   = lbp_to_tensor(pil_img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            scores = emotion_model(raw_tensor, lbp_tensor).squeeze(0).cpu().numpy()
        return {cls: float(scores[i]) for i,cls in enumerate(CLASSES)}
    except Exception as e:
        return default  # never return None — always return something

# ════════════════════════════════════════════════════════════
# LANDMARK INDICES
# ════════════════════════════════════════════════════════════
(LS,LE) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(RS,RE) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

MODEL_PTS = np.array([
    (0,0,0),(0,-330,-65),(-225,170,-135),
    (225,170,-135),(-150,-150,-125),(150,-150,-125)
], dtype=np.float64)

def get_ear(eye):
    A = dist.euclidean(eye[1],eye[5])
    B = dist.euclidean(eye[2],eye[4])
    C = dist.euclidean(eye[0],eye[3])
    return (A+B)/(2.0*C) if C>0 else 0.0

# ════════════════════════════════════════════════════════════
# FEATURE EXTRACTION — FOR 1920x1080
# ════════════════════════════════════════════════════════════
def extract_all_features(frame, emotion_model, detector, predictor):
    try:
        h_orig, w_orig = frame.shape[:2]

        # Step 1: Resize to 640x360 for fast face detection
        DETECT_W, DETECT_H = 640, 360
        small  = cv2.resize(frame, (DETECT_W, DETECT_H))
        gray   = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        rects  = detector(gray, 1)

        if not rects:
            return None, None

        rect   = max(rects, key=lambda r: r.width()*r.height())

        # Step 2: Scale factors
        sx = w_orig / DETECT_W
        sy = h_orig / DETECT_H

        # Step 3: Get landmarks on small frame, scale back
        shape_s = face_utils.shape_to_np(predictor(gray, rect))
        shape   = shape_s.copy().astype(float)
        shape[:,0] *= sx
        shape[:,1] *= sy
        shape = shape.astype(int)

        # Step 4: EAR
        ear = (get_ear(shape[LS:LE]) + get_ear(shape[RS:RE])) / 2.0

        # Step 5: YAR
        mouth = shape[48:68]
        inner = mouth[12:20]
        D     = dist.euclidean(inner[4], inner[0])
        yar   = (dist.euclidean(inner[1],inner[7]) +
                 dist.euclidean(inner[2],inner[6]) +
                 dist.euclidean(inner[3],inner[5])) / D if D > 0 else 0.0

        # Step 6: Head pose on original frame
        ipts = np.array([
            shape[30], shape[8],  shape[36],
            shape[45], shape[48], shape[54]
        ], dtype=np.float64)
        cm   = np.array([[w_orig,0,w_orig/2],[0,w_orig,h_orig/2],[0,0,1]],
                        dtype=np.float64)
        ok,rv,_ = cv2.solvePnP(MODEL_PTS, ipts, cm, np.zeros((4,1)),
                                flags=cv2.SOLVEPNP_ITERATIVE)
        ax, ay = 0.0, 0.0
        if ok:
            rm,_ = cv2.Rodrigues(rv)
            _,_,_,_,_,_,ea = cv2.decomposeProjectionMatrix(
                cv2.hconcat([rm, np.zeros((3,1))]))
            ax = float(np.array(ea[0]).flatten()[0])
            ay = float(np.array(ea[1]).flatten()[0])
            # Normalize extreme angles
            if abs(ax) > 90: ax = ax - np.sign(ax)*180
            if abs(ay) > 90: ay = ay - np.sign(ay)*180

        # Step 7: Face crop from ORIGINAL frame (scaled coordinates)
        x1 = max(0,    int(rect.left()  * sx) - 20)
        y1 = max(0,    int(rect.top()   * sy) - 20)
        x2 = min(w_orig, int(rect.right() * sx) + 20)
        y2 = min(h_orig, int(rect.bottom()* sy) + 20)
        face_crop = frame[y1:y2, x1:x2]

        # Step 8: Emotions — never returns None now
        emo = get_emotion_scores(emotion_model, face_crop)

        # Step 9: Build feature vector
        features = np.array([[
            round(ear,4), round(yar,4), round(ax,4), round(ay,4),
            emo['angry'],   emo['disgust'], emo['fear'],
            emo['happy'],   emo['neutral'], emo['sad'], emo['surprise']
        ]])

        # Scaled rect for drawing on original frame
        class ScaledRect:
            def left(s):   return int(rect.left()   * sx)
            def top(s):    return int(rect.top()    * sy)
            def right(s):  return int(rect.right()  * sx)
            def bottom(s): return int(rect.bottom() * sy)

        return features, {
            "ear": ear, "yar": yar,
            "ax":  ax,  "ay":  ay,
            "emotions": emo,
            "rect": ScaledRect(),
            "top_emotion": max(emo, key=emo.get)
        }

    except Exception as e:
        print(f"Feature extraction error: {e}")
        return None, None

# ════════════════════════════════════════════════════════════
# DRAW DASHBOARD
# ════════════════════════════════════════════════════════════
def draw_dashboard(frame, info, att_label, att_color, fps):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (w-290,0), (w,h), (15,15,15), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    px = w - 280

    cv2.putText(frame, "ATTENTIVENESS DETECTOR",
                (px,25), cv2.FONT_HERSHEY_SIMPLEX, 0.5,(150,150,150),1)

    label = att_label if att_label else "DETECTING..."
    color = att_color if att_color else (200,200,200)
    cv2.putText(frame, label,
                (px,58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    bar_w  = 265
    levels = {"NOT ATTENTIVE":1,"MODERATE":2,"HIGHLY ATTENTIVE":3}
    level  = levels.get(att_label, 0)
    fill   = int(bar_w * level / 3)
    cv2.rectangle(frame, (px,65), (px+bar_w,82), (50,50,50), -1)
    if fill > 0:
        cv2.rectangle(frame, (px,65), (px+fill,82), color, -1)

    if info is None:
        cv2.putText(frame, "No face detected",
                    (px,110), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,(0,0,255),2)
        cv2.putText(frame, f"FPS: {fps:.1f}",
                    (px,h-15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,(120,120,120),1)
        return frame

    y = 105
    ear_col = (0,0,255) if info["ear"] < EAR_THRESHOLD else (180,180,180)
    yar_col = (0,0,255) if info["yar"] > YAR_THRESHOLD else (180,180,180)
    cv2.putText(frame, f"EAR : {info['ear']:.3f}",
                (px,y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ear_col, 1)
    y += 24
    cv2.putText(frame, f"YAR : {info['yar']:.3f}",
                (px,y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, yar_col, 1)
    y += 22
    if info["ear"] < EAR_THRESHOLD:
        cv2.putText(frame, "EYES CLOSED",
                    (px,y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,(0,0,255),1)
    if info["yar"] > YAR_THRESHOLD:
        cv2.putText(frame, "YAWNING",
                    (px,y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,(0,80,255),1)
    y += 35
    cv2.putText(frame, "HEAD POSE",
                (px,y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,(180,180,0),1)
    y += 22
    cv2.putText(frame, f"Pitch : {info['ax']:.1f}",
                (px,y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,(180,180,180),1)
    y += 22
    cv2.putText(frame, f"Yaw   : {info['ay']:.1f}",
                (px,y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,(180,180,180),1)
    y += 35
    cv2.putText(frame, "EMOTIONS",
                (px,y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,(180,0,180),1)
    y += 5

    sorted_emo = sorted(info["emotions"].items(),
                        key=lambda x: x[1], reverse=True)
    for emo_name, emo_val in sorted_emo[:5]:
        y += 22
        bar_len = max(0, min(120, int((emo_val+10)*6)))
        cv2.rectangle(frame, (px,y-12), (px+bar_len,y),(80,40,120),-1)
        cv2.putText(frame, f"{emo_name[:7]}: {emo_val:.1f}",
                    (px,y), cv2.FONT_HERSHEY_SIMPLEX, 0.42,(220,220,220),1)

    # Draw face box
    try:
        r = info["rect"]
        cv2.rectangle(frame, (r.left(),r.top()),
                      (r.right(),r.bottom()), color, 2)
    except: pass

    cv2.putText(frame, f"FPS: {fps:.1f}",
                (px,h-15), cv2.FONT_HERSHEY_SIMPLEX,
                0.5,(120,120,120),1)
    cv2.putText(frame, "Press Q to quit",
                (10,h-15), cv2.FONT_HERSHEY_SIMPLEX,
                0.5,(120,120,120),1)
    return frame

# ════════════════════════════════════════════════════════════
# MAIN LOOP
# ════════════════════════════════════════════════════════════
def run_demo():
    emotion_model, att_model, scaler, detector, predictor = load_all_models()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open webcam")
        return

    print("🎥 Real-time demo started! Press Q to quit\n")

    pred_buffer  = []
    att_label    = None
    att_color    = None
    prev_time    = time.time()
    frame_count  = 0
    detect_count = 0

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame_count += 1
        curr_time   = time.time()
        fps         = 1.0 / max(curr_time - prev_time, 1e-6)
        prev_time   = curr_time

        features, info = extract_all_features(
            frame, emotion_model, detector, predictor)

        if features is not None:
            detect_count += 1
            features_scaled = scaler.transform(features)
            pred_class      = int(att_model.predict(features_scaled)[0])

            pred_buffer.append(pred_class)
            if len(pred_buffer) > 5:
                pred_buffer.pop(0)
            smoothed = max(set(pred_buffer), key=pred_buffer.count)
            att_label, att_color = ATTENTION_LABELS[smoothed]

        frame = draw_dashboard(frame, info, att_label, att_color, fps)

        cv2.putText(frame,
                    "Student Attentiveness Detection",
                    (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,(255,255,255),2)

        cv2.imshow("Real-Time Attentiveness Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n✅ Demo ended")
    print(f"   Total frames  : {frame_count}")
    print(f"   Face detected : {detect_count} ({detect_count/max(frame_count,1)*100:.1f}%)")

if __name__ == "__main__":
    run_demo()
