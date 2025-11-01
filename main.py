# main.py (GroomGuard) - gender-aware beard detection UI
import os
import cv2
import torch
import clip
from PIL import Image
from beard_detection import BeardDetector
from facenet_pytorch import MTCNN
import numpy as np
import time, uuid

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[GroomGuard] running on device: {DEVICE}")

# Initialize face detector and beard detector
mtcnn = MTCNN(keep_all=True, device=DEVICE)
beard_det = BeardDetector(device=DEVICE)

# Gender text tokens (pre-tokenize for speed)
_gender_texts = clip.tokenize(["a woman", "a man"]).to(DEVICE)

# Logging folder
MISTAKE_DIR = "mistakes"
os.makedirs(MISTAKE_DIR, exist_ok=True)

# Decision thresholds (tuned to be conservative for females)
GENDER_WOMAN_THRESHOLD = 0.60      # CLIP prob >= this => likely woman
BEARD_PROB_THRESHOLD_MALE = 0.60   # require >=60% for male
BEARD_PROB_THRESHOLD_FEMALE = 0.95 # require >=95% for female (very strict)

def gender_probs_from_pil(pil_img):
    """Return (woman_prob, man_prob) using CLIP."""
    with torch.no_grad():
        img_t = beard_det.preprocess(pil_img).unsqueeze(0).to(DEVICE)
        img_feat = beard_det.model.encode_image(img_t)
        txt_feat = beard_det.model.encode_text(_gender_texts)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
        sims = (100.0 * img_feat @ txt_feat.T).softmax(dim=-1).cpu().numpy()[0]
    return float(sims[0]), float(sims[1])

def save_mistake(crop_bgr, info):
    fname = f"{int(time.time())}_{uuid.uuid4().hex[:6]}.jpg"
    path = os.path.join(MISTAKE_DIR, fname)
    cv2.imwrite(path, crop_bgr)
    with open(path + ".txt", "w", encoding="utf-8") as f:
        f.write(str(info))

def run_webcam():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("[Error] Could not open webcam.")
        return

    print("[GroomGuard] Webcam started. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[Error] Failed to grab frame.")
            break

        h, w = frame.shape[:2]
        # convert to PIL for mtcnn
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_frame = Image.fromarray(img_rgb)
        boxes, probs = mtcnn.detect(pil_frame)

        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = [int(b) for b in box]
                # expand box to include chin (important)
                bw = x2 - x1
                bh = y2 - y1
                x1e = max(0, x1 - int(0.12 * bw))
                x2e = min(w - 1, x2 + int(0.12 * bw))
                y1e = max(0, y1 - int(0.25 * bh))
                y2e = min(h - 1, y2 + int(0.40 * bh))  # include more bottom to capture chin
                crop_bgr = frame[y1e:y2e, x1e:x2e]
                if crop_bgr.size == 0:
                    continue
                crop_pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))

                # beard classification (prob 0..1)
                res = beard_det.predict(crop_pil)  # dict {"label","prob"}
                beard_prob = float(res.get("prob", 0.0))

                # gender check
                woman_prob, man_prob = gender_probs_from_pil(crop_pil)

                # final decision (strict for women)
                if woman_prob >= GENDER_WOMAN_THRESHOLD:
                    is_beard = beard_prob >= BEARD_PROB_THRESHOLD_FEMALE
                else:
                    is_beard = beard_prob >= BEARD_PROB_THRESHOLD_MALE

                # UI text & color
                if is_beard:
                    label_text = f"Has beard ({beard_prob*100:.0f}%)"
                    color = (0, 200, 0)
                else:
                    label_text = f"No beard ({beard_prob*100:.0f}%)"
                    color = (0, 0, 200)

                cv2.rectangle(frame, (x1e, y1e), (x2e, y2e), color, 2)
                cv2.putText(frame, label_text, (x1e, max(20, y1e-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(frame, f"W:{woman_prob*100:.0f}% M:{man_prob*100:.0f}%",
                            (x1e, y2e + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

                # log suspicious cases:
                # - female (CLIP says woman) but predicted beard (unlikely) => save for review
                # - borderline beard probability (0.40-0.60) => save for review
                if (woman_prob >= GENDER_WOMAN_THRESHOLD and is_beard) or (0.40 < beard_prob < 0.60):
                    info = {"beard_prob": beard_prob, "woman_prob": woman_prob, "man_prob": man_prob}
                    save_mistake(crop_bgr, info)

        # Footer instruction
        cv2.putText(frame, "GroomGuard - Press 'q' to quit", (10, 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (255,255,255), 1)

        cv2.imshow("GroomGuard - Beard Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[GroomGuard] Exiting...")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_webcam()
