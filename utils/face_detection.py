# utils/face_detection.py
from facenet_pytorch import MTCNN
import numpy as np
from PIL import Image

def get_mtcnn(device="cpu", keep_all=False):
    return MTCNN(keep_all=keep_all, device=device)

def expand_box(box, frame_w, frame_h, pad_top_ratio=0.6, pad_side_ratio=0.15, pad_bottom_ratio=0.12):
    x1, y1, x2, y2 = [int(x) for x in box]
    w = x2 - x1
    h = y2 - y1
    x1_ext = max(0, int(x1 - pad_side_ratio * w))
    x2_ext = min(frame_w - 1, int(x2 + pad_side_ratio * w))
    y1_ext = max(0, int(y1 - pad_top_ratio * h))
    y2_ext = min(frame_h - 1, int(y2 + pad_bottom_ratio * h))
    return x1_ext, y1_ext, x2_ext, y2_ext

def bgr_to_pil(bgr_image):
    rgb = bgr_image[:, :, ::-1]
    return Image.fromarray(rgb)

def pil_to_bgr(pil_img):
    arr = np.array(pil_img)
    return arr[:, :, ::-1].copy()


# Optional convenience class used by main.py
class FaceDetector:
    def __init__(self, device='cpu', keep_all=True):
        self.mtcnn = get_mtcnn(device=device, keep_all=keep_all)

    def detect(self, pil_or_np):
        # Accept either a PIL image or numpy BGR frame
        if isinstance(pil_or_np, Image.Image):
            pil = pil_or_np
        else:
            pil = bgr_to_pil(pil_or_np)
        boxes, probs = self.mtcnn.detect(pil)
        return boxes
