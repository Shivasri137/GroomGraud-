# beard_detection.py
import os
import torch
import clip
from PIL import Image
import numpy as np
import joblib

MODELS_DIR = "models"
CLF_PATH = os.path.join(MODELS_DIR, "beard_clf.joblib")

class BeardDetector:
    """
    Loads CLIP + optional trained classifier.
    Methods:
      - get_embedding(pil_image) -> numpy array
      - predict(pil_image) -> dict { "label": ..., "prob": 0..1 }
    """
    def __init__(self, device="cpu"):
        self.device = device
        # load CLIP model + preprocess
        self.model, self.preprocess = clip.load("ViT-B/32", device=device)
        # load classifier if present (trained logistic / calibrated classifier)
        if os.path.exists(CLF_PATH):
            self.clf = joblib.load(CLF_PATH)
            print("[BeardDetector] Loaded classifier:", CLF_PATH)
        else:
            self.clf = None
            print("[BeardDetector] No trained classifier found. Falling back to CLIP zero-shot prompts.")

        # Zero-shot prompts (fallback)
        self.beard_prompts = [
            "a man with a beard",
            "a person with a beard",
            "a man with stubble",
            "a man with facial hair"
        ]
        self.no_beard_prompts = [
            "a clean shaven man",
            "a man with no facial hair",
            "a person with no beard",
            "a clean shaven face"
        ]
        # Pre-tokenize fallback prompts (used only if no classifier)
        self._zs_texts = clip.tokenize(self.beard_prompts + self.no_beard_prompts).to(self.device)
        self._n_pos = len(self.beard_prompts)

    @torch.no_grad()
    def get_embedding(self, pil_image: Image.Image) -> np.ndarray:
        img_t = self.preprocess(pil_image).unsqueeze(0).to(self.device)
        emb = self.model.encode_image(img_t)
        emb = emb.cpu().numpy().reshape(-1)
        return emb

    @torch.no_grad()
    def predict(self, pil_image: Image.Image) -> dict:
        """
        Returns:
          { "label": "Has beard"/"No beard"/"unknown", "prob": float(0..1) }
        If a trained classifier exists, uses it. Otherwise uses CLIP zero-shot scoring.
        """
        # If classifier exists, use it on CLIP embedding
        if self.clf is not None:
            emb = self.get_embedding(pil_image).reshape(1, -1)
            try:
                prob = float(self.clf.predict_proba(emb)[0, 1])  # probability of beard class
                label = "Has beard" if prob >= 0.5 else "No beard"
                return {"label": label, "prob": prob}
            except Exception as e:
                # fallback to zero-shot if classifier fails
                print("[BeardDetector] classifier predict error:", e)

        # Zero-shot fallback (softmax over prompts)
        img_t = self.preprocess(pil_image).unsqueeze(0).to(self.device)
        img_feat = self.model.encode_image(img_t)
        txt_feat = self.model.encode_text(self._zs_texts)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
        sims = (100.0 * img_feat @ txt_feat.T).softmax(dim=-1).cpu().numpy()[0]  # shape (num_prompts,)
        pos = sims[:self._n_pos].sum()
        neg = sims[self._n_pos:].sum()
        prob = float(pos / (pos + neg + 1e-12))  # normalized beard probability 0..1
        label = "Has beard" if prob >= 0.5 else "No beard"
        return {"label": label, "prob": prob}
