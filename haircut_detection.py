# haircut_detection.py
import clip
import torch

# Hair prompts (neat vs messy)
HAIR_POS = ["a man with a neat haircut", "a man with well-groomed hair", "a man with a tidy haircut"]
HAIR_NEG = ["a man with messy hair", "a man with unkempt hair", "a man with a bad haircut"]

class HaircutDetector:
    def __init__(self, device="cpu", model_name="ViT-B/32", threshold=0.02):
        self.device = device
        self.model, self.preprocess = clip.load(model_name, device=device)
        self.texts = clip.tokenize(HAIR_POS + HAIR_NEG).to(device)
        self.n_pos = len(HAIR_POS)
        self.threshold = threshold

    @torch.no_grad()
    def score(self, pil_image):
        image_tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)
        img_feat = self.model.encode_image(image_tensor)
        txt_feat = self.model.encode_text(self.texts)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
        sims = (100.0 * img_feat @ txt_feat.T).softmax(dim=-1)
        sims = sims.cpu().numpy()[0]
        pos = sims[:self.n_pos].sum()
        neg = sims[self.n_pos:].sum()
        return float(pos - neg), float(pos), float(neg)

    def predict(self, pil_image):
        score, pos, neg = self.score(pil_image)
        label = "Nice haircut" if score > self.threshold else "Not neat"
        return {"label": label, "score": score, "pos": pos, "neg": neg}
