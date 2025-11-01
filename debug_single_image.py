# debug_single_image.py
import sys, os, joblib, numpy as np
from PIL import Image
import torch, clip
from beard_detection import BeardDetector
from sklearn.metrics.pairwise import cosine_similarity

if len(sys.argv) < 2:
    print("Usage: python debug_single_image.py path/to/image.jpg")
    sys.exit(1)
img_path = sys.argv[1]
print("Image:", img_path)

bd = BeardDetector(device="cpu")
clf_path = os.path.join("models","beard_clf.joblib")
clf = joblib.load(clf_path) if os.path.exists(clf_path) else None
print("Loaded classifier:", clf_path if clf is not None else "NONE")

img = Image.open(img_path).convert("RGB")

# embedding and classifier prob
emb = bd.get_embedding(img)
if clf is not None:
    prob = float(clf.predict_proba(emb.reshape(1,-1))[0,1])
    pred = int(clf.predict(emb.reshape(1,-1))[0])
    print(f"Classifier -> prob(beard)={prob:.4f}, pred={pred}")
else:
    print("No classifier found.")

# gender via CLIP
gender_texts = clip.tokenize(["a woman","a man"]).to("cpu")
with torch.no_grad():
    it = bd.preprocess(img).unsqueeze(0)
    img_feat = bd.model.encode_image(it)
    txt_feat = bd.model.encode_text(gender_texts)
    img_feat = img_feat / img_feat.norm(dim=-1,keepdim=True)
    txt_feat = txt_feat / txt_feat.norm(dim=-1,keepdim=True)
    sims = (100.0 * img_feat @ txt_feat.T).softmax(dim=-1).cpu().numpy()[0]
print(f"Gender probs -> woman: {sims[0]:.4f}, man: {sims[1]:.4f}")

# nearest training examples
embs_path = os.path.join("models","embeddings.npy")
paths_path = os.path.join("models","paths.txt")
if os.path.exists(embs_path) and os.path.exists(paths_path):
    X = np.load(embs_path)
    with open(paths_path,"r",encoding="utf-8") as f: pths = [x.strip() for x in f]
    sims_all = cosine_similarity(emb.reshape(1,-1), X).reshape(-1)
    top_idx = sims_all.argsort()[::-1][:8]
    print("Top training matches (score, path):")
    for i in top_idx:
        print(f"{sims_all[i]:.4f}\t{pths[i]}")
else:
    print("No embeddings/paths available.")
