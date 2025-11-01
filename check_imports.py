
import sys, traceback
try:
    import torch, cv2, facenet_pytorch, clip
    print("python", sys.version.split()[0])
    print("torch", torch.__version__)
    print("cv2", cv2.__version__)
    import facenet_pytorch as fpt
    print("facenet-pytorch ok; MTCNN class:", hasattr(fpt, 'MTCNN'))
    print("clip ok")
except Exception:
    traceback.print_exc()
