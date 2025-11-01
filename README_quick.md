GroomGuard - Quick Run

1. Create and activate venv:
   Windows:
     python -m venv venv
     venv\Scripts\activate
   mac/linux:
     python -m venv venv
     source venv/bin/activate

2. Install requirements:
   pip install -r requirements.txt

3. Run:
   python main.py

Notes:
- First run may download CLIP weights (~80-200MB). Be patient.
- If webcam not detected, set cv2.VideoCapture(0) to a video file path or test with static image code.
- Tune thresholds in beard_detection.py and haircut_detection.py if needed.
