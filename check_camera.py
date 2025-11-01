# check_camera.py
"""
Simple webcam test for GroomGuard.
Run: python check_camera.py
Expected output:
  Camera opened: True
  Frame read: True
  Frame shape: (height, width, 3)
If Camera opened: False, try closing other apps (Zoom/Teams), check Windows Camera privacy settings,
or try a different camera index (0 -> 1).
"""

import cv2
import sys

def test_camera(index=0):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # use DirectShow backend on Windows for better compatibility
    try:
        opened = cap.isOpened()
        print("Camera opened:", opened)
        if not opened:
            cap.release()
            return opened, False, None

        ret, frame = cap.read()
        print("Frame read:", ret)
        if ret and frame is not None:
            print("Frame shape:", frame.shape)
        else:
            print("No frame captured. Check camera permissions or try a different index.")
        return opened, ret, frame.shape if (ret and frame is not None) else None
    finally:
        cap.release()

if __name__ == "__main__":
    # Try primary camera index 0 first. If it fails, automatically try index 1.
    ok_opened, ok_read, shape = test_camera(0)
    if not ok_opened:
        print("Trying camera index 1...")
        ok_opened, ok_read, shape = test_camera(1)

    # Exit with non-zero code if camera not usable (handy for scripts)
    if not ok_opened or not ok_read:
        print("\nCamera test FAILED. Troubleshooting tips:")
        print(" - Close programs that use the camera (Zoom, Teams, Skype).")
        print(" - Windows: Settings → Privacy & security → Camera → Allow apps to access the camera.")
        print(" - If using a USB webcam, try reconnecting it or using a different USB port.")
        print(" - Try changing the camera index in the script (0, 1, 2...).")
        sys.exit(1)

    print("\nCamera test PASSED. You can now run: python main.py")
