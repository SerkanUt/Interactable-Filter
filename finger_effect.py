import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

model_path = '/Users/utoglu/VSC/Finger-filter/hand_landmarker.task'

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

def distance(a, b):
    distance = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
    if distance < 50:
        print("pinching")
        return True
    else:
        return False
    
def main():
        cam = cv2.VideoCapture(0)

        if not cam.isOpened():
            print("Error: Could not open video capture.")
            return
        
        options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,)

        frame_idx = 0
        with HandLandmarker.create_from_options(options) as landmarker:
            while True:
                check, frame = cam.read()

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                timestamp_ms = int(frame_idx * (1000 / cam.get(cv2.CAP_PROP_FPS)))
                frame_idx += 1

                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                if result.hand_landmarks:
                    for hand in result.hand_landmarks:
                        h, w = frame.shape[:2]
                        x = int(hand[8].x * w)
                        y = int(hand[8].y *h)
                        cv2.circle(frame, (x, y), 10, (0,255,0), -1)

                        mask = np.zeros((h, w), dtype=np.uint8)
                        cv2.circle(mask, (x, y), 60, 255, -1)

                        inverted = 255 - frame
                        mask_normalized = mask.astype(np.float32) / 255.0
                        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0

                        blended = (inverted.astype(np.float32) * mask_3ch + frame.astype(np.float32) * (1 - mask_3ch))

                        frame = blended.astype(np.uint8)

                        
                

                cv2.imshow("Finger Effect", frame)
                
                key = cv2.waitKey(1)
                if key == 27:
                    break


                

            

        cam.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()