from unicodedata import mirrored, name

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time


model_path = '/Users/utoglu/VSC/Finger-filter/hand_landmarker.task'

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

def distance(a, b):
    distance = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
    return distance


def fx_invert(img):
    return 255 - img


def fx_thermal(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


def fx_edges(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

EFFECTS = [("invert", fx_invert), ("thermal", fx_thermal), ("edges", fx_edges)]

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

        HAND_LABELS = ("Left", "Right")

        PINCH_COOLDOWN = 0.5
        was_pinching = {label: False for label in HAND_LABELS}

        corners = None  

        dragging_idx = {label: None for label in HAND_LABELS}
        last_pinch_time = {label: 0.0 for label in HAND_LABELS}

        effect_idx = 0

        with HandLandmarker.create_from_options(options) as landmarker:
            while True:
                check, frame = cam.read()

                frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                timestamp_ms = int(frame_idx * (1000 / cam.get(cv2.CAP_PROP_FPS)))
                frame_idx += 1

                result = landmarker.detect_for_video(mp_image, timestamp_ms)


                h, w = frame.shape[:2]
                if corners is None:

                    a = int(w//2 - 70), int(h//2 - 70)
                    b = int(w//2 + 70), int(h//2 - 70)
                    c = int(w//2 + 70), int(h//2 + 70)
                    d = int(w//2 - 70), int(h//2 + 70)

                    corners = [a, b, c, d]

                hands_now = {}

                if result.hand_landmarks:
                    for hand,handedness in zip(result.hand_landmarks, result.handedness):
                        label = handedness[0].category_name
                        if label not in HAND_LABELS:
                            continue

                        h,w = frame.shape[:2]
                        thumb_tip = (int(hand[4].x * w), int(hand[4].y * h))
                        index_tip = (int(hand[8].x * w), int(hand[8].y * h))
                        pinch_point = ((thumb_tip[0] + index_tip[0]) // 2,
                        (thumb_tip[1] + index_tip[1]) // 2)


                        is_pinching = distance(thumb_tip, index_tip) < 35
                        hands_now[label] = (pinch_point, is_pinching)
                        

                        GRAB_RADIUS = 70

                        for label in HAND_LABELS:
                            if label not in hands_now:
                                was_pinching[label] = False
                                continue
                            pinch_point, is_pinching = hands_now[label]
                            now = time.time()
                            pinch_started = (is_pinching and not was_pinching[label] and (now - last_pinch_time[label]) > PINCH_COOLDOWN)
                                
                            if pinch_started and dragging_idx[label] is None:
                                last_pinch_time[label] = now
                                claimed_by_other = {i for other_label, i in dragging_idx.items() if i is not None and other_label != label}

                                distances = [distance(pinch_point, corner) if i not in claimed_by_other else float('inf') for i, corner in enumerate(corners)]
                                nearest_idx = distances.index(min(distances))
                                if distances[nearest_idx] < GRAB_RADIUS:
                                    dragging_idx[label] = nearest_idx

                            elif pinch_started and dragging_idx[label] is not None:
                                last_pinch_time[label] = now
                                corners[dragging_idx[label]] = [pinch_point[0], pinch_point[1]]
                                dragging_idx[label] = None


                            was_pinching[label] = is_pinching

                        for label, idx in dragging_idx.items():
                            if idx is not None and label in hands_now:
                                pinch_point, _ = hands_now[label]
                                corners[idx] = [pinch_point[0], pinch_point[1]]

                        pinch_ended = not is_pinching and was_pinching

                        
        

                mask = np.zeros((h, w), dtype=np.uint8)
                pts = np.array(corners, dtype=np.int32)
                cv2.fillPoly(mask, [pts], 255)

                _, effect_fn = EFFECTS[effect_idx]
                effected = effect_fn(frame)
                mask_normalized = mask.astype(np.float32) / 255.0
                mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0

                blended = (effected.astype(np.float32) * mask_3ch + frame.astype(np.float32) * (1 - mask_3ch))

                frame = blended.astype(np.uint8)

                #hud
                name, _ = EFFECTS[effect_idx]
                cv2.putText(frame, f"Press [1] to change filter: {name}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                held = [label for label, idx in dragging_idx.items() if idx is not None]
                if held:
                    cv2.putText(frame, f"Dragging: {', '.join(held)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(frame, "ESC: quit", (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                y_offset = 50
                for label in HAND_LABELS:
                    if label in hands_now:
                        _, is_pinching = hands_now[label]
                        status = "PINCHING" if is_pinching else "open"
                        cv2.putText(frame, f"{label}: {status}", (10, y_offset),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        y_offset += 20
                
                held_by = {}
                for label, idx in dragging_idx.items():
                    if idx is not None:
                        held_by[idx] = label

                HAND_COLORS = {"Left": (255, 255, 0), "Right": (255, 0, 255)}  # cyan, magenta

                for i, corner in enumerate(corners):
                    if i in held_by:
                        color = HAND_COLORS[held_by[i]]
                        radius = 10
                    else:
                        color = (255, 255, 255)
                        radius = 6
                    cv2.circle(frame, (int(corner[0]), int(corner[1])), radius, color, -1)
                    cv2.circle(frame, (int(corner[0]), int(corner[1])), radius, (0, 0, 0), 1)

                cv2.imshow("Finger Effect", frame)
                
                
                key = cv2.waitKey(1)
                if key == 27:
                    break
                elif key == ord('1'):
                    effect_idx = (effect_idx + 1) % len(EFFECTS)
                

            

        cam.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()