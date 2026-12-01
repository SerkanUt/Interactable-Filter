from unicodedata import mirrored, name

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
from collections import deque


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

class EchoEffect:
    """Time-echo: past silhouettes of the person stacked behind the live image as
    shaded, puffy colour slices over a posterized room, giving a 'slinky' trail."""

    SEG_MODEL = '/Users/utoglu/VSC/Finger-filter/selfie_segmenter.tflite'
    PROC_W = 640          # all heavy work happens at this width, then upscaled
    TRAIL_LEN = 14        # max number of echoes
    SAMPLE_MS = 45        # store an echo at most this often (same spacing at any fps)
    MOTION_THRESH = 0.004 # fraction of pixels that must change to store a new echo
    BEVEL_PX = 12         # width of the rounded 3D edge on each slice
    MASK_EMA = 0.6        # weight of the newest mask (lower = smoother, laggier)
    # BGR, oldest -> newest: deep violet, royal blue, sky blue, cyan, mint
    PALETTE = np.array([(160, 40, 90), (220, 80, 40), (240, 150, 70),
                        (230, 210, 60), (190, 235, 120)], np.float32)
    TINT = (90, 140, 30)  # teal-green the room background is pulled toward
    RIM_KERNEL = np.ones((3, 3), np.uint8)
    CLEAN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def __init__(self):
        self.segmenter = None
        self.trail = deque(maxlen=self.TRAIL_LEN)
        self.prev_conf = None
        self.last_mask = None
        self.last_sample = 0.0
        self.last_ts = -1
        self.tint_img = None

    def _segment(self, small):
        """Person confidence (float32 0..1) at processing res, smoothed over time."""
        if self.segmenter is None:
            opts = vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=self.SEG_MODEL),
                running_mode=VisionRunningMode.VIDEO,
                output_confidence_masks=True,
                output_category_mask=False)
            self.segmenter = vision.ImageSegmenter.create_from_options(opts)
        ts = max(int(time.monotonic() * 1000), self.last_ts + 1)  # must strictly increase
        self.last_ts = ts
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        res = self.segmenter.segment_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        conf = np.squeeze(res.confidence_masks[0].numpy_view()).astype(np.float32)
        if self.prev_conf is not None and self.prev_conf.shape == conf.shape:
            conf = self.MASK_EMA * conf + (1 - self.MASK_EMA) * self.prev_conf
        self.prev_conf = conf
        return conf

    def _make_echo(self, mask, small):
        """Precompute once per echo: coverage + rounded 'puffy' shading."""
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        bevel = np.minimum(dist, self.BEVEL_PX) / self.BEVEL_PX
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (9, 9), 0)
        poster = np.floor(gray / 256.0 * 3) / 2.0  # 0, 0.5, 1 for a bit of detail
        shade = (0.35 + 0.55 * bevel + 0.1 * poster).astype(np.float32)
        return mask, shade

    def _palette_lut(self, n):
        """Row 0 unused (background); rows 1..n = colours oldest -> newest."""
        t = np.linspace(0, 1, n) if n > 1 else np.ones(1)
        pos = t * (len(self.PALETTE) - 1)
        i = np.minimum(pos.astype(int), len(self.PALETTE) - 2)
        f = (pos - i)[:, None]
        lut = np.zeros((n + 1, 3), np.float32)
        lut[1:] = self.PALETTE[i] * (1 - f) + self.PALETTE[i + 1] * f
        return lut

    def _posterize(self, small):
        blur = cv2.medianBlur(small, 5)
        q = (blur // 64) * 64 + 32
        if self.tint_img is None or self.tint_img.shape != small.shape:
            self.tint_img = np.full_like(small, self.TINT)
        return cv2.addWeighted(q, 0.6, self.tint_img, 0.4, 0)

    def __call__(self, img):
        H, W = img.shape[:2]
        pw = self.PROC_W
        ph = int(round(H * pw / W))
        small = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA)

        conf = self._segment(small)
        # smooth contour + remove speckles and small holes
        mask = (cv2.GaussianBlur(conf, (7, 7), 0) > 0.5).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.CLEAN_KERNEL)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.CLEAN_KERNEL)

        now = time.monotonic() * 1000
        if now - self.last_sample >= self.SAMPLE_MS:
            self.last_sample = now
            moved = (self.last_mask is None or
                     np.count_nonzero(mask != self.last_mask) / mask.size > self.MOTION_THRESH)
            if moved:
                self.trail.append(self._make_echo(mask, small))
                self.last_mask = mask
            elif self.trail:
                self.trail.popleft()  # standing still: trail shrinks back

        out = self._posterize(small)
        n = len(self.trail)
        if n:
            # (np.where / cv2.copyTo here: numpy boolean indexing is ~20x slower)
            idx = np.zeros((ph, pw), np.uint8)       # newest echo covering each pixel
            shade = np.ones((ph, pw), np.float32)
            for k, (m, sh) in enumerate(self.trail):
                idx = np.where(m > 0, np.uint8(k + 1), idx)
                cv2.copyTo(sh, m, shade)
            colored = self._palette_lut(n)[idx] * shade[..., None]
            out = np.where((idx > 0)[..., None], colored, out).astype(np.float32)
            # soft dark rim where layers meet, so slices read as separate
            rim = (cv2.morphologyEx(idx, cv2.MORPH_GRADIENT, self.RIM_KERNEL) > 0).astype(np.float32)
            rim = cv2.GaussianBlur(rim, (5, 5), 0)
            out = np.clip(out * (1 - 0.75 * rim[..., None]), 0, 255).astype(np.uint8)

        up = cv2.resize(out, (W, H), interpolation=cv2.INTER_LINEAR)
        # live person on top with a soft, feathered edge
        alpha = cv2.resize(conf, (W, H), interpolation=cv2.INTER_LINEAR)
        alpha = np.clip((alpha - 0.3) / 0.4, 0, 1)
        return cv2.blendLinear(img, up, alpha, 1 - alpha)


EFFECTS = [("invert", fx_invert), ("thermal", fx_thermal), ("edges", fx_edges), ("echo", EchoEffect())]
FREEZE_OUTSIDE = {"echo"}  # effects whose outside-the-polygon area shows a frozen frame

def main():
        cam = cv2.VideoCapture(0)

        if not cam.isOpened():
            print("Error: Could not open video capture.")
            return

        # 720p runs at 30 fps; the default 1080p is capped at 15 fps on this camera
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cam.set(cv2.CAP_PROP_FPS, 30)
        
        options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,)

        last_ts = -1
        fps = 0.0
        prev_time = time.perf_counter()

        HAND_LABELS = ("Left", "Right")

        PINCH_COOLDOWN = 0.5
        was_pinching = {label: False for label in HAND_LABELS}

        corners = None  

        dragging_idx = {label: None for label in HAND_LABELS}
        last_pinch_time = {label: 0.0 for label in HAND_LABELS}

        effect_idx = 0
        frozen_frame = None

        with HandLandmarker.create_from_options(options) as landmarker:
            while True:
                check, frame = cam.read()
                if not check:
                    break

                frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                timestamp_ms = max(int(time.monotonic() * 1000), last_ts + 1)
                last_ts = timestamp_ms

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

                effect_name, effect_fn = EFFECTS[effect_idx]
                effected = effect_fn(frame)
                if effect_name in FREEZE_OUTSIDE:
                    # outside the polygon: keep showing the frame from the moment we switched
                    if frozen_frame is None or frozen_frame.shape != frame.shape:
                        frozen_frame = frame.copy()
                    frame = frozen_frame.copy()
                np.copyto(frame, effected, where=(mask > 0)[..., None])

                #hud
                name, _ = EFFECTS[effect_idx]
                cv2.putText(frame, f"Press [1] to change filter: {name}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                held = [label for label, idx in dragging_idx.items() if idx is not None]
                if held:
                    cv2.putText(frame, f"Dragging: {', '.join(held)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                now_t = time.perf_counter()
                fps = 0.9 * fps + 0.1 / max(now_t - prev_time, 1e-6)
                prev_time = now_t
                cv2.putText(frame, f"{fps:4.1f} fps", (w - 110, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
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
                    frozen_frame = None  # re-capture on the next frozen effect
                

            

        cam.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()