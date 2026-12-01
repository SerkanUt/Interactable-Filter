import os
import threading
import time
from dataclasses import dataclass

import cv2
import glfw
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

from gpu_renderer import GPURenderer, Window

HERE = os.path.dirname(os.path.abspath(__file__))
HAND_MODEL = os.path.join(HERE, 'hand_landmarker.task')
SEG_MODEL = os.path.join(HERE, 'selfie_segmenter.tflite')

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

FRAME_SIZE = (1280, 720)
PROC_SIZE = (640, 360)

EFFECTS = ["invert", "thermal", "edges", "sandevistan"]
FREEZE_OUTSIDE = {"sandevistan"}
SEGMENT_EFFECTS = {"sandevistan"}

HAND_LABELS = ("Left", "Right")
HAND_COLORS = {"Left": (255, 255, 0), "Right": (255, 0, 255)}
PINCH_DIST = 35
PINCH_COOLDOWN = 0.5
GRAB_RADIUS = 70

PEACE_EFFECT = "sandevistan"
PEACE_HOLD = 0.4
PEACE_GRACE = 0.15

TRAIL_LEN = 14
SAMPLE_MS = 45
MOTION_THRESH = 0.004
MASK_EMA = 0.6
CLEAN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def distance(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def is_peace_sign(pts):
    wrist = pts[0]

    def extended(tip, pip):
        return distance(wrist, pts[tip]) > 1.15 * distance(wrist, pts[pip])

    def curled(tip, pip):
        return distance(wrist, pts[tip]) < 1.0 * distance(wrist, pts[pip])

    v_spread = distance(pts[8], pts[12]) > 1.2 * distance(pts[5], pts[9])
    return (extended(8, 6) and extended(12, 10) and curled(16, 14) and curled(20, 18) and v_spread)


class PeaceToggle:

    def __init__(self):
        self.since = None
        self.last_seen = 0.0
        self.armed = True

    def update(self, seen):
        now = time.monotonic()
        if seen:
            self.last_seen = now
            if self.since is None:
                self.since = now
        elif now - self.last_seen > PEACE_GRACE:
            self.since = None
            self.armed = True
        if self.since is None or not self.armed:
            return False, 0.0
        progress = min((now - self.since) / PEACE_HOLD, 1.0)
        if progress >= 1.0:
            self.armed = False
            return True, 1.0
        return False, progress


class FrameGrabber(threading.Thread):

    def __init__(self, cam):
        super().__init__(daemon=True)
        self.cam = cam
        self.cond = threading.Condition()
        self.frame = None
        self.seq = 0
        self.running = True

    def run(self):
        while self.running:
            ok, frame = self.cam.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            with self.cond:
                self.frame = frame
                self.seq += 1
                self.cond.notify_all()
        self.running = False
        with self.cond:
            self.cond.notify_all()

    def wait_newer(self, seq, timeout=0.5):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != seq or not self.running, timeout)
            return self.frame, self.seq


@dataclass
class Bundle:
    seq: int
    frame: np.ndarray
    hands: list
    conf: np.ndarray | None
    mask: np.ndarray | None
    detail: np.ndarray | None
    track_ms: float


class Tracker(threading.Thread):

    def __init__(self, grabber):
        super().__init__(daemon=True)
        self.grabber = grabber
        self.want_segmentation = False
        self.lock = threading.Lock()
        self.bundle = None
        self.running = True
        self.prev_conf = None
        self.last_ts = -1

    def _timestamp(self):
        ts = max(int(time.monotonic() * 1000), self.last_ts + 1)
        self.last_ts = ts
        return ts

    def run(self):
        hand_opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=HAND_MODEL),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=2)
        seg_opts = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=SEG_MODEL),
            running_mode=VisionRunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False)
        with vision.HandLandmarker.create_from_options(hand_opts) as landmarker, \
             vision.ImageSegmenter.create_from_options(seg_opts) as segmenter:
            seq = 0
            while self.running and self.grabber.running:
                frame, seq = self.grabber.wait_newer(seq)
                if frame is None:
                    continue
                t0 = time.perf_counter()
                h, w = frame.shape[:2]
                small = cv2.resize(frame, PROC_SIZE, interpolation=cv2.INTER_AREA)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                                  data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                ts = self._timestamp()

                result = landmarker.detect_for_video(mp_img, ts)
                hands = []
                for hand, handed in zip(result.hand_landmarks, result.handedness):
                    label = handed[0].category_name
                    if label in HAND_LABELS:
                        pts = [(p.x * w, p.y * h) for p in hand]
                        hands.append((label, pts[4], pts[8], is_peace_sign(pts)))

                conf_u8 = mask = detail = None
                if self.want_segmentation:
                    res = segmenter.segment_for_video(mp_img, ts)
                    conf = np.squeeze(res.confidence_masks[0].numpy_view()).astype(np.float32)
                    if self.prev_conf is not None and self.prev_conf.shape == conf.shape:
                        conf = MASK_EMA * conf + (1 - MASK_EMA) * self.prev_conf
                    self.prev_conf = conf
                    conf_u8 = (np.clip(conf, 0, 1) * 255).astype(np.uint8)
                    mask = (cv2.GaussianBlur(conf, (7, 7), 0) > 0.5).astype(np.uint8) * 255
                    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, CLEAN_KERNEL)
                    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, CLEAN_KERNEL)
                    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (9, 9), 0)
                    detail = (np.floor(gray / 256.0 * 3) * 127).astype(np.uint8)
                else:
                    self.prev_conf = None

                bundle = Bundle(seq, frame, hands, conf_u8, mask, detail,
                                (time.perf_counter() - t0) * 1000)
                with self.lock:
                    self.bundle = bundle

    def latest(self):
        with self.lock:
            return self.bundle


class PinchController:

    def __init__(self, w, h):
        cx, cy = w // 2, h // 2
        self.corners = [[cx - 70, cy - 70], [cx + 70, cy - 70], [cx + 70, cy + 70], [cx - 70, cy + 70]]
        self.dragging_idx = {label: None for label in HAND_LABELS}
        self.was_pinching = {label: False for label in HAND_LABELS}
        self.last_pinch_time = {label: 0.0 for label in HAND_LABELS}
        self.hands_now = {}

    def update(self, hands):
        self.hands_now = {}
        for label, thumb, index, _peace in hands:
            pinch_point = ((thumb[0] + index[0]) / 2, (thumb[1] + index[1]) / 2)
            self.hands_now[label] = (pinch_point, distance(thumb, index) < PINCH_DIST)

        now = time.time()
        for label in HAND_LABELS:
            if label not in self.hands_now:
                self.was_pinching[label] = False
                continue
            pinch_point, is_pinching = self.hands_now[label]
            pinch_started = (is_pinching and not self.was_pinching[label]
                             and (now - self.last_pinch_time[label]) > PINCH_COOLDOWN)

            if pinch_started and self.dragging_idx[label] is None:
                self.last_pinch_time[label] = now
                claimed = {i for other, i in self.dragging_idx.items() if i is not None and other != label}
                dists = [distance(pinch_point, c) if i not in claimed else float('inf')
                         for i, c in enumerate(self.corners)]
                nearest = dists.index(min(dists))
                if dists[nearest] < GRAB_RADIUS:
                    self.dragging_idx[label] = nearest
            elif pinch_started and self.dragging_idx[label] is not None:
                self.last_pinch_time[label] = now
                self.corners[self.dragging_idx[label]] = list(pinch_point)
                self.dragging_idx[label] = None

            self.was_pinching[label] = is_pinching

        for label, idx in self.dragging_idx.items():
            if idx is not None and label in self.hands_now:
                self.corners[idx] = list(self.hands_now[label][0])


class EchoSampler:

    def __init__(self):
        self.last_mask = None
        self.last_sample = 0.0

    def reset(self):
        self.last_mask = None

    def update(self, bundle, renderer):
        if bundle.mask is None:
            return
        now = time.monotonic() * 1000
        if now - self.last_sample < SAMPLE_MS:
            return
        self.last_sample = now
        moved = (self.last_mask is None or
                 np.count_nonzero(bundle.mask != self.last_mask) / bundle.mask.size > MOTION_THRESH)
        if moved:
            renderer.push_echo(np.dstack([bundle.mask, bundle.detail]))
            self.last_mask = bundle.mask
        else:
            renderer.pop_oldest_echo()


def draw_hud(w, h, effect_name, pinch, render_fps, track_fps, track_ms, peace_progress):
    hud = np.zeros((h, w, 4), np.uint8)

    def text(s, org, scale, color, thick):
        cv2.putText(hud, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0, 255), thick + 2, cv2.LINE_AA)
        cv2.putText(hud, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (*color, 255), thick, cv2.LINE_AA)

    text(f"Press [1] to change filter: {effect_name}", (10, 25), 0.6, (255, 255, 255), 2)
    text(f"Peace sign: {PEACE_EFFECT} on/off", (10, h - 40), 0.5, (200, 200, 200), 1)
    if peace_progress > 0:
        x0, y0, bw = w // 2 - 100, h - 60, 200
        state = "deactivating" if effect_name == PEACE_EFFECT else "activating"
        label = f"Sandevistan {state}..."
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        text(label, (w // 2 - tw // 2, y0 - 10), 0.6, (190, 235, 120), 2)
        cv2.rectangle(hud, (x0, y0), (x0 + bw, y0 + 10), (0, 0, 0, 200), -1)
        cv2.rectangle(hud, (x0, y0), (x0 + int(bw * peace_progress), y0 + 10), (190, 235, 120, 255), -1)
    held = [label for label, idx in pinch.dragging_idx.items() if idx is not None]
    y = 50
    if held:
        text(f"Dragging: {', '.join(held)}", (10, y), 0.6, (0, 255, 255), 2)
        y += 25
    for label in HAND_LABELS:
        if label in pinch.hands_now:
            status = "PINCHING" if pinch.hands_now[label][1] else "open"
            text(f"{label}: {status}", (10, y), 0.5, (255, 255, 255), 1)
            y += 20
    text(f"{render_fps:4.1f} fps  track {track_fps:4.1f} fps / {track_ms:4.1f} ms",
         (w - 330, 25), 0.5, (255, 255, 255), 1)
    text("ESC: quit", (10, h - 15), 0.5, (200, 200, 200), 1)

    held_by = {idx: label for label, idx in pinch.dragging_idx.items() if idx is not None}
    for i, (x, y) in enumerate(pinch.corners):
        color, radius = ((*HAND_COLORS[held_by[i]], 255), 10) if i in held_by else ((255, 255, 255, 255), 6)
        cv2.circle(hud, (int(x), int(y)), radius, color, -1, cv2.LINE_AA)
        cv2.circle(hud, (int(x), int(y)), radius, (0, 0, 0, 255), 1, cv2.LINE_AA)
    return hud


def main():
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Error: Could not open video capture.")
        return
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_SIZE[0])
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_SIZE[1])
    cam.set(cv2.CAP_PROP_FPS, 30)
    ok, first = cam.read()
    if not ok:
        print("Error: Could not read from camera.")
        return
    h, w = first.shape[:2]

    window = Window(w, h, "Finger Effect")
    renderer = GPURenderer(window.ctx, size=(w, h), proc_size=PROC_SIZE, trail_len=TRAIL_LEN)

    grabber = FrameGrabber(cam)
    tracker = Tracker(grabber)
    grabber.start()
    tracker.start()

    pinch = PinchController(w, h)
    echo = EchoSampler()
    peace = PeaceToggle()
    peace_progress = 0.0
    effect_idx = 0
    prev_effect_idx = 0
    need_frozen = False
    last_seq = -1
    render_fps = track_fps = 0.0
    prev_render = prev_track = time.perf_counter()
    track_ms = 0.0

    def switch_to(idx):
        nonlocal effect_idx, need_frozen
        effect_idx = idx
        current = tracker.latest()
        if EFFECTS[idx] in FREEZE_OUTSIDE:
            if current is not None:
                renderer.set_frozen(current.frame)
            else:
                need_frozen = True
        renderer.upload_conf(np.zeros(PROC_SIZE[::-1], np.uint8))
        renderer.clear_trail()
        echo.reset()

    def toggle_peace_effect():
        nonlocal prev_effect_idx
        target = EFFECTS.index(PEACE_EFFECT)
        if effect_idx == target:
            switch_to(prev_effect_idx if prev_effect_idx != target else 0)
        else:
            prev_effect_idx = effect_idx
            switch_to(target)

    try:
        while not window.should_close() and grabber.running:
            for key in window.poll_keys():
                if key == glfw.KEY_ESCAPE:
                    glfw.set_window_should_close(window.handle, True)
                elif key == glfw.KEY_1:
                    switch_to((effect_idx + 1) % len(EFFECTS))

            effect_name = EFFECTS[effect_idx]
            tracker.want_segmentation = effect_name in SEGMENT_EFFECTS

            bundle = tracker.latest()
            if bundle is not None and bundle.seq != last_seq:
                last_seq = bundle.seq
                now = time.perf_counter()
                track_fps = 0.9 * track_fps + 0.1 / max(now - prev_track, 1e-6)
                prev_track = now
                track_ms = 0.9 * track_ms + 0.1 * bundle.track_ms

                renderer.upload_frame(bundle.frame)
                if bundle.conf is not None:
                    renderer.upload_conf(bundle.conf)
                if need_frozen:
                    renderer.set_frozen(bundle.frame)
                    need_frozen = False
                pinch.update(bundle.hands)
                fired, peace_progress = peace.update(any(hand[3] for hand in bundle.hands))
                if fired:
                    toggle_peace_effect()
                    effect_name = EFFECTS[effect_idx]
                    tracker.want_segmentation = effect_name in SEGMENT_EFFECTS
                if effect_name == "sandevistan":
                    echo.update(bundle, renderer)
                renderer.upload_hud(draw_hud(w, h, effect_name, pinch, render_fps, track_fps,
                                             track_ms, peace_progress))

            renderer.render(pinch.corners, effect_name, effect_name in FREEZE_OUTSIDE,
                            window.ctx.screen, window.viewport())
            window.swap()

            now = time.perf_counter()
            render_fps = 0.9 * render_fps + 0.1 / max(now - prev_render, 1e-6)
            prev_render = now
    finally:
        tracker.running = False
        grabber.running = False
        tracker.join(timeout=2)
        grabber.join(timeout=2)
        cam.release()
        window.close()


if __name__ == "__main__":
    main()
