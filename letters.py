import math
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

COLORS = [
    (57, 255, 20),
    (147, 20, 255),
    (255, 255, 0),
    (0, 255, 255),
    (0, 140, 255),
    (80, 80, 255),
    (255, 80, 160),
]
FRAME_W, FRAME_H = 960, 540
THICKNESS = 8
CORE_THICKNESS = 3
ERASER_RADIUS = 40
MIN_MOVE = 2

SMOOTH_MIN = 0.25
SMOOTH_MAX = 0.90
STABLE_FRAMES = 5
LEAVE_FRAMES = 12
MAX_JUMP_FRAC = 0.25

NEON_DIM = 0.65
GLOW_STRENGTH = 1.6

MIN_LETTER_SIZE = 60
SCORE_MIN = 0.80
MARGIN_MIN = 0.02
ANGLES = (-20, -10, 0, 10, 20)
SHEARS = (-0.2, 0.0, 0.2)
N_POINTS = 64


def arc(cx, cy, rx, ry, a0, a1):
    n = max(8, int(abs(a1 - a0) / 6))
    a = np.radians(np.linspace(a0, a1, n))
    return np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a)], axis=1)


def poly(*pts):
    return np.array(pts, dtype=float)


def join(*parts):
    return np.vstack(parts)


def circle_variants():
    out = []
    for direction in (-1, 1):
        for start in range(-90, 270, 45):
            out.append(arc(0.5, 0.5, 0.5, 0.5, start, start + direction * 360))
    return out


LETTER_SPECS = {
    "C": {"aspect": 0.80, "variants": [arc(0.5, 0.5, 0.5, 0.5, -45, -315)]},
    "O": {"aspect": 0.85, "variants": circle_variants()},
    "L": {"aspect": 0.60,
          "variants": [poly((0.1, 0), (0.1, 1), (0.9, 1))]},
    "U": {"aspect": 0.65,
          "variants": [join(poly((0, 0), (0, 0.6)), arc(0.5, 0.6, 0.5, 0.4, 180, 0),
                            poly((1, 0.6), (1, 0))),
                       join(poly((1, 0), (1, 0.6)), arc(0.5, 0.6, 0.5, 0.4, 0, 180),
                            poly((0, 0.6), (0, 0)))]},
    "V": {"aspect": 0.75,
          "variants": [poly((0, 0), (0.5, 1), (1, 0)),
                       poly((1, 0), (0.5, 1), (0, 0))]},
    "W": {"aspect": 1.00,
          "variants": [poly((0, 0), (0.25, 1), (0.5, 0.3), (0.75, 1), (1, 0)),
                       poly((1, 0), (0.75, 1), (0.5, 0.3), (0.25, 1), (0, 0))]},
    "M": {"aspect": 0.90,
          "variants": [poly((0, 1), (0, 0), (0.5, 0.65), (1, 0), (1, 1))]},
    "N": {"aspect": 0.70,
          "variants": [poly((0, 1), (0, 0), (1, 1), (1, 0))]},
    "Z": {"aspect": 0.70,
          "variants": [poly((0, 0), (1, 0), (0, 1), (1, 1))]},
    "S": {"aspect": 0.60,
          "variants": [join(arc(0.5, 0.25, 0.5, 0.25, -30, -270),
                            arc(0.5, 0.75, 0.5, 0.25, -90, 150))]},
    "R": {"aspect": 0.70,
          "variants": [join(poly((0.05, 1), (0.05, 0), (0.5, 0)),
                            arc(0.5, 0.27, 0.45, 0.27, -90, 90),
                            poly((0.95, 1))),
                       join(poly((0.05, 1), (0.05, 0), (0.5, 0)),
                            arc(0.5, 0.3, 0.45, 0.3, -90, 90),
                            poly((0.3, 0.6), (0.95, 1)))]},
    "J": {"aspect": 0.50,
          "variants": [join(poly((0.7, 0), (0.7, 0.75)),
                            arc(0.4, 0.75, 0.3, 0.25, 0, 150))]},
    "I": {"aspect": 0.12, "variants": [poly((0.5, 0), (0.5, 1))], "match": False},
}


def resample(pts, n=N_POINTS):
    p = np.asarray(pts, dtype=float)
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    p = p[np.insert(d > 1e-9, 0, True)]
    if len(p) < 2:
        return None
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.insert(np.cumsum(seg), 0, 0.0)
    targets = np.linspace(0, cum[-1], n)
    return np.stack([np.interp(targets, cum, p[:, 0]),
                     np.interp(targets, cum, p[:, 1])], axis=1)


def normalize(p):
    mn = p.min(axis=0)
    size = p.max(axis=0) - mn
    size = np.maximum(size, 0.15 * size.max())
    q = (p - mn) / size
    return q - q.mean(axis=0)


def transform(p, angle_deg, shear):
    q = p - p.mean(axis=0)
    q = np.stack([q[:, 0] + shear * q[:, 1], q[:, 1]], axis=1)
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return q @ np.array([[c, s], [-s, c]])


def build_templates():
    chars, arrays = [], []
    for ch, spec in LETTER_SPECS.items():
        if spec.get("match", True) is False:
            continue
        for v in spec["variants"]:
            chars.append(ch)
            arrays.append(normalize(resample(v)))
    return np.array(chars), np.stack(arrays)


TEMPLATE_CHARS, TEMPLATES = build_templates()
MAX_DIST = 0.5 * math.sqrt(2)


def recognize(pts):
    if len(pts) < 8:
        return "small", 0.0, None
    p = np.asarray(pts, dtype=float)
    w, h = np.ptp(p[:, 0]), np.ptp(p[:, 1])
    if max(w, h) < MIN_LETTER_SIZE:
        return "small", 0.0, None

    chord_vec = p[-1] - p[0]
    chord = float(np.linalg.norm(chord_vec))
    dx, dy = abs(chord_vec[0]), abs(chord_vec[1])
    if chord > MIN_LETTER_SIZE and dy > 2.5 * dx:
        rel = p - p[0]
        dev = np.abs(rel[:, 0] * chord_vec[1] - rel[:, 1] * chord_vec[0]) / chord
        if dev.max() < 0.10 * chord:
            return "I", 1.0, "I"

    r = resample(p)
    if r is None:
        return "small", 0.0, None

    best = {}
    for ang in ANGLES:
        for sh in SHEARS:
            c = normalize(transform(r, ang, sh))
            d = np.linalg.norm(TEMPLATES - c, axis=2).mean(axis=1)
            scores = 1.0 - d / MAX_DIST
            for ch, s in zip(TEMPLATE_CHARS, scores):
                if s > best.get(ch, -1):
                    best[ch] = s
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
    top_ch, top_s = ranked[0]
    second_s = ranked[1][1] if len(ranked) > 1 else 0.0
    if top_s >= SCORE_MIN and (top_s - second_s) >= MARGIN_MIN:
        return top_ch, float(top_s), top_ch
    return None, float(top_s), top_ch


def letter_points(letter):
    spec = LETTER_SPECS[letter["char"]]
    u = spec["variants"][0]
    h = letter["h"]
    w = h * spec["aspect"]
    pts = np.empty_like(u)
    pts[:, 0] = letter["cx"] + (u[:, 0] - 0.5) * w
    pts[:, 1] = letter["cy"] + (u[:, 1] - 0.5) * h
    return pts


def draw_letter(canvas, core, letter):
    pts = letter_points(letter).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts], False, letter["color"], THICKNESS, cv2.LINE_AA)
    cv2.polylines(core, [pts], False, (255, 255, 255), CORE_THICKNESS, cv2.LINE_AA)


def dist_to_segment(pts, a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ab = b - a
    denom = float(ab @ ab)
    if denom == 0:
        return np.linalg.norm(pts - a, axis=1)
    t = np.clip(((pts - a) @ ab) / denom, 0, 1)
    proj = a + t[:, None] * ab
    return np.linalg.norm(pts - proj, axis=1)


class Board:
    def __init__(self, shape):
        self.canvas = np.zeros(shape, np.uint8)
        self.core = np.zeros(shape, np.uint8)
        self.letters = []
        self.reset_stroke()

    def reset_stroke(self):
        self.pts = []
        self.broken = False
        self.snap = None

    def clear(self):
        self.canvas[:] = 0
        self.core[:] = 0
        self.letters = []
        self.reset_stroke()

    def begin_stroke(self):
        self.snap = (self.canvas.copy(), self.core.copy())

    def draw_segment(self, p0, p1, color):
        cv2.line(self.canvas, p0, p1, color, THICKNESS, cv2.LINE_AA)
        cv2.line(self.core, p0, p1, (255, 255, 255), CORE_THICKNESS, cv2.LINE_AA)

    def erase(self, p0, p1):
        if p0 is not None:
            cv2.line(self.canvas, p0, p1, 0, ERASER_RADIUS * 2)
            cv2.line(self.core, p0, p1, 0, ERASER_RADIUS * 2)
        cv2.circle(self.canvas, p1, ERASER_RADIUS, 0, -1)
        cv2.circle(self.core, p1, ERASER_RADIUS, 0, -1)
        a = p0 if p0 is not None else p1
        self.letters = [
            L for L in self.letters
            if dist_to_segment(letter_points(L), a, p1).min() > ERASER_RADIUS
        ]

    def finish_stroke(self, color, letter_mode):
        result = None
        if letter_mode and self.snap is not None and not self.broken:
            ch, score, guess = recognize(self.pts)
            p = np.asarray(self.pts, float)
            mn, mx = p.min(axis=0), p.max(axis=0)
            center = (mn + mx) / 2
            if ch is None:
                result = ("unknown", (int(center[0]), int(center[1])), guess, score)
            elif ch != "small":
                self.canvas[:] = self.snap[0]
                self.core[:] = self.snap[1]
                height = float(mx[1] - mn[1])
                if ch == "I":
                    height = float(np.linalg.norm(p[-1] - p[0]))
                self.letters.append({
                    "char": ch,
                    "cx": float(center[0]),
                    "cy": float(center[1]),
                    "h": max(height, MIN_LETTER_SIZE),
                    "color": color,
                })
                result = ("letter", ch)
        self.reset_stroke()
        return result

    def render(self, frame):
        canvas, core = self.canvas, self.core
        if self.letters:
            canvas, core = canvas.copy(), core.copy()
            for L in self.letters:
                draw_letter(canvas, core, L)

        h, w = frame.shape[:2]
        out = cv2.convertScaleAbs(frame, alpha=NEON_DIM)
        out = cv2.add(out, canvas)
        if canvas.any():
            small = cv2.resize(canvas, None, fx=0.25, fy=0.25,
                               interpolation=cv2.INTER_AREA)
            g1 = cv2.resize(cv2.GaussianBlur(small, (0, 0), 2), (w, h))
            g2 = cv2.resize(cv2.GaussianBlur(small, (0, 0), 6), (w, h))
            out = cv2.addWeighted(out, 1.0, g1, GLOW_STRENGTH, 0)
            out = cv2.addWeighted(out, 1.0, g2, GLOW_STRENGTH, 0)
        return cv2.add(out, core)


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75,
)


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def fingers_state(lm):
    p = lm.landmark
    wrist = p[0]
    state = [dist(p[4], p[17]) > dist(p[3], p[17]) * 1.1]
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        state.append(dist(p[tip], wrist) > dist(p[pip], wrist) * 1.1)
    return state


def classify(f):
    thumb, index, middle, ring, pinky = f
    if thumb and index and middle and ring and pinky:
        return "CLEAR"
    if index and middle and ring and not pinky:
        return "COLOR"
    if index and middle and not ring and not pinky:
        return "MOVE"
    if index and not middle and not ring and not pinky:
        return "DRAW"
    if pinky and not index and not middle and not ring:
        return "ERASE"
    return "NONE"


def smooth_point(prev, raw, width):
    if prev is None:
        return raw
    speed = float(np.linalg.norm(raw - prev))
    alpha = min(SMOOTH_MAX, SMOOTH_MIN + speed / (0.06 * width))
    return alpha * raw + (1 - alpha) * prev


DEFINITE = {"MOVE", "COLOR", "CLEAR", "ERASE"}


class GestureTracker:
    def __init__(self):
        self.stable = "NONE"
        self.history = deque(maxlen=STABLE_FRAMES)
        self.away = 0
        self.definite = 0

    def update(self, gesture):
        self.history.append(gesture)
        if self.stable == "DRAW":
            self.away = self.away + 1 if gesture != "DRAW" else 0
            self.definite = self.definite + 1 if gesture in DEFINITE else 0
            if self.definite >= STABLE_FRAMES or self.away >= LEAVE_FRAMES:
                same = len(set(self.history)) == 1
                self.stable = self.history[-1] if same else "NONE"
                self.away = self.definite = 0
        elif len(self.history) == STABLE_FRAMES and len(set(self.history)) == 1:
            self.stable = self.history[0]
        return self.stable


_BASE = {"THICKNESS": THICKNESS, "CORE_THICKNESS": CORE_THICKNESS,
         "ERASER_RADIUS": ERASER_RADIUS, "MIN_MOVE": MIN_MOVE,
         "MIN_LETTER_SIZE": MIN_LETTER_SIZE}


def apply_scale(width):
    global THICKNESS, CORE_THICKNESS, ERASER_RADIUS, MIN_MOVE, MIN_LETTER_SIZE
    k = width / 1280
    THICKNESS = max(3, round(_BASE["THICKNESS"] * k))
    CORE_THICKNESS = max(1, round(_BASE["CORE_THICKNESS"] * k))
    ERASER_RADIUS = max(15, round(_BASE["ERASER_RADIUS"] * k))
    MIN_MOVE = max(1, round(_BASE["MIN_MOVE"] * k))
    MIN_LETTER_SIZE = max(30, round(_BASE["MIN_LETTER_SIZE"] * k))


def put_text(img, text, org, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thick, cv2.LINE_AA)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    board = None
    color_idx = 0
    tracker = GestureTracker()
    stable = "NONE"
    sm_idx = None
    sm_pinky = None
    prev = None
    erase_prev = None
    letter_mode = False
    unknown_mark = None
    max_jump = 0.0
    glitches = 0
    show_fps = False
    fps = 0.0
    last_t = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        if board is None:
            board = Board(frame.shape)
            apply_scale(w)
            max_jump = MAX_JUMP_FRAC * w

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-3)
        last_t = now

        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        gesture = "NONE"
        hand_lm = None
        if result.multi_hand_landmarks:
            hand_lm = result.multi_hand_landmarks[0]
            gesture = classify(fingers_state(hand_lm))
            t = hand_lm.landmark[8]
            p = hand_lm.landmark[20]
            sm_idx = smooth_point(sm_idx, np.array([t.x * w, t.y * h]), w)
            sm_pinky = smooth_point(sm_pinky, np.array([p.x * w, p.y * h]), w)
        else:
            sm_idx = None
            sm_pinky = None

        old = stable
        stable = tracker.update(gesture)
        color = COLORS[color_idx]

        if stable != old:
            if old == "DRAW":
                res = board.finish_stroke(color, letter_mode)
                if res and res[0] == "unknown":
                    guess = res[2] or "-"
                    unknown_mark = [res[1], 40, f"? {guess} {res[3]:.2f}"]
            if stable == "COLOR":
                color_idx = (color_idx + 1) % len(COLORS)
            elif stable == "CLEAR":
                board.clear()
            prev = None
            erase_prev = None
            glitches = 0
        color = COLORS[color_idx]

        drawing = (stable == "DRAW" and gesture in ("DRAW", "NONE")
                   and sm_idx is not None)
        if drawing:
            pt = (int(sm_idx[0]), int(sm_idx[1]))
            if prev is None:
                if not board.pts:
                    board.begin_stroke()
                prev = pt
                board.pts.append(pt)
            else:
                d = math.hypot(pt[0] - prev[0], pt[1] - prev[1])
                if d > max_jump:
                    glitches += 1
                    if glitches >= 3:
                        board.broken = True
                        prev = pt
                        board.pts.append(pt)
                        glitches = 0
                else:
                    glitches = 0
                    if d >= MIN_MOVE:
                        board.draw_segment(prev, pt, color)
                        prev = pt
                        board.pts.append(pt)
        elif stable != "DRAW":
            prev = None

        erasing = stable == "ERASE" and gesture == "ERASE" and sm_pinky is not None
        if erasing:
            ep = (int(sm_pinky[0]), int(sm_pinky[1]))
            board.erase(erase_prev, ep)
            erase_prev = ep
        else:
            erase_prev = None

        output = board.render(frame)
        if hand_lm is not None:
            mp_draw.draw_landmarks(output, hand_lm, mp_hands.HAND_CONNECTIONS)

        if stable == "ERASE" and sm_pinky is not None:
            c = (int(sm_pinky[0]), int(sm_pinky[1]))
            cv2.circle(output, c, ERASER_RADIUS, (255, 255, 255), 2)
        elif sm_idx is not None:
            c = (int(sm_idx[0]), int(sm_idx[1]))
            if drawing:
                cv2.circle(output, c, 9, color, -1)
            else:
                cv2.circle(output, c, 11, color, 2)

        cv2.rectangle(output, (10, 10), (60, 60), color, -1)
        cv2.rectangle(output, (10, 10), (60, 60), (255, 255, 255), 2)
        if letter_mode:
            put_text(output, "LETTER MODE", (75, 45), 0.9, (0, 255, 255))
        if show_fps:
            put_text(output, f"{fps:.0f} FPS", (w - 150, 35), 0.8)

        if unknown_mark:
            unknown_mark[1] -= 1
            put_text(output, unknown_mark[2], unknown_mark[0], 1.0, (0, 255, 255), 2)
            if unknown_mark[1] <= 0:
                unknown_mark = None

        cv2.imshow("Air Draw", output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            board.clear()
        elif key == ord('l'):
            letter_mode = not letter_mode
        elif key == ord('f'):
            show_fps = not show_fps
        elif key == ord('s'):
            cv2.imwrite("drawing.png", board.render(np.zeros_like(frame)))

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
