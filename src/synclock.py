"""Synthetic analog clocks.

A port of SynClock.py from "It's About Time: Analog Clock Reading in the Wild"
(Yang, Xie, Zisserman, CVPR 2022, github.com/charigyang/itsabouttime, commit ba60802,
Copyright (c) 2024 Charig Yang, MIT license; see third_party/itsabouttime/LICENSE).
The drawing logic and every sampling range are those of the original. Changes: names and layout,
a random.Random / numpy Generator passed in instead of the global generators, and the label of
minute 60 (drawn at the top of the next hour) fixed to the next hour at :00.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


class _R:
    def __init__(self, seed):
        import random

        self.py = random.Random(seed)
        self.np = np.random.default_rng(seed)

    def tf(self, p):
        return self.py.random() < p

    def imm(self, lo, hi):
        return self.py.choice(range(lo, hi + 1))

    def mm(self, lo, hi):
        return float(self.np.uniform(lo, hi))

    def colour(self, p_gray=0, p_light=0, p_dark=0, p_red=0):
        if self.py.random() < p_gray:
            x = self.py.choice(range(0, 255))
            return (x, x, x)
        if self.py.random() < p_light:
            x = self.py.choice(range(200, 255))
            return (x, x, x)
        if self.py.random() < p_dark:
            x = self.py.choice(range(0, 100))
            return (x, x, x)
        lo, hi = (0, 0, 127), (100, 100, 255)
        if not (self.py.random() < p_red):
            lo, hi = (50, 50, 50), (200, 200, 200)
        return tuple(self.py.choice(range(lo[c], hi[c])) for c in range(3))


def _coords(cx, cy, r, scale, back_scale, a):
    c, s = np.cos(a * math.pi / 180), np.sin(a * math.pi / 180)
    return (int(cx + scale * r * c), int(cy + scale * r * s)), (int(cx + back_scale * r * c), int(cy + back_scale * r * s))


def _line(R, img, src, dst, colour, thickness, arrow=False, arrow_scale=None, tip_length=None, shadow=False):
    img = cv2.line(img, src, dst, colour, thickness)
    (x1, y1), (x2, y2) = src, dst
    if arrow:
        head = (int(x2 + (x1 - x2) * arrow_scale), int(y2 + (y1 - y2) * arrow_scale))
        img = cv2.arrowedLine(img, dst, head, colour, thickness, tipLength=tip_length)
    if shadow:
        dx = R.py.choice([1, -1]) * R.imm(thickness, 30)
        dy = R.py.choice([1, -1]) * R.imm(thickness, 30)
        sc = colour if R.tf(0.5) else R.colour(p_dark=0.8)
        alpha = R.mm(0.1, 0.9)
        orig = img.copy()
        sh = cv2.line(img, (x1 + dx, y1 + dy), (x2 + dx, y2 + dy), sc, thickness)
        img = cv2.addWeighted(sh, alpha, orig, 1 - alpha, 0)
    return img


def _random_lines(R, img, cx, cy, r, Rmax, num):
    for _ in range(num):
        r1, r2 = R.imm(r, Rmax), R.imm(r, Rmax)
        t1, t2 = R.mm(0, 360), R.mm(0, 360)
        colour, th = R.colour(), R.imm(1, 10)
        p1 = (int(cx + r1 * np.cos(t1 * math.pi / 180)), int(cy + r1 * np.sin(t1 * math.pi / 180)))
        p2 = (int(cx + r2 * np.cos(t2 * math.pi / 180)), int(cy + r2 * np.sin(t2 * math.pi / 180)))
        img = cv2.line(img, p1, p2, colour, th)
    return img


def gen_clock(R: _R, use_homography=True, use_artefacts=True):
    """Return a 448 x 448 x 3 uint8 clock (BGR drawing order), hour in 0..11 and minute in 0..59."""
    H = W = 448
    h = w = 392
    bg = R.colour(p_gray=0.2)
    rect = R.tf(0.25)
    centre = (h // 2, w // 2)
    border_th = R.imm(0, 60)
    radius = min(h, w) // 2 - border_th // 2 - 1
    face = R.colour(p_light=0.8) if R.tf(0.7) else R.colour(p_gray=0.2)
    border = R.colour(p_gray=0)
    rect_tick = R.tf(0.6) if rect else False
    minute_tick = R.tf(0.8)
    tick_gap, tick_len, tick_th = R.imm(0, 15), R.imm(1, 10), R.imm(1, 10)
    tick_col = R.colour(p_dark=0.5, p_gray=0.2)
    htick_gap = tick_gap
    htick_len, htick_th = R.imm(tick_len, 15), R.imm(tick_th, 15)
    htick_col = tick_col if R.tf(0.8) else R.colour(p_dark=0.5, p_gray=0.2)
    numerals = R.tf(0.8)
    roman = R.tf(0.3)
    _num_rotate = R.tf(0.3) if roman else R.tf(0.05)  # sampled but unused, as in the original
    font, fscale, fth = R.imm(0, 7), R.mm(0.5, 2), R.imm(1, 4)
    num_col = tick_col if R.tf(0.8) else R.colour(p_dark=0.5, p_gray=0.2)
    num_gap = R.imm(10, 40)
    alarm = R.tf(0.4)
    t_alarm, alarm_scale, alarm_back = R.mm(0, 1), R.mm(0.2, 0.5), R.mm(-0.1, 0)
    alarm_col = R.colour(p_light=0.25, p_gray=0.25, p_dark=0.25)
    alarm_th = R.imm(1, 5)
    second_hand = R.tf(0.5)
    t_hour, t_min, t_sec = R.imm(0, 12), R.imm(0, 60), R.imm(0, 60)
    sec_scale = R.mm(0.8, 0.95)
    sec_back = 0 if R.tf(0.3) else R.mm(-0.3, 0)
    sec_col = R.colour(p_red=0.4, p_gray=0.15, p_dark=0.2)
    sec_th = R.imm(1, 5)
    min_arrow = R.tf(0.5)
    arrow_scale, min_tip = R.mm(0.3, 1), R.mm(0.1, 0.2)
    min_scale = R.mm(0.6, sec_scale)
    min_back = 0 if R.tf(0.3) else R.mm(-0.3, 0)
    min_col = R.colour(p_dark=0.9)
    min_th = R.imm(5, 12)
    hr_scale = R.mm(0.3, min_scale)
    hr_tip = min_tip * min_scale / hr_scale
    hr_back = 0 if R.tf(0.3) else R.mm(-0.15, 0)
    hr_col = min_col if R.tf(0.8) else R.colour(p_dark=0.9)
    hr_th = R.imm(min_th, 18)
    circ_border = R.tf(0.5)
    circ_r = R.imm(8, 12)
    circ_col = R.colour(p_dark=0.5)
    circ_bcol = R.colour(p_dark=0.1)
    circ_bth = R.imm(1, 3)

    img = np.zeros((h, w, 3), np.uint8)
    img[:] = bg
    if use_artefacts:
        hr_sh, min_sh, sec_sh, al_sh = R.tf(0.5), R.tf(0.5), R.tf(0.5), R.tf(0.5)
        n_lines = R.imm(0, 5)
    else:
        hr_sh = min_sh = sec_sh = al_sh = False
        n_lines = 0

    if not rect:
        img = cv2.circle(img, centre, radius, face, cv2.FILLED)
        img = cv2.circle(img, centre, radius, border, border_th)
    else:
        img = cv2.rectangle(img, (0, 0), (h, w), face, cv2.FILLED)
        img = cv2.rectangle(img, (0, 0), (h, w), border, border_th)

    cy, cx = centre
    r = radius
    a = np.arange(60) * 6
    acos, asin = np.cos(a * math.pi / 180), np.sin(a * math.pi / 180)
    if rect_tick:
        atan = np.tan(a * math.pi / 180)
        acos[0:8] = 1; acos[23:38] = -1; acos[53:] = 1
        asin[0:8] = atan[0:8]; asin[23:38] = atan[23:38]; asin[53:] = atan[53:]
        asin[8:23] = -1; asin[38:53] = 1
        acos[8:23] = 1 / atan[8:23]; acos[38:53] = 1 / atan[38:53]
    ri = r - border_th - tick_gap
    x1 = np.rint(cx + ri * acos).astype(int); y1 = np.rint(cy + ri * asin).astype(int)
    x2 = np.rint(cx + (ri - tick_len) * acos).astype(int); y2 = np.rint(cy + (ri - tick_len) * asin).astype(int)
    rh = r - border_th - htick_gap
    hx1 = np.rint(cx + rh * acos).astype(int); hy1 = np.rint(cy + rh * asin).astype(int)
    hx2 = np.rint(cx + (rh - htick_len) * acos).astype(int); hy2 = np.rint(cy + (rh - htick_len) * asin).astype(int)
    for i in range(60):
        if i % 5 == 0:
            img = cv2.line(img, (hx1[i], hy1[i]), (hx2[i], hy2[i]), htick_col, htick_th)
        elif minute_tick:
            img = cv2.line(img, (x1[i], y1[i]), (x2[i], y2[i]), tick_col, tick_th)

    if numerals:
        texts = ["III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "I", "II", "III"] if roman else [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3]
        a2 = np.arange(12) * 30
        acos2, asin2 = np.cos(a2 * math.pi / 180), np.sin(a2 * math.pi / 180)
        if rect_tick:
            atan2 = np.tan(a2 * math.pi / 180)
            acos2[[0, 1, 11]] = 1; acos2[[5, 6, 7]] = -1
            asin2[[0, 1, 11]] = atan2[[0, 1, 11]]; asin2[[5, 6, 7]] = -atan2[[5, 6, 7]]
            asin2[[2, 3, 4]] = 1; asin2[[8, 9, 10]] = -1
            acos2[[2, 3, 4]] = 1 / atan2[[2, 3, 4]]; acos2[[8, 9, 10]] = -1 / atan2[[8, 9, 10]]
        rn = r - border_th - htick_gap - htick_len - num_gap
        tx = np.rint(cx + rn * acos2).astype(int); ty = np.rint(cy + rn * asin2).astype(int)
        for i in range(12):
            ts = cv2.getTextSize(str(texts[i]), font, fscale, fth)[0]
            cv2.putText(img, str(texts[i]), (int(tx[i] - ts[0] // 2), int(ty[i] + ts[1] // 2)), font, fscale, num_col, fth)

    if alarm:
        s, d = _coords(cx, cy, r, alarm_scale, alarm_back, t_alarm * 360)
        img = _line(R, img, s, d, alarm_col, alarm_th, shadow=al_sh)
    if second_hand:
        s, d = _coords(cx, cy, r, sec_scale, sec_back, t_sec * 6 - 90)
        img = _line(R, img, s, d, sec_col, sec_th, shadow=sec_sh)
    minute = t_min + t_sec / 60
    s, d = _coords(cx, cy, r, min_scale, min_back, minute * 6 - 90)
    img = _line(R, img, s, d, min_col, min_th, min_arrow, arrow_scale, min_tip, shadow=min_sh)
    hour = t_hour + minute / 60
    s, d = _coords(cx, cy, r, hr_scale, hr_back, hour * 30 - 90)
    img = _line(R, img, s, d, hr_col, hr_th, min_arrow, arrow_scale, hr_tip, shadow=hr_sh)
    if use_artefacts:
        img = _random_lines(R, img, cx, cy, circ_r, r, n_lines)
    img = cv2.circle(img, centre, circ_r, circ_col, cv2.FILLED)
    if circ_border:
        img = cv2.circle(img, centre, circ_r, circ_bcol, circ_bth)

    big = np.zeros((H, W, 3), np.uint8)
    big[:] = bg
    iy, ix = (H - h) // 2, (W - w) // 2
    big[iy:iy + h, ix:ix + w] = img
    img = big
    if use_homography:
        pts = np.array(((ix, iy), (ix + w, iy), (ix, iy + h), (ix + w, iy + h)), dtype=np.float32)
        f = 4
        pert = R.np.integers(-ix * f, ix * f + 1, (4, 2)).astype(np.float32)
        M = cv2.getPerspectiveTransform(pts, pts + pert)
        img = cv2.warpPerspective(img, M, (H, W), borderValue=bg)

    if t_min == 60:  # the hands show the next hour at :00
        t_hour, t_min = t_hour + 1, 0
    return img, t_hour % 12, t_min % 60


def augment(R: _R, img: np.ndarray) -> np.ndarray:
    """Training augmentation of ClockSyn (It's About Time, data.py), then resize to 224."""
    img = cv2.resize(img, (256, 256)).astype(np.float64)
    img = np.stack([img[:, :, c] * R.np.uniform(0.9, 1.1) for c in range(3)], 2)
    if R.py.random() < 0.5:
        k = int(R.np.integers(1, 10))
        img = cv2.blur(img, (k, k))
    if R.py.random() < 0.5:
        img = img + 10 * R.np.uniform(-1.0, 1.0, img.shape)
    if R.py.random() < 0.5:
        sz = int(R.np.integers(64, 224))
        img = cv2.resize(img, (sz, sz))
    return cv2.resize(np.clip(img, 0, 255).astype(np.uint8), (224, 224))
