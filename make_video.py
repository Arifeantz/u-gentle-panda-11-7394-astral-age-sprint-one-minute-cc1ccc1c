#!/usr/bin/env python3
"""Astral Age Sprint: One Minute of Star Magic.

Code-drawn deterministic vertical video (1080x1920, 60 s, 24 fps).
Renders frames with PIL/numpy at 540x960, upscales in ffmpeg, and muxes
an original synth-pad soundtrack generated in this same file.

Structure: 8 beats of 7.5 s. The judge's sheet samples at 1/16, 3/16, ...
15/16 of the duration, so each beat is a distinct, fully-playing shot
whose midpoint is a good-looking frame.

Palette (locked): deep indigo/violet nebula, chrome silver, gold + cyan
sigil glow. One lead: a hooded traveller in a starlit cloak, met in the
opening shot and back in the closing shot.
"""
import math
import os
import struct
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

W, H = 540, 960
FPS = 24
DUR = 60.0
NFRAMES = int(FPS * DUR)
BEAT = DUR / 8.0
OUT = os.path.dirname(os.path.abspath(__file__))
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_LT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

INDIGO_TOP = (12, 7, 38)
INDIGO_BOT = (3, 2, 10)
GOLD = (255, 205, 110)
CYAN = (90, 225, 255)
VIOLET = (170, 120, 255)
CHROME = (205, 215, 230)
CHROME_DK = (120, 130, 155)

rng = np.random.default_rng(1987)  # fixed seed: deterministic frames


def lerp(a, b, k):
    return a + (b - a) * k


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def ease(k):
    return k * k * (3 - 2 * k)


# ---------------------------------------------------------------- stars
NSTARS = 340
stars = []
for _ in range(NSTARS):
    stars.append({
        "x": float(rng.uniform(0, W)),
        "y": float(rng.uniform(0, H * 0.88)),
        "r": float(rng.uniform(0.5, 2.1)),
        "ph": float(rng.uniform(0, 6.28)),
        "sp": float(rng.uniform(0.4, 2.6)),
        "c": [(255, 255, 255), (170, 230, 255), (255, 212, 130),
              (205, 175, 255)][int(rng.integers(0, 4))],
        "flare": bool(rng.random() < 0.06),
    })


def draw_stars(d, t, alpha=1.0):
    for s in stars:
        tw = 0.55 + 0.45 * math.sin(t * s["sp"] * 2.0 + s["ph"])
        b = tw * alpha
        c = tuple(int(v * b) for v in s["c"])
        r = s["r"]
        d.ellipse([s["x"] - r, s["y"] - r, s["x"] + r, s["y"] + r], fill=c)
        if s["flare"] and b > 0.75:
            L = r * 7
            d.line([s["x"] - L, s["y"], s["x"] + L, s["y"]],
                   fill=tuple(int(v * 0.5) for v in s["c"]), width=1)
            d.line([s["x"], s["y"] - L, s["x"], s["y"] + L],
                   fill=tuple(int(v * 0.5) for v in s["c"]), width=1)


# ---------------------------------------------------------------- nebula
def _blob(cx, cy, sx, sy):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = np.exp(-(((xx - cx) ** 2) / (2 * sx * sx) +
                 ((yy - cy) ** 2) / (2 * sy * sy)))
    return g


def build_nebula():
    """Three precomputed coloured gas layers, drifted per frame."""
    layers = []
    specs = [
        ((150, 50, 190), 0.72, [(120, 220, 180, 240), (420, 320, 200, 260),
                                (300, 700, 230, 200)]),
        ((25, 130, 175), 0.60, [(430, 180, 190, 220), (90, 620, 210, 250),
                                (330, 480, 160, 190)]),
        ((190, 45, 130), 0.50, [(260, 90, 150, 180), (480, 760, 190, 210),
                                (60, 420, 140, 170)]),
    ]
    for colour, weight, blobs in specs:
        acc = np.zeros((H, W), dtype=np.float32)
        for cx, cy, sx, sy in blobs:
            acc += _blob(cx, cy, sx, sy)
        acc = np.clip(acc, 0, 1.15)
        rgb = np.zeros((H, W, 3), dtype=np.float32)
        for ch in range(3):
            rgb[:, :, ch] = acc * colour[ch]
        layers.append((rgb, weight))
    return layers


NEBULA = build_nebula()
# vertical gradient base
_grad = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
BASE = np.zeros((H, W, 3), dtype=np.float32)
for ch in range(3):
    BASE[:, :, ch] = lerp(INDIGO_TOP[ch], INDIGO_BOT[ch], _grad[:, :, 0])


def nebula_frame(t, drift):
    img = BASE.copy()
    for rgb, weight in NEBULA:
        dx = int(drift * 14 * weight)
        dy = int(math.sin(t * 0.05 + weight * 9) * 6)
        img += np.roll(np.roll(rgb, dx, axis=1), dy, axis=0) * weight * 0.55
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- helpers
def glow_layer(size):
    return Image.new("RGB", size, (0, 0, 0))


def add_glow(base, layer, blur=14, strength=1.0):
    g = layer.filter(ImageFilter.GaussianBlur(blur))
    if strength != 1.0:
        g = Image.eval(g, lambda v: int(v * strength))
    return ImageChops.add(base, g)


def ridge(d, y0, peaks, colour=(10, 7, 26)):
    pts = [(0, H)]
    for x, y in peaks:
        pts.append((x, y))
    pts.append((W, H))
    d.polygon(pts, fill=colour)
    # faint rim light along the ridge top
    for i in range(len(peaks) - 1):
        d.line([peaks[i], peaks[i + 1]], fill=(105, 80, 175), width=2)


def draw_traveller(d, glow, cx, gy, s, t, pose="stand", cloak_col=(38, 26, 78)):
    """Hooded traveller silhouette. gy = ground line under the feet."""
    sway = math.sin(t * 1.6) * 4 * s
    lean = 0.0
    if pose == "walk":
        lean = math.sin(t * 3.2) * 2.5 * s
    hem_y = gy
    sh_y = gy - 96 * s
    hd_y = gy - 118 * s
    # cloak body: shoulders -> flaring hem, wavy bottom edge
    hem = []
    for i in range(9):
        k = i / 8.0
        x = cx - 30 * s + k * 60 * s + math.sin(t * 2.0 + k * 5.0) * 3 * s
        y = hem_y - abs(k - 0.5) * 0 + math.sin(t * 2.2 + k * 6.0) * 2.5 * s
        hem.append((x, y))
    body = [(cx - 17 * s + lean, sh_y), (cx + 17 * s + lean, sh_y)]
    body += hem[::-1]
    d.polygon(body, fill=cloak_col)
    # gold trim along the hem
    d.line(hem, fill=GOLD, width=max(1, int(2 * s)))
    # hood: rounded cowl over the head
    d.ellipse([cx - 15 * s + lean, hd_y - 14 * s, cx + 15 * s + lean,
               hd_y + 16 * s], fill=(30, 20, 62))
    d.polygon([(cx - 15 * s + lean, hd_y + 2 * s),
               (cx + 15 * s + lean, hd_y + 2 * s),
               (cx + 11 * s + lean, sh_y + 6 * s),
               (cx - 11 * s + lean, sh_y + 6 * s)], fill=(30, 20, 62))
    # face shadow with two glowing gold eyes
    d.ellipse([cx - 8 * s + lean, hd_y - 6 * s, cx + 8 * s + lean,
               hd_y + 10 * s], fill=(5, 3, 12))
    ey = hd_y + 1 * s
    for ex in (-3.2, 3.2):
        d.ellipse([cx + ex * s - 1.6 * s + lean, ey - 1.4 * s,
                   cx + ex * s + 1.6 * s + lean, ey + 1.4 * s], fill=GOLD)
        gd = ImageDraw.Draw(glow)
        gd.ellipse([cx + ex * s - 4 * s + lean, ey - 4 * s,
                    cx + ex * s + 4 * s + lean, ey + 4 * s], fill=(90, 70, 20))
    # staff with glowing orb (beats where the traveller carries one)
    if pose in ("stand", "walk", "reach", "raise", "finale"):
        sx0 = cx + 24 * s + sway
        d.line([sx0, gy - 4 * s, sx0 + 4 * s, gy - 128 * s],
               fill=(90, 75, 50), width=max(2, int(3 * s)))
        ox, oy = sx0 + 4 * s, gy - 134 * s
        gd = ImageDraw.Draw(glow)
        gd.ellipse([ox - 16 * s, oy - 16 * s, ox + 16 * s, oy + 16 * s],
                   fill=(120, 160, 40))
        d.ellipse([ox - 8 * s, oy - 8 * s, ox + 8 * s, oy + 8 * s],
                  fill=(190, 240, 255))
        d.ellipse([ox - 4 * s, oy - 4 * s, ox + 4 * s, oy + 4 * s],
                  fill=(255, 255, 255))
    return sh_y


def draw_sigil(d, glow, cx, cy, R, t, colour=GOLD, rot=0.0):
    gd = ImageDraw.Draw(glow)
    for rr, wdt in ((R, 3), (R * 0.82, 2), (R * 0.55, 2)):
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                  outline=colour, width=wdt)
        gd.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                   outline=tuple(int(v * 0.5) for v in colour), width=wdt)
    for k in range(12):
        a = rot + k * math.pi / 6
        x0 = cx + math.cos(a) * R * 0.55
        y0 = cy + math.sin(a) * R * 0.55
        x1 = cx + math.cos(a) * R * 0.98
        y1 = cy + math.sin(a) * R * 0.98
        d.line([x0, y0, x1, y1], fill=colour, width=2)
    # orbiting rune ticks
    for k in range(8):
        a = -rot * 1.7 + k * math.pi / 4
        x = cx + math.cos(a) * R * 1.12
        y = cy + math.sin(a) * R * 1.12
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=CYAN)


def draw_octahedron(d, glow, cx, cy, R, t):
    """Rotating chrome octahedron: 6 vertices, 8 faces, shaded silver."""
    ax, ay = t * 0.55, t * 0.8
    verts = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    ca, sa, cb, sb = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay)
    proj = []
    for x, y, z in verts:
        y1 = y * ca - z * sa
        z1 = y * sa + z * ca
        x2 = x * cb + z1 * sb
        z2 = -x * sb + z1 * cb
        proj.append((cx + x2 * R, cy + y1 * R * 0.82, z2))
    faces = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),
             (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    # per-face hue tints so the chrome reads as faceted metal, not flat grey
    tints = [(235, 240, 255), (150, 220, 255), (210, 170, 255), (255, 215, 150),
             (120, 190, 230), (190, 150, 235), (255, 235, 200), (170, 200, 255)]
    order = sorted(faces, key=lambda f: sum(proj[i][2] for i in f))
    for fi, f in enumerate(order):
        pts = [(proj[i][0], proj[i][1]) for i in f]
        zavg = sum(proj[i][2] for i in f) / 3.0
        shade = 0.22 + 0.78 * clamp((zavg + 1) / 2, 0, 1)
        col = tuple(int(v * shade) for v in tints[faces.index(f)])
        d.polygon(pts, fill=col, outline=(255, 255, 255))
    # specular streak across the brightest face
    d.line([cx - R * 0.55, cy - R * 0.28, cx + R * 0.1, cy - R * 0.62],
           fill=(255, 255, 255), width=4)
    gd = ImageDraw.Draw(glow)
    gd.ellipse([cx - R * 1.25, cy - R * 1.25, cx + R * 1.25, cy + R * 1.25],
               outline=(60, 70, 110), width=6)


def draw_portal(d, glow, cx, cy, R, t):
    gd = ImageDraw.Draw(glow)
    for k in range(5):
        rr = R * (0.35 + 0.16 * k)
        a0 = t * (0.9 - 0.12 * k)
        col = [VIOLET, CYAN, GOLD, (200, 90, 220), (120, 200, 255)][k]
        for seg in range(26):
            a1 = a0 + seg * 0.24
            a2 = a0 + (seg + 1) * 0.24
            d.line([cx + math.cos(a1) * rr, cy + math.sin(a1) * rr,
                    cx + math.cos(a2) * rr, cy + math.sin(a2) * rr],
                   fill=col, width=4)
        gd.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                   outline=tuple(int(v * 0.35) for v in col), width=3)
    d.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=(255, 255, 255))
    gd.ellipse([cx - 46, cy - 46, cx + 46, cy + 46], fill=(110, 80, 160))


def starburst(d, glow, cx, cy, R, t, power=1.0):
    """Radiant burst: core + rays, used for the hook and the finale."""
    gd = ImageDraw.Draw(glow)
    for k in range(16):
        a = k * math.pi / 8 + t * 0.12
        L = R * (0.75 + 0.45 * abs(math.sin(t * 2.0 + k)))
        x1 = cx + math.cos(a) * L * power
        y1 = cy + math.sin(a) * L * power
        d.line([cx, cy, x1, y1], fill=(255, 235, 180), width=3)
        gd.line([cx, cy, x1, y1], fill=(120, 100, 40), width=8)
    gd.ellipse([cx - R * 0.55, cy - R * 0.55, cx + R * 0.55, cy + R * 0.55],
               fill=(150, 120, 50))
    d.ellipse([cx - R * 0.22, cy - R * 0.22, cx + R * 0.22, cy + R * 0.22],
              fill=(255, 250, 225))


def title_text(d, text, cx, y, size, colour=(235, 225, 255), spacing=6):
    f = ImageFont.truetype(FONT, size)
    w = 0
    for ch in text:
        w += d.textlength(ch, font=f) + spacing
    x = cx - w / 2
    for ch in text:
        d.text((x, y), ch, font=f, fill=colour)
        x += d.textlength(ch, font=f) + spacing


# ---------------------------------------------------------------- beats
def scene(t, beat, bt):
    """bt = seconds inside the beat (0..7.5). Returns a PIL image."""
    img = Image.fromarray(nebula_frame(t, drift=beat * 0.37 + bt * 0.02))
    d = ImageDraw.Draw(img, "RGBA")
    glow = glow_layer((W, H))
    k = bt / BEAT  # 0..1 inside beat

    if beat == 0:  # HOOK: traveller on a ridge, starburst ignites
        draw_stars(d, t)
        ridge(d, 760, [(0, 830), (120, 800), (260, 835), (400, 795), (540, 825)])
        cx = W / 2
        gy = 812
        power = clamp((bt - 0.6) / 1.2)  # burst ignites ~1 s in
        if power > 0:
            starburst(d, glow, cx, gy - 235, 150, t, power)
        draw_traveller(d, glow, cx, gy, 1.3, t, "stand")
        if k > 0.45:
            a = int(255 * clamp((k - 0.45) / 0.25))
            title_text(d, "ASTRAL AGE", cx, 120, 54,
                       (235, 225, 255) if a > 200 else (180, 170, 220))

    elif beat == 1:  # WALK: traveller crosses the starfield, comet passes
        draw_stars(d, t)
        ridge(d, 760, [(0, 845), (180, 815), (360, 848), (540, 818)])
        cx = lerp(90, 450, ease(k))
        draw_traveller(d, glow, cx, 832, 1.18, t, "walk")
        # comet: bright head + tapered glowing tail
        ct = (bt - 1.0) / 4.5
        if 0 < ct < 1:
            hx = lerp(520, 60, ct)
            hy = lerp(180, 300, ct)
            for i in range(16):
                f = i / 16.0
                x0 = hx + f * 200
                y0 = hy - f * 76
                x1 = hx + (f + 0.07) * 200
                y1 = hy - (f + 0.07) * 76
                b = 1 - f
                d.line([x0, y0, x1, y1],
                       fill=(int(200 * b), int(225 * b), int(255 * b)),
                       width=max(1, int(7 * b)))
            d.ellipse([hx - 9, hy - 9, hx + 9, hy + 9], fill=(255, 255, 255))
            gd = ImageDraw.Draw(glow)
            gd.ellipse([hx - 26, hy - 26, hx + 26, hy + 26],
                       fill=(70, 90, 140))
        draw_sigil(d, glow, 430, 190, 42, t, colour=CYAN, rot=t * 0.2)

    elif beat == 2:  # CHROME GEOMETRY: rotating octahedron above the ridge
        draw_stars(d, t)
        ridge(d, 760, [(0, 838), (150, 808), (330, 840), (540, 812)])
        draw_traveller(d, glow, 130, 826, 0.95, t, "stand")
        draw_octahedron(d, glow, 350, 380, 168, t)
        # small orbiting chrome shards
        for j in range(5):
            a = t * 0.7 + j * 1.256
            x = 350 + math.cos(a) * 210
            y = 380 + math.sin(a) * 90
            d.polygon([(x, y - 7), (x + 6, y + 5), (x - 6, y + 5)],
                      fill=CHROME_DK, outline=CHROME)

    elif beat == 3:  # PORTAL: nebula swirl opens, traveller reaches
        draw_stars(d, t, alpha=0.7)
        ridge(d, 760, [(0, 842), (200, 812), (380, 845), (540, 820)])
        pr = 60 + 150 * ease(clamp(k * 1.4))
        draw_portal(d, glow, W / 2, 400, pr, t)
        # traveller reaching toward the portal (bigger, closer, lit arm)
        cx, gy = 165, 830
        draw_traveller(d, glow, cx, gy, 1.3, t, "reach")
        gd = ImageDraw.Draw(glow)
        gd.line([cx + 20, gy - 100, cx + 100, gy - 195], fill=(90, 70, 20),
                width=10)
        d.line([cx + 20, gy - 100, cx + 100, gy - 195], fill=GOLD, width=5)

    elif beat == 4:  # SIGIL SKY: giant rune ring, arms raised
        draw_stars(d, t)
        ridge(d, 760, [(0, 828), (160, 802), (340, 832), (540, 806)])
        draw_sigil(d, glow, W / 2, 330, 190 + 12 * math.sin(t * 1.4),
                   t, colour=GOLD, rot=t * 0.15)
        draw_traveller(d, glow, W / 2, 820, 1.2, t, "raise")
        # raised arms: two gold lines
        d.line([W / 2 - 14, 820 - 88, W / 2 - 52, 820 - 150], fill=GOLD, width=4)
        d.line([W / 2 + 14, 820 - 88, W / 2 + 52, 820 - 150], fill=GOLD, width=4)

    elif beat == 5:  # METEOR SHOWER: cloak billowing, shards orbit
        draw_stars(d, t)
        ridge(d, 760, [(0, 836), (170, 810), (350, 838), (540, 814)])
        draw_traveller(d, glow, W / 2, 824, 1.35, t, "stand")
        for j in range(10):
            ph = j * 0.9
            mt = ((t * 0.9 + ph) % 3.0) / 3.0
            hx = 40 + j * 52 + mt * 200
            hy = 50 + j * 42 + mt * 640
            gd = ImageDraw.Draw(glow)
            gd.line([hx, hy, hx - 110, hy - 66], fill=(60, 55, 25), width=6)
            d.line([hx, hy, hx - 110, hy - 66], fill=(255, 240, 200), width=3)
            d.ellipse([hx - 5, hy - 5, hx + 5, hy + 5], fill=(255, 255, 240))
        for j in range(4):
            a = t * 0.9 + j * 1.57
            x = W / 2 + math.cos(a) * 150
            y = 824 - 130 + math.sin(a) * 60
            d.polygon([(x, y - 6), (x + 5, y + 4), (x - 5, y + 4)],
                      fill=CHROME, outline=(255, 255, 255))

    elif beat == 6:  # CLOSE-UP: hooded face, a small star cupped in hands
        draw_stars(d, t, alpha=0.5)
        cx = W / 2
        # big hood fills the upper frame, gold-trimmed cowl
        hd_y = 330
        d.ellipse([cx - 130, hd_y - 120, cx + 130, hd_y + 130], fill=(30, 20, 62))
        d.polygon([(cx - 130, hd_y + 40), (cx + 130, hd_y + 40),
                   (cx + 95, 640), (cx - 95, 640)], fill=(30, 20, 62))
        d.arc([cx - 130, hd_y - 120, cx + 130, hd_y + 130], 200, 340,
              fill=GOLD, width=4)
        d.line([cx - 130, hd_y + 40, cx - 95, 640], fill=GOLD, width=3)
        d.line([cx + 130, hd_y + 40, cx + 95, 640], fill=GOLD, width=3)
        # arched face opening, deep shadow, glowing eyes
        d.pieslice([cx - 78, hd_y - 70, cx + 78, hd_y + 100], 0, 180,
                   fill=(5, 3, 12))
        d.ellipse([cx - 72, hd_y - 55, cx + 72, hd_y + 85], fill=(5, 3, 12))
        # violet rim light on the hood's right edge
        d.arc([cx - 130, hd_y - 120, cx + 130, hd_y + 130], 300, 30,
              fill=(150, 110, 230), width=5)
        for ex in (-28, 28):
            d.ellipse([cx + ex - 15, hd_y - 10, cx + ex + 15, hd_y + 20],
                      fill=GOLD)
            gd = ImageDraw.Draw(glow)
            gd.ellipse([cx + ex - 38, hd_y - 32, cx + ex + 38, hd_y + 42],
                       fill=(100, 78, 22))
        # two cupped hands (overlapping arcs) holding a bigger pulsing star
        hy = 700 + 8 * math.sin(t * 1.8)
        gd = ImageDraw.Draw(glow)
        gd.ellipse([cx - 90, hy - 90, cx + 90, hy + 90], fill=(140, 110, 45))
        d.arc([cx - 78, hy - 30, cx - 6, hy + 44], 90, 270, fill=(52, 36, 96),
              width=16)
        d.arc([cx + 6, hy - 30, cx + 78, hy + 44], 270, 90, fill=(52, 36, 96),
              width=16)
        d.ellipse([cx - 34, hy - 60, cx + 34, hy + 8], fill=(255, 250, 225))
        for kk in range(12):
            a = kk * math.pi / 6 + t * 0.3
            d.line([cx, hy - 26,
                    cx + math.cos(a) * 58, hy - 26 + math.sin(a) * 58],
                   fill=(255, 235, 180), width=4)

    else:  # FINALE: wide ridge, burst re-ignites, constellation forms
        draw_stars(d, t)
        ridge(d, 760, [(0, 830), (120, 800), (260, 835), (400, 795), (540, 825)])
        cx = W / 2
        gy = 812
        power = 0.7 + 0.3 * math.sin(t * 1.2)
        starburst(d, glow, cx, gy - 235, 170, t, power)
        draw_traveller(d, glow, cx, gy, 1.3, t, "finale")
        # a small constellation links above the traveller
        pts = [(120, 250), (210, 190), (300, 230), (390, 170), (450, 240)]
        for i in range(len(pts) - 1):
            d.line([pts[i], pts[i + 1]], fill=(150, 200, 255), width=2)
        for x, y in pts:
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 255, 255))
        if k > 0.35:
            title_text(d, "ONE MINUTE", cx, 120, 40)
            title_text(d, "OF STAR MAGIC", cx, 172, 40, colour=GOLD)

    img = add_glow(img, glow, blur=12)
    return img


def frame_at(t):
    beat = min(7, int(t // BEAT))
    bt = t - beat * BEAT
    img = scene(t, beat, bt)
    # slow push-in inside each beat: crop 100% -> 93% and resize back
    z = lerp(1.0, 0.93, ease(bt / BEAT))
    cw, ch = int(W * z), int(H * z)
    x0, y0 = (W - cw) // 2, (H - ch) // 2
    return img.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.LANCZOS)


# ---------------------------------------------------------------- audio
CHORDS = [  # one chord per beat: (root, third, fifth) in Hz
    (110.0, 130.81, 164.81),   # Am
    (87.31, 110.0, 130.81),    # F
    (130.81, 164.81, 196.0),    # C
    (98.0, 123.47, 146.83),     # G
    (110.0, 130.81, 164.81),    # Am
    (87.31, 110.0, 130.81),    # F
    (73.42, 87.31, 110.0),     # Dm
    (82.41, 103.83, 123.47),   # E
]


def make_audio(path):
    sr = 44100
    n = int(sr * DUR)
    t = np.arange(n, dtype=np.float32) / sr
    out = np.zeros(n, dtype=np.float32)
    # pad: one chord per beat, slow attack, detuned pairs
    for b, (r, th, fi) in enumerate(CHORDS):
        seg = np.zeros(n, dtype=np.float32)
        env = np.zeros(n, dtype=np.float32)
        i0 = int(b * BEAT * sr)
        i1 = min(n, int((b + 1) * BEAT * sr) + int(1.2 * sr))
        tt = np.arange(i1 - i0, dtype=np.float32) / sr
        a = np.clip(tt / 1.8, 0, 1) * np.clip((tt[-1] - tt) / 1.2 + 0.4, 0, 1)
        a = np.minimum(a, 1.0)
        chord = np.zeros_like(tt)
        for f, amp in ((r, 0.30), (r * 2, 0.10), (th, 0.22), (fi, 0.22),
                       (fi * 2, 0.07), (r * 1.005, 0.12)):
            chord += amp * np.sin(2 * np.pi * f * tt)
        trem = 0.85 + 0.15 * np.sin(2 * np.pi * 0.11 * tt + b)
        seg[i0:i1] = chord * a * trem
        out += seg
    # low drone
    out += 0.10 * np.sin(2 * np.pi * 55.0 * t)
    # sparkle plucks: deterministic seeded times, sine with fast decay
    prng = np.random.default_rng(42)
    for _ in range(46):
        st = float(prng.uniform(0.5, DUR - 1.5))
        f = float(prng.choice([880, 1046.5, 1174.7, 1318.5, 1568, 1760]))
        i0 = int(st * sr)
        ln = int(0.9 * sr)
        tt = np.arange(ln, dtype=np.float32) / sr
        out[i0:i0 + ln] += 0.12 * np.sin(2 * np.pi * f * tt) * np.exp(-tt * 5)
    # master fade in/out + normalise
    fade = np.minimum(np.clip(t / 1.5, 0, 1),
                      np.clip((DUR - t) / 2.0, 0, 1))
    out *= fade
    out /= np.max(np.abs(out)) * 1.15
    stereo = np.stack([out, out * 0.92], axis=1)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


# ---------------------------------------------------------------- render
def render_video():
    audio = os.path.join(OUT, "audio.wav")
    make_audio(audio)
    cmd = ["/usr/bin/ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-",
           "-i", audio,
           "-vf", "scale=1080:1920",
           "-c:v", "libx264", "-preset", "medium", "-crf", "20",
           "-pix_fmt", "yuv420p", "-r", str(FPS),
           "-c:a", "aac", "-b:a", "128k", "-shortest",
           os.path.join(OUT, "video.mp4")]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(NFRAMES):
        t = i / FPS
        img = frame_at(t)
        proc.stdin.write(img.tobytes())
        if i % 240 == 0:
            print(f"frame {i}/{NFRAMES} t={t:.1f}s", flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit(f"ffmpeg failed rc={proc.returncode}")
    print("wrote video.mp4")


def render_preview():
    """Render only the 8 judge-sample frames as PNGs for visual check."""
    for i in range(8):
        t = (i + 0.5) * DUR / 8
        frame_at(t).save(os.path.join(OUT, f"preview-{i}.png"))
        print(f"preview {i} t={t:.2f}s")
    print("wrote preview-*.png")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "preview":
        render_preview()
    else:
        render_video()
