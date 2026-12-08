"""Cut the raw screencast into a ~60 s promo: title card, splash, zoom on the
MediaPipe hand tracking, walk-through, materialize effect, end card, with
animated captions. Silent output (music goes on later).

Usage: python make_promo.py <ffmpeg> <raw.mp4> <out.mp4>
Needs Pillow.
"""
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FFMPEG, RAW, OUT = sys.argv[1:4]
W, H, FPS = 1920, 1080, 30
def smooth(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


# ---------------------------------------------------------------- timeline --
# (raw start, raw end, speed, zoom?)
SEGMENTS = [
    (16.0, 18.5, 1.0, False),   # splash, scans loading, camera turns on
    (18.5, 28.0, 1.0, True),    # gesture tutorial: zoom on the hand tracking
    (29.5, 46.5, 1.35, False),  # walking and turning in the empty house
    (46.5, 48.2, 1.0, False),   # thumbs up held
    (48.2, 50.0, 0.6, False),   # materialize wave, slow motion
    (50.0, 60.0, 1.4, False),   # staged living room
    (60.0, 62.5, 1.0, False),   # thumbs up again, back to empty
    (64.0, 74.5, 1.8, False),   # into the kitchen
    (74.5, 80.0, 1.0, False),   # thumbs up, staged dining room
]
TITLE_DUR, END_DUR = 4.0, 5.5

# Zoom on the webcam preview + gesture cards (segment 2, local seconds)
ZOOM_MAX, ZOOM_CENTER = 1.9, (1405.0, 796.0)
ZOOM_IN, ZOOM_OUT = (0.3, 1.9), (7.9, 9.5)

# Captions in raw time: (start, end, kicker, text[, position])
# text: "\n" splits lines, one block per line.
# position "step" = top left (calm, blurred area during the zoom);
# default = lower third, left of the webcam panel and above phone play bars.
CAPTIONS = [
    (16.3, 19.8, "STEP 1", "Turn on\nyour webcam", "step"),
    (20.0, 23.7, "STEP 2", "It understands\nyour hand gestures", "step"),
    (23.9, 27.8, "STEP 3", "Learn three\nsimple moves", "step"),
    (29.6, 33.0, "", "Let's start with\nan empty home"),
    (33.3, 36.6, "", "Fist + open hand\nto turn"),
    (36.9, 41.6, "", "Both hands open\nto walk"),
    (46.6, 48.3, "", "Thumbs up..."),
    (48.3, 50.8, "", "...and the furniture\nappears!"),
    (51.2, 55.0, "", "We scanned this\nhome twice:"),
    (55.2, 59.8, "", "once empty,\nonce staged"),
    (60.0, 62.5, "", "Switch back\nanytime"),
    (64.5, 73.5, "", "Just your hands.\nNo controller."),
    (77.0, 80.0, "", "Empty or furnished?\nYou choose."),
]


def raw_to_out(t):
    """Map a raw-video time to output time (or None if it was cut)."""
    out = TITLE_DUR
    for a, b, speed, _ in SEGMENTS:
        if a <= t <= b:
            return out + (t - a) / speed
        out += (b - a) / speed
    return None


def raw_range_to_out(a, b):
    oa, ob = raw_to_out(a), raw_to_out(b)
    assert oa is not None and ob is not None, (a, b)
    return oa, ob


# ---------------------------------------------------------------- captions --
# Style: social-media text blocks. Black text on solid white (or yellow)
# rectangles, one per line, square corners, a slight tilt, popping in.
HN = "/System/Library/Fonts/HelveticaNeue.ttc"
HN_BOLD, HN_MEDIUM = 1, 10
WHITE, YELLOW, INK = (255, 255, 255, 255), (255, 214, 64, 255), (15, 15, 15, 255)
CAP_SIZE, KICK_SIZE = 80, 50  # sized to stay readable on a phone


def hn(size, face=HN_MEDIUM):
    return ImageFont.truetype(HN, size, index=face)


def blocks(lines, f, fg=INK, bg=WHITE, pad=(24, 13)):
    """One solid block per line, stacked left-aligned."""
    out = []
    for l in lines:
        b = f.getbbox(l)
        im = Image.new("RGBA", (b[2] - b[0] + 2 * pad[0], f.size + 2 * pad[1]), bg)
        ImageDraw.Draw(im).text((pad[0] - b[0], pad[1] + f.size * 0.5), l,
                                font=f, fill=fg, anchor="lm")
        out.append(im)
    return out


def stack(ims, gap=7, tilt=2.0):
    w = max(i.width for i in ims)
    h = sum(i.height for i in ims) + gap * (len(ims) - 1)
    c = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    y = 0
    for i in ims:
        c.paste(i, (0, y))
        y += i.height + gap
    return c.rotate(tilt, expand=True, resample=Image.Resampling.BICUBIC)


def render_caption(kicker, text):
    ims = blocks([kicker], hn(KICK_SIZE, HN_BOLD), bg=YELLOW, pad=(18, 9)) if kicker else []
    ims += blocks(text.split("\n"), hn(CAP_SIZE))
    return stack(ims)


CAPTION_IMGS = []
for a, b, k, t, *pos in CAPTIONS:
    oa, ob = raw_range_to_out(a, b)
    img = render_caption(k, t)
    if (pos or [""])[0] == "step":
        xy = (80, 70)
    else:  # lower third, centred left of the webcam, bottom at y = 860
        xy = (max(60, 820 - img.width // 2), 860 - img.height)
    CAPTION_IMGS.append((oa, ob, img, xy))

POP_IN, FADE_OUT = 0.28, 0.2


def back_out(u):
    """Ease with a small overshoot, for the pop."""
    u = min(max(u, 0.0), 1.0)
    c = 1.9
    return 1 + (c + 1) * (u - 1) ** 3 + c * (u - 1) ** 2


def paste_pop(frame, img, xy, t_in, t_out=None):
    """Paste img at xy, popping in t_in seconds after it appears and
    fading t_out seconds before it leaves."""
    if t_in < 0 or (t_out is not None and t_out < 0):
        return
    alpha = min(1.0, t_in / 0.12)
    scale = 0.82 + 0.18 * back_out(t_in / POP_IN)
    if t_out is not None and t_out < FADE_OUT:
        alpha = min(alpha, t_out / FADE_OUT)
        scale *= 0.97 + 0.03 * t_out / FADE_OUT
    im = img
    if abs(scale - 1) > 0.002:
        im = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))),
                        Image.Resampling.BICUBIC)
    x = xy[0] + (img.width - im.width) // 2
    y = xy[1] + (img.height - im.height) // 2
    mask = im.getchannel("A")
    if alpha < 1:
        mask = mask.point(lambda v: int(v * alpha))
    frame.paste(im, (x, y), mask)


def draw_captions(frame, t):
    for oa, ob, img, xy in CAPTION_IMGS:
        if oa <= t <= ob:
            paste_pop(frame, img, xy, t - oa, ob - t)


# ------------------------------------------------------------------ frames --
def grab(t):
    """One full-resolution still from the raw video."""
    p = subprocess.run(
        [FFMPEG, "-v", "error", "-ss", str(t), "-i", RAW, "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True)
    return Image.frombytes("RGB", (W, H), p.stdout[: W * H * 3])


def read_segment(a, b, speed):
    cmd = [FFMPEG, "-v", "error", "-ss", str(a), "-t", str(b - a), "-i", RAW,
           "-an", "-vf", f"setpts=(PTS-STARTPTS)/{speed},fps={FPS}",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = W * H * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield Image.frombytes("RGB", (W, H), buf)
    p.wait()


def zoomed(img, z, center):
    cx, cy = center
    hw, hh = W / 2 / z, H / 2 / z
    cx = min(max(cx, hw), W - hw)
    cy = min(max(cy, hh), H - hh)
    return img.transform((W, H), Image.Transform.EXTENT,
                         (cx - hw, cy - hh, cx + hw, cy + hh),
                         Image.Resampling.BICUBIC)


def segment_zoom(t_local):
    s = smooth((t_local - ZOOM_IN[0]) / (ZOOM_IN[1] - ZOOM_IN[0])) - \
        smooth((t_local - ZOOM_OUT[0]) / (ZOOM_OUT[1] - ZOOM_OUT[0]))
    z = 1 + (ZOOM_MAX - 1) * s
    cx = W / 2 + (ZOOM_CENTER[0] - W / 2) * s
    cy = H / 2 + (ZOOM_CENTER[1] - H / 2) * s
    return z, (cx, cy), s


# Spotlight on the webcam panel during the zoom: blur and darken the busy
# splash screen around it (rect in source-frame pixels).
WEBCAM_RECT = (1416, 701, 1902, 1067)
_mask = Image.new("L", (W, H), 0)
ImageDraw.Draw(_mask).rounded_rectangle(WEBCAM_RECT, radius=14, fill=255)
SPOT_MASK = _mask.filter(ImageFilter.GaussianBlur(3))


def spotlight(img, amount):
    soft = img.filter(ImageFilter.GaussianBlur(16))
    soft = Image.blend(soft, Image.new("RGB", (W, H)), 0.45)
    return Image.blend(img, Image.composite(img, soft, SPOT_MASK), amount)


def card_background(raw_t):
    """A staged room, cropped to leave out the webcam panel and app UI."""
    bg = zoomed(grab(raw_t), 1.6, (800.0, 430.0)).filter(ImageFilter.GaussianBlur(2))
    return Image.blend(bg, Image.new("RGB", (W, H), (10, 10, 12)), 0.35)


def card_frames(bg, items, dur):
    """items: (image, (x, y), appear_at)."""
    for i in range(int(round(dur * FPS))):
        t = i / FPS
        frame = zoomed(bg, 1.0 + 0.05 * t / dur, (W / 2, H / 2))  # slow push-in
        for img, xy, at in items:
            paste_pop(frame, img, xy, t - at)
        fade = min(smooth(t / 0.4), smooth((dur - t) / 0.4))  # dip to black
        if fade < 1:
            frame = Image.blend(Image.new("RGB", (W, H)), frame, fade)
        yield frame


def title_card():
    bg = card_background(52.0)  # staged living room
    items = [
        (stack(blocks(["Bellevue Home"], hn(160, HN_BOLD), pad=(36, 20))), (150, 300), 0.25),
        (stack(blocks(["Tour a home with", "just your hands"], hn(84), bg=YELLOW),
               tilt=-1.5), (175, 580), 0.85),
    ]
    return card_frames(bg, items, TITLE_DUR)


def end_card():
    bg = card_background(79.5)  # staged dining room
    items = [
        (stack(blocks(["Created by Paolo Tosolini"], hn(96, HN_BOLD), pad=(32, 18))), (150, 120), 0.2),
        (stack(blocks(["Try it live"], hn(52, HN_BOLD), bg=YELLOW, pad=(18, 9)), tilt=-1.5), (165, 350), 0.7),
        (stack(blocks(["paolotosolini.github.io/bellevue-home-materialize"], hn(60)), tilt=-1.5), (165, 430), 0.8),
        (stack(blocks(["Made with"], hn(44, HN_BOLD), bg=YELLOW, pad=(16, 8)), tilt=1.5), (165, 600), 1.2),
        (stack(blocks(["Claude Code  ·  MediaPipe  ·  Spark"], hn(56))), (165, 665), 1.3),
        (stack(blocks(["Scanned with"], hn(44, HN_BOLD), bg=YELLOW, pad=(16, 8)), tilt=-1.5), (165, 815), 1.7),
        (stack(blocks(["XGRIDS PortalCam"], hn(56)), tilt=1.0), (165, 882), 1.8),
    ]
    return card_frames(bg, items, END_DUR)


def main():
    enc = subprocess.Popen(
        [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-preset", "slow", "-crf", "17",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUT],
        stdin=subprocess.PIPE)
    count = 0

    def emit(img):
        nonlocal count
        enc.stdin.write(img.tobytes())
        count += 1

    for f in title_card():
        emit(f)
    for a, b, speed, zoom in SEGMENTS:
        start = count
        for i, f in enumerate(read_segment(a, b, speed)):
            if zoom:
                z, c, amount = segment_zoom(i / FPS)
                if amount > 0.001:
                    f = zoomed(spotlight(f, amount), z, c)
            draw_captions(f, count / FPS)
            emit(f)
        print(f"segment {a}-{b} x{speed}: {count - start} frames", flush=True)
    for f in end_card():
        emit(f)
    enc.stdin.close()
    enc.wait()
    print(f"done: {count} frames, {count / FPS:.1f} s -> {OUT}")


if __name__ == "__main__":
    main()
