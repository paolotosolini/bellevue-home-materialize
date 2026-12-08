"""YouTube thumbnail (1280x720) in the channel's style: big rounded bold
text with a drop shadow, a coloured first line, a white second line.

Usage: python make_thumbnail.py <room.png> <webcam.png> <out.jpg> [og]
  og         also write a 1200x630 link-preview image (Open Graph) instead
  room.png   full 1920x1080 frame of the furniture materializing (raw ~49 s)
  webcam.png full 1920x1080 frame with both hands open (raw ~22 s)
"""
import sys
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageEnhance

W, H = 1280, 720
import os
FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "Poppins-Black.ttf")
YELLOW = (255, 206, 40)
WHITE = (255, 255, 255)
WEBCAM_RECT = (1416, 701, 1902, 1067)


def shadow_text(canvas, x, y, text, width, fill, tracking=-0.045, shadow=(9, 10)):
    """Draw text sized to fill `width`, tightly tracked, with a hard black
    offset shadow (no blur), like the channel's Canva thumbnails.
    Returns the bottom of the ink."""
    def layout(size):
        f = ImageFont.truetype(FONT, size)
        pos, cx = [], 0.0
        for ch in text:
            pos.append(cx)
            cx += f.getlength(ch) + tracking * size
        return f, pos, cx - tracking * size
    size = 200
    f, pos, w = layout(size)
    size = int(size * width / w)
    f, pos, w = layout(size)
    top = f.getbbox(text)[1]
    d = ImageDraw.Draw(canvas)
    for dx, dy, c in [(shadow[0], shadow[1], (0, 0, 0, 255)), (0, 0, fill + (255,))]:
        for px, ch in zip(pos, text):
            d.text((x + px + dx, y - top + dy), ch, font=f, fill=c)
    return y + f.getbbox(text)[3] - top


def main(room_p, cam_p, out_p, mode=None):
    global H
    if mode == "og":
        H = 672                       # 1.905:1, scaled to 1200x630 at the end
    room = Image.open(room_p).convert("RGB")
    # crop away the app badges and the webcam panel
    bg = room.crop((170, 110, 1410, 110 + round(1240 * H / W))).resize((W, H), Image.LANCZOS)
    bg = ImageEnhance.Color(bg).enhance(1.25)
    bg = ImageEnhance.Contrast(bg).enhance(1.08)
    canvas = bg.convert("RGBA")

    # darken the top so the title pops
    grad = Image.new("L", (1, H))
    for yy in range(H):
        t = max(0.0, 1 - yy / (H * 0.62))
        grad.putpixel((0, yy), int(190 * t ** 1.4))
    shade = Image.new("RGBA", (W, H), (20, 12, 40, 0))
    shade.putalpha(grad.resize((W, H)))
    canvas.alpha_composite(shade)

    # webcam card: both hands open, tracked
    cam = Image.open(cam_p).convert("RGB").crop(WEBCAM_RECT)
    cam = cam.crop((0, 0, cam.width, 318))           # drop the status label
    cam = ImageEnhance.Brightness(cam).enhance(1.25)
    cam = cam.resize((int(cam.width * 1.05), int(cam.height * 1.05)), Image.LANCZOS)
    bw = 10
    card = Image.new("RGBA", (cam.width + 2 * bw, cam.height + 2 * bw), (0, 0, 0, 0))
    m = Image.new("L", card.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, card.width - 1, card.height - 1), 26, fill=255)
    card.paste((255, 255, 255, 255), (0, 0), m)
    mi = Image.new("L", cam.size, 0)
    ImageDraw.Draw(mi).rounded_rectangle((0, 0, cam.width - 1, cam.height - 1), 18, fill=255)
    card.paste(cam, (bw, bw), mi)
    card = card.rotate(-4, resample=Image.BICUBIC, expand=True)
    cx, cy = W - card.width - 30, H - card.height - 22
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh.paste((0, 0, 0, 170), (cx + 10, cy + 14), card.split()[3])
    canvas.alpha_composite(sh.filter(ImageFilter.GaussianBlur(14)))
    canvas.alpha_composite(card, (cx, cy))

    bottom = shadow_text(canvas, 26, 22, "HAND GESTURE", 1222, YELLOW)
    shadow_text(canvas, 30, bottom + 24, "3D Home Tour", 1010, WHITE)

    out = canvas.convert("RGB")
    if mode == "og":
        out = out.resize((1200, 630), Image.LANCZOS)
    out.save(out_p, quality=90)


if __name__ == "__main__":
    main(*sys.argv[1:5])
