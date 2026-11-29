"""Synthetic printed-label defect dataset (2 products: herbal_tea, organic_honey).

For each product folder:
  reference.png              clean golden label (lossless)
  test_01..20.jpg            tuning/dev set (some good, some defective), phone-photo style
  test_XX.txt                ground truth, one defect per line: x1 y1 x2 y2 type  (empty = good)
  unseen/test_01..20.jpg     separate set made with a different seed -> final check only
  unseen/test_XX.txt
  preview.jpg                reference + a few tests with boxes drawn
Plus annotations.csv (all boxes, both products, both sets).

Defect types (ink):
  missing_text  a text line not printed               (missing)
  scratch       thin light line scraped through ink   (missing)
  torn_corner   a corner of the label torn away       (missing)
  faded_print   part of a text line washed out        (missing)
  smudge        dark blurred ink smear                (extra)
  stain         coloured blob / spill                 (extra)

Run: python generate_labels.py   (needs opencv-python, numpy, pillow; DejaVu fonts or edit FONT_*)
"""
import csv, os, random, shutil
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

OUT = "labels_dataset"
W, H = 720, 500                    # photo size
LX, LY, LW, LH = 60, 50, 600, 400  # label position on the table (reference)
TABLE = (190, 190, 185)            # RGB
N_TEST = 20
GOOD_SHARE = 0.25
SEEDS = {"": 7, "unseen": 2026}    # sub-folder -> random seed
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
INK = {"missing_text": "missing", "scratch": "missing", "torn_corner": "missing",
       "faded_print": "missing", "smudge": "extra", "stain": "extra"}

DESIGNS = [
    dict(name="herbal_tea", bg=(244, 238, 220), accent=(40, 110, 60),
         title="HERBAL TEA", sub="Tulsi & Ginger Blend",
         lines=["Ingredients: tulsi leaves, ginger,", "lemongrass, black pepper.",
                "Net wt: 100 g   Best before: 12/2027"]),
    dict(name="organic_honey", bg=(255, 246, 214), accent=(190, 120, 20),
         title="ORGANIC HONEY", sub="Raw Forest Honey",
         lines=["100% pure, unprocessed honey from", "the Western Ghats.",
                "Net wt: 250 g   Batch: H-2041"]),
]


def make_label(d):
    """Clean label on the table (BGR) + boxes of every text line."""
    img = Image.new("RGB", (W, H), TABLE)
    dr = ImageDraw.Draw(img)
    dr.rectangle([LX, LY, LX + LW, LY + LH], fill=d["bg"])
    dr.rectangle([LX + 12, LY + 12, LX + LW - 12, LY + LH - 12], outline=d["accent"], width=4)
    cx, cy = LX + 80, LY + 85
    dr.ellipse([cx - 42, cy - 42, cx + 42, cy + 42], fill=d["accent"])
    dr.ellipse([cx - 26, cy - 26, cx + 26, cy + 26], fill=d["bg"])
    dr.polygon([(cx, cy - 18), (cx + 16, cy + 12), (cx - 16, cy + 12)], fill=d["accent"])
    text_boxes = []

    def put(xy, txt, font, fill):
        dr.text(xy, txt, font=font, fill=fill)
        text_boxes.append(dr.textbbox(xy, txt, font=font))
    put((LX + 145, LY + 45), d["title"], ImageFont.truetype(FONT_B, 40), d["accent"])
    put((LX + 147, LY + 98), d["sub"], ImageFont.truetype(FONT_R, 22), (60, 60, 60))
    dr.line([LX + 40, LY + 150, LX + LW - 40, LY + 150], fill=d["accent"], width=2)
    f = ImageFont.truetype(FONT_R, 19)
    for i, t in enumerate(d["lines"]):
        put((LX + 45, LY + 172 + i * 34), t, f, (40, 40, 40))
    bx, by = LX + 360, LY + 290                      # barcode
    x, rng = bx, random.Random(d["name"])
    while x < bx + 190:
        w = rng.choice([2, 3, 4, 6])
        dr.rectangle([x, by, x + w - 1, by + 70], fill=(20, 20, 20))
        x += w + rng.choice([2, 3, 4])
    put((LX + 45, LY + 320), "Made in India", ImageFont.truetype(FONT_B, 18), d["accent"])
    return np.array(img)[:, :, ::-1].copy(), text_boxes


def ink_mask(ref, d):
    """Pixels that are printed ink (clearly different from the label background)."""
    diff = np.abs(ref.astype(int) - np.array(d["bg"][::-1])).sum(2)
    m = (diff > 60).astype(np.uint8)
    m[:LY + 1, :] = 0; m[LY + LH:, :] = 0; m[:, :LX + 1] = 0; m[:, LX + LW:] = 0
    return m


def add_defect(img, kind, text_boxes, d, ink):
    """Draw one defect in place; return its box on the untransformed image."""
    bg = d["bg"][::-1]
    if kind == "missing_text":
        x1, y1, x2, y2 = random.choice(text_boxes[1:])   # keep the title
        x1, y1, x2, y2 = x1 - 3, y1 - 3, x2 + 3, y2 + 3
        cv2.rectangle(img, (x1, y1), (x2, y2), bg, -1)
        return x1, y1, x2, y2
    if kind == "scratch":                                 # must cross printed ink to be visible
        for _ in range(200):
            x1 = random.randint(LX + 40, LX + LW - 220); y1 = random.randint(LY + 40, LY + LH - 60)
            x2 = x1 + random.randint(90, 200); y2 = y1 + random.randint(-60, 60)
            th = random.randint(2, 4)
            line = np.zeros(img.shape[:2], np.uint8)
            cv2.line(line, (x1, y1), (x2, y2), 1, th)
            if (line & ink).sum() >= 60:
                break
        cv2.line(img, (x1, y1), (x2, y2), (236, 236, 236), th, cv2.LINE_AA)
        return min(x1, x2) - 3, min(y1, y2) - 3, max(x1, x2) + 3, max(y1, y2) + 3
    if kind == "torn_corner":
        s = random.randint(45, 80)
        c = random.choice(["tl", "tr", "bl", "br"])
        X = LX if c[1] == "l" else LX + LW; Y = LY if c[0] == "t" else LY + LH
        sx = 1 if c[1] == "l" else -1; sy = 1 if c[0] == "t" else -1
        pts = [(X, Y), (X + sx * s, Y)]
        for k in range(1, 6):                             # jagged tear edge
            t = k / 6
            pts.append((int(X + sx * s * (1 - t) + random.randint(-4, 4)),
                        int(Y + sy * s * t + random.randint(-4, 4))))
        pts.append((X, Y + sy * s))
        poly = np.array(pts, np.int32)
        cv2.fillPoly(img, [poly], TABLE[::-1])
        return int(poly[:, 0].min()), int(poly[:, 1].min()), int(poly[:, 0].max()), int(poly[:, 1].max())
    if kind == "faded_print":
        x1, y1, x2, y2 = random.choice(text_boxes)
        w = max(40, (x2 - x1) // 2); xs = random.randint(x1, max(x1, x2 - w))
        keep = random.uniform(0.2, 0.35)
        roi = img[y1 - 4:y2 + 4, xs:xs + w].astype(np.float32)
        img[y1 - 4:y2 + 4, xs:xs + w] = (roi * keep + np.array(bg) * (1 - keep)).astype(np.uint8)
        return xs, y1 - 4, xs + w, y2 + 4
    if kind == "smudge":
        cx = random.randint(LX + 80, LX + LW - 80); cy = random.randint(LY + 80, LY + LH - 80)
        ax, ay = random.randint(25, 55), random.randint(12, 28)
        layer = np.zeros(img.shape[:2], np.float32)
        cv2.ellipse(layer, (cx, cy), (ax, ay), random.randint(0, 180), 0, 360, 1.0, -1)
        layer = cv2.GaussianBlur(layer, (0, 0), 6) * 0.75
        img[:] = (img * (1 - layer[..., None]) + np.array([30, 30, 30]) * layer[..., None]).astype(np.uint8)
        ys, xs = np.where(layer > 0.05)               # tight box around the visible smear
        return int(xs.min()) - 2, int(ys.min()) - 2, int(xs.max()) + 2, int(ys.max()) + 2
    if kind == "stain":
        cx = random.randint(LX + 80, LX + LW - 80); cy = random.randint(LY + 80, LY + LH - 80)
        col = np.array(random.choice([(40, 90, 160), (60, 140, 200), (90, 60, 120)]), np.float32)
        layer = np.zeros(img.shape[:2], np.float32)
        for _ in range(5):
            cv2.circle(layer, (cx + random.randint(-18, 18), cy + random.randint(-12, 12)),
                       random.randint(10, 24), 1.0, -1)
        layer = cv2.GaussianBlur(layer, (0, 0), 3) * 0.6
        img[:] = (img * (1 - layer[..., None]) + col * layer[..., None]).astype(np.uint8)
        ys, xs = np.where(layer > 0.05)
        return int(xs.min()) - 2, int(ys.min()) - 2, int(xs.max()) + 2, int(ys.max()) + 2
    raise ValueError(kind)


def overlaps(a, b, pad=10):
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def phone_effect(img, boxes):
    """Hand-held phone photo: small tilt (perspective), rotation, shift, scale,
    uneven lighting, exposure change, slight blur and noise. Boxes move with the image."""
    ang = np.radians(random.uniform(-5, 5)); sc = random.uniform(0.97, 1.03)
    tx, ty = random.uniform(-15, 15), random.uniform(-15, 15)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    c, s = np.cos(ang) * sc, np.sin(ang) * sc
    dst = []
    for x, y in src:
        x0, y0 = x - W / 2, y - H / 2
        dst.append([c * x0 - s * y0 + W / 2 + tx + random.uniform(-8, 8),
                    s * x0 + c * y0 + H / 2 + ty + random.uniform(-8, 8)])
    M = cv2.getPerspectiveTransform(src, np.float32(dst))
    out = cv2.warpPerspective(img, M, (W, H), borderValue=TABLE[::-1]).astype(np.float32)
    gx, gy = random.uniform(-0.06, 0.06), random.uniform(-0.06, 0.06)   # uneven light
    xx, yy = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
    out *= (1 + gx * xx + gy * yy)[..., None]
    out = out * random.uniform(0.72, 0.88) + random.uniform(-12, 4)    # exposure (kept below clipping)
    if random.random() < 0.5:
        out = cv2.GaussianBlur(out, (0, 0), random.uniform(0.5, 0.9))
    out = np.clip(out + np.random.normal(0, 3, out.shape), 0, 255).astype(np.uint8)
    new = []
    for (x1, y1, x2, y2, t) in boxes:
        p = cv2.perspectiveTransform(np.float32([[[x1, y1], [x2, y1], [x1, y2], [x2, y2]]]), M)[0]
        new.append((max(0, int(p[:, 0].min())), max(0, int(p[:, 1].min())),
                    min(W - 1, int(np.ceil(p[:, 0].max()))), min(H - 1, int(np.ceil(p[:, 1].max()))), t))
    return out, new


def draw_boxes(img, boxes, title):
    vis = img.copy()
    for (x1, y1, x2, y2, t) in boxes:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(vis, t, (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    cv2.putText(vis, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 0, 255) if boxes else (0, 150, 0), 2)
    return vis


def make_set(d, ref, text_boxes, ink, folder, seed, rows):
    random.seed(seed + sum(map(ord, d["name"]))); np.random.seed(seed + len(d["name"]))
    os.makedirs(folder, exist_ok=True)
    n_good = round(N_TEST * GOOD_SHARE)
    good_idx = set(random.sample(range(1, N_TEST + 1), n_good))
    kinds = list(INK); bag = []
    previews = []
    for i in range(1, N_TEST + 1):
        img = ref.copy(); boxes = []
        if i not in good_idx:
            for _ in range(random.choice([1, 1, 2])):
                if not bag:
                    bag = kinds[:]; random.shuffle(bag)        # balanced defect types
                k = bag.pop()
                for _try in range(50):
                    trial = img.copy()
                    b = add_defect(trial, k, text_boxes, d, ink)
                    if not any(overlaps(b, o) for o in boxes) and \
                            np.abs(trial.astype(int) - img.astype(int)).sum() > 0:
                        img = trial; boxes.append((*b, k)); break
        img, boxes = phone_effect(img, boxes)
        name = f"test_{i:02d}"
        cv2.imwrite(os.path.join(folder, name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(os.path.join(folder, name + ".txt"), "w") as fh:
            for b in boxes:
                fh.write(" ".join(map(str, b)) + "\n")
        split = os.path.basename(folder) if os.path.basename(folder) == "unseen" else "test"
        for b in boxes:
            rows.append([d["name"], split, name + ".jpg", *b, INK[b[4]]])
        if not boxes:
            rows.append([d["name"], split, name + ".jpg", "", "", "", "", "none", "none"])
        if len(previews) < 5:
            previews.append(draw_boxes(img, boxes, f"{name}: " + ("REJECT" if boxes else "PASS")))
    return previews


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    rows = []
    for d in DESIGNS:
        ddir = os.path.join(OUT, d["name"]); os.makedirs(ddir)
        ref, text_boxes = make_label(d)
        cv2.imwrite(os.path.join(ddir, "reference.png"), ref)
        ink = ink_mask(ref, d)
        prev = make_set(d, ref, text_boxes, ink, ddir, SEEDS[""], rows)
        make_set(d, ref, text_boxes, ink, os.path.join(ddir, "unseen"), SEEDS["unseen"], rows)
        refvis = ref.copy()
        cv2.putText(refvis, "REFERENCE", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 60, 0), 2)
        tiles = [cv2.resize(p, (360, 250)) for p in [refvis] + prev]
        grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])
        cv2.imwrite(os.path.join(ddir, "preview.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(os.path.join(OUT, "annotations.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["product", "set", "image", "x1", "y1", "x2", "y2", "defect_type", "ink"])
        w.writerows(rows)
    for split in ("test", "unseen"):
        r = [x for x in rows if x[1] == split]
        print(split, "defects:", sum(x[7] != "none" for x in r), "good:", sum(x[7] == "none" for x in r))


if __name__ == "__main__":
    main()
