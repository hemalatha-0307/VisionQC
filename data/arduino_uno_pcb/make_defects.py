"""Make full-board PCB test images with DeepPCB-style defects + answer files.

Input : Arduino Uno KiCad board file (top copper is rendered as the reference).
Output: arduino_uno_pcb/
          reference.png          perfect board (copper black, board white)
          test_XX.jpg            boards to inspect, slightly rotated/shifted/noisy like a scan
          test_XX.txt            answers, one defect per line: x1 y1 x2 y2 type   (DeepPCB format)
                                 type: 1 open, 2 short, 3 mousebite, 4 spur, 5 spurious copper, 6 pin-hole
          annotations.csv        all answers in one table
          preview_board.jpg      one test board with its answer boxes drawn
          preview_defects.jpg    close-up of every defect type (reference vs test)
Usage: python make_defects.py <board.kicad_pcb>
"""
import csv, math, os, random, shutil, sys
import numpy as np
import cv2
from render_uno import parse_sexpr, find, first, nums, Renderer

random.seed(11); np.random.seed(11)
PPM = 30.0           # pixels per mm
MARGIN = 1.0         # mm of white border around the board
OUT = "arduino_uno_pcb"
N_BOARDS, N_GOOD = 20, 3
NAMES = {1: "open", 2: "short", 3: "mousebite", 4: "spur", 5: "spurious_copper", 6: "pin_hole"}


def mm(v):
    return v * PPM


def load(path):
    board = parse_sexpr(open(path, encoding="utf-8").read())
    r = Renderer(board, PPM)
    ref = r.render()
    m = int(MARGIN * PPM)
    ref = cv2.copyMakeBorder(ref, m, m, m, m, cv2.BORDER_CONSTANT, value=255)
    segs = []
    for s in find(board, "segment"):
        if first(s, "layer")[1] != "F.Cu":
            continue
        (x1, y1), (x2, y2) = nums(first(s, "start")), nums(first(s, "end"))
        w = nums(first(s, "width"))[0]
        p1 = ((x1 - r.x0) * PPM + m, (y1 - r.y0) * PPM + m)
        p2 = ((x2 - r.x0) * PPM + m, (y2 - r.y0) * PPM + m)
        if math.dist(p1, p2) > mm(1.5) and w < 0.6:
            segs.append((p1, p2, mm(w)))
    # board outline (inside = 1) and drilled holes, needed for the colour photo
    H, W = ref.shape
    def px(p):
        return int(round((p[0] - r.x0) * PPM + m)), int(round((p[1] - r.y0) * PPM + m))
    edge = np.zeros((H + 2, W + 2), np.uint8)
    for g in find(board, "gr_line") + find(board, "gr_arc"):
        if first(g, "layer")[1] != "Edge.Cuts":
            continue
        pts = [px(nums(first(g, k))) for k in ("start", "mid", "end") if first(g, k)]
        for a, c in zip(pts, pts[1:]):
            cv2.line(edge[1:-1, 1:-1], a, c, 255, 3)
    outside = edge.copy()
    cv2.floodFill(outside, None, (0, 0), 128)
    board_mask = (outside[1:-1, 1:-1] != 128).astype(np.uint8)
    for g in find(board, "gr_circle"):                      # mounting holes cut out of the board
        if first(g, "layer")[1] == "Edge.Cuts":
            c, e = nums(first(g, "center")), nums(first(g, "end"))
            cv2.circle(board_mask, px(c), int(math.dist(c, e) * PPM), 0, -1)
    holes = cv2.copyMakeBorder(r.holes, m, m, m, m, cv2.BORDER_CONSTANT, value=0)
    board_mask[holes > 0] = 0
    return ref, segs, board_mask


COPPER = np.array([70, 125, 196], np.float32)    # BGR: bright etched copper
FR4 = np.array([120, 178, 186], np.float32)      # BGR: pale yellow-green laminate
TABLE = np.array([45, 45, 48], np.float32)       # BGR: dark background seen through holes / outside


def colourise(binary, board_mask):
    """Turn a black/white copper map into a colour photo of an etched bare board."""
    H, W = binary.shape
    cu = (binary < 128).astype(np.float32)[..., None]
    inside = board_mask.astype(np.float32)[..., None]
    tex = cv2.GaussianBlur(np.random.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 3)[..., None]
    grain = np.random.normal(0, 1, (H, W, 1)).astype(np.float32)
    copper = COPPER * (1 + 0.06 * tex) + 4 * grain                      # slightly uneven copper
    fr4 = FR4 * (1 + 0.03 * tex) + 3 * grain                            # woven laminate texture
    img = cu * copper + (1 - cu) * fr4
    img = inside * img + (1 - inside) * TABLE
    # uneven lighting across the board (lamp from one side)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ang = random.uniform(0, 2 * math.pi)
    light = 1 + 0.12 * ((xx / W - 0.5) * math.cos(ang) + (yy / H - 0.5) * math.sin(ang))
    return np.clip(img * light[..., None], 0, 255)


class Board:
    def __init__(self, ref, segs):
        self.ref, self.segs = ref, segs
        self.cu = (ref == 0).astype(np.uint8)                 # 1 = copper
        self.ncomp, self.lab = cv2.connectedComponents(self.cu, connectivity=8)
        self.dist_in = cv2.distanceTransform(self.cu, cv2.DIST_L2, 5)         # depth inside copper
        self.dist_out = cv2.distanceTransform(1 - self.cu, cv2.DIST_L2, 5)    # distance to copper
        H, W = ref.shape
        inner = np.zeros_like(self.cu); m = int(mm(MARGIN + 2))
        inner[m:H - m, m:W - m] = 1
        self.inner = inner

    def seg_point(self):
        p1, p2, w = random.choice(self.segs)
        t = random.uniform(0.3, 0.7)
        c = np.array(p1) + t * (np.array(p2) - np.array(p1))
        d = (np.array(p2) - np.array(p1)); d /= np.linalg.norm(d)
        return c, d, np.array([-d[1], d[0]]), w

    @staticmethod
    def box(pts, pad=4):
        pts = np.array(pts)
        return [int(pts[:, 0].min() - pad), int(pts[:, 1].min() - pad),
                int(pts[:, 0].max() + pad), int(pts[:, 1].max() + pad)]

    def ok_on_copper(self, c):
        x, y = int(c[0]), int(c[1])
        return self.inner[y, x] and self.cu[y, x]

    # ---- six defect types; each draws on img and returns a box or None ----
    def d_open(self, img):
        c, d, n, w = self.seg_point()
        if not self.ok_on_copper(c) or self.dist_in[int(c[1]), int(c[0])] > w:  # skip tracks inside pours
            return None
        g = mm(random.uniform(0.15, 0.3)) / 2; a = w / 2 + mm(0.12)
        pts = [c - d * g - n * a, c + d * g - n * a, c + d * g + n * a, c - d * g + n * a]
        cv2.fillPoly(img, [np.int32(pts)], 255)
        return self.box(pts)

    def d_mousebite(self, img):
        c, d, n, w = self.seg_point()
        if not self.ok_on_copper(c) or self.dist_in[int(c[1]), int(c[0])] > w:
            return None
        e = c + n * (w / 2) * random.choice([-1, 1]); r = w * random.uniform(0.4, 0.6)
        cv2.circle(img, (int(e[0]), int(e[1])), max(2, int(r)), 255, -1)
        return self.box([e - r, e + r])

    def d_spur(self, img):
        c, d, n, w = self.seg_point()
        if not self.ok_on_copper(c):
            return None
        s = random.choice([-1, 1]); start = c + n * s * (w / 2)
        end = start + n * s * mm(random.uniform(0.25, 0.45))
        x, y = int(end[0]), int(end[1])
        if self.dist_out[y, x] < mm(0.15) or self.cu[y, x]:   # must not touch other copper
            return None
        cv2.line(img, tuple(np.int32(start)), tuple(np.int32(end)), 0, max(2, int(mm(0.1))))
        return self.box([start, end])

    def d_short(self, img):
        c, d, n, w = self.seg_point()
        if not self.ok_on_copper(c):
            return None
        s = random.choice([-1, 1]); own = self.lab[int(c[1]), int(c[0])]
        p = c + n * s * (w / 2)
        for _ in range(int(mm(1.5))):                     # walk outward until other copper
            p = p + n * s
            x, y = int(p[0]), int(p[1])
            if not (0 <= x < self.cu.shape[1] and 0 <= y < self.cu.shape[0]):
                return None
            if self.cu[y, x]:
                if self.lab[y, x] == own:
                    return None
                start = c + n * s * (w / 2)
                cv2.line(img, tuple(np.int32(start)), (x, y), 0, max(2, int(mm(0.1))))
                return self.box([start, p])
        return None

    def d_spurious(self, img):
        ys, xs = np.where((self.dist_out > mm(0.5)) & (self.inner > 0))
        if len(xs) == 0:
            return None
        i = random.randrange(len(xs)); c = np.array([xs[i], ys[i]], float)
        pts = []
        for _ in range(random.randint(2, 3)):
            q = c + np.random.uniform(-mm(0.12), mm(0.12), 2); r = mm(random.uniform(0.08, 0.2))
            cv2.circle(img, (int(q[0]), int(q[1])), max(2, int(r)), 0, -1); pts += [q - r, q + r]
        return self.box(pts)

    def d_pinhole(self, img):
        ys, xs = np.where((self.dist_in > mm(0.5)) & (self.inner > 0))
        if len(xs) == 0:
            return None
        i = random.randrange(len(xs)); c = np.array([xs[i], ys[i]], float)
        r = mm(random.uniform(0.08, 0.18))
        cv2.circle(img, (int(c[0]), int(c[1])), max(2, int(r)), 255, -1)
        return self.box([c - r, c + r])

    def add(self, img, t):
        fn = {1: self.d_open, 2: self.d_short, 3: self.d_mousebite,
              4: self.d_spur, 5: self.d_spurious, 6: self.d_pinhole}[t]
        for _ in range(200):
            before = img.copy()
            b = fn(img)
            if b is None:
                continue
            x1, y1, x2, y2 = b
            changed = np.count_nonzero(before[max(0, y1):y2, max(0, x1):x2] != img[max(0, y1):y2, max(0, x1):x2])
            if changed >= 4:
                return b
            img[:] = before
        return None


def scan_effect(img, boxes):
    """Small rotation/scale/shift + blur + brightness + noise, like a real camera on a stand.
    Works on the colour photo. Boxes are moved with the image so answers stay correct."""
    H, W = img.shape[:2]
    ang, sc = random.uniform(-3, 3), random.uniform(0.98, 1.02)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, sc)
    M[:, 2] += (random.uniform(-30, 30), random.uniform(-30, 30))
    out = cv2.warpAffine(img.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR,
                         borderValue=tuple(float(v) for v in TABLE))
    out = cv2.GaussianBlur(out, (0, 0), random.uniform(0.5, 1.0))
    out = out * random.uniform(0.85, 1.12) + random.uniform(-12, 12)     # exposure
    out = out * np.random.uniform(0.95, 1.05, 3).astype(np.float32)      # white balance
    out = np.clip(out + np.random.normal(0, 4, out.shape), 0, 255).astype(np.uint8)
    new = []
    for x1, y1, x2, y2, t in boxes:
        p = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]], np.float32) @ M.T
        new.append((int(p[:, 0].min()), int(p[:, 1].min()), int(p[:, 0].max()), int(p[:, 1].max()), t))
    return out, new, M


def main():
    ref, segs, board_mask = load(sys.argv[1])
    b = Board(ref, segs)
    shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
    cv2.imwrite(os.path.join(OUT, "reference.png"), ref)
    cv2.imwrite(os.path.join(OUT, "golden_board_photo.jpg"),
                colourise(ref, board_mask).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
    rows, crops = [], {t: None for t in NAMES}
    good_ids = set(random.sample(range(1, N_BOARDS + 1), N_GOOD))
    for i in range(1, N_BOARDS + 1):
        img = ref.copy(); boxes = []
        if i not in good_ids:
            types = list(NAMES) + random.choices(list(NAMES), k=random.randint(0, 4))
            random.shuffle(types)
            for t in types:
                bx = b.add(img, t)
                if bx:
                    boxes.append((*bx, t))
                    if crops[t] is None:
                        crops[t] = (bx, img.copy())
        out, boxes_t, _ = scan_effect(colourise(img, board_mask), boxes)
        name = f"test_{i:02d}"
        cv2.imwrite(os.path.join(OUT, name + ".jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(os.path.join(OUT, name + ".txt"), "w") as fh:
            for x1, y1, x2, y2, t in boxes_t:
                fh.write(f"{x1} {y1} {x2} {y2} {t}\n")
        rows += [[name + ".jpg", *bx[:4], bx[4], NAMES[bx[4]]] for bx in boxes_t] or \
                [[name + ".jpg", "", "", "", "", 0, "none (good board)"]]
        if i == min(set(range(1, N_BOARDS + 1)) - good_ids):
            vis = out.copy()
            for x1, y1, x2, y2, t in boxes_t:
                cv2.rectangle(vis, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), (0, 0, 255), 3)
                cv2.putText(vis, NAMES[t], (x1, y1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            cv2.imwrite(os.path.join(OUT, "preview_board.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
    with open(os.path.join(OUT, "annotations.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image", "x1", "y1", "x2", "y2", "type_id", "type"]); w.writerows(rows)
    # close-ups: reference vs defect for each type
    tiles = []
    for t, v in crops.items():
        if v is None:
            continue
        (x1, y1, x2, y2), img = v
        cx, cy, s = (x1 + x2) // 2, (y1 + y2) // 2, 60
        a = cv2.resize(ref[cy - s:cy + s, cx - s:cx + s], (240, 240), interpolation=cv2.INTER_NEAREST)
        c = cv2.resize(img[cy - s:cy + s, cx - s:cx + s], (240, 240), interpolation=cv2.INTER_NEAREST)
        pair = cv2.cvtColor(np.hstack([a, np.full((240, 8), 128, np.uint8), c]), cv2.COLOR_GRAY2BGR)
        cap = np.full((36, pair.shape[1], 3), 255, np.uint8)
        cv2.putText(cap, f"{t} {NAMES[t]}: reference | test", (6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 200), 2)
        tiles.append(np.vstack([cap, pair]))
    rowsimg = [np.hstack(tiles[k:k + 3] + [np.full_like(tiles[0], 255)] * (3 - len(tiles[k:k + 3])))
               for k in range(0, len(tiles), 3)]
    cv2.imwrite(os.path.join(OUT, "preview_defects.jpg"), np.vstack(rowsimg))
    n_def = sum(1 for r in rows if r[5])
    print(f"boards: {N_BOARDS}, good: {N_GOOD}, defects: {n_def}, image size: {ref.shape[1]}x{ref.shape[0]}")
    for t in NAMES:
        print(t, NAMES[t], sum(1 for r in rows if r[5] == t))


if __name__ == "__main__":
    main()
