"""Render the top copper layer (F.Cu) of a KiCad board file to a black/white image.

Copper = black, bare board = white, drilled holes = white (same look as DeepPCB).
Usage: python render_uno.py <board.kicad_pcb> <out.png> [px_per_mm]
"""
import math, sys
import numpy as np
import cv2


def parse_sexpr(text):
    """Tiny S-expression parser -> nested Python lists of strings."""
    tokens, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c in "()":
            tokens.append(c); i += 1
        elif c.isspace():
            i += 1
        elif c == '"':
            j = i + 1
            while text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            tokens.append(text[i + 1:j]); i = j + 1
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in "()":
                j += 1
            tokens.append(text[i:j]); i = j
    stack = [[]]
    for t in tokens:
        if t == "(":
            stack.append([])
        elif t == ")":
            done = stack.pop(); stack[-1].append(done)
        else:
            stack[-1].append(t)
    return stack[0][0]


def find(node, key):
    return [c for c in node if isinstance(c, list) and c and c[0] == key]


def first(node, key):
    r = find(node, key)
    return r[0] if r else None


def nums(node):
    return [float(x) for x in node[1:] if isinstance(x, str)]


def on_front(node):
    ly = first(node, "layer") or first(node, "layers")
    return ly is not None and any(l in ("F.Cu", "*.Cu") for l in ly[1:])


class Renderer:
    def __init__(self, board, ppm):
        self.b, self.ppm = board, ppm
        xs, ys = [], []
        for kind in ("gr_line", "gr_rect", "gr_arc"):
            for g in find(board, kind):
                if first(g, "layer")[1] == "Edge.Cuts":
                    for k in ("start", "end", "mid"):
                        if first(g, k):
                            x, y = nums(first(g, k))[:2]; xs.append(x); ys.append(y)
        self.x0, self.y0 = min(xs), min(ys)
        self.W = int(round((max(xs) - self.x0) * ppm)) + 1
        self.H = int(round((max(ys) - self.y0) * ppm)) + 1
        self.SH = 4  # sub-pixel bits for OpenCV drawing
        self.copper = np.zeros((self.H, self.W), np.uint8)   # 255 = copper
        self.holes = np.zeros((self.H, self.W), np.uint8)    # 255 = drilled hole

    def P(self, x, y):
        f = self.ppm * (1 << self.SH)
        return int(round((x - self.x0) * f)), int(round((y - self.y0) * f))

    def L(self, v):
        return max(1, int(round(v * self.ppm)))

    def circle(self, img, x, y, d):
        cv2.circle(img, self.P(x, y), int(round(d / 2 * self.ppm * (1 << self.SH))), 255, -1,
                   cv2.LINE_8, self.SH)

    def poly(self, img, pts):
        arr = np.array([self.P(x, y) for x, y in pts], np.int32)
        cv2.fillPoly(img, [arr], 255, cv2.LINE_8, self.SH)

    def line(self, img, a, b, w):
        cv2.line(img, self.P(*a), self.P(*b), 255, self.L(w), cv2.LINE_8, self.SH)
        self.circle(img, *a, w); self.circle(img, *b, w)   # round ends

    def pad(self, fx, fy, fang, p):
        at = nums(first(p, "at"))
        px, py = at[0], at[1]
        pang = at[2] if len(at) > 2 else fang
        a = math.radians(fang)
        cx = fx + px * math.cos(a) + py * math.sin(a)
        cy = fy - px * math.sin(a) + py * math.cos(a)
        w, h = nums(first(p, "size"))[:2]
        shape = p[3]
        b = math.radians(pang)
        def rot(dx, dy):
            return cx + dx * math.cos(b) + dy * math.sin(b), cy - dx * math.sin(b) + dy * math.cos(b)
        if shape == "circle":
            self.circle(self.copper, cx, cy, w)
        elif shape == "oval":
            if w >= h:
                self.line(self.copper, rot(-(w - h) / 2, 0), rot((w - h) / 2, 0), h)
            else:
                self.line(self.copper, rot(0, -(h - w) / 2), rot(0, (h - w) / 2), w)
        else:  # rect, roundrect, trapezoid, custom -> rectangle (roundrect gets rounded corners)
            r = 0.0
            if shape == "roundrect" and first(p, "roundrect_rratio"):
                r = min(w, h) * float(first(p, "roundrect_rratio")[1])
            hw, hh = w / 2, h / 2
            self.poly(self.copper, [rot(-hw + r, -hh), rot(hw - r, -hh), rot(hw - r, hh), rot(-hw + r, hh)])
            self.poly(self.copper, [rot(-hw, -hh + r), rot(hw, -hh + r), rot(hw, hh - r), rot(-hw, hh - r)])
            if r > 0:
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        self.circle(self.copper, *rot(sx * (hw - r), sy * (hh - r)), 2 * r)
        dr = first(p, "drill")
        if dr is not None:
            dv = [float(x) for x in dr[1:] if isinstance(x, str) and x.replace(".", "", 1).isdigit()]
            if dv:
                self.circle(self.holes, cx, cy, dv[0])

    def render(self):
        b = self.b
        for z in find(b, "zone"):
            for fp in find(z, "filled_polygon"):
                if first(fp, "layer")[1] == "F.Cu":
                    self.poly(self.copper, [tuple(nums(xy)) for xy in find(first(fp, "pts"), "xy")])
        for s in find(b, "segment"):
            if first(s, "layer")[1] == "F.Cu":
                self.line(self.copper, nums(first(s, "start")), nums(first(s, "end")),
                          nums(first(s, "width"))[0])
        for a in find(b, "arc"):
            if first(a, "layer")[1] == "F.Cu":
                s, m, e = (nums(first(a, k)) for k in ("start", "mid", "end"))
                w = nums(first(a, "width"))[0]
                pts = [(s[0] + (m[0] - s[0]) * t, s[1] + (m[1] - s[1]) * t) for t in np.linspace(0, 1, 8)]
                pts += [(m[0] + (e[0] - m[0]) * t, m[1] + (e[1] - m[1]) * t) for t in np.linspace(0, 1, 8)]
                for p1, p2 in zip(pts, pts[1:]):
                    self.line(self.copper, p1, p2, w)
        for v in find(b, "via"):
            x, y = nums(first(v, "at"))[:2]
            self.circle(self.copper, x, y, nums(first(v, "size"))[0])
            self.circle(self.holes, x, y, nums(first(v, "drill"))[0])
        for fp in find(b, "footprint"):
            at = nums(first(fp, "at"))
            fx, fy, fang = at[0], at[1], (at[2] if len(at) > 2 else 0.0)
            for p in find(fp, "pad"):
                if on_front(p):
                    self.pad(fx, fy, fang, p)
                elif first(p, "drill") is not None:  # NPTH / back-only holes still go through
                    self.pad_hole_only(fx, fy, fang, p)
        img = np.full((self.H, self.W), 255, np.uint8)
        img[self.copper > 0] = 0
        img[self.holes > 0] = 255
        return img

    def pad_hole_only(self, fx, fy, fang, p):
        tmp = self.copper.copy()
        self.pad(fx, fy, fang, p)
        self.copper[:] = tmp


def render_file(path, ppm=30.0, margin_mm=1.0):
    board = parse_sexpr(open(path, encoding="utf-8").read())
    img = Renderer(board, ppm).render()
    m = int(margin_mm * ppm)
    return cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255)


if __name__ == "__main__":
    ppm = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
    out = render_file(sys.argv[1], ppm)
    cv2.imwrite(sys.argv[2], out)
    print("saved", sys.argv[2], out.shape)
