"""Prototype label inspector (reference mode) to see what accuracy is realistic."""
import sys, glob, os, json
import numpy as np, cv2

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
P = dict(blur=2.0, tL=12.0, tab=9.0, kgrad=0.45, min_area=25, group_px=9, min_region=60, sc_L=6.0, sc_c=4.0, sc_votes=35, sc_len=70, sc_gap=25, sc_support=0.45, extra_min_dL=20.0)

sift = cv2.SIFT_create(4000)


class Ref:
    def __init__(self, path):
        self.bgr = cv2.imread(path)
        self.kp, self.des = sift.detectAndCompute(cv2.cvtColor(self.bgr, cv2.COLOR_BGR2GRAY), None)
        lab = cv2.cvtColor(self.bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        self.lab = cv2.GaussianBlur(lab, (0, 0), P["blur"])
        # label mask = not table grey (table has low chroma); label background = most common label colour
        chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
        m = ((chroma > 6) | (lab[..., 0] > 215)).astype(np.uint8)
        n, cc, st, _ = cv2.connectedComponentsWithStats(m)
        big = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
        self.label = (cc == big).astype(np.uint8)
        self.label = cv2.morphologyEx(self.label, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        x, y, w, h = cv2.boundingRect(self.label)
        self.rect = (x, y, x + w - 1, y + h - 1)
        cnt, _ = cv2.findContours(self.label, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        band = np.zeros_like(self.label); cv2.drawContours(band, cnt, -1, 1, 9)
        self.edgeband = band > 0
        L = lab[..., 0]
        bgL = np.median(L[self.label > 0])
        self.ink = ((L < bgL - 40) & (self.label > 0)).astype(np.uint8)
        gx = cv2.Sobel(self.lab[..., 0], cv2.CV_32F, 1, 0); gy = cv2.Sobel(self.lab[..., 0], cv2.CV_32F, 0, 1)
        self.grad = np.hypot(gx, gy) / 8.0     # per-pixel L change
        # text line boxes: dark ink grouped horizontally
        lines = cv2.dilate(self.ink, np.ones((5, 25), np.uint8))
        n, cc, st, _ = cv2.connectedComponentsWithStats(lines)
        self.lines = [tuple(st[i, :4]) for i in range(1, n) if st[i, 2] > 60 and 12 < st[i, 3] < 60]


def align(ref, img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kp, des = sift.detectAndCompute(g, None)
    m = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50)).knnMatch(des, ref.des, k=2)
    good = [a for a, b in m if a.distance < 0.75 * b.distance]
    src = np.float32([kp[a.queryIdx].pt for a in good]); dst = np.float32([ref.kp[a.trainIdx].pt for a in good])
    Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    # ECC refine (homography) on blurred grey
    try:
        r = cv2.GaussianBlur(cv2.cvtColor(ref.bgr, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
        t = cv2.GaussianBlur(g, (0, 0), 1.5).astype(np.float32)
        Hinv = np.linalg.inv(Hm).astype(np.float32)
        _, Hinv = cv2.findTransformECC(r, t, Hinv, cv2.MOTION_HOMOGRAPHY,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), None, 3)
        Hm = np.linalg.inv(Hinv)
    except cv2.error:
        pass
    h, w = ref.bgr.shape[:2]
    warped = cv2.warpPerspective(img, Hm, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    cover = cv2.warpPerspective(np.full(g.shape, 255, np.uint8), Hm, (w, h)) > 0
    return warped, cover, Hm, int(inl.sum())


def fit_light(ref_lab, test_lab, mask):
    """test = ref * g(x,y) + b per channel; g = 2nd-order surface. Robust (2 passes)."""
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx = xx / w - .5; yy = yy / h - .5
    out = np.empty_like(test_lab)
    idx = np.flatnonzero(mask)[::7]
    for c in range(3):
        r = ref_lab[..., c].ravel(); t = test_lab[..., c].ravel()
        X = lambda ii: np.stack([r[ii], r[ii] * xx.ravel()[ii], r[ii] * yy.ravel()[ii], r[ii] * xx.ravel()[ii] ** 2,
                                 r[ii] * yy.ravel()[ii] ** 2, r[ii] * xx.ravel()[ii] * yy.ravel()[ii], np.ones(len(ii))], 1)
        ii = idx
        for _ in range(3):
            A = X(ii); coef, *_ = np.linalg.lstsq(A, t[ii], rcond=None)
            res = t[ii] - A @ coef
            ii = ii[np.abs(res) < 2.5 * np.median(np.abs(res)) + 2]
        gsurf = (coef[0] + coef[1] * xx + coef[2] * yy + coef[3] * xx ** 2 + coef[4] * yy ** 2 + coef[5] * xx * yy)
        out[..., c] = (test_lab[..., c] - coef[6]) / np.maximum(gsurf, 0.3)
    return out


def L_ov(a, b, pad=6):
    ix = min(a[2], b[2]) - max(a[0], b[0]) + pad; iy = min(a[3], b[3]) - max(a[1], b[1]) + pad
    if ix <= 0 or iy <= 0: return False
    small = min((a[2]-a[0]+1)*(a[3]-a[1]+1), (b[2]-b[0]+1)*(b[3]-b[1]+1))
    return ix * iy > 0.5 * small


def boxes_from(mask):
    n, cc, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [(st[i, 0], st[i, 1], st[i, 0] + st[i, 2] - 1, st[i, 1] + st[i, 3] - 1, i) for i in range(1, n)], cc


def inspect(ref, img):
    warped, cover, Hm, ninl = align(ref, img)
    lab = cv2.GaussianBlur(cv2.cvtColor(warped, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), P["blur"])
    valid = cover & (cv2.erode(cover.astype(np.uint8), np.ones((9, 9))) > 0)
    roi = cv2.dilate(ref.label, np.ones((7, 7))) > 0
    lab = fit_light(ref.lab, lab, (ref.label > 0) & valid)
    d = lab - ref.lab
    dL = d[..., 0]; dab = np.hypot(d[..., 1], d[..., 2])
    edge = P["kgrad"] * ref.grad
    sL = np.abs(dL) - edge
    hit = ((sL > P["tL"]) | (dab - 0.3 * edge > P["tab"])) & valid & roi
    hit = cv2.morphologyEx(hit.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # --- scratch: thin light line. Weak signal on plain label, strong where it crosses ink -> Hough on a low-threshold map
    cref = np.hypot(ref.lab[..., 1] - 128, ref.lab[..., 2] - 128); ctest = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    weak = (((dL - edge) > P["sc_L"]) | ((cref - ctest - 0.3 * edge) > P["sc_c"])) & valid & (ref.label > 0) & ~ref.edgeband
    weak = weak.astype(np.uint8) * 255
    segs = cv2.HoughLinesP(weak, 1, np.pi / 180, P["sc_votes"], minLineLength=P["sc_len"], maxLineGap=P["sc_gap"])
    scratches = []
    for x1, y1, x2, y2 in ([] if segs is None else segs.reshape(-1, 4).tolist()):
        line = np.zeros_like(weak); cv2.line(line, (x1, y1), (x2, y2), 1, 3)
        sup = (weak[line > 0] > 0).mean()
        # a real scratch is a long thin line; reject if the change is a wide blob (smudge/stain) along it
        wide = cv2.dilate(line, np.ones((15, 15), np.uint8)) & (hit > 0) & ~(cv2.dilate(line, np.ones((5, 5), np.uint8)) > 0)
        if sup >= P["sc_support"] and wide.sum() < 0.6 * line.sum():
            scratches.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
    merged = []
    for b in sorted(scratches, key=lambda b: -(b[2] - b[0] + b[3] - b[1])):
        if not any(L_ov(b, m) for m in merged):
            merged.append(b)
    smask = np.zeros_like(hit)
    for (x1, y1, x2, y2) in merged:
        cv2.rectangle(smask, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), 1, -1)
    lightonly = (dL > 0)
    hit[(smask > 0) & lightonly] = 0       # light pixels along the scratch belong to the scratch, not to other defects
    # drop tiny specks, then group nearby pieces
    n, cc, st, _ = cv2.connectedComponentsWithStats(hit)
    keep = np.zeros_like(hit)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= P["min_area"] // 3:
            keep[cc == i] = 1
    group = cv2.dilate(keep, np.ones((P["group_px"], P["group_px"]), np.uint8))
    regs, gcc = boxes_from(group)
    dets = []
    for (x1, y1, x2, y2, i) in regs:
        m = (gcc == i) & (keep > 0)
        area = int(m.sum())
        if area < P["min_region"]:
            continue
        ys, xs = np.nonzero(m)
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
        c = classify(ref, m, d, dL, dab, lab, (x1, y1, x2, y2), area)
        if c[1] in ("smudge", "stain") and c[2]["mL"] > -P["extra_min_dL"]:
            continue          # too faint to be a real smear/spill (edge/lighting residue)
        dets.append(c)
    # merge text defects of the same type that sit on the same printed line (word gaps split them)
    def line_of(b):
        cy = (b[1] + b[3]) / 2
        for i, (lx, ly, lw, lh) in enumerate(ref.lines):
            if ly - 4 <= cy <= ly + lh + 4 and b[2] >= lx - 10 and b[0] <= lx + lw + 10:
                return i
        return None
    out_d, groups = [], {}
    for c in dets:
        li = line_of(c[0]) if c[1] in ("missing_text", "faded_print") else None
        if li is None:
            out_d.append(c); continue
        k = (li, c[1])
        if k in groups:
            b0 = groups[k][0]; b = c[0]
            groups[k] = ((min(b0[0], b[0]), min(b0[1], b[1]), max(b0[2], b[2]), max(b0[3], b[3])), c[1], c[2])
        else:
            groups[k] = c
    dets = out_d + list(groups.values())
    for (x1, y1, x2, y2) in merged:
        dets.append(((x1 - 3, y1 - 3, x2 + 3, y2 + 3), "scratch", dict(len=float(np.hypot(x2 - x1, y2 - y1)))))
    # map boxes back to test image coordinates
    Hi = np.linalg.inv(Hm); out = []
    for (bx, t, f) in dets:
        x1, y1, x2, y2 = bx
        p = cv2.perspectiveTransform(np.float32([[[x1, y1], [x2, y1], [x1, y2], [x2, y2]]]), Hi)[0]
        out.append((int(p[:, 0].min()), int(p[:, 1].min()), int(p[:, 0].max()), int(p[:, 1].max()), t, f))
    return out


def classify(ref, m, d, dL, dab, lab, bx, area):
    x1, y1, x2, y2 = bx
    w, h = x2 - x1 + 1, y2 - y1 + 1
    mL = float(np.median(dL[m])); mab = float(np.median(dab[m]))
    lighter = float((dL[m] > 0).mean())
    # shape: thin & long?
    cnt = np.argwhere(m)[:, ::-1].astype(np.float32)
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    length, width = max(rw, rh), max(1.0, min(rw, rh))
    fill = area / max(1.0, rw * rh)
    lx1, ly1, lx2, ly2 = ref.rect
    near_corner = min(abs(x1 - lx1), abs(x2 - lx2)) < 12 and min(abs(y1 - ly1), abs(y2 - ly2)) < 12
    # chroma of test inside region: table grey has low chroma
    tchroma = float(np.median(np.hypot(lab[..., 1][m] - 128, lab[..., 2][m] - 128)))
    inkfrac = float(ref.ink[m].mean())
    f = dict(mL=mL, mab=mab, lighter=lighter, len=length, wid=width, fill=fill, corner=near_corner,
             tchroma=tchroma, inkfrac=inkfrac, area=area)
    if near_corner and lighter < 0.5 and tchroma < 8:
        t = "torn_corner"
    elif lighter >= 0.5:
        if length > 70 and fill < 0.35 and (length / width) > 4:
            t = "scratch"
        else:
            # residual ink contrast where reference had ink
            inkm = m & (ref.ink > 0)
            if inkm.sum() > 10:
                bgL = np.median(ref.lab[..., 0][ref.label > 0])
                resid = (bgL - lab[..., 0][inkm]) / np.maximum(bgL - ref.lab[..., 0][inkm], 1)
                f["resid"] = float(np.median(resid))
                t = "faded_print" if f["resid"] > 0.12 else "missing_text"
            else:
                t = "scratch"
    else:
        ratio = mab / max(1.0, abs(mL))
        f["ratio"] = ratio
        t = "stain" if mab > 12 else "smudge"
    return bx, t, f


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]) + 1); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    inter = ix * iy
    ua = (a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - inter
    return inter / ua


def grade(sets):
    types = ["missing_text", "scratch", "torn_corner", "faded_print", "smudge", "stain"]
    TP = FP = FN = 0; TPt = 0; per = {t: [0, 0, 0] for t in types}; acc = []; conf = {}
    for prod, files in sets:
        ref = Ref(os.path.join(DATA, prod, "reference.png"))
        for f in files:
            gt = [l.split() for l in open(f[:-4] + ".txt").read().splitlines() if l.strip()]
            gt = [(int(a), int(b), int(c), int(e), t) for a, b, c, e, t in gt]
            det = inspect(ref, cv2.imread(f))
            acc.append((len(det) > 0) == (len(gt) > 0))
            used = set()
            for dbx in det:
                best, bi = 0, -1
                for j, g in enumerate(gt):
                    if j in used: continue
                    v = iou(dbx[:4], g[:4])
                    if v > best: best, bi = v, j
                if best >= 0.33:
                    used.add(bi); TP += 1
                    g = gt[bi]; conf[(g[4], dbx[4])] = conf.get((g[4], dbx[4]), 0) + 1
                    if g[4] == dbx[4]:
                        TPt += 1; per[g[4]][0] += 1
                    else:
                        per[g[4]][2] += 1; per[dbx[4]][1] += 1
                else:
                    FP += 1; per[dbx[4]][1] += 1
                    if os.environ.get("V"): print("FP", f[-20:], dbx[4], dbx[:4], {k: round(v, 2) if isinstance(v, float) else v for k, v in dbx[5].items()})
            for j, g in enumerate(gt):
                if j not in used:
                    FN += 1; per[g[4]][2] += 1
                    if os.environ.get("V"): print("FN", f[-20:], g)
    f1 = lambda tp, fp, fn: 2 * tp / max(1, 2 * tp + fp + fn)
    nG = TP + FN
    print(f"agnostic P={TP/max(1,TP+FP):.3f} R={TP/max(1,nG):.3f} F1={f1(TP,FP,FN):.3f} | type-aware F1={f1(TPt, TP+FP-TPt, nG-TPt):.3f} | acc={np.mean(acc):.3f}")
    print({t: round(f1(*v), 3) for t, v in per.items()})
    print({f"{a}->{b}": n for (a, b), n in conf.items() if a != b})


if __name__ == "__main__":
    split = sys.argv[2]
    prods = ["herbal_tea", "organic_honey"]
    if split == "tune":
        sets = [(p, sorted(glob.glob(f"{DATA}/{p}/test_0*.jpg")) + [f"{DATA}/{p}/test_10.jpg"]) for p in prods]
    elif split == "held":
        sets = [(p, sorted(glob.glob(f"{DATA}/{p}/test_1[1-9].jpg")) + [f"{DATA}/{p}/test_20.jpg"]) for p in prods]
    else:
        sets = [(p, sorted(glob.glob(f"{DATA}/{p}/unseen/test_*.jpg"))) for p in prods]
    grade(sets)
