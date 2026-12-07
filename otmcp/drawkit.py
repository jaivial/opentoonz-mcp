"""drawkit: helpers that let an agent draw like an artist instead of a plotter.

Pure numpy / Pillow / OpenCV, no Blender or OpenToonz import, so both MCP forks share it:
  * shapes  - named vector shapes (svg-like path "M/L/C/Q/Z" or ellipse) and relative edits on them
  * layers  - layer composite with blend modes (normal, multiply, add, screen, overlay) + clipping masks
  * see     - reference overlay, crop+zoom on the touched area, diff heat-map with the worst cells
  * trace   - turn a sketch / reference image into editable filled shapes + ink lines
"""
from __future__ import annotations

import io
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ------------------------------------------------------------------ shapes
_TOK = re.compile(r"[MLCQZ]|-?\d+(?:\.\d+)?(?:e-?\d+)?")


def path_points(d: str) -> list[float]:
    return [float(t) for t in _TOK.findall(d) if t not in "MLCQZ"]


def map_path(d: str, fn) -> str:
    """Apply fn(x, y) -> (x, y) to every coordinate pair of an absolute M/L/C/Q/Z path."""
    toks, out, pend = _TOK.findall(d), [], []
    for t in toks:
        if t in "MLCQZ":
            out.append(t)
            continue
        pend.append(float(t))
        if len(pend) == 2:
            x, y = fn(*pend)
            out.append(f"{x:.1f} {y:.1f}")
            pend = []
    return " ".join(out)


def shape_bbox(s: dict) -> tuple[float, float, float, float]:
    if s.get("type") == "ellipse":
        r = max(s["rx"], s["ry"])
        return s["x"] - r, s["y"] - r, s["x"] + r, s["y"] + r
    p = path_points(s["d"])
    xs, ys = p[0::2], p[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def union_bbox(boxes):
    boxes = list(boxes)
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def edit_shape(s: dict, move=(0, 0), scale=1.0, scale_xy=None, rotate=0.0, pivot=None, set_props=None,
               bend=None) -> dict:
    """Relative edit of one shape: move [dx,dy], scale (uniform or [sx,sy]) and rotate (deg) around pivot
    (default: bbox centre), bend={"at":[x,y],"by":[dx,dy],"radius":r} pulls nearby points with a smooth falloff
    (the 'push this lock a bit left' gesture), set_props overrides fill/stroke/stroke_width."""
    s = dict(s)
    x0, y0, x1, y1 = shape_bbox(s)
    px, py = pivot or ((x0 + x1) / 2, (y0 + y1) / 2)
    sx, sy = scale_xy or (scale, scale)
    ca, sa = math.cos(math.radians(rotate)), math.sin(math.radians(rotate))

    def f(x, y):
        if bend:
            bx, by = bend["at"]
            r = bend.get("radius", 60)
            w = math.exp(-((x - bx) ** 2 + (y - by) ** 2) / (2 * r * r))
            x, y = x + bend["by"][0] * w, y + bend["by"][1] * w
        x, y = (x - px) * sx, (y - py) * sy
        x, y = x * ca - y * sa, x * sa + y * ca
        return x + px + move[0], y + py + move[1]

    if s.get("type") == "ellipse":
        s["x"], s["y"] = f(s["x"], s["y"])
        s["rx"], s["ry"] = s["rx"] * sx, s["ry"] * sy
        s["rotation"] = s.get("rotation", 0) + rotate
    else:
        s["d"] = map_path(s["d"], f)
    if set_props:
        s.update(set_props)
    return s


# ------------------------------------------------------------------ image io
def load_rgba(p) -> np.ndarray:
    if isinstance(p, (bytes, bytearray)):
        im = Image.open(io.BytesIO(p))
    elif isinstance(p, Image.Image):
        im = p
    else:
        im = Image.open(p)
    return np.asarray(im.convert("RGBA")).astype(np.float32) / 255.0


def to_png(a: np.ndarray) -> bytes:
    a = np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)
    b = io.BytesIO()
    Image.fromarray(a, "RGBA" if a.shape[2] == 4 else "RGB").save(b, "PNG")
    return b.getvalue()


def fit(a: np.ndarray, w: int, h: int) -> np.ndarray:
    im = Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8), "RGBA")
    return np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32) / 255.0


# ------------------------------------------------------------------ layer composite
BLENDS = ("normal", "multiply", "add", "screen", "overlay")


def blend(base: np.ndarray, top: np.ndarray, mode: str) -> np.ndarray:
    if mode == "multiply":
        return base * top
    if mode == "add":
        return np.minimum(base + top, 1)
    if mode == "screen":
        return 1 - (1 - base) * (1 - top)
    if mode == "overlay":
        return np.where(base < 0.5, 2 * base * top, 1 - 2 * (1 - base) * (1 - top))
    return top


def composite(layers: list[dict], w: int, h: int, bg=(0, 0, 0, 0)) -> np.ndarray:
    """layers: [{"name", "rgba": HxWx4 straight-alpha, "blend", "opacity", "clip": name-or-None}] bottom→top.
    A clipped layer only shows where the layer it clips to has alpha (a clipping mask)."""
    out = np.zeros((h, w, 4), np.float32)
    out[...] = bg
    alpha_of = {}
    for L in layers:
        top = L["rgba"]
        a = top[..., 3:4] * float(L.get("opacity", 1.0))
        if L.get("clip"):
            a = a * alpha_of.get(L["clip"], np.zeros_like(a))
        alpha_of[L["name"]] = top[..., 3:4]
        col = blend(out[..., :3], top[..., :3], L.get("blend", "normal"))
        out[..., :3] = out[..., :3] * (1 - a) + col * a
        out[..., 3:4] = out[..., 3:4] + a * (1 - out[..., 3:4])
    return out


# ------------------------------------------------------------------ seeing
def overlay_reference(img: np.ndarray, ref_path: str, opacity: float = 0.4, mode: str = "onion") -> np.ndarray:
    """onion: reference blended over the drawing; split: left half drawing, right half reference."""
    h, w = img.shape[:2]
    ref = fit(load_rgba(ref_path), w, h)
    if mode == "split":
        o = img.copy()
        o[:, w // 2:] = ref[:, w // 2:]
        o[:, w // 2 - 1:w // 2 + 1] = (1, 0.2, 0.4, 1)
        return o
    o = img.copy()
    o[..., :3] = img[..., :3] * (1 - opacity) + ref[..., :3] * opacity
    return o


def crop_zoom(img: np.ndarray, box, pad: int = 40, max_side: int = 900) -> tuple[np.ndarray, list[int]]:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    x0, y0 = max(0, int(x0) - pad), max(0, int(y0) - pad)
    x1, y1 = min(w, int(x1) + pad), min(h, int(y1) + pad)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return img, [0, 0, w, h]
    c = img[y0:y1, x0:x1]
    k = max_side / max(c.shape[:2])
    if k > 1:
        c = fit(c, int(c.shape[1] * k), int(c.shape[0] * k))
    return c, [x0, y0, x1, y1]


def diff_report(img: np.ndarray, ref_path: str, grid: int = 8) -> tuple[np.ndarray, dict]:
    """Heat-map of how far the drawing is from the reference (colour + edges) and the worst grid cells,
    so the next edit targets a region instead of redrawing everything."""
    import cv2

    h, w = img.shape[:2]
    ref = fit(load_rgba(ref_path), w, h)
    a = (img[..., :3] * 255).astype(np.uint8)
    b = (ref[..., :3] * 255).astype(np.uint8)
    la = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32)
    lb = cv2.cvtColor(b, cv2.COLOR_RGB2LAB).astype(np.float32)
    col = np.linalg.norm(la - lb, axis=2) / 100.0
    ea = cv2.Canny(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), 60, 140)
    eb = cv2.Canny(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), 60, 140)
    da = cv2.distanceTransform(255 - ea, cv2.DIST_L2, 3)
    db = cv2.distanceTransform(255 - eb, cv2.DIST_L2, 3)
    edge = np.clip((np.where(eb > 0, da, 0) + np.where(ea > 0, db, 0)) / 25.0, 0, 1)
    err = np.clip(0.6 * col + 0.4 * cv2.GaussianBlur(edge, (0, 0), 6) * 4, 0, 1)
    heat = cv2.applyColorMap((err * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1] / 255.0
    vis = np.dstack([a / 255.0 * 0.45 + heat * 0.55, np.ones((h, w))]).astype(np.float32)
    cells = []
    for gy in range(grid):
        for gx in range(grid):
            y0, y1, x0, x1 = gy * h // grid, (gy + 1) * h // grid, gx * w // grid, (gx + 1) * w // grid
            cells.append({"box": [x0, y0, x1, y1], "error": round(float(err[y0:y1, x0:x1].mean()), 3)})
    cells.sort(key=lambda c: -c["error"])
    pil = Image.fromarray((vis[..., :3] * 255).astype(np.uint8))
    dr = ImageDraw.Draw(pil)
    for i, c in enumerate(cells[:5]):
        dr.rectangle(c["box"], outline=(0, 255, 160), width=3)
        dr.text((c["box"][0] + 6, c["box"][1] + 4), f"#{i + 1}", fill=(0, 255, 160))
    vis = np.dstack([np.asarray(pil) / 255.0, np.ones((h, w))]).astype(np.float32)
    score = round(float(1 - err.mean()), 3)
    return vis, {"similarity": score, "worst_cells": cells[:5]}


def side_by_side(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    h = max(a.shape[0], b.shape[0])
    a2 = fit(a, int(a.shape[1] * h / a.shape[0]), h)
    b2 = fit(b, int(b.shape[1] * h / b.shape[0]), h)
    return np.concatenate([a2, b2], axis=1)


# ------------------------------------------------------------------ trace
def _hex(c) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in c[:3])


def _poly_d(cnt, scale_x, scale_y, ox, oy) -> str:
    pts = cnt.reshape(-1, 2)
    return "M " + " L ".join(f"{p[0] * scale_x + ox:.1f} {p[1] * scale_y + oy:.1f}" for p in pts) + " Z"


def trace_image(path: str, box: list[float], colors: int = 8, min_area: float = 60.0, simplify: float = 1.5,
                ink: bool = True, ink_color: str = "#231c2e", ink_width: float = 3.0) -> dict:
    """Image -> editable shapes. Colour regions (k-means palette) become filled svgpath shapes, painted
    biggest first; dark edges become ink strokes. box = [x, y, w, h] where the image lands on the canvas."""
    import cv2

    rgba = (load_rgba(path) * 255).astype(np.uint8)
    rgb = rgba[..., :3].copy()
    alpha = rgba[..., 3]
    h, w = rgb.shape[:2]
    sx, sy, ox, oy = box[2] / w, box[3] / h, box[0], box[1]
    sm = cv2.bilateralFilter(rgb, 9, 60, 9)
    data = sm.reshape(-1, 3).astype(np.float32)
    k = max(2, min(int(colors), 24))
    _, lab, cen = cv2.kmeans(data, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0), 3,
                             cv2.KMEANS_PP_CENTERS)
    lab = lab.reshape(h, w)
    fills = []
    for ci in range(k):
        m = ((lab == ci) & (alpha > 32)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            a = cv2.contourArea(c)
            if a * sx * sy < min_area:
                continue
            c = cv2.approxPolyDP(c, simplify, True)
            if len(c) < 3:
                continue
            fills.append((a, {"type": "svgpath", "d": _poly_d(c, sx, sy, ox, oy), "fill": _hex(cen[ci])}))
    fills.sort(key=lambda t: -t[0])
    shapes = [s for _, s in fills]
    lines = []
    if ink:
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        e = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 50, 130)
        dark = (g < 90).astype(np.uint8) * 255
        e = cv2.bitwise_and(cv2.dilate(e, np.ones((2, 2), np.uint8)), cv2.dilate(dark, np.ones((5, 5), np.uint8)))
        cnts, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.arcLength(c, False) * sx < 25:
                continue
            c = cv2.approxPolyDP(c, simplify * 1.5, False).reshape(-1, 2)
            d = "M " + " L ".join(f"{p[0] * sx + ox:.1f} {p[1] * sy + oy:.1f}" for p in c)
            lines.append({"type": "svgpath", "d": d, "stroke": ink_color, "stroke_width": ink_width})
    return {"fills": shapes, "ink": lines, "palette": [_hex(c) for c in cen]}


def label(img: np.ndarray, text: str) -> np.ndarray:
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGBA")
    dr = ImageDraw.Draw(pil)
    try:
        f = ImageFont.load_default(size=22)
    except TypeError:
        f = ImageFont.load_default()
    dr.rectangle([0, 0, pil.width, 34], fill=(10, 10, 10, 255))
    dr.text((10, 6), text, fill=(255, 255, 255, 255), font=f)
    return np.asarray(pil).astype(np.float32) / 255.0


def save(path: str | Path, a: np.ndarray) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(to_png(a))
    return str(path)


# ------------------------------------------------------------------ anchors + ids (Code2Video-style visual anchors,
# CIG-style "judge sees image and program": the render carries the grid cells and the ids of the shapes)
ROWS = "ABCDEFGHIJKL"


def anchor_cell(cell: str, w: int, h: int, cols: int = 6, rows: int = 8) -> tuple[float, float, float, float]:
    """'B3' -> canvas box (x0, y0, x1, y1) of that cell; 'B3:D4' -> the union box."""
    if ":" in cell:
        a, b = cell.split(":")
        A, B = anchor_cell(a, w, h, cols, rows), anchor_cell(b, w, h, cols, rows)
        return min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3])
    r, c = ROWS.index(cell[0].upper()), int(cell[1:]) - 1
    cw, ch = w / cols, h / rows
    return c * cw, r * ch, (c + 1) * cw, (r + 1) * ch


def anchor_point(cell: str, w: int, h: int, cols: int = 6, rows: int = 8, at: str = "c") -> tuple[float, float]:
    x0, y0, x1, y1 = anchor_cell(cell, w, h, cols, rows)
    fx = {"l": 0, "c": .5, "r": 1}[at[-1] if at[-1] in "lcr" else "c"]
    fy = {"t": 0, "m": .5, "b": 1}[at[0] if at[0] in "tmb" else "m"]
    return x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy


def overlay_grid(img: np.ndarray, cols: int = 6, rows: int = 8) -> np.ndarray:
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGBA")
    dr = ImageDraw.Draw(pil, "RGBA")
    W, H = pil.size
    try:
        f = ImageFont.load_default(size=max(12, W // 60))
    except TypeError:
        f = ImageFont.load_default()
    for c in range(1, cols):
        dr.line([(c * W / cols, 0), (c * W / cols, H)], fill=(0, 255, 200, 110), width=1)
    for r in range(1, rows):
        dr.line([(0, r * H / rows), (W, r * H / rows)], fill=(0, 255, 200, 110), width=1)
    for r in range(rows):
        for c in range(cols):
            dr.text((c * W / cols + 4, r * H / rows + 2), f"{ROWS[r]}{c + 1}", fill=(0, 255, 200, 230), font=f,
                    stroke_width=2, stroke_fill=(0, 0, 0, 200))
    return np.asarray(pil).astype(np.float32) / 255.0


def overlay_ids(img: np.ndarray, items: list[tuple[str, tuple]], scale: float = 1.0) -> np.ndarray:
    """items: [(id, bbox canvas px)] -> dashed boxes + id tags, so a critic can name what it sees."""
    pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGBA")
    dr = ImageDraw.Draw(pil, "RGBA")
    try:
        f = ImageFont.load_default(size=13)
    except TypeError:
        f = ImageFont.load_default()
    for k, (sid, b) in enumerate(items):
        x0, y0, x1, y1 = [v * scale for v in b]
        col = [(255, 80, 80), (80, 200, 255), (255, 210, 60), (160, 255, 120), (230, 120, 255)][k % 5]
        dr.rectangle([x0, y0, x1, y1], outline=col + (170,), width=1)
        dr.text((x0 + 2, y0 + 1), sid, fill=col + (255,), font=f, stroke_width=2, stroke_fill=(0, 0, 0, 220))
    return np.asarray(pil).astype(np.float32) / 255.0


def contact_sheet(imgs: list[np.ndarray], labels: list[str], cell: int = 360) -> np.ndarray:
    """Best-of-N: variants side by side, each labelled, for a judge to pick."""
    tiles = []
    for im, lb in zip(imgs, labels):
        k = cell / max(im.shape[:2])
        t = fit(im, max(1, int(im.shape[1] * k)), max(1, int(im.shape[0] * k)))
        pad = np.ones((cell, cell, 4), np.float32)
        pad[:t.shape[0], :t.shape[1]] = t
        tiles.append(label(pad, lb))
    cols = min(4, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.ones((rows * cell, cols * cell, 4), np.float32)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = t
    return sheet


# ------------------------------------------------------------------ centerline vectorization (ink -> strokes)
def _thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning, vectorised with numpy. mask: bool HxW -> 1-px skeleton."""
    img = np.pad(mask.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            P = img
            p2, p3, p4 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:]
            p5, p6, p7 = P[2:, 2:], P[2:, 1:-1], P[2:, :-2]
            p8, p9 = P[1:-1, :-2], P[:-2, :-2]
            nb = [p2, p3, p4, p5, p6, p7, p8, p9]
            B = sum(n.astype(np.int32) for n in nb)
            seq = nb + [p2]
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.int32) for i in range(8))
            c = P[1:-1, 1:-1] == 1
            if step == 0:
                m = c & (B >= 2) & (B <= 6) & (A == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                m = c & (B >= 2) & (B <= 6) & (A == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            if m.any():
                img[1:-1, 1:-1][m] = 0
                changed = True
        if not changed:
            return img[1:-1, 1:-1].astype(bool)


def centerline_strokes(path: str, box: list[float], min_len: float = 3.0, simplify: float = 1.0,
                       color: str | None = None, width_scale: float = 1.0) -> list[dict]:
    """Ink drawing (dark lines, or opaque lines on transparency) -> list of open svgpath strokes with a width
    estimated from the line thickness. Lines stay lines (closed outlines are not filled)."""
    import cv2

    rgba = (load_rgba(path) * 255).astype(np.uint8)
    h, w = rgba.shape[:2]
    if (rgba[..., 3] < 250).mean() > 0.2:   # transparent background: opaque pixels are ink
        mask = rgba[..., 3] > 20
    else:
        mask = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY) < 110
    mask = cv2.dilate(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), np.ones((2, 2), np.uint8)).astype(bool)
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    sk = _thin(mask)
    # remove staircase pixels (a pixel whose two 4-neighbours on an L-corner are both set) so the skeleton is
    # 8-connected without spurious junctions
    P = np.pad(sk, 1)
    c = P[1:-1, 1:-1]
    n, e, so, wv = P[:-2, 1:-1], P[1:-1, 2:], P[2:, 1:-1], P[1:-1, :-2]
    ne, se, sw_, nw = P[:-2, 2:], P[2:, 2:], P[2:, :-2], P[:-2, :-2]
    stair = c & (((n & e) & ~ne) | ((e & so) & ~se) | ((so & wv) & ~sw_) | ((wv & n) & ~nw))
    sk = sk & ~stair
    sx, sy, ox, oy = box[2] / w, box[3] / h, box[0], box[1]
    ys, xs = np.nonzero(sk)
    pts = set(zip(ys.tolist(), xs.tolist()))
    N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    deg = {p: sum((p[0] + dy, p[1] + dx) in pts for dy, dx in N8) for p in pts}
    seen_edges = set()
    chains = []

    def walk(a, b):
        chain = [a, b]
        seen_edges.add((a, b)); seen_edges.add((b, a))
        prev, cur = a, b
        while deg.get(cur, 0) == 2:
            nxt = [(cur[0] + dy, cur[1] + dx) for dy, dx in N8 if (cur[0] + dy, cur[1] + dx) in pts
                   and (cur[0] + dy, cur[1] + dx) != prev and ((cur, (cur[0] + dy, cur[1] + dx)) not in seen_edges)]
            if not nxt:
                break
            n = nxt[0]
            seen_edges.add((cur, n)); seen_edges.add((n, cur))
            chain.append(n); prev, cur = cur, n
        return chain

    for p in [q for q in pts if deg[q] != 2] + list(pts):
        for dy, dx in N8:
            q = (p[0] + dy, p[1] + dx)
            if q in pts and (p, q) not in seen_edges:
                chains.append(walk(p, q))
    # merge chains meeting at a junction pixel two at a time (continue the straightest pair)
    chains = [c for c in chains if len(c) >= 2]
    for _ in range(3):
        ends = {}
        for i, ch in enumerate(chains):
            ends.setdefault(ch[0], []).append((i, 0)); ends.setdefault(ch[-1], []).append((i, 1))
        used, new = set(), []
        for i, ch in enumerate(chains):
            if i in used:
                continue
            used.add(i)
            for _k in range(6):
                p = ch[-1]
                cand = [(j, sd) for (j, sd) in ends.get(p, []) if j not in used]
                if not cand:
                    break
                d0 = np.subtract(ch[-1], ch[max(0, len(ch) - 6)])
                def score(js):
                    j, sd = js; o = chains[j] if sd == 0 else chains[j][::-1]
                    d1 = np.subtract(o[min(len(o) - 1, 5)], o[0])
                    return -float(np.dot(d0, d1) / ((np.linalg.norm(d0) * np.linalg.norm(d1)) + 1e-6))
                j, sd = sorted(cand, key=score)[0]
                o = chains[j] if sd == 0 else chains[j][::-1]
                used.add(j); ch = ch + o[1:]
            new.append(ch)
        chains = new
    out = []
    col = color
    for ch in chains:
        if len(ch) * max(sx, sy) < min_len:
            continue
        arr = np.array([[x, y] for y, x in ch], np.float32).reshape(-1, 1, 2)
        arr = cv2.approxPolyDP(arr, simplify, False).reshape(-1, 2)
        if len(arr) < 2:
            continue
        wpx = float(np.median([dist[y, x] for y, x in ch])) * 2 * (sx + sy) / 2 * width_scale
        if col is None:
            yy, xx = ch[len(ch) // 2]
            r, g, b = rgba[yy, xx, :3]
            c = "#%02x%02x%02x" % (r, g, b)
        else:
            c = col
        arr = arr.astype(np.float32)
        ext = max(1.5, wpx / max(sx, sy) * 0.9)   # overlap neighbours so end tapers do not open gaps
        for i0, i1 in ((0, 1), (-1, -2)):
            v = arr[i0] - arr[i1]; n = float(np.linalg.norm(v))
            if n > 1e-3:
                arr[i0] = arr[i0] + v / n * ext
        d = "M " + " L ".join(f"{p[0] * sx + ox:.1f} {p[1] * sy + oy:.1f}" for p in arr)
        out.append({"type": "svgpath", "d": d, "stroke": c, "stroke_width": round(max(1.0, wpx), 2)})
    return out
