"""Artist tools: draw with eyes, layer composite with blend modes + clipping masks, references, tracing.

Added by the jaivial fork. They sit on top of the existing scene/state machinery in server.py:
  set_reference        tracing reference / sketch shown in views, never rendered into the scene
  set_blend            per-layer blend (normal|multiply|add|screen|overlay) and clip_to (clipping mask)
  composite_view       render each layer alone through tcomposer and composite them with the blend modes and
                       clipping masks; modes full | onion | split | diff (heat-map + worst cells) | zoom box
  draw_and_look        draw(...) then immediately return the composite zoomed on the shapes just drawn
  edit_shapes          relative edits on the stored shapes of a drawing (move/scale/rotate/bend/recolour) by index
  list_shapes          stored shapes of a drawing with index, colours and bounding boxes
  trace_to_layer       vectorise an image into editable shapes on a vector layer (OpenCV)
  export_composite     final PNG of the composite (what blend modes OpenToonz columns cannot express)
"""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from mcp.server.fastmcp import Image as McpImage

from . import drawkit as dk
from . import server as S


def _draw(*a):
    """draw() without its scene lock: we already hold it."""
    return S.draw.__wrapped__(*a)


def _ctx(scene: str, tool: str, mutate: bool = False):
    return S.Ctx(scene, tool, {}, mutate=mutate)


def _layer_order(c) -> list[str]:
    """Layer names bottom→top following the xsheet columns."""
    names = []
    for ci in range(len(c.doc.columns())):
        for n in c.st["layers"]:
            if c.col_index(n) == ci:
                names.append(n)
    return names


def _render_layers(scene: str, frame: int) -> tuple[list[dict], tuple[int, int], tuple]:
    c, _ = S._prepare(scene)
    W, H = c.doc.camera_res()
    bg = S._bg(c)
    order = _layer_order(c)
    meta = c.st.get("artist", {}).get("layers", {})
    tmpd = S.TMP / f"layers_{c.name}_{uuid.uuid4().hex[:8]}"
    tmpd.mkdir(parents=True, exist_ok=True)
    out = []
    try:
        for name in order:
            ci = c.col_index(name)
            m = meta.get(name, {})
            if not m.get("visible", True):
                continue
            doc = S.SceneDoc.load(c.sf)
            visible_any = False
            for k in range(len(doc.columns())):
                on = k == ci
                doc.set_column_visible(k, on)
                visible_any |= on
            doc.set_bg((bg[0], bg[1], bg[2], 0))
            sf = c.sf.with_name(f".__layer_{c.name}_{uuid.uuid4().hex[:6]}.tnz")
            try:
                doc.save(sf)
                pat = tmpd / f"{name}..png"
                S._tcomposer(sf, pat, (frame, frame))
                f = next(tmpd.glob(f"{name}.*.png"))
            finally:
                sf.unlink(missing_ok=True)
            rgba = dk.load_rgba(f)
            if rgba.shape[:2] != (H, W):
                rgba = dk.fit(rgba, W, H)
            out.append({"name": name, "rgba": rgba, "blend": m.get("blend", "normal"),
                        "opacity": 1.0, "clip": m.get("clip")})
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)
    return out, (W, H), tuple(v / 255 for v in bg)


def _composite(scene: str, frame: int):
    layers, (W, H), bg = _render_layers(scene, frame)
    return dk.composite(layers, W, H, bg=bg)


def _image(a, max_side=960) -> McpImage:
    if max(a.shape[:2]) > max_side:
        k = max_side / max(a.shape[:2])
        a = dk.fit(a, int(a.shape[1] * k), int(a.shape[0] * k))
    return McpImage(data=dk.to_png(a), format="png")


def _ref(scene: str) -> dict | None:
    return S._load_state(scene).get("artist", {}).get("reference")


def _anchor_shapes(scene: str, shapes: list[dict]) -> list[dict]:
    """Shapes with "anchor": "B3" | "B3:C4" are authored in 0..1 units inside that grid cell/range."""
    c = _ctx(scene, "anchor")
    W, H = c.doc.camera_res()
    out = []
    for s in shapes:
        s = dict(s)
        a = s.pop("anchor", None)
        if a:
            x0, y0, x1, y1 = dk.anchor_cell(a, W, H)
            sw, sh = x1 - x0, y1 - y0
            f = lambda x, y: (x0 + x * sw, y0 + y * sh)
            t = s.get("type")
            if t == "svgpath":
                s["d"] = dk.map_path(s["d"], f)
            elif t in ("ellipse", "circle", "rect", "text"):
                s["x"], s["y"] = f(s["x"], s["y"])
                for k, m in (("rx", sw), ("ry", sh), ("w", sw), ("h", sh), ("r", (sw + sh) / 2)):
                    if k in s:
                        s[k] = s[k] * m
            if "points" in s:
                s["points"] = [[*f(p[0], p[1]), *p[2:]] for p in s["points"]]
        out.append(s)
    return out


def _id_items(scene: str, frame: int) -> list[tuple[str, tuple]]:
    st = S._load_state(scene)
    items = []
    for name, L in st["layers"].items():
        for i, sh in enumerate(L.get("drawings", {}).get(str(frame)) or []):
            try:
                items.append((f"{name}#{i}", _bbox(sh)))
            except Exception:
                pass
    return items


def _look(scene: str, frame: int, mode: str, box=None, note: str = "", grid: bool = False, ids: bool = False) -> list:
    img = _composite(scene, frame)
    ref = _ref(scene)
    info = {"note": note} if note else {}
    if mode == "diff":
        if not ref:
            raise ValueError("diff needs a reference: call set_reference")
        img, rep = dk.diff_report(img, ref["path"])
        info.update(rep)
    elif mode == "onion" and ref:
        img = dk.overlay_reference(img, ref["path"], ref.get("opacity", 0.4))
    elif mode == "split" and ref:
        img = dk.overlay_reference(img, ref["path"], mode="split")
    if ids:
        img = dk.overlay_ids(img, _id_items(scene, frame))
    if grid:
        img = dk.overlay_grid(img)
    if box:
        if isinstance(box, str):
            box = dk.anchor_cell(box, img.shape[1], img.shape[0])
        img, used = dk.crop_zoom(img, box)
        info["crop"] = used
    return [json.dumps(info), _image(img)]


def _set_meta(scene: str, key: str, value) -> None:
    st = S._load_state(scene)
    st.setdefault("artist", {"layers": {}})
    st["artist"].setdefault("layers", {})
    if key == "reference":
        st["artist"]["reference"] = value
    else:
        st["artist"]["layers"][key] = value
    S._save_state(st)


@S.tool
def set_reference(scene: str, path: str, opacity: float = 0.4) -> McpImage:
    """Tracing reference / sketch for this scene. Only shown in composite_view onion/split and used by the
    diff; it is never added to the xsheet or the render."""
    p = str(Path(path).expanduser())
    dk.load_rgba(p)
    _set_meta(S._safe(scene), "reference", {"path": p, "opacity": opacity})
    return _image(dk.load_rgba(p), 600)


@S.tool
def set_blend(scene: str, layer: str, blend: str = "normal", clip_to: str | None = None,
              visible: bool = True) -> dict:
    """Composite settings of a layer: blend normal|multiply|add|screen|overlay and clip_to=<layer below> (a
    clipping mask: the layer only shows where that layer has paint). Applied by composite_view and
    export_composite. Typical cel setup: base colours (normal), shadows (multiply, clip_to base), lights
    (add/screen, clip_to base), ink (normal) on top."""
    if blend not in dk.BLENDS:
        raise ValueError(f"blend must be one of {dk.BLENDS}")
    st = S._load_state(scene)
    name = S._safe(layer)
    if name not in st["layers"]:
        raise ValueError(f"no layer '{layer}'")
    if clip_to and S._safe(clip_to) not in st["layers"]:
        raise ValueError(f"clip_to: no layer '{clip_to}'")
    _set_meta(S._safe(scene), name,
              {"blend": blend, "clip": S._safe(clip_to) if clip_to else None, "visible": visible})
    return {"layer": name, "blend": blend, "clip_to": clip_to, "visible": visible}


@S.tool
def composite_view(scene: str, frame: int = 1, mode: str = "full", box: list[float] | str | None = None,
                   grid: bool = False, ids: bool = False) -> list:
    """See the frame as the layer composite (blend modes + clipping masks). mode: full | onion (reference over)
    | split (left drawing, right reference) | diff (heat-map vs reference, similarity, 5 worst cells to fix).
    box=[x0,y0,x1,y1] or an anchor cell/range ("B2:C4") crops and zooms. grid=true overlays the 6x8 anchor grid
    (A1..H6); ids=true tags every stored shape as layer#index with its box (review image and program together)."""
    return _look(scene, frame, mode, box, grid=grid, ids=ids)


@S.tool
def draw_and_look(scene: str, layer: str, frame: int, shapes: list[dict], force: bool = False,
                  view: str = "zoom") -> list:
    """draw() + an immediate look: returns the composite zoomed on the shapes just drawn (onion with the
    reference if one is set). view: zoom | full | diff | none. Shapes may carry "anchor": "B3" | "B3:C4" to be
    authored in 0..1 units inside that grid cell/range."""
    shapes = _anchor_shapes(scene, shapes)
    _draw(scene, layer, frame, shapes, force)
    if view == "none":
        return ["drawn"]
    box = None
    if view == "zoom":
        try:
            box = dk.union_bbox(_bbox(s) for s in shapes)
        except Exception:
            box = None
    mode = "onion" if view == "zoom" and _ref(scene) else ("full" if view == "zoom" else view)
    return _look(scene, frame, mode, box, note=f"drew {len(shapes)} shapes on {layer}")


def _bbox(s: dict):
    t = s.get("type")
    if t == "svgpath" or ("d" in s and t is None):
        return dk.shape_bbox({"d": s["d"]})
    if t in ("ellipse",):
        return dk.shape_bbox({"type": "ellipse", **s})
    if t == "circle":
        return s["x"] - s["r"], s["y"] - s["r"], s["x"] + s["r"], s["y"] + s["r"]
    if t == "rect":
        return s["x"], s["y"], s["x"] + s["w"], s["y"] + s["h"]
    pts = s.get("points") or []
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _edit_any(s: dict, **kw) -> dict:
    t = s.get("type")
    if t in ("svgpath", "ellipse"):
        return dk.edit_shape(s, **kw)
    if t == "circle":
        e = dk.edit_shape({"type": "ellipse", "x": s["x"], "y": s["y"], "rx": s["r"], "ry": s["r"]}, **kw)
        return dict(s, x=e["x"], y=e["y"], r=(e["rx"] + e["ry"]) / 2, **(kw.get("set_props") or {}))
    if "points" in s:
        d = "M " + " L ".join(f"{p[0]} {p[1]}" for p in s["points"])
        e = dk.edit_shape({"type": "svgpath", "d": d}, **kw)
        nums = dk.path_points(e["d"])
        pts = [[nums[i], nums[i + 1], *s["points"][i // 2][2:]] for i in range(0, len(nums), 2)]
        return dict(s, points=pts, **(kw.get("set_props") or {}))
    if t == "rect":
        e = dk.edit_shape({"type": "ellipse", "x": s["x"], "y": s["y"], "rx": s["w"], "ry": s["h"]}, **kw)
        return dict(s, x=e["x"], y=e["y"], w=e["rx"], h=e["ry"], **(kw.get("set_props") or {}))
    raise ValueError(f"cannot edit shape type {t}")


@S.tool
def list_shapes(scene: str, layer: str, frame: int = 1) -> list[dict]:
    """The stored shapes of drawing #frame on a layer: index, type, colours and bounding box (for edit_shapes)."""
    st = S._load_state(scene)
    L = st["layers"][S._safe(layer)]
    shapes = L["drawings"].get(str(frame)) or []
    out = []
    for i, s in enumerate(shapes):
        try:
            bb = [round(v) for v in _bbox(s)]
        except Exception:
            bb = None
        out.append({"index": i, "type": s.get("type"), "fill": s.get("fill"), "stroke": s.get("stroke"), "bbox": bb})
    return out


@S.tool
def edit_shapes(scene: str, layer: str, frame: int, indices: list[int], move: list[float] | None = None,
                scale: float | list[float] = 1.0, rotate: float = 0.0, pivot: list[float] | None = None,
                bend: dict | None = None, set: dict | None = None, view: str = "zoom") -> list:
    """Relative edit of stored shapes (by index from list_shapes) without redrawing the rest: move [dx,dy],
    scale k or [sx,sy], rotate deg, bend {"at":[x,y],"by":[dx,dy],"radius":r} pulls part of an outline,
    set {fill, stroke, stroke_width, ...}. Rewrites the drawing and returns a zoom on the edited area."""
    st = S._load_state(scene)
    L = st["layers"][S._safe(layer)]
    shapes = [dict(s) for s in (L["drawings"].get(str(frame)) or [])]
    boxes = []
    sxy = scale if isinstance(scale, list) else None
    for i in indices:
        boxes.append(_bbox(shapes[i]))
        shapes[i] = _edit_any(shapes[i], move=move or (0, 0), scale=1.0 if sxy else scale, scale_xy=sxy,
                              rotate=rotate, pivot=pivot, bend=bend, set_props=set)
        boxes.append(_bbox(shapes[i]))
    _draw(scene, layer, frame, shapes, True)
    if view == "none":
        return ["edited"]
    return _look(scene, frame, "onion" if _ref(scene) else "full",
                 dk.union_bbox(boxes) if view == "zoom" else None, note=f"edited {indices}")


@S.tool
def trace_to_layer(scene: str, layer: str, image: str, frame: int = 1, box: list[float] | None = None,
                   colors: int = 8, ink: bool = True, ink_layer: str | None = None, min_area: float = 60.0,
                   simplify: float = 1.5, ink_width: float = 3.0, mode: str = "fills") -> list:
    """Vectorise a sketch / image into editable vector shapes: k-means colour regions → filled svgpath shapes
    on `layer`, dark edges → ink strokes on `ink_layer` (default: same layer, on top). Layers must exist
    (add_layer mode=vector). box=[x,y,w,h] on the canvas (default whole camera). Returns a split view.
    mode="centerline": the image is an ink drawing (dark lines, or opaque lines on transparency); every line
    becomes one open vector stroke with its measured width (closed outlines stay lines, never filled)."""
    st = S._load_state(scene)
    c = _ctx(scene, "trace_to_layer")
    W, H = c.doc.camera_res()
    if mode == "centerline":
        strokes = dk.centerline_strokes(str(Path(image).expanduser()), box or [0, 0, W, H], simplify=simplify)
        strokes = [dict(s, human=False, shadow=False) for s in strokes]
        _draw(scene, layer, frame, strokes, True)
        return _look(scene, frame, "full", note=f"{len(strokes)} centerline strokes")
    t = dk.trace_image(str(Path(image).expanduser()), box or [0, 0, W, H], colors=colors, min_area=min_area,
                       simplify=simplify, ink=ink, ink_width=ink_width)
    fills = [dict(s, stroke=None, stroke_width=0, human=False) for s in t["fills"]]
    lines = [dict(s, human=True) for s in t["ink"]]
    if ink_layer:
        _draw(scene, layer, frame, fills, True)
        _draw(scene, ink_layer, frame, lines, True)
    else:
        _draw(scene, layer, frame, fills + lines, True)
    del st
    return _look(scene, frame, "split" if _ref(scene) else "full",
                 note=f"{len(fills)} fills, {len(lines)} ink lines; palette {t['palette']}")


@S.tool
def export_composite(scene: str, path: str, frame: int = 1) -> dict:
    """Write the final composite of a frame (blend modes + clipping masks, reference excluded) as PNG."""
    p = Path(path).expanduser()
    dk.save(p, _composite(scene, frame))
    return {"png": str(p)}
