"""Assign detected cards to two players using bbox centers and a draggable split line."""
import numpy as np

AXIS_TOP_BOTTOM = 'top_bottom'
AXIS_LEFT_RIGHT = 'left_right'


def normalize_axis(axis):
    if axis in (AXIS_TOP_BOTTOM, 'horizontal', 'tb'):
        return AXIS_TOP_BOTTOM
    if axis in (AXIS_LEFT_RIGHT, 'vertical', 'lr'):
        return AXIS_LEFT_RIGHT
    raise ValueError(f'unsupported split axis: {axis!r}')


def clamp_split_ratio(ratio):
    return float(min(max(ratio, 0.05), 0.95))


def box_center(box_pts):
    pts = np.asarray(box_pts, dtype=np.float64)
    return float(pts[:, 0].mean()), float(pts[:, 1].mean())


def assign_player(box_pts, frame_width, frame_height, axis=AXIS_TOP_BOTTOM, split_ratio=0.5):
    """Return ``'a'`` (top/left) or ``'b'`` (bottom/right) from frame-space center."""
    cx, cy = box_center(box_pts)
    ratio = clamp_split_ratio(split_ratio)
    axis = normalize_axis(axis)
    if axis == AXIS_TOP_BOTTOM:
        split_y = ratio * frame_height
        return 'a' if cy < split_y else 'b'
    split_x = ratio * frame_width
    return 'a' if cx < split_x else 'b'


def partition_indices(boxes, frame_shape, axis=AXIS_TOP_BOTTOM, split_ratio=0.5):
    """Partition box indices into player A and player B lists."""
    height, width = frame_shape[:2]
    player_a, player_b = [], []
    for idx, pts in enumerate(boxes):
        side = assign_player(pts, width, height, axis, split_ratio)
        if side == 'a':
            player_a.append(idx)
        else:
            player_b.append(idx)
    return player_a, player_b


def frame_display_geometry(frame_width, frame_height, canvas_width, canvas_height):
    """Letterboxed display mapping: frame pixels -> canvas pixels."""
    scale = min(canvas_width / max(frame_width, 1), canvas_height / max(frame_height, 1))
    disp_w = max(1, int(frame_width * scale))
    disp_h = max(1, int(frame_height * scale))
    offset_x = (canvas_width - disp_w) // 2
    offset_y = (canvas_height - disp_h) // 2
    return scale, offset_x, offset_y, disp_w, disp_h


def frame_point_to_canvas(x, y, scale, offset_x, offset_y):
    return offset_x + x * scale, offset_y + y * scale


def canvas_point_to_frame(x, y, scale, offset_x, offset_y):
    return (x - offset_x) / scale, (y - offset_y) / scale


def split_line_canvas_segment(
    frame_width,
    frame_height,
    canvas_width,
    canvas_height,
    axis=AXIS_TOP_BOTTOM,
    split_ratio=0.5,
):
    scale, ox, oy, dw, dh = frame_display_geometry(
        frame_width, frame_height, canvas_width, canvas_height,
    )
    ratio = clamp_split_ratio(split_ratio)
    axis = normalize_axis(axis)
    if axis == AXIS_TOP_BOTTOM:
        y = ratio * frame_height
        x0, y0 = frame_point_to_canvas(0, y, scale, ox, oy)
        x1, y1 = frame_point_to_canvas(frame_width, y, scale, ox, oy)
    else:
        x = ratio * frame_width
        x0, y0 = frame_point_to_canvas(x, 0, scale, ox, oy)
        x1, y1 = frame_point_to_canvas(x, frame_height, scale, ox, oy)
    return (x0, y0, x1, y1), (scale, ox, oy)


def split_ratio_from_canvas_drag(
    canvas_x,
    canvas_y,
    frame_width,
    frame_height,
    scale,
    offset_x,
    offset_y,
    axis=AXIS_TOP_BOTTOM,
):
    """Map a canvas drag position to a normalized split ratio along the active axis."""
    fx, fy = canvas_point_to_frame(canvas_x, canvas_y, scale, offset_x, offset_y)
    axis = normalize_axis(axis)
    if axis == AXIS_TOP_BOTTOM:
        return clamp_split_ratio(fy / max(frame_height, 1))
    return clamp_split_ratio(fx / max(frame_width, 1))


def near_split_line(
    canvas_x,
    canvas_y,
    frame_width,
    frame_height,
    canvas_width,
    canvas_height,
    axis=AXIS_TOP_BOTTOM,
    split_ratio=0.5,
    threshold_px=10,
):
    segment, _ = split_line_canvas_segment(
        frame_width,
        frame_height,
        canvas_width,
        canvas_height,
        axis,
        split_ratio,
    )
    x0, y0, x1, y1 = segment
    axis = normalize_axis(axis)
    if axis == AXIS_TOP_BOTTOM:
        return abs(canvas_y - y0) <= threshold_px and min(x0, x1) <= canvas_x <= max(x0, x1)
    return abs(canvas_x - x0) <= threshold_px and min(y0, y1) <= canvas_y <= max(y0, y1)