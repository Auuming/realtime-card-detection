"""Unit tests for two-player split assignment and display geometry."""
import unittest
import numpy as np
from two_player import (
    AXIS_LEFT_RIGHT,
    AXIS_TOP_BOTTOM,
    assign_player,
    canvas_point_to_frame,
    near_split_line,
    partition_indices,
    split_line_canvas_segment,
    split_ratio_from_canvas_drag,
)


def _box(cx, cy, w=40, h=60):
    half_w, half_h = w / 2, h / 2
    return np.float32([
        [cx - half_w, cy - half_h],
        [cx + half_w, cy - half_h],
        [cx + half_w, cy + half_h],
        [cx - half_w, cy + half_h],
    ])


class TwoPlayerSplitTests(unittest.TestCase):
    def test_top_bottom_assigns_by_vertical_center(self):
        top = _box(100, 40)
        bottom = _box(100, 160)
        self.assertEqual(assign_player(top, 200, 200, AXIS_TOP_BOTTOM, 0.5), 'a')
        self.assertEqual(assign_player(bottom, 200, 200, AXIS_TOP_BOTTOM, 0.5), 'b')
        player_a, player_b = partition_indices([top, bottom], (200, 200), AXIS_TOP_BOTTOM, 0.5)
        self.assertEqual(player_a, [0])
        self.assertEqual(player_b, [1])

    def test_left_right_assigns_by_horizontal_center(self):
        left = _box(40, 100)
        right = _box(160, 100)
        self.assertEqual(assign_player(left, 200, 200, AXIS_LEFT_RIGHT, 0.5), 'a')
        self.assertEqual(assign_player(right, 200, 200, AXIS_LEFT_RIGHT, 0.5), 'b')
        player_a, player_b = partition_indices([left, right], (200, 200), AXIS_LEFT_RIGHT, 0.5)
        self.assertEqual(player_a, [0])
        self.assertEqual(player_b, [1])

    def test_moving_split_reclassifies_immediately(self):
        box = _box(100, 95)
        self.assertEqual(assign_player(box, 200, 200, AXIS_TOP_BOTTOM, 0.4), 'b')
        self.assertEqual(assign_player(box, 200, 200, AXIS_TOP_BOTTOM, 0.55), 'a')

    def test_letterboxed_canvas_mapping_and_hit_test(self):
        frame_w, frame_h = 400, 300
        canvas_w, canvas_h = 200, 200
        segment, (scale, ox, oy) = split_line_canvas_segment(
            frame_w, frame_h, canvas_w, canvas_h, AXIS_TOP_BOTTOM, 0.5,
        )
        self.assertEqual(len(segment), 4)
        mid_x = (segment[0] + segment[2]) / 2
        line_y = segment[1]
        self.assertTrue(near_split_line(mid_x, line_y, frame_w, frame_h, canvas_w, canvas_h, AXIS_TOP_BOTTOM, 0.5))
        self.assertFalse(near_split_line(mid_x, line_y + 30, frame_w, frame_h, canvas_w, canvas_h, AXIS_TOP_BOTTOM, 0.5))
        fx, fy = canvas_point_to_frame(mid_x, line_y, scale, ox, oy)
        self.assertAlmostEqual(fy, frame_h * 0.5, delta=2)
        ratio = split_ratio_from_canvas_drag(
            mid_x, line_y + 20, frame_w, frame_h, scale, ox, oy, AXIS_TOP_BOTTOM,
        )
        self.assertGreater(ratio, 0.5)


if __name__ == '__main__':
    unittest.main()