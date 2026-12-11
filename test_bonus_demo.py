"""Focused tests for TableLens bonus demo UI helpers."""

import unittest
from unittest.mock import Mock, patch

from app import App, clamp_video_frame, seek_frame_by_seconds
from camera_sources import parse_source_input, probe_opencv_camera_indices
from ygo_catalog import format_ban_status_label


class BanCopyLabelTests(unittest.TestCase):
    def test_formats_copy_limits(self):
        self.assertEqual(format_ban_status_label("Forbidden"), "Forbidden (0 copies)")
        self.assertEqual(format_ban_status_label("Limited"), "Limited (1 copy)")
        self.assertEqual(format_ban_status_label("Semi-Limited"), "Semi-Limited (2 copies)")
        self.assertEqual(format_ban_status_label("Unlimited"), "Unlimited (3 copies)")

    def test_unknown_status_unchanged(self):
        self.assertEqual(format_ban_status_label("Pending"), "Pending")


class SourceInputTests(unittest.TestCase):
    def test_parse_dropdown_label(self):
        self.assertEqual(parse_source_input("1 — Continuity Camera"), 1)
        self.assertEqual(parse_source_input("0"), 0)

    def test_parse_stream_url(self):
        self.assertEqual(parse_source_input("rtsp://192.168.0.5/stream"), "rtsp://192.168.0.5/stream")

    def test_empty_defaults_to_zero(self):
        self.assertEqual(parse_source_input(""), 0)


class CameraOptionTests(unittest.TestCase):
    def test_probe_returns_only_open_indices_and_releases_every_handle(self):
        opened, missing = Mock(), Mock()
        opened.isOpened.return_value = True
        missing.isOpened.return_value = False
        with patch('camera_sources.cv2.VideoCapture', side_effect=[opened, missing]):
            self.assertEqual(probe_opencv_camera_indices(2), [0])
        opened.release.assert_called_once_with()
        missing.release.assert_called_once_with()


class SeekHelperTests(unittest.TestCase):
    def test_clamp_endpoints(self):
        self.assertEqual(clamp_video_frame(-10, 100), 0)
        self.assertEqual(clamp_video_frame(150, 100), 99)
        self.assertEqual(clamp_video_frame(50.4, 100), 50)

    def test_five_second_steps_match_timeline(self):
        # 30 fps × 223 s ≈ 03:43 on frame index 6689 within a 7200-frame clip
        fps = 30.0
        total = 7200
        at_343 = 223 * fps
        back = seek_frame_by_seconds(at_343, -5, fps, total)
        forward = seek_frame_by_seconds(back, 5, fps, total)
        self.assertEqual(back, 218 * fps)
        self.assertEqual(forward, at_343)

    def test_format_time(self):
        self.assertEqual(App.format_time(223), "03:43")
        self.assertEqual(App.format_time(218), "03:38")


if __name__ == "__main__":
    unittest.main()