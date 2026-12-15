"""Helpers for opening still images in the desktop scanner."""
import unittest

from camera_sources import is_still_image_path


class StillImagePathTests(unittest.TestCase):
    def test_common_image_suffixes(self):
        for path in ('card.JPG', '/tmp/a.png', 'x.webp', 'y.tiff'):
            self.assertTrue(is_still_image_path(path), path)

    def test_video_and_other_paths_are_not_still_images(self):
        for path in ('duel.mp4', 'clip.mov', 'notes.txt', 'noext'):
            self.assertFalse(is_still_image_path(path), path)


if __name__ == '__main__':
    unittest.main()
