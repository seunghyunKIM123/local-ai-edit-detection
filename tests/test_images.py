"""Image preprocessing checks for the full experiment environment."""
import hashlib
from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("jpeglib") and find_spec("scipy"), "Install requirements-gpu.txt")
class ImageTests(unittest.TestCase):
    def test_jpeg_pixels(self):
        from local_edits.images import jpeg_control

        # RGB digest from the original IJG 9e encode/decode at quality 75.
        pixels = (np.arange(31 * 41 * 3) * 13 % 251).astype(np.uint8).reshape(31, 41, 3)
        output = jpeg_control(pixels, 75)
        self.assertEqual(hashlib.sha256(output.tobytes()).hexdigest(),
                         "ae29648e219317346ce1d549684cbbf26be740d13fd4afbeab4d3ec9e4d7fd53")

    def test_control_masks(self):
        from local_edits.images import controls

        ref = np.random.default_rng(42).integers(0, 256, size=(33, 57, 3), dtype=np.uint8)
        mask = np.zeros(ref.shape[:2], dtype=bool)
        mask[8:24, 6:40] = True
        edits = dict(controls(ref, mask, "image"))
        self.assertEqual(len(edits), 11)
        for name, image in controls(ref, mask, "image"):
            np.testing.assert_array_equal(image[~mask], ref[~mask])
            np.testing.assert_array_equal(image, edits[name])


if __name__ == "__main__":
    unittest.main()
