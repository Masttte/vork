"""Pixel comparisons and PNG fixtures for CLI picture tests."""
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from render_png import decode_png_rgba, write_png

class RgbaImage:
    """In-memory 8-bit RGBA image backed by tightly packed row-major bytes."""

    __slots__ = ("width", "height", "rgba")

    def __init__(self, width: int, height: int, rgba: bytes):
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid image dimensions {width}x{height}")
        if len(rgba) != width * height * 4:
            raise ValueError(f"expected {width * height * 4} RGBA bytes, got {len(rgba)}")
        self.width = width
        self.height = height
        self.rgba = bytes(rgba)

    def pixel(self, x: int, y: int) -> tuple[int, int, int, int]:
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise IndexError(f"pixel ({x}, {y}) outside {self.width}x{self.height}")
        offset = (y * self.width + x) * 4
        data = self.rgba
        return (data[offset], data[offset + 1], data[offset + 2], data[offset + 3])

    def channel(self, index: int) -> bytes:
        if not 0 <= index < 4:
            raise IndexError(f"channel index {index} outside 0..3")
        return self.rgba[index::4]

    def rgb_channels(self) -> tuple[bytes, bytes, bytes]:
        data = self.rgba
        return (data[0::4], data[1::4], data[2::4])

    def channel_extrema(self, index: int) -> tuple[int, int]:
        values = self.channel(index)
        return (min(values), max(values))

    def crop_channel(self, index: int, box: tuple[int, int, int, int]) -> bytes:
        x0, y0, x1, y1 = box
        if not (0 <= x0 <= x1 <= self.width and 0 <= y0 <= y1 <= self.height):
            raise ValueError(f"crop box {box} outside {self.width}x{self.height}")
        values = self.channel(index)
        width = self.width
        return b"".join(values[y * width + x0 : y * width + x1] for y in range(y0, y1))


def decode_png(data: bytes) -> RgbaImage:
    return RgbaImage(*decode_png_rgba(data))


def read_png(path: str | Path) -> RgbaImage:
    return decode_png(Path(path).read_bytes())


def write_rgb_png(path: str | Path, width: int, height: int, pixels) -> None:
    """Write an 8-bit RGB PNG from either flat RGB bytes or an iterable of (r, g, b) tuples."""
    if isinstance(pixels, (bytes, bytearray)):
        rgb = bytes(pixels)
    else:
        buf = bytearray()
        for r, g, b in pixels:
            buf.extend((r, g, b))
        rgb = bytes(buf)
    write_png(path, width, height, rgb)


def rgb_channel_rms(first: RgbaImage, second: RgbaImage) -> tuple[float, float, float]:
    """Return per-channel (R, G, B) RMS of absolute differences, matching PIL ImageStat.Stat(difference).rms."""
    if (first.width, first.height) != (second.width, second.height):
        raise ValueError(f"image size mismatch: {first.width}x{first.height} vs {second.width}x{second.height}")
    count = first.width * first.height
    return tuple(
        math.sqrt(sum((a - b) * (a - b) for a, b in zip(ca, cb)) / count)
        for ca, cb in zip(first.rgb_channels(), second.rgb_channels())
    )


def rgba_max_abs_diff(first: RgbaImage, second: RgbaImage) -> int:
    """Return maximum absolute per-channel difference across RGBA pixels."""
    if (first.width, first.height) != (second.width, second.height):
        raise ValueError(f"image size mismatch: {first.width}x{first.height} vs {second.width}x{second.height}")
    return max(abs(a - b) for a, b in zip(first.rgba, second.rgba))


def count_channel_margin(first: bytes, second: bytes, threshold: int) -> int:
    """Count pixels where first - second >= threshold."""
    if len(first) != len(second):
        raise ValueError(f"channel length mismatch: {len(first)} vs {len(second)}")
    return sum(1 for a, b in zip(first, second) if a - b >= threshold)


def count_dominant_channel(image: RgbaImage, index: int, threshold: int) -> int:
    """Count pixels where RGB channel `index` exceeds both other RGB channels by at least `threshold`."""
    channels = image.rgb_channels()
    target = channels[index]
    other_a = channels[(index + 1) % 3]
    other_b = channels[(index + 2) % 3]
    return sum(1 for t, a, b in zip(target, other_a, other_b) if t - (a if a >= b else b) >= threshold)


if __name__ == "__main__":
    import importlib
    import struct
    import zlib
    import tempfile
    import unittest

    PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
    _COLOR_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


    def _paeth(a: int, b: int, c: int) -> int:
        p = a + b - c
        pa = abs(p - a)
        pb = abs(p - b)
        pc = abs(p - c)
        if pa <= pb and pa <= pc:
            return a
        if pb <= pc:
            return b
        return c


    def _png_chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)


    def encode_png(width: int, height: int, channels: bytes, *, color_type: int, filter_type: int = 0) -> bytes:
        """Encode 8-bit tightly packed scanlines as PNG with the requested filter type (0..4)."""
        if color_type not in (0, 2, 4, 6):
            raise ValueError(f"unsupported color type {color_type}")
        bpp = _COLOR_CHANNELS[color_type]
        row_bytes = width * bpp
        if len(channels) != height * row_bytes:
            raise ValueError(f"expected {height * row_bytes} pixel bytes, got {len(channels)}")
        filtered = bytearray()
        prev = bytes(row_bytes)
        for y in range(height):
            row = channels[y * row_bytes : (y + 1) * row_bytes]
            filtered.append(filter_type)
            if filter_type == 0:
                filtered.extend(row)
            elif filter_type == 1:
                for i in range(row_bytes):
                    left = row[i - bpp] if i >= bpp else 0
                    filtered.append((row[i] - left) & 0xFF)
            elif filter_type == 2:
                for i in range(row_bytes):
                    filtered.append((row[i] - prev[i]) & 0xFF)
            elif filter_type == 3:
                for i in range(row_bytes):
                    left = row[i - bpp] if i >= bpp else 0
                    filtered.append((row[i] - ((left + prev[i]) >> 1)) & 0xFF)
            elif filter_type == 4:
                for i in range(row_bytes):
                    left = row[i - bpp] if i >= bpp else 0
                    up = prev[i]
                    up_left = prev[i - bpp] if i >= bpp else 0
                    filtered.append((row[i] - _paeth(left, up, up_left)) & 0xFF)
            else:
                raise ValueError(f"unsupported PNG filter type {filter_type}")
            prev = row
        ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
        return (
            PNG_SIGNATURE
            + _png_chunk(b"IHDR", ihdr)
            + _png_chunk(b"IDAT", zlib.compress(bytes(filtered)))
            + _png_chunk(b"IEND", b"")
        )


    class _BlockPil:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "PIL" or fullname.startswith("PIL."):
                raise ModuleNotFoundError("No module named 'PIL'")
            return None

    class PngPixelsTests(unittest.TestCase):
        def test_roundtrip_all_filters_and_color_types(self):
            w, h = 7, 5
            rgba = bytes(((x * 37 + y * 53 + c * 71) & 0xFF) for y in range(h) for x in range(w) for c in range(4))
            rgb = bytes(rgba[i] for i in range(len(rgba)) if i % 4 != 3)
            gray_a = bytes(v for i in range(0, len(rgba), 4) for v in (rgba[i], rgba[i + 3]))
            gray = bytes(rgba[i] for i in range(0, len(rgba), 4))
            cases = [
                (6, rgba, rgba),
                (2, rgb, bytes(v for i in range(0, len(rgb), 3) for v in (rgb[i], rgb[i + 1], rgb[i + 2], 255))),
                (4, gray_a, bytes(v for i in range(0, len(gray_a), 2) for v in (gray_a[i], gray_a[i], gray_a[i], gray_a[i + 1]))),
                (0, gray, bytes(v for g in gray for v in (g, g, g, 255))),
            ]
            for color_type, src, expected_rgba in cases:
                for filter_type in range(5):
                    with self.subTest(color_type=color_type, filter_type=filter_type):
                        encoded = encode_png(w, h, src, color_type=color_type, filter_type=filter_type)
                        decoded = decode_png(encoded)
                        self.assertEqual((decoded.width, decoded.height), (w, h))
                        self.assertEqual(decoded.rgba, expected_rgba)

        def test_multi_idat_and_indexed_palette(self):
            palette = bytes([10, 20, 30, 40, 50, 60, 70, 80, 90])
            trns = bytes([255, 128])
            rows = bytes([0, 0, 1, 0, 2, 1])
            compressed = zlib.compress(rows)
            mid = len(compressed) // 2
            ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 3, 0, 0, 0)
            blob = (
                PNG_SIGNATURE
                + _png_chunk(b"IHDR", ihdr)
                + _png_chunk(b"PLTE", palette)
                + _png_chunk(b"tRNS", trns)
                + _png_chunk(b"IDAT", compressed[:mid])
                + _png_chunk(b"IDAT", compressed[mid:])
                + _png_chunk(b"IEND", b"")
            )
            img = decode_png(blob)
            self.assertEqual(img.pixel(0, 0), (10, 20, 30, 255))
            self.assertEqual(img.pixel(1, 0), (40, 50, 60, 128))
            self.assertEqual(img.pixel(0, 1), (70, 80, 90, 255))
            self.assertEqual(img.pixel(1, 1), (40, 50, 60, 128))

        def test_write_rgb_png_and_metrics(self):
            with tempfile.TemporaryDirectory() as folder:
                swatch = Path(folder) / "swatch.png"
                write_rgb_png(swatch, 2, 1, [(255, 0, 0), (0, 255, 0)])
                img = read_png(swatch)
                self.assertEqual((img.width, img.height), (2, 1))
                self.assertEqual(img.pixel(0, 0), (255, 0, 0, 255))
                self.assertEqual(img.pixel(1, 0), (0, 255, 0, 255))
                self.assertEqual(count_dominant_channel(img, 0, 31), 1)
                self.assertEqual(count_dominant_channel(img, 1, 31), 1)
                self.assertEqual(count_dominant_channel(img, 2, 31), 0)
                other = RgbaImage(2, 1, bytes([252, 0, 0, 255, 0, 251, 0, 255]))
                self.assertEqual(rgba_max_abs_diff(img, other), 4)
                rms = rgb_channel_rms(img, other)
                self.assertAlmostEqual(rms[0], math.sqrt(9 / 2))
                self.assertAlmostEqual(rms[1], math.sqrt(16 / 2))
                self.assertEqual(rms[2], 0.0)
                self.assertEqual(img.channel_extrema(3), (255, 255))
                self.assertEqual(img.crop_channel(1, (1, 0, 2, 1)), bytes([255]))

        def test_rejects_trailing_bytes_after_iend(self):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "trailing.png"
                write_rgb_png(path, 1, 1, b"abc")
                path.write_bytes(path.read_bytes() + b"x")
                with self.assertRaisesRegex(ValueError, "IEND"):
                    read_png(path)

        def test_rejects_bad_crc(self):
            blob = bytearray(encode_png(1, 1, bytes([1, 2, 3]), color_type=2))
            blob[-13] ^= 0xFF
            with self.assertRaises(ValueError):
                decode_png(bytes(blob))

        def test_cli_picture_scripts_import_without_pillow(self):
            tests_dir = str(Path(__file__).resolve().parent)
            blocker = _BlockPil()
            saved_pil = {k: v for k, v in sys.modules.items() if k == "PIL" or k.startswith("PIL.")}
            for k in saved_pil:
                del sys.modules[k]
            sys.meta_path.insert(0, blocker)
            if tests_dir not in sys.path:
                sys.path.insert(0, tests_dir)
            try:
                for module_name in ("asset_node_materials", "previs_clay"):
                    sys.modules.pop(module_name, None)
                    importlib.import_module(module_name)
            finally:
                sys.meta_path.remove(blocker)
                sys.modules.update(saved_pil)

    unittest.main()
