"""Font startup arguments must work without an installed language extension."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("isaac_cjk_font", ROOT / "python/isaac_cjk_font.py")
font_config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(font_config)


class ChineseFontTests(unittest.TestCase):
    def test_system_font_works_without_language_extension(self):
        with tempfile.TemporaryDirectory() as directory:
            font = Path(directory) / "NotoSansCJK-Regular.ttc"
            font.touch()
            with patch.object(font_config, "TC_EXT_GLOB", str(Path(directory) / "missing-*")), \
                 patch.object(font_config, "SYSTEM_FONT_PATHS", (str(font),), create=True):
                args = font_config.chinese_font_args()
            self.assertIn(f"--/app/font/customFontPath={font}", args)
            region_arg = next(arg for arg in args if arg.startswith("--/app/font/customRegionFiles="))
            region_path = Path(region_arg.split("=[", 1)[1].removesuffix("]"))
            glyphs = region_path.read_text(encoding="utf-8")
            self.assertTrue(set("手勢控制累計放入方塊圓柱長條已暫停待測量") <= set(glyphs))
            self.assertIn("--/app/font/overresolutionSize=66", args)

    def test_installed_language_extension_keeps_priority(self):
        with tempfile.TemporaryDirectory() as directory:
            ext = Path(directory) / "traditional_chinese-1.0"
            font = ext / "data/fonts/NotoSansTC-SemiBold.ttf"
            regions = ext / "data/regions/TC_Big5_UTF8.txt"
            font.parent.mkdir(parents=True)
            regions.parent.mkdir(parents=True)
            font.touch()
            regions.write_text("繁體中文", encoding="utf-8")
            system_font = Path(directory) / "system.ttc"
            system_font.touch()
            with patch.object(font_config, "TC_EXT_GLOB", str(Path(directory) / "traditional_chinese-*")), \
                 patch.object(font_config, "SYSTEM_FONT_PATHS", (str(system_font),), create=True):
                args = font_config.chinese_font_args()
            self.assertIn(f"--/app/font/customFontPath={font}", args)
            self.assertIn(f"--/app/font/customRegionFiles=[{regions}]", args)

    def test_missing_fonts_do_not_pass_nonexistent_paths_to_kit(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(font_config, "TC_EXT_GLOB", str(Path(directory) / "missing-*")), \
                 patch.object(font_config, "SYSTEM_FONT_PATHS", (str(Path(directory) / "missing.ttc"),), create=True):
                self.assertEqual(font_config.chinese_font_args(), [])


if __name__ == "__main__":
    unittest.main()
