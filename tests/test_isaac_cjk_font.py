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
            self.assertIn(f"--/app/font/customRegionFiles=[{regions},{font_config.PROJECT_REGIONS}]", args)

    def test_project_glyphs_include_check_mark(self):
        # 計分區「方塊 ✓」：Big5 字元表沒有 ✓，靠專案的字元表補上
        self.assertIn("✓", Path(font_config.PROJECT_REGIONS).read_text(encoding="utf-8"))

    def test_missing_fonts_do_not_pass_nonexistent_paths_to_kit(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(font_config, "TC_EXT_GLOB", str(Path(directory) / "missing-*")), \
                 patch.object(font_config, "SYSTEM_FONT_PATHS", (str(Path(directory) / "missing.ttc"),), create=True):
                self.assertEqual(font_config.chinese_font_args(), [])


if __name__ == "__main__":
    unittest.main()


class GlyphCoverageTests(unittest.TestCase):
    def test_every_chinese_string_in_the_code_has_a_glyph(self):
        """Isaac 面板只載入 isaac_cjk_chars.txt 裡的字：程式裡用到的字少一個就會顯示成 ?"""
        import ast
        glyphs = set((ROOT / "python/data/isaac_cjk_chars.txt").read_text(encoding="utf-8"))
        used = set()
        for path in (ROOT / "python").rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    used |= {c for c in node.value if ord(c) > 127 and c != "\ufe0f"}
        self.assertEqual("".join(sorted(used - glyphs)), "", "把這些字加進 python/data/isaac_cjk_chars.txt")
