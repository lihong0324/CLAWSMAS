# 離線測試問卷 QR code 疊圖（python/mm_gripper/survey.py）
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, "python", "mm_gripper"))
import survey  # noqa: E402


def test_poster_ships_with_the_game():
    assert cv2.imread(survey.SURVEY_PATH) is not None


def test_toggle_draws_poster_centered_and_hides_again():
    ov = survey.SurveyOverlay()
    img = np.full((720, 1280, 3), 200, np.uint8)
    assert ov.draw(img.copy()).mean() == 200            # 還沒開：原樣
    assert ov.toggle() is True
    shown = ov.draw(img.copy())
    assert shown[5, 5].tolist() == [50, 50, 50]          # 背景調暗
    assert (shown[300:420, 600:680] < 30).any()          # 正中間有 QR 的黑色方塊
    assert ov.toggle() is False
    assert ov.draw(img.copy()).mean() == 200


def test_missing_poster_does_not_open(tmp_path):
    ov = survey.SurveyOverlay(str(tmp_path / "none.png"))
    assert ov.toggle() is None and not ov.visible


def test_show_and_hide_for_auto_popup():
    ov = survey.SurveyOverlay()
    assert ov.show() is True and ov.show() is True       # 已經開著：維持開著
    ov.hide()
    assert not ov.visible
    assert survey.SURVEY_DELAY_SEC == 3.0
