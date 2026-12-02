"""First-straight guide: what happens when one of the two lines drops out."""
from __future__ import annotations

import main
from ctrl_zero.control import DriveCommand
from ctrl_zero.vision.lane_pair_guide import LanePairGuide, LanePairResult


class _ScriptedGuide(LanePairGuide):
    """LanePairGuide whose update() returns the next scripted result."""

    def __init__(self, results):
        super().__init__()
        self._script = list(results)

    def update(self, frame_bgr, now_s=None, draw=True, capture_hold=False):
        return self._script.pop(0)


def _both(steer):
    return LanePairResult(state="both", steer=steer, lateral=0.0, heading=0.0)


def _run(monkeypatch, mode, results, trim=-27):
    monkeypatch.setattr(main, "LANE_GUIDE_ONE_LINE_MODE", mode)
    guide = _ScriptedGuide(results)
    out = []
    for _ in range(len(results)):
        cmd, _res = main.apply_right_line_guide(guide, None, DriveCommand(trim, 150, "search"), True, trim=trim)
        out.append(cmd)
    return out


def test_hold_keeps_the_two_line_steer_when_the_right_line_drops_out(monkeypatch) -> None:
    left_only = LanePairResult(state="left_only", steer=-40, lateral=-0.3, heading=-0.1)
    out = _run(monkeypatch, "hold", [_both(10), _both(12), _both(11), left_only, left_only])
    assert [c.steer for c in out[:3]] == [10 - 27, 12 - 27, 11 - 27]
    # the single line says "steer -40": ignored, the median two-line steer (11) is held
    assert [c.steer for c in out[3:]] == [11 - 27, 11 - 27]
    assert out[3].reason.endswith("left_only_hold") and out[3].speed == 150


def test_two_lines_again_ends_the_hold(monkeypatch) -> None:
    left_only = LanePairResult(state="left_only", steer=-40, lateral=-0.3, heading=-0.1)
    out = _run(monkeypatch, "hold", [_both(10), left_only, _both(-5)])
    assert out[1].steer == 10 - 27 and out[2].steer == -5 - 27


def test_without_any_two_line_frame_the_hold_is_the_trim_alone(monkeypatch) -> None:
    left_only = LanePairResult(state="left_only", steer=-40, lateral=-0.3, heading=-0.1)
    out = _run(monkeypatch, "hold", [left_only])
    assert out[0].steer == -27


def test_width_mode_is_the_old_behaviour_and_heading_mode_uses_direction_only(monkeypatch) -> None:
    left_only = LanePairResult(state="left_only", steer=-40, lateral=-0.3, heading=-0.1)
    assert _run(monkeypatch, "width", [_both(10), left_only])[1].steer == -40 - 27
    head = _run(monkeypatch, "heading", [_both(10), left_only])[1]
    assert head.steer == round(main.LANE_GUIDE_STEER_SIGN * main.LANE_GUIDE_K_HEAD * -0.1) - 27
    assert head.reason.endswith("left_only_heading")
