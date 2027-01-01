"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import time

import raylib_nb as rl

from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached

SIGN_RADIUS = 36
MARGIN_TOP = 14
MARGIN_RIGHT = 54  # the confidence ball moves along the right edge
LIMIT_FONT_SIZES = (40, 30)  # up to two digits, three digits
DISTANCE_FONT_SIZE = 30
PAUSED_FONT_SIZE = 24
STARTUP_TIME = 15.0  # s, until the first position

RED = rl.Color(235, 32, 32, 255)
ORANGE = rl.Color(255, 149, 0, 255)


class SpeedCameraIndicator:
  """Limit sign with the distance to the speed camera ahead, at the top right. Also says when cameras can't be found."""

  def __init__(self):
    self._font = gui_app.font(FontWeight.BOLD)
    self._alpha_filter = FirstOrderFilter(0.0, 0.1, 1 / gui_app.target_fps)
    self._limit_text = ""
    self._distance_text = ""
    self._zone_text = ""
    self._overspeed = False
    self._paused = False

  def update(self, can_draw: bool) -> None:
    sm = ui_state.sm
    camera = sm['speedCameraSP']
    alive = sm.alive['speedCameraSP']
    enabled = ui_state.started and ui_state.speed_camera_alerts
    in_zone = alive and camera.zoneAverageSpeed > 0
    paused = enabled and not in_zone and (camera.paused or not alive) and time.monotonic() - ui_state.started_time > STARTUP_TIME
    visible = paused or (ui_state.started and alive and (camera.cameraAhead or in_zone or camera.zoneMayContinue))
    self._alpha_filter.update(1.0 if visible and can_draw else 0.0)
    if not visible:
      return  # keep the last text while fading out
    self._paused = paused

    conversion = CV.MS_TO_KPH if ui_state.is_metric else CV.MS_TO_MPH
    self._limit_text = str(round(camera.speedLimit * conversion)) if camera.speedLimit > 0 else "!"
    self._zone_text = ""
    average_text = f"avg {round(camera.zoneAverageSpeed * conversion)}"
    if in_zone and not camera.cameraAhead:
      self._distance_text = average_text
      left = camera.zoneDistanceLeft
      self._zone_text = f"{left / 1000:.1f} km" if ui_state.is_metric else f"{left * CV.METER_TO_MILE:.1f} mi"
    elif camera.zoneMayContinue:
      self._distance_text = "zone?"
    else:
      self._distance_text = f"{round(camera.distance, -1):.0f} m" if ui_state.is_metric else f"{round(camera.distance * 3.28084, -2):.0f} ft"
      self._zone_text = average_text if in_zone else ""
    self._overspeed = camera.overspeed

  def _draw_centered(self, text: str, size: int, center: rl.Vector2, color: rl.Color) -> None:
    text_size = measure_text_cached(self._font, text, size)
    rl.draw_text_ex(self._font, text, rl.Vector2(center.x - text_size.x / 2, center.y - text_size.y / 2), size, 0, color)

  def render(self, rect: rl.Rectangle) -> None:
    alpha = self._alpha_filter.x
    if alpha < 1e-2:
      return

    if self._paused:
      center_x = rect.x + rect.width - MARGIN_RIGHT - SIGN_RADIUS
      for k, text in enumerate(("camera", "alerts", "paused")):
        self._draw_centered(text, PAUSED_FONT_SIZE, rl.Vector2(center_x, rect.y + MARGIN_TOP + (k + 0.5) * PAUSED_FONT_SIZE), rl.fade(rl.WHITE, alpha * 0.7))
      return

    center = rl.Vector2(rect.x + rect.width - MARGIN_RIGHT - SIGN_RADIUS, rect.y + MARGIN_TOP + SIGN_RADIUS)
    rl.draw_circle_v(center, SIGN_RADIUS, rl.fade(rl.WHITE, alpha))
    rl.draw_ring(center, SIGN_RADIUS * 0.8, SIGN_RADIUS, 0, 360, 48, rl.fade(RED, alpha))
    self._draw_centered(self._limit_text, LIMIT_FONT_SIZES[len(self._limit_text) > 2], center, rl.fade(RED if self._overspeed else rl.BLACK, alpha))

    below = rl.Vector2(center.x, center.y + SIGN_RADIUS + DISTANCE_FONT_SIZE / 2 + 4)
    self._draw_centered(self._distance_text, DISTANCE_FONT_SIZE, rl.Vector2(below.x + 2, below.y + 2), rl.fade(rl.BLACK, alpha * 0.6))
    self._draw_centered(self._distance_text, DISTANCE_FONT_SIZE, below, rl.fade(ORANGE if self._overspeed else rl.WHITE, alpha))
    if self._zone_text:
      self._draw_centered(self._zone_text, DISTANCE_FONT_SIZE, rl.Vector2(below.x, below.y + DISTANCE_FONT_SIZE), rl.fade(rl.WHITE, alpha * 0.8))
