"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
"""
Warns about the fixed speed cameras ahead. It only tells the driver: nothing in the controls reads speedCameraSP.
"""
import time

import openpilot.cereal.messaging as messaging
from openpilot.cereal import custom
from openpilot.common.constants import CV
from openpilot.common.realtime import Ratekeeper
from openpilot.sunnypilot.selfdrive.selfdrived.events import EventsSP
from openpilot.sunnypilot.speed_camera.database import CameraDatabase
from openpilot.sunnypilot.speed_camera.tracker import MIN_SPEED, CameraAlert, CameraState, SpeedCameraTracker

EventNameSP = custom.OnroadEventSP.EventName

RATE = 5.  # Hz
MAX_POSITION_ERROR = 50.0  # m
PAUSED_DELAY = 3.0  # s

ALERT_EVENTS = {
  CameraAlert.ahead: EventNameSP.speedCameraAhead,
  CameraAlert.overspeed: EventNameSP.speedCameraOverspeed,
}


class SpeedCamerad:
  def __init__(self, db: CameraDatabase | None = None):
    self.tracker = SpeedCameraTracker(db if db is not None else CameraDatabase.load())
    self.events = EventsSP()
    self.heading: float | None = None
    self.position_ok_t: float | None = None

  def update(self, t: float, gps, gps_valid: bool, v_ego: float = 0.):
    # The raw qcom fix has no horizontal accuracy, which reads as 0. It can be hundreds of meters off.
    position_ok = gps_valid and gps.hasFix and 0. < gps.horizontalAccuracy < MAX_POSITION_ERROR
    if position_ok or self.position_ok_t is None:
      self.position_ok_t = t

    # the raw fix has no usable heading when slow, the fused one does
    if position_ok and (gps.fused or gps.speed >= MIN_SPEED):
      self.heading = gps.bearingDeg

    state = CameraState()
    if position_ok and self.heading is not None:
      state = self.tracker.update(t, gps.latitude, gps.longitude, self.heading, gps.speed)
    elif not position_ok:
      state = self.tracker.update_without_position(t, v_ego)

    self.events.clear()
    if state.alert in ALERT_EVENTS:
      self.events.add(ALERT_EVENTS[state.alert])

    msg = messaging.new_message('speedCameraSP', valid=position_ok)
    camera = msg.speedCameraSP
    camera.cameraAhead = state.camera_ahead
    camera.distance = state.distance
    camera.speedLimit = state.limit_kph * CV.KPH_TO_MS
    camera.averageSpeedZone = state.avg_zone
    camera.overspeed = state.overspeed
    camera.zoneMayContinue = state.zone_may_continue
    camera.zoneLength = state.zone_length
    camera.zoneDistanceLeft = state.zone_distance_left
    camera.zoneAverageSpeed = state.zone_average
    camera.paused = t - self.position_ok_t > PAUSED_DELAY  # such as in a long tunnel
    camera.events = self.events.to_msg()
    return msg


def main():
  sm = messaging.SubMaster(['gpsLocationSP', 'carState'])
  pm = messaging.PubMaster(['speedCameraSP'])
  camerad = SpeedCamerad()
  rk = Ratekeeper(RATE, print_delay_threshold=None)

  while True:
    sm.update(0)
    gps_valid = sm.seen['gpsLocationSP'] and sm.alive['gpsLocationSP'] and sm.valid['gpsLocationSP']
    pm.send('speedCameraSP', camerad.update(time.monotonic(), sm['gpsLocationSP'], gps_valid, sm['carState'].vEgo))
    rk.keep_time()


if __name__ == "__main__":
  main()
