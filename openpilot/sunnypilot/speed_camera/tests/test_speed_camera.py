"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math
from typing import Any, cast

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.cereal import custom
from openpilot.common.test import OpenpilotTestCase
from openpilot.sunnypilot.selfdrive.selfdrived.events import EVENTS_SP, ET, speed_camera_ahead_alert
from openpilot.sunnypilot.speed_camera.database import CameraDatabase, Confidence
from openpilot.sunnypilot.speed_camera.speed_camerad import SpeedCamerad
from openpilot.sunnypilot.speed_camera.tracker import METERS_PER_DEG, CameraAlert, CameraState, SpeedCameraTracker, heading_error
from openpilot.sunnypilot.speed_camera.update_data import (add_official_list, build_carriageways, carriageway_heading, convert, county_limit,
                                                                 drop_duplicates, road_heading, to_plane)

LAT, LON = 24.0, 121.0
DT = 0.2
EventNameSP = custom.OnroadEventSP.EventName


def site(north=0., east=0., limit=60, heading: float | str = "", avg_zone=0, freeway=0, exact=0, confidence=2, zone_end=None, zone_length="", main_road=None):
  return {
    "id": f"{north}_{east}_{heading}", "limit_kph": limit, "heading_deg": heading, "heading_exact": exact, "avg_zone": avg_zone, "freeway": freeway,
    "confidence": confidence, "zone_length": zone_length, "main_road": freeway if main_road is None else main_road,
    "zone_end_latitude": "" if zone_end is None else LAT + zone_end / METERS_PER_DEG, "zone_end_longitude": "" if zone_end is None else LON,
    "latitude": LAT + north / METERS_PER_DEG,
    "longitude": LON + east / (METERS_PER_DEG * math.cos(math.radians(LAT))),
  }


def drive(tracker, kph, start=-1000., end=300., heading=0., east=0., t0=0.):
  """Drives straight north (or south) past the origin. Returns [(north, state)]."""
  v = kph / 3.6
  step = v * DT * (1 if end > start else -1)
  out = []
  for k, north in enumerate(np.arange(start, end, step)):
    s = tracker.update(t0 + k * DT, LAT + north / METERS_PER_DEG, LON + east / (METERS_PER_DEG * math.cos(math.radians(LAT))), heading, v)
    out.append((float(north), s))
  return out


def make(*sites):
  return SpeedCameraTracker(CameraDatabase.from_rows(list(sites)))


def count_alerts(log, kind):
  alerts = [s.alert for _, s in log]
  return sum(b == kind and a != kind for a, b in zip([CameraAlert.none] + alerts, alerts, strict=False))


class TestTracker(OpenpilotTestCase):
  def test_warn_distance_scales_with_speed(self):
    for kph, expected in ((40, 300), (70, 428), (110, 672), (180, 800)):
      log = drive(make(site(limit=200)), kph)
      first = next(n for n, s in log if s.camera_ahead)
      assert abs(-first - expected) < 15, (kph, first)

  def test_one_chime_when_within_limit(self):
    log = drive(make(site(limit=60, heading=0)), 58)
    assert count_alerts(log, CameraAlert.ahead) == 1
    assert count_alerts(log, CameraAlert.overspeed) == 0
    assert not any(s.camera_ahead for n, s in log if n > 0)

  def test_overspeed_warns_again_when_near(self):
    log = drive(make(site(limit=50)), 70)
    assert all(s.overspeed for _, s in log if s.camera_ahead)
    near = [n for n, s in log if s.alert == CameraAlert.overspeed]
    assert near and min(near) > -150

  def test_unknown_limit_is_never_overspeed(self):
    log = drive(make(site(limit=0)), 110)
    assert any(s.camera_ahead for _, s in log)
    assert not any(s.overspeed or s.alert == CameraAlert.overspeed for _, s in log)

  def test_opposite_direction(self):
    for freeway in (0, 1):
      assert not any(s.camera_ahead for _, s in drive(make(site(heading=180, freeway=freeway)), 60))
      assert any(s.camera_ahead for _, s in drive(make(site(heading=180, freeway=freeway)), 60, start=1000., end=-300., heading=180.))

  def test_nominal_direction(self):
    # the heading wraps around north
    assert any(s.camera_ahead for _, s in drive(make(site(heading=315)), 60, heading=5.))
    # freeway 1 "southbound" runs due west in places
    assert any(s.camera_ahead for _, s in drive(make(site(heading=90, freeway=1)), 100))
    assert not any(s.camera_ahead for _, s in drive(make(site(heading=90, freeway=0)), 100))

  def test_exact_direction(self):
    assert not any(s.camera_ahead for _, s in drive(make(site(heading=90, freeway=1, exact=1)), 100))
    assert any(s.camera_ahead for _, s in drive(make(site(heading=40, freeway=1, exact=1)), 100))

  def test_city_street_below_freeway(self):
    # far over the limit: shown and announced once, but never told to slow down
    for kph in (75, 105):
      log = drive(make(site(limit=50)), kph)
      assert count_alerts(log, CameraAlert.ahead) == 1
      assert not any(s.overspeed or s.alert == CameraAlert.overspeed for _, s in log)
    for log in (drive(make(site(limit=50)), 68), drive(make(site(limit=60, freeway=1)), 100)):
      assert count_alerts(log, CameraAlert.overspeed) >= 1

  def test_street_camera_found_on_the_ramp(self):
    tracker = make(site(limit=50))
    assert any(s.camera_ahead for _, s in drive(tracker, 65, start=-380., end=-250.))
    log = drive(tracker, 105, start=-250., t0=10.)
    assert log[0][1].camera_ahead and not any(s.overspeed or s.alert == CameraAlert.overspeed for _, s in log)

  def test_parallel_road(self):
    assert not any(s.camera_ahead for _, s in drive(make(site(east=120.)), 60))

  def test_camera_behind(self):
    assert not any(s.camera_ahead for _, s in drive(make(site(north=-1200.)), 60))

  def test_listed_twice(self):
    log = drive(make(site(), site(north=200.)), 60)
    assert count_alerts(log, CameraAlert.ahead) == 1

  def test_listed_twice_with_different_limits(self):
    for other in (0, 70):
      log = drive(make(site(limit=50), site(north=-90., limit=other)), 62)
      first = next(n for n, s in log if s.alert == CameraAlert.overspeed)
      assert first < -180., (other, first)
      assert count_alerts(log, CameraAlert.ahead) == 1
      assert all(s.limit_kph == 50 for n, s in log if s.camera_ahead)

  def test_round_the_block(self):
    tracker = make(site())
    assert count_alerts(drive(tracker, 50, end=-150.), CameraAlert.ahead) == 1
    # turns off, and comes back to the same road after a minute
    for k in range(300):
      assert not tracker.update(50. + k * DT, LAT - 150. / METERS_PER_DEG, LON + 0.002, 90., 10.).camera_ahead
    assert count_alerts(drive(tracker, 50, start=-280., t0=120.), CameraAlert.ahead) == 1

  def test_curve_does_not_announce_again(self):
    tracker = make(site())
    drive(tracker, 50, end=-250.)
    for k in range(25):
      tracker.update(60. + k * DT, LAT - 250. / METERS_PER_DEG, LON, 80., 14.)
    assert count_alerts(drive(tracker, 50, start=-250., t0=65.), CameraAlert.ahead) == 0

  def test_u_turn(self):
    tracker = make(site(heading=0), site(north=-60., heading=180))
    assert count_alerts(drive(tracker, 50, end=150.), CameraAlert.ahead) == 1
    assert count_alerts(drive(tracker, 50, start=150., end=-300., heading=180., t0=100.), CameraAlert.ahead) == 1

  def test_average_speed_zone_may_continue(self):
    log = drive(make(site(limit=60, avg_zone=1)), 70, end=4000.)
    after = [(n, s) for n, s in log if n > 5.]
    assert all(s.zone_may_continue == (n <= 3000.) for n, s in after if abs(n - 3000.) > 10.)
    assert all(s.limit_kph == 60 and s.overspeed and s.alert == CameraAlert.none for n, s in after if n < 2990.)
    assert not any(s.camera_ahead for _, s in after)
    assert not any(s.zone_may_continue for _, s in drive(make(site(limit=60)), 70))

  def test_confidence(self):
    for confidence, ahead, overspeed in ((Confidence.sign, 0, 0), (Confidence.announce, 1, 0), (Confidence.full, 1, 1)):
      log = drive(make(site(limit=50, confidence=confidence)), 60)
      assert any(s.camera_ahead for _, s in log)
      assert (count_alerts(log, CameraAlert.ahead), count_alerts(log, CameraAlert.overspeed)) == (ahead, overspeed)

  def test_sign_only_site_does_not_hide_a_camera(self):
    log = drive(make(site(limit=60), site(north=-120., limit=40, confidence=0), site(north=-290., limit=40, confidence=0)), 65)
    first = next(n for n, s in log if s.alert == CameraAlert.ahead)
    assert abs(-first - 397.) < 15.
    assert all(s.limit_kph == 60 for n, s in log if s.camera_ahead and n >= first)
    assert min(n for n, s in log if s.alert == CameraAlert.overspeed) < -90.

  def zone(self):
    return make(site(limit=60, heading=0, avg_zone=1, zone_end=2000., zone_length=2000))

  def test_average_speed_in_zone(self):
    tracker = self.zone()
    log = drive(tracker, 54, end=1000.)
    assert next(s for _, s in log if s.camera_ahead).zone_length == 2000.
    log += drive(tracker, 90, start=1000., end=2500., t0=(2000. / 15.))
    at = {n: next(s for m, s in log if m >= n) for n in (-10., 20., 900., 1900., 2100.)}
    assert at[-10.].camera_ahead and not at[-10.].zone_average
    assert abs(at[900.].zone_average * 3.6 - 54.) < 0.5 and not at[900.].overspeed
    assert abs(at[900.].zone_distance_left - 1100.) < 20.
    assert abs(at[1900.].zone_average * 3.6 - 1900. / (1000. / 54. + 900. / 90.)) < 1.
    assert at[1900.].overspeed
    assert at[2100.] == CameraState()

  def test_zone_from_the_other_end(self):
    assert not any(s.camera_ahead or s.zone_average for _, s in drive(self.zone(), 60, start=2500., end=-500., heading=180.))

  def test_zone_ends_when_taking_another_road(self):
    tracker = self.zone()
    drive(tracker, 60, start=-300., end=200.)
    v = 60 / 3.6
    east = [k * DT * v for k in range(700)]
    states = [tracker.update(200. + k * DT, LAT + 200. / METERS_PER_DEG, LON + e / (METERS_PER_DEG * math.cos(math.radians(LAT))), 90., v)
              for k, e in enumerate(east)]
    gone = next(e for e, s in zip(east, states, strict=True) if not s.zone_average)
    assert gone < 1200.

  def test_zone_goes_on_without_position(self):
    tracker = self.zone()
    log = drive(tracker, 60, start=-300., end=500.)
    t = len(log) * DT
    states = [tracker.update_without_position(t + k * DT, 60 / 3.6) for k in range(600)]
    assert abs(states[240].zone_average * 3.6 - 60.) < 0.5 and abs(states[240].zone_distance_left - 700.) < 20.
    assert states[-1] == CameraState()

  def test_crossing_road_at_zone_start(self):
    # a zone to the east, and the car goes north across its road, or beside it the right way
    zone = site(limit=60, heading=90, avg_zone=1, zone_length=2000) | {"zone_end_latitude": LAT, "zone_end_longitude": LON + 0.0197}
    for east in (-50., -10., 10., 50.):
      assert not any(s.zone_average for _, s in drive(make(zone), 60, start=-300., end=600., east=east))
    for east in (-60., 60.):
      assert not any(s.zone_average for _, s in drive(self.zone(), 60, start=-300., end=600., east=east))

  def test_crossing_road_at_open_zone(self):
    zone = site(limit=60, avg_zone=1)
    assert not any(s.zone_may_continue for _, s in drive(make(zone), 60, east=60.))
    assert any(s.zone_may_continue for _, s in drive(make(zone), 60, east=20.))

  def test_average_far_over_the_limit(self):
    for kph in (70, 79, 82, 120):
      inside = [s for n, s in drive(self.zone(), kph, start=-300., end=1500.) if n > 20.]
      assert all(s.zone_average and s.overspeed for s in inside), kph

  def test_open_zone_next_to_other_sites(self):
    for north in (-35., 0., 20., 60.):
      for confidence in (Confidence.sign, Confidence.full):
        log = drive(make(site(limit=60), site(north=north, limit=60, confidence=confidence, avg_zone=0), site(limit=60, avg_zone=1)), 50, end=600.)
        assert log[-1][1].zone_may_continue, (north, confidence)

  def test_position_returns_facing_away_from_the_zone_end(self):
    # a winding road, where the end is close in a straight line but still far along the road
    tracker = make(site(limit=60, heading=0, avg_zone=1, zone_end=2000., zone_length=6000))
    log = drive(tracker, 54, start=-300., end=150.)
    t = len(log) * DT
    for k in range(400):
      tracker.update_without_position(t + k * DT, 15.)
    for north in (900., 1900.):
      s = tracker.update(t + 400 * DT, LAT + north / METERS_PER_DEG, LON, 180., 15.)
      assert s.zone_average and s.zone_distance_left > 4000.

  def test_zone_end_passed_without_position(self):
    log = self.dropout(self.zone(), 60, (1900., 2150.), 2200.)
    assert log[-1][1] == CameraState()

  def test_limit_does_not_rise_with_speed(self):
    for others in ({}, {"confidence": Confidence.announce}):
      shown = []
      for kph in (40, 55, 68, 75, 95, 110):
        log = drive(make(site(limit=50), site(north=-25., limit=80, **others)), kph)
        shown.append({s.limit_kph for n, s in log if s.camera_ahead and n > -200.})
      assert all(s == {50} for s in shown), shown

  def test_freeway_above_a_street(self):
    for street in ({}, {"freeway": 1, "main_road": 0}):
      # slower traffic on the freeway: it can be either road, so there is no limit and no order to slow down
      for kph, limits, overspeed in ((45, {0}, False), (65, {0}, False), (69, {0}, False), (77, {80}, False), (95, {80}, True)):
        log = drive(make(site(limit=80, freeway=1, heading=0), site(north=-60., limit=50, heading=0, **street)), kph, end=-70.)
        near = [s for n, s in log if s.camera_ahead and n > -250.]
        assert near and {s.limit_kph for s in near} == limits and all(s.overspeed == overspeed for s in near), (kph, street)
    # the limit that is higher is exceeded on either road
    log = drive(make(site(limit=60, freeway=1, heading=0), site(north=-60., limit=50, heading=0)), 66, end=-70.)
    assert any(s.alert == CameraAlert.overspeed for _, s in log) and {s.limit_kph for n, s in log if s.camera_ahead and n > -250.} == {60}

  def test_ramp_camera_does_not_slow_down_the_freeway(self):
    log = drive(make(site(limit=40, freeway=1, main_road=0)), 100)
    assert any(s.alert == CameraAlert.ahead for _, s in log) and not any(s.overspeed for _, s in log)

  def test_camera_in_zone(self):
    for confidence in (Confidence.sign, Confidence.full):
      tracker = make(site(limit=60, heading=0, avg_zone=1, zone_end=2000., zone_length=2000), site(north=1000., limit=0, confidence=confidence))
      log = drive(tracker, 60, start=-300., end=1900.)
      inside = [s for n, s in log if n > 10.]
      assert all(s.zone_average and s.zone_distance_left for s in inside)
      assert any(s.camera_ahead for s in inside) == (confidence == Confidence.full)
      assert all(s.limit_kph == 60 for s in inside if not s.camera_ahead)

  def test_zone_next_to_camera(self):
    # the alert has to tell about the zone, also when a camera with the same limit is at or before its start
    for camera in (-3., -150., -240., -290.):
      tracker = make(site(north=camera, limit=60), site(limit=60, heading=0, avg_zone=1, zone_end=2000., zone_length=2000))
      log = drive(tracker, 60, end=300.)
      assert any(s.alert == CameraAlert.ahead and s.avg_zone and s.zone_length == 2000. for _, s in log), camera
      assert any(s.zone_average for n, s in log if n > 0.)

  def test_same_zone_twice(self):
    tracker = make(site(limit=60, heading=0, avg_zone=1, zone_end=2000., zone_length=2000),
                   site(north=60., limit=60, heading=0, avg_zone=1, zone_end=2050., zone_length=2000))
    log = drive(tracker, 60, end=1000.)
    assert abs(log[-1][1].zone_distance_left - 1000.) < 20. and count_alerts(log, CameraAlert.ahead) == 1

  def dropout(self, tracker, kph, lost, end, start=-500.):
    """Drives north, without a position between the given places"""
    v = kph / 3.6
    log = []
    for k, north in enumerate(np.arange(start, end, v * DT)):
      if lost[0] <= north < lost[1]:
        s = tracker.update_without_position(k * DT, v)
      else:
        s = tracker.update(k * DT, LAT + north / METERS_PER_DEG, LON, 0., v)
      log.append((float(north), s))
    return log

  def test_short_dropout_keeps_the_alert(self):
    clean = [(n, s.alert) for n, s in self.dropout(make(site(limit=50)), 60, (0., 0.), 50.)]
    for a in range(-360, -5, 15):
      for length in (1., 30.):
        log = self.dropout(make(site(limit=50)), 60, (a, a + length), 50.)
        assert count_alerts(log, CameraAlert.ahead) == 1 and count_alerts(log, CameraAlert.overspeed) == 1, (a, length)
        assert sum(x[1] != s.alert for x, (_, s) in zip(clean, log, strict=True)) <= 20, (a, length)

  def test_target_is_dropped_without_position(self):
    log = self.dropout(make(site(limit=50)), 60, (-300., 400.), 400.)
    assert all(s == CameraState() for n, s in log if n > -240.)

  def test_zone_starts_without_position(self):
    for lost in ((-2., 3.), (-30., 20.), (-150., 200.)):
      log = self.dropout(self.zone(), 60, lost, 1000.)
      assert abs(log[-1][1].zone_average * 3.6 - 60.) < 1. and abs(log[-1][1].zone_distance_left - 1000.) < 20., lost
      log = self.dropout(make(site(limit=60, avg_zone=1)), 60, lost, 1000.)
      assert log[-1][1].zone_may_continue, lost

  def test_alert_goes_on_when_a_sign_hands_over(self):
    for gap in (3., 30., 120.):
      for limit in (40, 50, 0):
        log = drive(make(site(limit=50), site(north=-gap, limit=limit, confidence=Confidence.sign)), 48, end=-20.)
        assert count_alerts(log, CameraAlert.ahead) == 1
        assert abs(sum(s.alert == CameraAlert.ahead for _, s in log) * DT - 4.) < 0.5, (gap, limit)

  def test_freeway_limit_next_to_street_camera(self):
    tracker = make(site(limit=80, freeway=1, heading=0, exact=1, confidence=Confidence.announce), site(north=-188., east=13., limit=60))
    log = drive(tracker, 95)
    assert {s.limit_kph for _, s in log if s.camera_ahead and s.distance < 180.} == {80}
    near = [s.limit_kph for n, s in log if -380. < n < -200. and s.camera_ahead]
    assert near and set(near) == {80}

  def test_next_camera_is_announced(self):
    log = drive(make(site(north=-400.), site(north=200., limit=50)), 48)
    assert count_alerts(log, CameraAlert.ahead) == 2

  def test_second_trip(self):
    tracker = make(site())
    for trip in range(2):
      assert count_alerts(drive(tracker, 60, t0=1000. * trip, end=1500.), CameraAlert.ahead) == 1

  def test_stop_and_go(self):
    # waiting at a light keeps the camera, and doesn't announce it again
    tracker = make(site())
    drive(tracker, 50, end=-150.)
    for k in range(100):
      s = tracker.update(100. + k * DT, LAT - 150. / METERS_PER_DEG, LON, 0., 0.)
      assert s.camera_ahead and s.alert == CameraAlert.none
    assert count_alerts(drive(tracker, 50, start=-150., t0=200.), CameraAlert.ahead) == 0


class TestCamerad(OpenpilotTestCase):
  @staticmethod
  def gps(north=-200., **kwargs):
    msg = messaging.new_message('gpsLocationSP').gpsLocationSP
    values = {"latitude": LAT + north / METERS_PER_DEG, "longitude": LON, "speed": 20., "bearingDeg": 0., "horizontalAccuracy": 3.,
              "hasFix": True, "fused": True} | kwargs
    for k, v in values.items():
      setattr(msg, k, v)
    return msg

  def camerad(self, **kwargs):
    return SpeedCamerad(CameraDatabase.from_rows([site(**kwargs)]))

  def test_message(self):
    msg = self.camerad(limit=60).update(0., self.gps(), True)
    camera = msg.speedCameraSP
    assert msg.valid and camera.cameraAhead and camera.overspeed
    assert abs(camera.distance - 200.) < 1. and abs(camera.speedLimit - 60 / 3.6) < 1e-3
    assert [e.name for e in camera.events] == ['speedCameraAhead']
    assert all(e.permanent for e in camera.events)  # also shown while not engaged

  def test_bad_gps(self):
    for valid, kwargs in ((False, {}), (True, {"hasFix": False}), (True, {"horizontalAccuracy": 80.}),
                          (True, {"horizontalAccuracy": 0., "fused": False})):
      msg = self.camerad().update(0., self.gps(**kwargs), valid)
      assert not msg.valid and not msg.speedCameraSP.cameraAhead and len(msg.speedCameraSP.events) == 0

  def test_paused_without_position(self):
    camerad = self.camerad()
    assert not camerad.update(0., self.gps(), True).speedCameraSP.paused
    assert not camerad.update(2., self.gps(), False).speedCameraSP.paused
    assert camerad.update(4., self.gps(), False).speedCameraSP.paused
    assert not camerad.update(5., self.gps(), True).speedCameraSP.paused

  def test_never_covers_a_driving_alert(self):
    from openpilot.selfdrive.selfdrived.alertmanager import AlertManager
    from openpilot.selfdrive.selfdrived.events import EVENTS
    from openpilot.cereal import log
    sm = {'speedCameraSP': self.camerad(limit=60).update(0., self.gps(), True).speedCameraSP}
    steer = cast(Any, EVENTS[log.OnroadEvent.EventName.steerSaturated][ET.WARNING])
    steer.alert_type = "steerSaturated/warning"
    for name in (EventNameSP.speedCameraAhead, EventNameSP.speedCameraOverspeed):
      am = AlertManager()
      camera = cast(Any, EVENTS_SP[name][ET.PERMANENT])(None, None, sm, True, 0, None)
      camera.alert_type = "camera"
      am.add_many(0, [steer])
      am.add_many(1, [steer, camera])  # the camera alert starts later
      am.process_alerts(1, set())
      assert am.current_alert.alert_text_1 == steer.alert_text_1

  def test_never_silences_a_driving_alert(self):
    from openpilot.cereal import log
    from openpilot.selfdrive.selfdrived.events import EVENTS, Alert, Priority
    from openpilot.selfdrive.ui.soundd import Soundd, sound_list

    none = log.SelfdriveState.AudibleAlert.none
    sm = {'speedCameraSP': self.camerad(limit=60).update(0., self.gps(), True).speedCameraSP}
    names = (EventNameSP.speedCameraAhead, EventNameSP.speedCameraOverspeed)
    cameras = [cast(Any, EVENTS_SP[n][ET.PERMANENT])(None, None, sm, True, 0, None).audible_alert for n in names]
    assert none not in cameras and len(set(cameras)) == 2

    others = [a for events in (EVENTS, {k: v for k, v in EVENTS_SP.items() if k not in names}) for e in events.values() for a in e.values()]
    for a in others:
      if isinstance(a, Alert) and a.audible_alert != none:
        assert a.audible_alert not in cameras and a.priority > Priority.LOWER, a

    class FakeSoundd(Soundd):
      def load_sounds(self):
        self.loaded_sounds = {k: np.ones(1000, dtype=np.float32) for k in sound_list}

    for camera in cameras:
      for sound in set(sound_list) - set(cameras):
        for played in (100, 2000):  # the camera's sound goes on, or is finished while its alert is still shown
          s = FakeSoundd()
          s.update_alert(camera)
          s.get_sound_data(played)
          s.update_alert(sound)
          assert s.current_alert == sound and s.current_sound_frame == 0
          # the driving alert can be shorter than its sound. A looping one is stopped at the end of the alert, as usual.
          s.get_sound_data(300)
          s.update_alert(camera)
          one_shot = sound_list[sound][1] is not None
          assert (s.current_alert, s.current_sound_frame) == ((sound, 300) if one_shot else (none, 0))
          s.get_sound_data(800)
          s.update_alert(camera)
          assert s.current_alert == camera

  def test_zone_message(self):
    zone = {"limit": 60, "heading": 0, "avg_zone": 1, "zone_end": 2000., "zone_length": 2000}
    camerad = self.camerad(**zone)
    assert camerad.update(0., self.gps(-20.), True).speedCameraSP.zoneLength == 2000.
    camerad.update(2., self.gps(20.), True)
    camera = camerad.update(12., self.gps(220.), True).speedCameraSP
    assert abs(camera.zoneAverageSpeed - 20.) < 0.1 and abs(camera.zoneDistanceLeft - 1800.) < 1. and camera.overspeed
    # a tunnel: the speed of the car is enough
    camera = camerad.update(22., self.gps(220.), False, v_ego=10.).speedCameraSP
    assert abs(camera.zoneAverageSpeed - 15.) < 0.1 and abs(camera.zoneDistanceLeft - 1700.) < 1.
    sm = {'speedCameraSP': self.camerad(**zone).update(0., self.gps(), True).speedCameraSP}
    assert speed_camera_ahead_alert(None, None, cast(Any, sm), True, 0, None).alert_text_2 == "200 m ahead, 2.0 km long"

  def test_raw_heading_is_ignored_when_slow(self):
    camerad = self.camerad()
    assert camerad.update(0., self.gps(fused=False), True).speedCameraSP.cameraAhead
    assert camerad.update(1., self.gps(fused=False, speed=0., bearingDeg=170.), True).speedCameraSP.cameraAhead

  def test_alerts_only(self):
    # a speed camera must never be able to disengage, or to block engaging
    for name in (EventNameSP.speedCameraAhead, EventNameSP.speedCameraOverspeed):
      assert set(EVENTS_SP[name]) == {ET.PERMANENT}

  def test_alert_text(self):
    sm = {'speedCameraSP': self.camerad(limit=60, avg_zone=1).update(0., self.gps(), True).speedCameraSP}
    alert = speed_camera_ahead_alert(None, None, cast(Any, sm), True, 0, None)
    assert (alert.alert_text_1, alert.alert_text_2) == ("Average Speed Zone 60 km/h", "200 m ahead, may go on")


class TestData(OpenpilotTestCase):
  def test_freeway_traffic_within_the_limit(self):
    # never tell a driver on the freeway to slow down when within its limit, whatever else is listed around
    db = CameraDatabase.load()
    sites = np.flatnonzero(db.main_road & (db.confidence > Confidence.sign))
    assert len(sites) > 200
    wrong = []
    for i in sites:
      heading = 0. if np.isnan(db.heading_deg[i]) else math.radians(db.heading_deg[i])
      limit = int(db.limit_kph[i])
      for kph in {limit, limit - 5, *range(55, limit, 20)}:
        tracker = SpeedCameraTracker(db)
        for k, d in enumerate(np.arange(-500., 0., kph / 3.6)):
          latitude = db.latitude[i] + d * math.cos(heading) / METERS_PER_DEG
          longitude = db.longitude[i] + d * math.sin(heading) / METERS_PER_DEG / math.cos(math.radians(latitude))
          if tracker.update(float(k), latitude, longitude, math.degrees(heading) % 360., kph / 3.6).alert == CameraAlert.overspeed:
            wrong.append((db.ids[i], limit, kph))
            break
    assert not wrong, wrong

  def test_every_site_makes_a_message(self):
    # past every site, below and over its limit, and into every zone
    db = CameraDatabase.load()
    camerad = SpeedCamerad(db)
    t, zones = 0., 0
    for i in range(len(db)):
      heading = 0. if np.isnan(db.heading_deg[i]) else float(db.heading_deg[i])
      for speed in (max(db.limit_kph[i] - 5., 30.) / 3.6, max(db.limit_kph[i] + 10., 30.) / 3.6):
        for d in (-180., -5., 15., 40.):
          t += 1.
          h = math.radians(heading)
          latitude = db.latitude[i] + d * math.cos(h) / METERS_PER_DEG
          longitude = db.longitude[i] + d * math.sin(h) / METERS_PER_DEG / math.cos(math.radians(latitude))
          gps = TestCamerad.gps(latitude=float(latitude), longitude=float(longitude), speed=float(speed), bearingDeg=heading)
          camera = camerad.update(t, gps, True).speedCameraSP
          assert camera.cameraAhead or d > -180., db.ids[i]
          zones += camera.zoneAverageSpeed > 0
        t += 100.
    assert zones > 20

  def test_bundled_data(self):
    db = CameraDatabase.load()
    assert len(db) > 1500 and len(set(db.ids)) == len(db)
    assert np.all((db.latitude > 21.5) & (db.latitude < 26.5) & (db.longitude > 118.) & (db.longitude < 122.5))
    assert np.all((db.limit_kph >= 0) & (db.limit_kph <= 110))
    known = db.heading_deg[~np.isnan(db.heading_deg)]
    assert np.all((known >= 0) & (known < 360))
    zone = db.zone_length > 0
    assert zone.sum() > 20 and np.all(db.avg_zone[zone]) and np.array_equal(zone, ~np.isnan(db.zone_end_latitude))
    straight = np.hypot(*(to_plane(db.latitude, db.longitude) - to_plane(db.zone_end_latitude, db.zone_end_longitude))[zone].T)
    assert np.all(straight < db.zone_length[zone] * 1.1)
    assert all(c == Confidence.sign for i, c in zip(db.ids, db.confidence, strict=True) if i.startswith("osm_"))

  def test_convert(self):
    c = {"id": "a", "lat": 24., "lon": 121., "limit_kph": 50, "bearing_deg": 90., "type": 1, "source": "tw_npa", "freeway": False}
    rows = convert([c, c | {"id": "b", "source": "osm"}, c | {"id": "c", "bearing_deg": -1.}, c | {"id": "d", "lat": 0.}])
    assert [(r["id"], r["heading_deg"]) for r in rows] == [("a", 90), ("b", ""), ("c", "")]

  def test_osm_duplicates(self):
    c = {"lat": 24., "lon": 121., "limit_kph": 50, "bearing_deg": 90., "type": 1, "source": "tw_npa", "freeway": False}
    osm = {"source": "osm", "bearing_deg": -1.}
    def north(m):
      return {"lat": 24. + m / METERS_PER_DEG}
    rows = convert([c | {"id": "npa_a"},
                    c | osm | north(200.) | {"id": "osm_same"}, c | osm | north(200.) | {"id": "osm_unknown", "limit_kph": 0},
                    c | osm | north(80.) | {"id": "osm_old_limit", "limit_kph": 70},
                    c | osm | north(200.) | {"id": "osm_other", "limit_kph": 70}, c | osm | north(400.) | {"id": "osm_far"}])
    assert [r["id"] for r in drop_duplicates(rows)] == ["npa_a", "osm_other", "osm_far"]

  def test_official_list(self):
    def npa(i, north, **kwargs):
      return {"id": f"npa_{i}", "lat": 24. + north / METERS_PER_DEG, "lon": 121., "limit_kph": 50, "bearing_deg": -1., "type": 1, "source": "tw_npa",
              "freeway": False} | kwargs

    def official(i, north, to=None, **kwargs):
      return {"id": f"tw-{i}", "kind": "speed", "items": ["speed"], "lat": 24. + north / METERS_PER_DEG, "lng": 121., "limit": 50, "address": i,
              "status": "official", "dir": {"way": "unknown" if to is None else "one", "to": [] if to is None else [to], "width": 135}} | kwargs

    def county(north, limit, text=""):
      return {"file": "c.csv", "position": to_plane(24. + north / METERS_PER_DEG, 121.), "limit_kph": limit, "text": text}

    zone = {"start": [24.2, 121.], "end": [24.22, 121.], "length": 2300., "ends_checked": True, "poles": [{"lat": 24.2, "lng": 121., "limit": 60}]}
    points = [official("same", 0.), official("heading", 1000., to=90), official("county", 2000., limit=70), official("unsettled", 3000., limit=40),
              official("corrected", 4000., limit=60), official("contradiction", 5000., limit=60), official("opposite", 6000., to=180),
              official("new", 7000., to=10), official("other way", 7040., to=190), official("other limit", 7500., limit=40),
              official("unconfirmed", 8000.), official("pending", 9000., status="pending"),
              official("red", 10000., kind="enforcement", items=["red"]), official("zone", 0., lat=24.2, kind="zone", items=["average"], zone=zone, limit=None)]
    rows = convert([npa(k, k * 1000.) for k in range(6)] + [npa(6, 6000., bearing_deg=0.), npa("zone", 0., lat=24.2, type=2)])
    rows, report = add_official_list(rows, points, [county(4000., 60, "corrected"), county(5000., 60, "contradiction")],
                                     [county(2000., 70), county(5000., 50), county(7000., 50), county(7500., 70), county(99., 90, "other")], [], {})
    got = {r["id"]: r for r in rows}
    assert [got[f"npa_{k}"]["limit_kph"] for k in range(6)] == [50, 50, 70, 40, 60, 50]
    assert got["npa_1"]["heading_deg"] == 90 and got["npa_6"]["heading_deg"] == ""
    assert got["tw-new"]["confidence"] == Confidence.full and got["tw-unconfirmed"]["confidence"] == Confidence.announce
    # another camera for the other direction, and one that the county lists with another limit
    assert got["tw-other way"]["heading_deg"] == 190 and got["tw-other way"]["confidence"] == Confidence.full
    assert (got["tw-other limit"]["limit_kph"], got["tw-other limit"]["confidence"]) == (70, Confidence.announce)
    assert not {"tw-pending", "tw-red", "npa_zone"} & set(got)
    z = got["tw-zone"]
    assert (z["limit_kph"], z["heading_deg"], z["zone_length"], z["zone_end_latitude"]) == (50, 0, 2300, "24.220000")
    assert {r["what"] for r in report} == {"limit", "heading", "added", "zone"}

  def test_same_address_in_another_county(self):
    here = to_plane(24., 121.)
    record = {"file": "c.csv", "limit_kph": 60, "text": "某縣中山路與中正路口"}
    for north, expected in ((2000., (60, "c.csv")), (90000., None)):
      record["position"] = here + [0., north]
      assert county_limit(here, "中山路與中正路口", [record], []) == expected
      assert county_limit(here, "某縣中山路與中正路口", [], [record]) == expected

  def test_road_heading(self):
    # a road that first goes east, then north, with a sign every 100 m or every 500 m
    east, north = [(s, 0.) for s in range(0, 2000, 100)], [(2000., s) for s in range(0, 3001, 100)]
    for step in (1, 5):
      signs = {"台9": np.array([(1000. + 100 * k, *p) for k, p in enumerate(east + north)][::step])}
      start, end = np.array([500., 10.]), np.array([2000., 2500.])
      for a, b, expected in ((start, end, 90.), (end, start, 180.)):
        heading = road_heading(a, b, 4000., "某鄉臺9線1K至5K", signs)
        assert heading is not None and heading_error(heading, expected) < 1.
      assert road_heading(start + [0., 900.], end, 4000., "台9線", signs) is None
      assert road_heading(start, end, 4000., "台9甲線", signs) is None

  def test_carriageway_heading(self):
    # a route that goes south overall, but due west at the camera. Traffic drives on the right, so southbound is the northern one here.
    def way(i, pts):
      return {"type": "way", "id": i, "tags": {"ref": "1", "oneway": "yes"}, "geometry": [{"lat": a, "lon": b} for a, b in pts]}
    south = [(24.3, 121.1), (24.2, 121.1), (24.2, 121.0), (24.1, 121.0)]
    north = [(a - 0.0002, b + 0.0002) for a, b in reversed(south)]
    lines = build_carriageways([way(1, south[:2]), way(2, south[1:]), way(3, north)])
    assert len(lines) == 2

    camera = to_plane(24.1999, 121.05)
    southbound, northbound = (carriageway_heading(camera, nominal, lines) for nominal in (180., 0.))
    assert southbound is not None and abs(southbound - 270.) < 1.
    assert northbound is not None and abs(northbound - 90.) < 1.
    # a direction that was measured there, which is against the nominal one of the route on a stretch like this
    for direction, expected in ((280., 270.), (100., 90.), (200., 270.)):
      local = carriageway_heading(camera, direction, lines, local=True)
      assert local is not None and abs(local - expected) < 1.
    assert carriageway_heading(to_plane(24.21, 121.05), 180., lines) is None
