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
from openpilot.sunnypilot.speed_camera.tracker import METERS_PER_DEG, CameraAlert, CameraState, SpeedCameraTracker
from openpilot.sunnypilot.speed_camera.update_data import add_official_list, build_carriageways, carriageway_heading, convert, drop_duplicates, to_plane

LAT, LON = 24.0, 121.0
DT = 0.2
EventNameSP = custom.OnroadEventSP.EventName


def site(north=0., east=0., limit=60, heading: float | str = "", avg_zone=0, freeway=0, exact=0, confidence=2, zone_end=None, zone_length=""):
  return {
    "id": f"{north}_{east}_{heading}", "limit_kph": limit, "heading_deg": heading, "heading_exact": exact, "avg_zone": avg_zone, "freeway": freeway,
    "confidence": confidence, "zone_length": zone_length,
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
    assert next(s for _, s in log if s.camera_ahead).zone_distance_left == 2000.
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

  def test_zone_message(self):
    zone = {"limit": 60, "heading": 0, "avg_zone": 1, "zone_end": 2000., "zone_length": 2000}
    camerad = self.camerad(**zone)
    assert camerad.update(0., self.gps(-20.), True).speedCameraSP.zoneDistanceLeft == 2000.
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
              "status": "official", "dir": {"way": "unknown" if to is None else "one", "to": [] if to is None else [to]}} | kwargs

    def county(north, limit, text=""):
      return {"file": "c.csv", "position": to_plane(24. + north / METERS_PER_DEG, 121.), "limit_kph": limit, "text": text}

    zone = {"start": [24.2, 121.], "end": [24.22, 121.], "length": 2300., "ends_checked": True, "poles": [{"lat": 24.2, "lng": 121., "limit": 60}]}
    points = [official("same", 0.), official("heading", 1000., to=90), official("county", 2000., limit=70), official("unsettled", 3000., limit=40),
              official("corrected", 4000., limit=60), official("contradiction", 5000., limit=60), official("opposite", 6000., to=180),
              official("new", 7000., to=10), official("unconfirmed", 8000.), official("pending", 9000., status="pending"),
              official("red", 10000., kind="enforcement", items=["red"]), official("zone", 0., lat=24.2, kind="zone", items=["average"], zone=zone, limit=None)]
    rows = convert([npa(k, k * 1000.) for k in range(6)] + [npa(6, 6000., bearing_deg=0.), npa("zone", 0., lat=24.2, type=2)])
    rows, report = add_official_list(rows, points, {"corrected": (60, "new list"), "contradiction": (60, "new list")},
                                     [county(2000., 70), county(5000., 50), county(7000., 50), county(99., 90, "other")], [])
    got = {r["id"]: r for r in rows}
    assert [got[f"npa_{k}"]["limit_kph"] for k in range(6)] == [50, 50, 70, 40, 60, 50]
    assert got["npa_1"]["heading_deg"] == 90 and got["npa_6"]["heading_deg"] == ""
    assert got["tw-new"]["confidence"] == Confidence.full and got["tw-unconfirmed"]["confidence"] == Confidence.announce
    assert not {"tw-pending", "tw-red", "npa_zone"} & set(got)
    z = got["tw-zone"]
    assert (z["limit_kph"], z["heading_deg"], z["zone_length"], z["zone_end_latitude"]) == (50, 0, 2300, "24.220000")
    assert {r["what"] for r in report} == {"limit", "heading", "added", "zone"}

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
    assert carriageway_heading(to_plane(24.21, 121.05), 180., lines) is None
