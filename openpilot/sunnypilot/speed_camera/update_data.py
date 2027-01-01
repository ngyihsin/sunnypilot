#!/usr/bin/env python3
"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
"""
Rebuilds data/taiwan.csv from the daily export of https://github.com/herizon1054/opview-osm
(National Police Agency open data, already cleaned up, plus OpenStreetMap). Run it on a PC and commit the result.

The roads are an Overpass export ("out geom") of the freeways and expressways: way[highway~"^(motorway|trunk)$"][oneway=yes].
They turn nominal directions such as "southbound" into the heading of the carriageway at the camera.

Usage: update_data.py [--cameras tw_cameras.json.gz] --roads roads.json [roads.json ...]
"""
import argparse
import csv
import gzip
import json
import math
import urllib.request
from collections import defaultdict

import numpy as np

from openpilot.sunnypilot.speed_camera.database import DATA_PATH, FIELDS
from openpilot.sunnypilot.speed_camera.tracker import METERS_PER_DEG, heading_error

URL = "https://github.com/herizon1054/opview-osm/releases/download/cameras/tw_cameras.json.gz"
MIN_SITES = 1500  # fewer than this means that the export is broken
BOUNDS = ((21.5, 26.5), (118.0, 122.5))  # latitude, longitude

REFERENCE_LATITUDE = 24.0
MIN_ROUTE_LENGTH = 5000.0  # m, shorter pieces don't tell which way the route goes
SNAP_DISTANCE = 60.0  # m
HEADING_BASE = 50.0  # m, on both sides of the camera

DUPLICATE_DISTANCE = 100.0  # m
DUPLICATE_DISTANCE_SAME_LIMIT = 250.0  # m, also when OSM has no limit


def to_plane(latitude, longitude) -> np.ndarray:
  """(east, north) in m. Taiwan is small enough for one plane."""
  return np.stack([np.asarray(longitude) * METERS_PER_DEG * math.cos(math.radians(REFERENCE_LATITUDE)),
                   np.asarray(latitude) * METERS_PER_DEG], axis=-1)


def bearing(vector: np.ndarray) -> float:
  return math.degrees(math.atan2(vector[0], vector[1])) % 360.0


def build_carriageways(ways: list[dict]) -> list[np.ndarray]:
  """Joins the one-way pieces of each route into lines in the direction of travel."""
  ways = list({w["id"]: w for w in ways if w["type"] == "way" and w["tags"].get("oneway") == "yes" and "ref" in w["tags"]}.values())
  points = {w["id"]: [(g["lat"], g["lon"]) for g in w["geometry"]] for w in ways}
  starts = defaultdict(list)
  for w in ways:
    starts[(w["tags"]["ref"], points[w["id"]][0])].append(w)
  ends = {(w["tags"]["ref"], points[w["id"]][-1]) for w in ways}

  lines, used = [], set()
  # begin with the pieces that nothing leads to
  for way in sorted(ways, key=lambda w: (w["tags"]["ref"], points[w["id"]][0]) in ends):
    joined: list[tuple[float, float]] = []
    piece: dict | None = way
    while piece is not None and piece["id"] not in used:
      used.add(piece["id"])
      joined += points[piece["id"]]
      piece = next((w for w in starts[(piece["tags"]["ref"], joined[-1])] if w["id"] not in used), None)
    if joined:
      line = to_plane(*np.array(joined).T)
      line = line[np.r_[True, np.any(np.diff(line, axis=0) != 0, axis=1)]]
      if len(line) > 1 and np.hypot(*(line[-1] - line[0])) > MIN_ROUTE_LENGTH:
        lines.append(line)
  return lines


def carriageway_heading(position: np.ndarray, nominal: float, lines: list[np.ndarray]) -> float | None:
  """Heading at the camera, of the closest carriageway whose route goes in the nominal direction."""
  best, heading = SNAP_DISTANCE, None
  for line in lines:
    if heading_error(np.array(bearing(line[-1] - line[0])), nominal) >= 90.0:
      continue
    a, d = line[:-1], np.diff(line, axis=0)
    length = np.hypot(*d.T)
    u = np.clip(np.sum((position - a) * d, axis=1) / length ** 2, 0.0, 1.0)
    dist = np.hypot(*(a + u[:, None] * d - position).T)
    i = int(np.argmin(dist))
    if dist[i] < best:
      along = np.r_[0.0, np.cumsum(length)]
      s = along[i] + u[i] * length[i]
      p = [np.array([np.interp(s + o, along, line[:, k]) for k in (0, 1)]) for o in (-HEADING_BASE, HEADING_BASE)]
      best, heading = dist[i], bearing(p[1] - p[0])
  return heading


def drop_duplicates(rows: list[dict]) -> list[dict]:
  """Drops the OSM record of a camera that the police list too. It has no direction, so it would warn the opposite traffic."""
  police = [r for r in rows if not r["id"].startswith("osm_")]
  if not police:
    return rows
  positions = to_plane([float(r["latitude"]) for r in police], [float(r["longitude"]) for r in police])
  limits = np.array([r["limit_kph"] for r in police])

  def is_duplicate(r: dict) -> bool:
    dist = np.hypot(*(positions - to_plane(float(r["latitude"]), float(r["longitude"]))).T)
    same_limit = (limits == r["limit_kph"]) | (limits == 0) | (r["limit_kph"] == 0)
    return bool(np.any(dist < np.where(same_limit, DUPLICATE_DISTANCE_SAME_LIMIT, DUPLICATE_DISTANCE)))

  return [r for r in rows if not (r["id"].startswith("osm_") and is_duplicate(r))]


def convert(cameras: list[dict], carriageways: list[np.ndarray] | None = None) -> list[dict]:
  rows = []
  for c in cameras:
    lat, lon = float(c["lat"]), float(c["lon"])
    if not (BOUNDS[0][0] <= lat <= BOUNDS[0][1] and BOUNDS[1][0] <= lon <= BOUNDS[1][1]):
      continue
    # OSM's direction tag may mean where the camera looks, which is against the traffic. Don't trust it.
    known_heading = c["source"] == "tw_npa" and c["bearing_deg"] >= 0
    exact = carriageway_heading(to_plane(lat, lon), c["bearing_deg"], carriageways or []) if known_heading and c["freeway"] else None
    rows.append({
      "id": c["id"],
      "latitude": f"{lat:.6f}",
      "longitude": f"{lon:.6f}",
      "limit_kph": int(c["limit_kph"]),
      "heading_deg": round(c["bearing_deg"] if exact is None else exact) % 360 if known_heading else "",
      "heading_exact": int(exact is not None),
      "avg_zone": int(c["type"] == 2),
      "freeway": int(c["freeway"]),
    })
  return sorted(drop_duplicates(rows), key=lambda r: r["id"])


def main():
  parser = argparse.ArgumentParser(description="Rebuild the bundled speed camera data")
  parser.add_argument("--cameras", help="local tw_cameras.json.gz, instead of downloading it")
  parser.add_argument("--roads", nargs="+", required=True, help="Overpass exports of the freeways and expressways")
  args = parser.parse_args()

  if args.cameras:
    with open(args.cameras, "rb") as f:
      raw = f.read()
  else:
    with urllib.request.urlopen(URL, timeout=60) as r:
      raw = r.read()

  ways = []
  for path in args.roads:
    with open(path, encoding="utf-8") as f:
      ways += json.load(f)["elements"]

  export = json.loads(gzip.decompress(raw))
  rows = convert(export["cameras"], build_carriageways(ways))
  if len(rows) < MIN_SITES:
    raise SystemExit(f"only {len(rows)} sites, keeping the current data")

  with open(DATA_PATH, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
  print(f"wrote {len(rows)} sites, {sum(r['heading_exact'] for r in rows)} with an exact heading, exported {export['generated_at']}")


if __name__ == "__main__":
  main()
