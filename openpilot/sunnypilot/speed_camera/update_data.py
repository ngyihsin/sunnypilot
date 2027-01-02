#!/usr/bin/env python3
"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
"""
Rebuilds data/taiwan.csv. Run it on a PC and commit the result. It compares these sources site by site:
- the daily export of https://github.com/herizon1054/opview-osm: National Police Agency (NPA) open data, already cleaned up,
  plus OpenStreetMap
- https://github.com/shuili1013/Pamogug: the lists of the NPA, the freeway police and the counties, merged. Only its data is used:
  patch/patches/src/main/resources/tw_points/official.points and patch/tools/camera_points/corrections.json
- the original files of the freeway police and the counties from data.gov.tw (csv), to settle what the two disagree on
- the kilometre signs of the provincial highways (https://data.gov.tw/dataset/7040), for the direction of the road at the start of a zone

The roads are an Overpass export ("out geom") of the freeways and expressways: way[highway~"^(motorway|trunk)$"][oneway=yes].
They turn nominal directions such as "southbound" into the heading of the carriageway at the camera.

Usage: update_data.py [--cameras tw_cameras.json.gz] --roads roads.json [...] --points official.points --corrections corrections.json
                      --county county.csv [...] --signs signs.csv [--report report.csv]
"""
import argparse
import csv
import gzip
import io
import itertools
import json
import math
import os
import re
import urllib.request
from collections import defaultdict

import numpy as np

from openpilot.sunnypilot.speed_camera.database import DATA_PATH, FIELDS, Confidence
from openpilot.sunnypilot.speed_camera.tracker import METERS_PER_DEG, heading_error

URL = "https://github.com/herizon1054/opview-osm/releases/download/cameras/tw_cameras.json.gz"
MIN_SITES = 1500  # fewer than this means that the export is broken
BOUNDS = ((21.5, 26.5), (118.0, 122.5))  # latitude, longitude

REFERENCE_LATITUDE = 24.0
MIN_ROUTE_LENGTH = 5000.0  # m, shorter pieces don't tell which way the route goes
SNAP_DISTANCE = 60.0  # m
HEADING_BASE = 50.0  # m, on both sides of the camera

SAME_POLE_DISTANCE = 15.0  # m, between the records of two lists
MATCH_DISTANCE = 100.0  # m, a site this close is not a new one
CONFIRM_DISTANCE = 60.0  # m
SAME_ADDRESS_DISTANCE = 5000.0  # m, for one address in two lists. Street names repeat all over the country.
SIGN_DISTANCE = 200.0  # m, from an end of a zone to the closest kilometre sign
SIGN_SPACING = (150.0, 600.0)  # m, there is a sign every 100 m or every 500 m
FREEWAY = re.compile(r"國道|高速公路|快速道路|快速公路")
# a ramp, or a street next to or below the freeway, that is listed as the freeway
NOT_MAIN_ROAD = re.compile(r"匝道|聯絡道|橋下|高架下|高架道下|平面|巷口|路口處|與.*路口")
MIN_MAIN_ROAD_LIMIT = 60  # km/h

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


def carriageway_heading(position: np.ndarray, direction: float, lines: list[np.ndarray], local: bool = False) -> float | None:
  """Heading at the camera, of the closest carriageway that goes in the direction: its route as a whole, or right there if local."""
  best, heading = SNAP_DISTANCE, None
  for line in lines:
    if not local and heading_error(np.array(bearing(line[-1] - line[0])), direction) >= 90.0:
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
      here = bearing(p[1] - p[0])
      if not local or heading_error(np.array(here), direction) < 90.0:
        best, heading = dist[i], here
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
  """The NPA and OSM sites of opview-osm"""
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
      "freeway": int(c["freeway"]), "main_road": int(c["freeway"] and NOT_MAIN_ROAD.search(c.get("road", "")) is None),
      "confidence": int(Confidence.full if c["source"] == "tw_npa" else Confidence.sign),
      "zone_end_latitude": "", "zone_end_longitude": "", "zone_length": "",
    })
  return rows


def read_county_files(paths: list[str]) -> list[dict]:
  """Sites with a speed limit from the original files. Every agency names its columns differently, so look at the values."""
  sites = []
  for path in paths:
    with open(path, "rb") as f:
      raw = f.read()
    try:
      text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
      text = raw.decode("cp950", errors="replace")
    for row in csv.DictReader(io.StringIO(text)):
      values = {k: v.strip() for k, v in row.items() if k and isinstance(v, str)}
      numbers = [float(v) for v in values.values() if re.fullmatch(r"\d{2,3}\.\d{3,}", v)]
      lat = next((n for n in numbers if BOUNDS[0][0] < n < BOUNDS[0][1]), None)
      lon = next((n for n in numbers if BOUNDS[1][0] < n < BOUNDS[1][1]), None)
      limit = next((re.search(r"\d{2,3}", v) for k, v in values.items() if "速限" in k or "limit" in k.lower()), None)
      if lat is not None and lon is not None and limit:
        sites.append({"file": os.path.basename(path), "position": to_plane(lat, lon), "limit_kph": int(limit.group()), "text": " ".join(values.values())})
  return sites


def is_main_road(address: str) -> int:
  return int(FREEWAY.search(address) is not None and NOT_MAIN_ROAD.search(address) is None)


def normal_address(address: str) -> str:
  return re.sub(r"[\s()（）,，、]", "", address).replace("臺", "台")


def read_signs(path: str) -> dict[str, np.ndarray]:
  """Kilometre signs of each provincial highway: (m along the road, east, north), in order"""
  with open(path, encoding="cp950", errors="replace") as f:
    rows = list(csv.DictReader(f))
  signs = defaultdict(list)
  for row in rows:
    at = re.fullmatch(r"(\d+)K\+(\d+)", row["起點樁號"] or "")
    try:
      lat, lon = float(row["坐標-N-WGS84"]), float(row["坐標-E-WGS84"])
    except (TypeError, ValueError):
      continue
    if at:
      signs[row["公路編號"]].append((int(at[1]) * 1000 + int(at[2]), *to_plane(lat, lon)))
  return {road: np.array(sorted(s)) for road, s in signs.items()}


def road_heading(start: np.ndarray, end: np.ndarray, length: float, address: str, signs: dict[str, np.ndarray]) -> float | None:
  """Direction of the road at the start of a zone. On a mountain road it has little to do with where the end is."""
  road = re.search(r"台\d+[甲乙丙丁戊]?(?=線)", address.replace("臺", "台"))
  if road is None or road.group() not in signs:
    return None
  at, positions = signs[road.group()][:, 0], signs[road.group()][:, 1:]
  from_start, from_end = np.hypot(*(positions - start).T), np.hypot(*(positions - end).T)
  i = int(np.argmin(from_start))
  from_end = np.where(np.abs(at - at[i]) < length * 1.5, from_end, np.inf)  # some numbers are used twice
  j = int(np.argmin(from_end))
  if max(from_start[i], from_end[j]) > SIGN_DISTANCE or at[i] == at[j]:
    return None
  for spacing in SIGN_SPACING:
    beside = (np.abs(at - at[i]) <= spacing) & (from_start < spacing + SIGN_DISTANCE)
    if np.ptp(at[beside]) > spacing / 2:
      slope = np.polyfit(at[beside] - at[i], positions[beside], 1)[0]
      return bearing(slope * np.sign(at[j] - at[i]))
  return None


def county_limit(position: np.ndarray, address: str, county: list[dict], corrections: list[dict]) -> tuple[int, str] | None:
  """The limit that the county or the freeway police list for this site, and where that is from. None if they disagree too."""
  found = {(s["limit_kph"], s["file"]) for s in county
           if (dist := np.hypot(*(s["position"] - position))) < CONFIRM_DISTANCE or
           (dist < SAME_ADDRESS_DISTANCE and normal_address(address) in normal_address(s["text"]))}
  found |= {(c["limit_kph"], c["file"]) for c in corrections
            if c["text"] == address and np.hypot(*(c["position"] - position)) < SAME_ADDRESS_DISTANCE}
  return min(found) if len({limit for limit, _ in found}) == 1 else None


def add_official_list(rows: list[dict], points: list[dict], corrections: list[dict], county: list[dict],
                      carriageways: list[np.ndarray], signs: dict[str, np.ndarray]) -> tuple[list[dict], list[dict]]:
  """Merges the official lists into the rows. Returns them and a report of what was changed or can't be confirmed."""
  report: list[dict] = []

  def note(row_id: str, what: str, old, new, source: str, address: str) -> None:
    report.append({"id": row_id, "what": what, "old": old, "new": new, "source": source, "address": address})

  def in_force(p: dict) -> bool:
    return p["status"] != "pending" and bool({"speed", "average"} & set(p["items"]) or p["kind"] in ("speed", "zone"))

  points = [p for p in points if in_force(p)]
  zones = [p for p in points if p["kind"] == "zone" and p["zone"].get("ends_checked")]
  singles = [p for p in points if p not in zones]
  positions = to_plane([p["lat"] for p in singles], [p["lng"] for p in singles])
  poles = to_plane([q["lat"] for z in zones for q in z["zone"]["poles"]], [q["lng"] for z in zones for q in z["zone"]["poles"]])
  pole_limits = [q.get("limit") for z in zones for q in z["zone"]["poles"]]
  merged, zone_limits = [], defaultdict(set)

  for row in rows:
    here = to_plane(float(row["latitude"]), float(row["longitude"]))
    if row["id"].startswith("osm_"):
      merged.append(row)
      continue
    if row["avg_zone"] and len(poles):
      dist = np.hypot(*(poles - here).T)
      if dist.min() < MATCH_DISTANCE:  # replaced by the zone with both ends
        zone_limits[int(np.argmin(dist))].add(row["limit_kph"])
        continue
    dist = np.hypot(*(positions - here).T)
    same = [singles[i] for i in np.flatnonzero(dist < SAME_POLE_DISTANCE)]
    row = dict(row)

    limits = {p["limit"] for p in same if p.get("limit")}
    if limits and row["limit_kph"] not in limits:
      address = same[0]["address"]
      settled = county_limit(here, address, county, corrections)
      new, source = settled if settled is not None else (min(limits | {row["limit_kph"]} - {0}), "lower of the two")
      note(row["id"], "limit", row["limit_kph"], new, source, address)
      row["limit_kph"] = new

    headings = {p["dir"]["to"][0] if p["dir"]["way"] == "one" and p["dir"]["to"] else None for p in same}
    known = [h for h in headings if h is not None]
    if known and len(known) == len(headings):
      if row["heading_deg"] == "" and len(known) == 1:
        row["heading_deg"] = round(known[0]) % 360
        note(row["id"], "heading", "", row["heading_deg"], "official list", same[0]["address"])
      elif row["heading_deg"] != "" and not row["heading_exact"] and all(heading_error(h, row["heading_deg"]) > 90.0 for h in known):
        note(row["id"], "heading", row["heading_deg"], "", "sources disagree, warn both directions", same[0]["address"])
        row["heading_deg"] = ""
    merged.append(row)

  ours = [r for r in merged if not r["id"].startswith("osm_")]
  our_positions = to_plane([float(r["latitude"]) for r in ours], [float(r["longitude"]) for r in ours])
  for p, here in zip(singles, positions, strict=True):
    heading = p["dir"]["to"][0] if p["dir"]["way"] == "one" and p["dir"]["to"] else ""
    exact = None
    if heading != "" and FREEWAY.search(p["address"]):
      # a wide direction is a compass point from the text and nominal for the route, a narrower one was measured on the road
      exact = carriageway_heading(here, heading, carriageways, local=p["dir"]["width"] < 135)
    heading = heading if exact is None else exact  # the road can bend far from the nominal direction of the route
    near = [r["heading_deg"] for r in itertools.compress(ours, np.hypot(*(our_positions - here).T) < MATCH_DISTANCE)] if ours else []
    # a camera for the other direction is another one
    if any(heading == "" or h == "" or heading_error(h, float(heading)) <= 90.0 for h in near):
      continue
    limit = p.get("limit") or 0
    listed = {s["limit_kph"] for s in county if np.hypot(*(s["position"] - here)) < CONFIRM_DISTANCE}
    confirmed = limit in listed
    if listed and not confirmed:
      settled = county_limit(here, p["address"], county, corrections)
      new, source = settled if settled is not None else (min(listed | {limit} - {0}), "lower of the two")
      note(p["id"], "limit", limit, new, source, p["address"])
      limit = new
    merged.append({
      "id": p["id"], "latitude": f"{p['lat']:.6f}", "longitude": f"{p['lng']:.6f}", "limit_kph": limit,
      "heading_deg": round(heading) % 360 if heading != "" else "", "heading_exact": int(exact is not None),
      "avg_zone": int(p["kind"] == "zone"), "freeway": int(bool(FREEWAY.search(p["address"]))), "main_road": is_main_road(p["address"]),
      "confidence": int(Confidence.full if confirmed and not p.get("active") else Confidence.announce),
      "zone_end_latitude": "", "zone_end_longitude": "", "zone_length": "",
    })
    note(p["id"], "added", "", "confirmed" if confirmed else "not confirmed, announced only", "official list", p["address"])

  first_pole = 0
  for z in zones:
    (lat, lon), (end_lat, end_lon) = z["zone"]["start"], z["zone"]["end"]
    its_poles = range(first_pole, first_pole + len(z["zone"]["poles"]))
    first_pole = its_poles.stop
    limits = {z["limit"]} if z.get("limit") else {n for i in its_poles for n in (pole_limits[i], *zone_limits[i]) if n}
    across = to_plane(end_lat, end_lon) - to_plane(lat, lon)
    length = max(z["zone"]["length"], float(np.hypot(*across)))  # the published length can be a bit short for the positions
    heading = road_heading(to_plane(lat, lon), to_plane(end_lat, end_lon), length, z["address"], signs)
    merged.append({
      "id": z["id"], "latitude": f"{lat:.6f}", "longitude": f"{lon:.6f}", "limit_kph": min(limits, default=0),
      "heading_deg": round(bearing(across) if heading is None else heading) % 360, "heading_exact": 0,
      "avg_zone": 1, "freeway": int(bool(FREEWAY.search(z["address"]))), "main_road": is_main_road(z["address"]), "confidence": int(Confidence.full),
      "zone_end_latitude": f"{end_lat:.6f}", "zone_end_longitude": f"{end_lon:.6f}", "zone_length": round(length),
    })
    note(z["id"], "zone", "", f"{length:.0f} m, heading {'of the road' if heading is not None else 'from start to end'}", "official list", z["address"])
  return merged, report


def main():
  parser = argparse.ArgumentParser(description="Rebuild the bundled speed camera data")
  parser.add_argument("--cameras", help="local tw_cameras.json.gz, instead of downloading it")
  parser.add_argument("--roads", nargs="+", required=True, help="Overpass exports of the freeways and expressways")
  parser.add_argument("--points", required=True, help="official.points of Pamogug")
  parser.add_argument("--corrections", required=True, help="corrections.json of Pamogug")
  parser.add_argument("--county", nargs="+", required=True, help="original csv files of the freeway police and the counties")
  parser.add_argument("--signs", required=True, help="kilometre signs of the provincial highways (csv)")
  parser.add_argument("--report", help="write what was changed, added or can't be confirmed to this csv")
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
  carriageways = build_carriageways(ways)
  with gzip.open(args.points) as f:
    points = json.load(f)["points"]
  with open(args.corrections, encoding="utf-8") as f:
    corrections = [{"file": " ".join(c["sources"]), "position": to_plane(float(c["of"][2]), float(c["of"][1])),
                    "limit_kph": int(c["limit"]), "text": c["of"][3]}
                   for c in json.load(f)["changes"] if c.get("limit") and c.get("sources")]
  rows, report = add_official_list(convert(export["cameras"], carriageways), points, corrections, read_county_files(args.county), carriageways,
                                   read_signs(args.signs))
  rows = sorted(drop_duplicates(rows), key=lambda r: r["id"])
  for r in rows:
    if r["limit_kph"] < MIN_MAIN_ROAD_LIMIT:
      r["main_road"] = 0
  if len(rows) < MIN_SITES:
    raise SystemExit(f"only {len(rows)} sites, keeping the current data")

  with open(DATA_PATH, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
  if args.report:
    with open(args.report, "w", encoding="utf-8-sig", newline="") as f:
      report_writer = csv.DictWriter(f, ("id", "what", "old", "new", "source", "address"), lineterminator="\n")
      report_writer.writeheader()
      report_writer.writerows(report)
  print(f"wrote {len(rows)} sites, {sum(r['heading_exact'] for r in rows)} with an exact heading, exported {export['generated_at']}")


if __name__ == "__main__":
  main()
