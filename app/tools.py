"""
Data-source layer for facility discovery.

DESIGN: no single free public API covers Assisted Living / Independent
Living / Memory Care / Home Health nationally — licensing is per-state.
SNF (skilled nursing) DOES have a real federal API: CMS Care Compare
(data.cms.gov / medicare.gov provider data). So this module is a small
plugin registry rather than one hardcoded integration:

  - CMSSNFDataSource   : real API shape, hits data.cms.gov (requires
                         open network egress; not reachable from this
                         sandbox, wired for production use).
  - MockALFDataSource  : deterministic fake data for AL/IL/Memory
                         Care/Home Health, clearly labeled as such.
                         Swap for a state licensing board scraper
                         (e.g. each state DOH publishes a facility
                         directory) or a paid vendor (e.g. NPI
                         registry + a data broker) in production.

fetch_facilities() merges both sources for a ZIP code.
"""
from __future__ import annotations
import hashlib
import math
import random
import requests
from dataclasses import dataclass, field
from typing import Literal

ServiceType = Literal["SNF", "IL", "AL", "Memory Care", "Home Health"]


@dataclass
class Facility:
    facility_id: str
    name: str
    zip_code: str
    address: str
    lat: float
    lon: float
    distance_miles: float
    beds: int
    avg_monthly_fee: float
    services: list[str] = field(default_factory=list)
    management: str | None = None
    acos: list[str] = field(default_factory=list)
    source: str = "unknown"


def _zip_centroid(zip_code: str) -> tuple[float, float]:
    """
    Deterministic pseudo-geocode for offline/demo use: hashes the ZIP into
    a stable lat/lon near the continental US. Replace with a real geocoder
    (e.g. Census Bureau geocoder API, or a bundled ZCTA centroid table) in
    production -- this exists purely so distance math is stable/testable
    without network access.
    """
    h = int(hashlib.sha256(zip_code.encode()).hexdigest(), 16)
    lat = 30 + (h % 1500) / 100.0        # ~30-45 N
    lon = -100 - ((h >> 16) % 3000) / 100.0  # ~ -100 to -130 W
    return lat, lon


def _haversine_miles(lat1, lon1, lat2, lon2) -> float:
    R = 3958.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


class CMSSNFDataSource:
    """Real integration shape for CMS Care Compare SNF provider data."""

    BASE_URL = "https://data.cms.gov/provider-data/api/1/datastore/query/4pq5-n9py/0"

    def fetch(self, zip_code: str) -> list[Facility]:
        try:
            resp = requests.get(
                self.BASE_URL,
                params={"conditions[0][property]": "zip_code",
                        "conditions[0][value]": zip_code,
                        "conditions[0][operator]": "="},
                timeout=8,
            )
            resp.raise_for_status()
            rows = resp.json().get("results", [])
        except Exception:
            # No egress in this sandbox, or API shape changed upstream.
            # Fail soft: SNF augmentation is optional, not required.
            return []

        clat, clon = _zip_centroid(zip_code)
        out = []
        for r in rows:
            lat, lon = float(r.get("latitude", clat)), float(r.get("longitude", clon))
            out.append(
                Facility(
                    facility_id=f"cms_{r.get('cms_certification_number_ccn', r.get('provider_name'))}",
                    name=r.get("provider_name", "Unknown SNF"),
                    zip_code=zip_code,
                    address=r.get("provider_address", ""),
                    lat=lat, lon=lon,
                    distance_miles=round(_haversine_miles(clat, clon, lat, lon), 1),
                    beds=int(r.get("number_of_certified_beds", 0) or 0),
                    avg_monthly_fee=0.0,  # CMS doesn't publish private-pay fees
                    services=["SNF"],
                    source="cms_care_compare",
                )
            )
        return out


class MockALFDataSource:
    """
    Deterministic synthetic AL/IL/Memory Care/Home Health facilities for a
    ZIP. Replace with a state licensing board integration in production.
    Explicitly labeled `source="mock"` so downstream consumers never
    mistake this for real data.
    """

    NAMES = ["Willow Creek", "Sunrise Manor", "Harborview", "Cedar Grove",
             "Maple Ridge", "The Fairways", "Golden Pond", "Autumn Leaves",
             "Brookdale Commons", "Heritage Place"]
    MGMT_COS = ["Brookdale Senior Living", "Sunrise Senior Living",
                "Atria Senior Living", "Five Star Senior Living",
                "Independently Operated"]
    ACOS = ["Longwood ACO", "Atrius Health ACO", "Beth Israel Lahey ACO",
            "Mass General Brigham ACO", "None on file"]
    SERVICE_POOL = ["IL", "AL", "Memory Care", "Home Health"]

    def fetch(self, zip_code: str, n: int = 8) -> list[Facility]:
        rng = random.Random(int(zip_code) if zip_code.isdigit() else hash(zip_code))
        clat, clon = _zip_centroid(zip_code)
        out = []
        for i in range(n):
            lat = clat + rng.uniform(-0.15, 0.15)
            lon = clon + rng.uniform(-0.15, 0.15)
            services = rng.sample(self.SERVICE_POOL, k=rng.randint(1, 3))
            out.append(
                Facility(
                    facility_id=f"mock_{zip_code}_{i}",
                    name=f"{rng.choice(self.NAMES)} at {zip_code}",
                    zip_code=zip_code,
                    address=f"{100+i*10} Example St, {zip_code}",
                    lat=lat, lon=lon,
                    distance_miles=round(_haversine_miles(clat, clon, lat, lon), 1),
                    beds=rng.randint(20, 180),
                    avg_monthly_fee=round(rng.uniform(3200, 8500), 0),
                    services=services,
                    management=rng.choice(self.MGMT_COS),
                    acos=[rng.choice(self.ACOS)],
                    source="mock",
                )
            )
        return out


def fetch_facilities(zip_code: str) -> list[Facility]:
    sources = [CMSSNFDataSource(), MockALFDataSource()]
    facilities: list[Facility] = []
    for s in sources:
        facilities.extend(s.fetch(zip_code))
    return facilities