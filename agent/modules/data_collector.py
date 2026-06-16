"""
Real-time multi-source data collector.
Sources: OpenMeteo API, USGS Earthquake, NASA FIRMS (wildfires), GDACS RSS, ReliefWeb.
All network calls are async and run concurrently.
"""
import asyncio
import aiohttp
import xml.etree.ElementTree as ET
import re
import math
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

logger = logging.getLogger(__name__)

OPENMETEO_URL = "https://api.open-meteo.com/v1/forecast"
USGS_EARTHQUAKE_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
NASA_FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
GDACS_RSS_URL = "https://www.gdacs.org/xml/rss.xml"
RELIEFWEB_URL = "https://api.reliefweb.int/v1/reports"


@dataclass
class WeatherData:
    latitude: float
    longitude: float
    timestamp: datetime
    temperature_max: float
    temperature_min: float
    temperature_current: float
    precipitation: float         # mm/day
    wind_speed: float            # m/s
    wind_direction: float        # degrees
    humidity: float              # %
    pressure: float              # hPa
    cloud_cover: float           # %
    uv_index: float
    visibility: float            # km
    hourly_temperature: list = field(default_factory=list)
    hourly_precipitation: list = field(default_factory=list)
    hourly_wind_speed: list = field(default_factory=list)
    forecast_days: list = field(default_factory=list)
    data_source: str = "OpenMeteo"


@dataclass
class EarthquakeData:
    earthquake_id: str
    magnitude: float
    depth_km: float
    latitude: float
    longitude: float
    timestamp: datetime
    location_description: str
    distance_km: float
    tsunami_risk: bool
    url: str
    data_source: str = "USGS"


@dataclass
class FireData:
    latitude: float
    longitude: float
    brightness: float    # Kelvin
    scan: float
    track: float
    acquisition_date: datetime
    confidence: str      # high/nominal/low
    frp: float           # fire radiative power MW
    distance_km: float
    data_source: str = "NASA_FIRMS"


@dataclass
class NewsItem:
    title: str
    description: str
    url: str
    published: datetime
    source: str
    severity: str        # green / orange / red (GDACS scale)
    event_type: str
    affected_countries: list = field(default_factory=list)


@dataclass
class CollectedData:
    latitude: float
    longitude: float
    query_time: datetime
    weather: Optional[WeatherData] = None
    earthquakes: list = field(default_factory=list)
    fires: list = field(default_factory=list)
    news_items: list = field(default_factory=list)
    satellite_imagery_available: bool = False
    collection_errors: list = field(default_factory=list)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


class DataCollector:
    """Async parallel data collector for weather, seismic, fire, and disaster news."""

    def __init__(self, config: dict, nasa_firms_api_key: str = ""):
        self.config = config
        self.nasa_firms_api_key = nasa_firms_api_key
        self._session: Optional[aiohttp.ClientSession] = None

    async def _session_(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.config.get("request_timeout_seconds", 30))
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()

    async def collect_all(self, latitude: float, longitude: float, radius_km: float = 500) -> CollectedData:
        """Fetch all data sources in parallel and return unified CollectedData."""
        result = CollectedData(
            latitude=latitude,
            longitude=longitude,
            query_time=datetime.now(timezone.utc),
        )
        tasks = [
            self._collect_weather(latitude, longitude),
            self._collect_earthquakes(latitude, longitude, radius_km),
            self._collect_fires(latitude, longitude, radius_km),
            self._collect_gdacs_news(),
            self._collect_reliefweb_news(),
        ]
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)

        # Weather
        if isinstance(outcomes[0], Exception):
            result.collection_errors.append(f"Weather: {outcomes[0]}")
            logger.warning("Weather collection failed: %s", outcomes[0])
        else:
            result.weather = outcomes[0]

        # Earthquakes
        if isinstance(outcomes[1], Exception):
            result.collection_errors.append(f"Earthquakes: {outcomes[1]}")
        else:
            result.earthquakes = outcomes[1] or []

        # Fires
        if isinstance(outcomes[2], Exception):
            result.collection_errors.append(f"Fires: {outcomes[2]}")
        else:
            result.fires = outcomes[2] or []

        # GDACS
        if isinstance(outcomes[3], Exception):
            result.collection_errors.append(f"GDACS: {outcomes[3]}")
        else:
            result.news_items.extend(outcomes[3] or [])

        # ReliefWeb
        if isinstance(outcomes[4], Exception):
            result.collection_errors.append(f"ReliefWeb: {outcomes[4]}")
        else:
            result.news_items.extend(outcomes[4] or [])

        return result

    # ------------------------------------------------------------------
    # OpenMeteo weather
    # ------------------------------------------------------------------
    async def _collect_weather(self, lat: float, lon: float) -> Optional[WeatherData]:
        session = await self._session_()
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "temperature_2m,precipitation,wind_speed_10m,relative_humidity_2m,cloud_cover,visibility",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max,wind_direction_10m_dominant,uv_index_max,precipitation_probability_max",
            "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m,cloud_cover,pressure_msl,visibility",
            "wind_speed_unit": "ms",
            "timezone": "auto",
            "forecast_days": 7,
        }
        async with session.get(OPENMETEO_URL, params=params) as resp:
            resp.raise_for_status()
            data = await resp.json()

        current = data.get("current", {})
        daily = data.get("daily", {})
        hourly = data.get("hourly", {})

        forecast_days = []
        dates = daily.get("time", [])
        for i, date in enumerate(dates[:7]):
            forecast_days.append({
                "date": date,
                "temp_max": (daily.get("temperature_2m_max") or [None] * 7)[i],
                "temp_min": (daily.get("temperature_2m_min") or [None] * 7)[i],
                "precipitation": (daily.get("precipitation_sum") or [0] * 7)[i],
                "wind_max": (daily.get("wind_speed_10m_max") or [0] * 7)[i],
                "wind_direction": (daily.get("wind_direction_10m_dominant") or [0] * 7)[i],
                "uv_index": (daily.get("uv_index_max") or [0] * 7)[i],
                "precip_prob": (daily.get("precipitation_probability_max") or [0] * 7)[i],
            })

        return WeatherData(
            latitude=lat,
            longitude=lon,
            timestamp=datetime.now(timezone.utc),
            temperature_max=(daily.get("temperature_2m_max") or [current.get("temperature_2m", 20)])[0],
            temperature_min=(daily.get("temperature_2m_min") or [current.get("temperature_2m", 10)])[0],
            temperature_current=current.get("temperature_2m", 15.0),
            precipitation=(daily.get("precipitation_sum") or [0.0])[0],
            wind_speed=current.get("wind_speed_10m", 0.0),
            wind_direction=current.get("wind_direction_10m", 0.0),
            humidity=current.get("relative_humidity_2m", 50.0),
            pressure=current.get("pressure_msl", 1013.0),
            cloud_cover=current.get("cloud_cover", 0.0),
            uv_index=(daily.get("uv_index_max") or [0.0])[0],
            visibility=current.get("visibility", 10000.0) / 1000.0,
            hourly_temperature=(hourly.get("temperature_2m") or [])[:48],
            hourly_precipitation=(hourly.get("precipitation") or [])[:48],
            hourly_wind_speed=(hourly.get("wind_speed_10m") or [])[:48],
            forecast_days=forecast_days,
        )

    # ------------------------------------------------------------------
    # USGS Earthquake
    # ------------------------------------------------------------------
    async def _collect_earthquakes(self, lat: float, lon: float, radius_km: float) -> list:
        session = await self._session_()
        start_time = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d")
        params = {
            "format": "geojson",
            "starttime": start_time,
            "latitude": lat,
            "longitude": lon,
            "maxradiuskm": min(radius_km, 20001),
            "minmagnitude": self.config.get("earthquake_min_magnitude", 3.0),
            "orderby": "magnitude",
            "limit": self.config.get("max_earthquakes", 20),
        }
        async with session.get(USGS_EARTHQUAKE_URL, params=params) as resp:
            resp.raise_for_status()
            data = await resp.json()

        earthquakes = []
        for feature in data.get("features", []):
            props = feature.get("properties", {})
            coords = feature.get("geometry", {}).get("coordinates", [0, 0, 0])
            eq_lat, eq_lon = coords[1], coords[0]
            depth = coords[2] if len(coords) > 2 else 0.0
            dist = _haversine_km(lat, lon, eq_lat, eq_lon)
            ts = props.get("time", 0)
            eq_time = datetime.fromtimestamp(ts / 1000, tz=timezone.utc) if ts else datetime.now(timezone.utc)
            mag = props.get("mag") or 0.0
            earthquakes.append(EarthquakeData(
                earthquake_id=feature.get("id", ""),
                magnitude=mag,
                depth_km=depth,
                latitude=eq_lat,
                longitude=eq_lon,
                timestamp=eq_time,
                location_description=props.get("place", "Unknown location"),
                distance_km=dist,
                tsunami_risk=bool(props.get("tsunami")) or (mag >= 7.0 and depth < 70),
                url=props.get("url", ""),
            ))
        return earthquakes

    # ------------------------------------------------------------------
    # NASA FIRMS wildfire
    # ------------------------------------------------------------------
    async def _collect_fires(self, lat: float, lon: float, radius_km: float) -> list:
        if not self.nasa_firms_api_key:
            return []
        session = await self._session_()
        deg = radius_km / 111.0
        bbox = f"{lon - deg},{lat - deg},{lon + deg},{lat + deg}"
        url = f"{NASA_FIRMS_URL}/{self.nasa_firms_api_key}/VIIRS_SNPP_NRT/{bbox}/1"
        try:
            async with session.get(url) as resp:
                if resp.status in (401, 403):
                    logger.warning("NASA FIRMS: API key rejected (status %s)", resp.status)
                    return []
                resp.raise_for_status()
                text = await resp.text()
        except Exception as exc:
            logger.warning("NASA FIRMS fetch failed: %s", exc)
            return []

        fires = []
        lines = text.strip().splitlines()
        if len(lines) < 2:
            return []
        headers = [h.strip() for h in lines[0].split(",")]
        for line in lines[1:]:
            parts = line.split(",")
            if len(parts) < len(headers):
                continue
            row = dict(zip(headers, [p.strip() for p in parts]))
            try:
                f_lat = float(row.get("latitude", 0))
                f_lon = float(row.get("longitude", 0))
                acq_date = row.get("acq_date", "2026-01-01")
                acq_time_str = row.get("acq_time", "0000").zfill(4)
                acq_dt = datetime.strptime(f"{acq_date} {acq_time_str}", "%Y-%m-%d %H%M").replace(tzinfo=timezone.utc)
                fires.append(FireData(
                    latitude=f_lat,
                    longitude=f_lon,
                    brightness=float(row.get("bright_ti4", 300)),
                    scan=float(row.get("scan", 0)),
                    track=float(row.get("track", 0)),
                    acquisition_date=acq_dt,
                    confidence=row.get("confidence", "nominal"),
                    frp=float(row.get("frp", 0)),
                    distance_km=_haversine_km(lat, lon, f_lat, f_lon),
                ))
            except (ValueError, KeyError):
                continue
        return fires

    # ------------------------------------------------------------------
    # GDACS RSS disaster news
    # ------------------------------------------------------------------
    async def _collect_gdacs_news(self) -> list:
        session = await self._session_()
        try:
            async with session.get(GDACS_RSS_URL) as resp:
                resp.raise_for_status()
                text = await resp.text()
        except Exception as exc:
            logger.warning("GDACS RSS fetch failed: %s", exc)
            return []

        items = []
        try:
            root = ET.fromstring(text)
            ns = {"gdacs": "http://www.gdacs.org"}
            channel = root.find("channel")
            if not channel:
                return []
            for item_el in channel.findall("item")[:20]:
                title = item_el.findtext("title", "")
                desc = item_el.findtext("description", "")[:500]
                link = item_el.findtext("link", "")
                pub_str = item_el.findtext("pubDate", "")
                severity = (item_el.findtext("gdacs:alertlevel", "Green", ns) or "Green").lower()
                event_type = (item_el.findtext("gdacs:eventtype", "unknown", ns) or "unknown").lower()
                country = item_el.findtext("gdacs:country", "", ns) or ""
                try:
                    from email.utils import parsedate_to_datetime
                    pub_dt = parsedate_to_datetime(pub_str)
                except Exception:
                    pub_dt = datetime.now(timezone.utc)
                items.append(NewsItem(
                    title=title,
                    description=desc,
                    url=link,
                    published=pub_dt,
                    source="GDACS",
                    severity=severity,
                    event_type=event_type,
                    affected_countries=[country] if country else [],
                ))
        except ET.ParseError as exc:
            logger.warning("GDACS RSS XML parse error: %s", exc)
        return items

    # ------------------------------------------------------------------
    # ReliefWeb humanitarian news
    # ------------------------------------------------------------------
    async def _collect_reliefweb_news(self) -> list:
        session = await self._session_()
        cutoff = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%S+00:00")
        payload = {
            "query": {"value": "disaster flood earthquake storm cyclone wildfire", "fields": ["title", "body"]},
            "filter": {"field": "date.created", "value": {"from": cutoff}},
            "sort": [{"date.created": "desc"}],
            "limit": 10,
            "fields": {"include": ["title", "url", "date.created", "source.name", "primary_country.name", "body-html"]},
        }
        try:
            async with session.post(RELIEFWEB_URL, json=payload) as resp:
                if resp.status != 200:
                    return []
                data = await resp.json()
        except Exception as exc:
            logger.warning("ReliefWeb fetch failed: %s", exc)
            return []

        items = []
        for report in data.get("data", []):
            fields = report.get("fields", {})
            title = fields.get("title", "")
            url = fields.get("url", "")
            date_str = (fields.get("date") or {}).get("created", "")
            sources = fields.get("source") or []
            source_name = sources[0].get("name", "") if sources else "ReliefWeb"
            country_obj = fields.get("primary_country") or {}
            country = country_obj.get("name", "") if isinstance(country_obj, dict) else ""
            body_html = fields.get("body-html", "")
            desc = re.sub(r"<[^>]+>", "", body_html)[:400]
            try:
                pub_dt = datetime.fromisoformat(date_str.replace("Z", "+00:00")) if date_str else datetime.now(timezone.utc)
            except ValueError:
                pub_dt = datetime.now(timezone.utc)
            items.append(NewsItem(
                title=title,
                description=desc,
                url=url,
                published=pub_dt,
                source=source_name,
                severity="orange",
                event_type="disaster",
                affected_countries=[country] if country else [],
            ))
        return items
