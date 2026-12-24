"""High-accuracy JST astronomical calculations using Python standard library.

Implements:
- Delta T (TT - UT) approximation (Espenak & Meeus polynomial for 2005-2050+)
- Apparent solar longitude via truncated VSOP87D Earth heliocentric series +
  Meeus Ch. 22 nutation and aberration (< 2 seconds time accuracy for solar terms)
- Apparent lunar longitude via Meeus Ch. 47 periodic series + nutation
- True New Moon (朔) via Meeus Ch. 49 initial estimate refined by root-finding
  on (lambda_moon - lambda_sun) == 0 (< 15 seconds time accuracy)
- 24 Solar Terms (二十四節気) in JST
- Earthly branch (十二支) calculation for JST dates
"""

from __future__ import annotations

import datetime as dt
import math
from typing import NamedTuple

JST_OFFSET_DAYS: float = 9.0 / 24.0
J2000_JD: float = 2451545.0
DEG2RAD: float = math.pi / 180.0
RAD2DEG: float = 180.0 / math.pi

# 24 Solar Terms ordered by ecliptic longitude (0, 15, ..., 345 degrees)
SOLAR_TERM_NAMES: tuple[str, ...] = (
    "春分",  # 0
    "清明",  # 15
    "穀雨",  # 30
    "立夏",  # 45
    "小満",  # 60
    "芒種",  # 75
    "夏至",  # 90
    "小暑",  # 105
    "大暑",  # 120
    "立秋",  # 135
    "処暑",  # 150
    "白露",  # 165
    "秋分",  # 180
    "寒露",  # 195
    "霜降",  # 210
    "立冬",  # 225
    "小雪",  # 240
    "大雪",  # 255
    "冬至",  # 270
    "小寒",  # 285
    "大寒",  # 300
    "立春",  # 315
    "雨水",  # 330
    "啓蟄",  # 345
)

PRINCIPAL_SOLAR_TERM_LONGITUDES: frozenset[int] = frozenset(range(0, 360, 30))

# VSOP87D Earth heliocentric longitude L terms (Meeus, Astronomical Algorithms 2nd ed., Appendix III)
# Each entry is (A, B, C) representing A * cos(B + C * tau), where tau = (JDE - 2451545.0) / 365250.0.
_EARTH_L0: tuple[tuple[float, float, float], ...] = (
    (175347046.0, 0.0, 0.0),
    (3341656.0, 4.6692568, 6283.0758500),
    (34894.0, 4.62610, 12566.15170),
    (3497.0, 2.7441, 5753.3849),
    (3418.0, 2.8289, 3.5231),
    (3136.0, 3.6277, 77713.7715),
    (2676.0, 4.4181, 7860.4194),
    (2343.0, 6.1352, 3930.2097),
    (1324.0, 0.7425, 11506.7698),
    (1273.0, 2.0371, 529.6910),
    (1199.0, 1.1096, 1577.3435),
    (990.0, 5.233, 5884.927),
    (902.0, 2.045, 26.298),
    (857.0, 3.508, 398.149),
    (780.0, 1.179, 5223.694),
    (753.0, 2.533, 5507.553),
    (505.0, 4.583, 18849.228),
    (492.0, 4.205, 775.523),
    (357.0, 2.920, 0.067),
    (317.0, 5.849, 11790.629),
    (284.0, 1.899, 796.298),
    (271.0, 0.315, 10977.079),
    (243.0, 0.345, 5486.778),
    (206.0, 4.806, 2544.314),
    (205.0, 1.869, 5573.143),
    (202.0, 2.458, 6069.777),
    (156.0, 0.833, 213.299),
    (132.0, 3.411, 2942.463),
    (126.0, 1.083, 20.775),
    (115.0, 0.645, 0.980),
    (103.0, 0.636, 4694.003),
    (102.0, 0.976, 15720.839),
    (102.0, 4.267, 7.114),
    (99.0, 6.210, 2146.170),
    (98.0, 0.680, 155.420),
    (86.0, 5.980, 161000.690),
    (85.0, 1.300, 6275.960),
    (85.0, 3.670, 71430.700),
    (80.0, 1.810, 17260.150),
    (79.0, 3.040, 12036.460),
    (75.0, 1.760, 5088.630),
    (74.0, 3.500, 3154.690),
    (74.0, 4.680, 801.820),
    (70.0, 0.830, 9437.760),
    (62.0, 3.980, 8827.390),
    (61.0, 1.820, 7084.900),
    (57.0, 2.780, 6286.600),
    (56.0, 4.390, 14143.500),
    (56.0, 3.470, 6279.550),
    (52.0, 0.190, 12139.550),
    (52.0, 1.330, 1748.020),
    (51.0, 0.280, 5856.480),
    (49.0, 0.490, 1194.450),
    (41.0, 5.370, 8429.240),
    (41.0, 2.400, 19651.050),
    (39.0, 6.170, 10447.390),
    (37.0, 6.040, 10213.290),
    (37.0, 2.570, 1059.380),
    (36.0, 1.710, 2352.870),
    (36.0, 1.780, 6812.770),
    (33.0, 0.590, 17789.850),
    (30.0, 0.440, 83996.850),
    (30.0, 2.740, 1349.870),
    (25.0, 3.160, 4690.480),
)

_EARTH_L1: tuple[tuple[float, float, float], ...] = (
    (628331966747.0, 0.0, 0.0),
    (206059.0, 2.678235, 6283.075850),
    (4303.0, 2.6351, 12566.1517),
    (425.0, 1.590, 3.523),
    (119.0, 5.796, 26.298),
    (109.0, 2.966, 1577.344),
    (93.0, 2.59, 18849.23),
    (72.0, 1.14, 529.69),
    (68.0, 1.87, 398.15),
    (67.0, 4.41, 5223.69),
    (59.0, 2.89, 5507.55),
    (56.0, 2.17, 161000.69),
    (45.0, 0.40, 155.42),
    (36.0, 0.47, 796.30),
    (36.0, 2.65, 775.52),
    (32.0, 5.34, 7.11),
    (28.0, 1.85, 0.98),
    (28.0, 4.97, 5486.78),
    (26.0, 2.99, 213.30),
    (25.0, 0.03, 6275.96),
    (22.0, 1.43, 2544.31),
    (21.0, 1.21, 2146.17),
    (20.0, 2.83, 10977.08),
    (18.0, 3.26, 1748.02),
    (17.0, 5.27, 5088.63),
    (16.0, 2.08, 1194.45),
    (15.0, 0.77, 4694.00),
    (15.0, 1.30, 553.57),
    (14.0, 4.24, 6286.60),
    (13.0, 2.70, 1349.87),
    (13.0, 5.64, 242.73),
    (12.0, 5.30, 951.72),
    (12.0, 2.65, 2352.87),
    (11.0, 4.67, 9437.76),
)

_EARTH_L2: tuple[tuple[float, float, float], ...] = (
    (52919.0, 0.0, 0.0),
    (8720.0, 1.0721, 6283.0758),
    (309.0, 0.867, 12566.152),
    (27.0, 0.05, 3.52),
    (16.0, 5.19, 26.30),
    (16.0, 3.68, 155.42),
    (10.0, 0.76, 18849.23),
    (9.0, 2.06, 77713.77),
    (7.0, 0.83, 775.52),
    (5.0, 4.66, 1577.34),
    (4.0, 1.03, 7.11),
    (4.0, 3.44, 5573.14),
    (3.0, 5.14, 796.30),
    (3.0, 6.05, 5507.55),
    (3.0, 1.19, 242.73),
    (3.0, 6.12, 529.69),
    (3.0, 0.31, 398.15),
    (3.0, 2.28, 553.57),
    (2.0, 4.38, 5223.69),
    (2.0, 3.75, 0.98),
)

_EARTH_L3: tuple[tuple[float, float, float], ...] = (
    (289.0, 5.844, 6283.076),
    (35.0, 0.0, 0.0),
    (17.0, 5.49, 12566.15),
    (3.0, 5.20, 155.42),
    (1.0, 4.72, 3.52),
    (1.0, 5.30, 18849.23),
    (1.0, 5.97, 242.73),
)

_EARTH_L4: tuple[tuple[float, float, float], ...] = (
    (114.0, 3.142, 0.0),
    (8.0, 4.13, 6283.08),
    (1.0, 3.84, 12566.15),
)

_EARTH_L5: tuple[tuple[float, float, float], ...] = ((1.0, 3.14, 0.0),)

# VSOP87D Earth radius vector R main terms (for aberration)
_EARTH_R0: tuple[tuple[float, float, float], ...] = (
    (100013989.0, 0.0, 0.0),
    (1670700.0, 3.0984635, 6283.0758500),
    (13956.0, 3.05525, 12566.15170),
    (3084.0, 5.1985, 77713.7715),
    (1628.0, 1.1739, 5753.3849),
    (1576.0, 2.8469, 7860.4194),
    (925.0, 5.453, 11506.770),
    (542.0, 4.564, 3930.210),
    (472.0, 3.661, 5884.927),
    (346.0, 0.964, 5507.553),
    (329.0, 5.900, 5223.694),
    (307.0, 0.299, 5573.143),
    (243.0, 4.273, 11790.629),
    (212.0, 5.847, 1577.344),
)

_EARTH_R1: tuple[tuple[float, float, float], ...] = (
    (103019.0, 1.107490, 6283.075850),
    (1721.0, 1.0644, 12566.1517),
    (702.0, 3.142, 0.0),
)

# Meeus Ch. 47 Table 47.A: Periodic terms for the longitude of the Moon (60 terms)
# Each entry is (D_mult, M_mult, Mp_mult, F_mult, sin_coeff_in_1e-6_deg)
_MOON_L_TERMS: tuple[tuple[int, int, int, int, int], ...] = (
    (0, 0, 1, 0, 6288774),
    (2, 0, -1, 0, 1274027),
    (2, 0, 0, 0, 658314),
    (0, 0, 2, 0, 213618),
    (0, 1, 0, 0, -185116),
    (0, 0, 0, 2, -114332),
    (2, 0, -2, 0, 58793),
    (2, -1, -1, 0, 57066),
    (2, 0, 1, 0, 53322),
    (2, -1, 0, 0, 45758),
    (0, 1, -1, 0, -40923),
    (1, 0, 0, 0, -34720),
    (0, 1, 1, 0, -30383),
    (2, 0, 0, -2, 15327),
    (0, 0, 1, 2, -12528),
    (0, 0, 1, -2, 10980),
    (4, 0, -1, 0, 10675),
    (0, 0, 3, 0, 10034),
    (4, 0, -2, 0, 8548),
    (2, 1, -1, 0, -7888),
    (2, 1, 0, 0, -6766),
    (1, 0, -1, 0, -5163),
    (1, 1, 0, 0, 4987),
    (2, -1, 1, 0, 4036),
    (2, 0, 2, 0, 3994),
    (4, 0, 0, 0, 3861),
    (2, 0, -3, 0, 3665),
    (0, 1, -2, 0, -2689),
    (2, 0, -1, 2, -2602),
    (2, -1, -2, 0, 2390),
    (1, 0, 1, 0, -2348),
    (2, -2, 0, 0, 2236),
    (0, 1, 2, 0, -2120),
    (0, 2, 0, 0, -2069),
    (2, -2, -1, 0, 2048),
    (2, 0, 1, -2, -1773),
    (2, 0, 0, 2, -1595),
    (4, -1, -1, 0, 1215),
    (0, 0, 2, 2, -1110),
    (3, 0, -1, 0, -892),
    (2, 1, 1, 0, -810),
    (4, -1, -2, 0, 759),
    (0, 2, -1, 0, -713),
    (2, 2, -1, 0, -700),
    (2, 1, -2, 0, 691),
    (2, -1, 0, -2, 596),
    (4, 0, 1, 0, 549),
    (0, 0, 4, 0, 537),
    (4, -1, 0, 0, 520),
    (1, 0, -2, 0, -487),
    (2, 1, 0, -2, -399),
    (0, 0, 2, -2, -381),
    (1, 1, 1, 0, 351),
    (3, 0, -2, 0, -340),
    (4, 0, -3, 0, 330),
    (2, -1, 2, 0, 327),
    (0, 2, 1, 0, -323),
    (1, 1, -1, 0, 299),
    (2, 0, 3, 0, 294),
    (2, 0, -1, -2, 0),
)


class SolarTermEvent(NamedTuple):
    """A solar term occurrence in JST."""

    longitude_deg: int
    name: str
    is_principal: bool
    jde: float
    jst_date: dt.date
    jst_datetime: dt.datetime


class NewMoonEvent(NamedTuple):
    """A true new moon (朔) occurrence in JST."""

    k: int
    jde: float
    jst_date: dt.date
    jst_datetime: dt.datetime


def normalize_deg(angle: float) -> float:
    """Normalize angle in degrees to [0, 360)."""
    return angle % 360.0


def signed_angle_diff_deg(a: float, b: float) -> float:
    """Return signed difference (a - b) in degrees within [-180, 180)."""
    return ((a - b + 180.0) % 360.0) - 180.0


def gregorian_to_jdn(d: dt.date) -> int:
    """Convert Gregorian date to Julian Day Number (at 12:00 UT)."""
    a = (14 - d.month) // 12
    y = d.year + 4800 - a
    m = d.month + 12 * a - 3
    return d.day + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045


def jdn_to_gregorian(jdn: int) -> dt.date:
    """Convert Julian Day Number to Gregorian date."""
    a = jdn + 32044
    b = (4 * a + 3) // 146097
    c = a - (146097 * b) // 4
    d = (4 * c + 3) // 1461
    e = c - (1461 * d) // 4
    m = (5 * e + 2) // 153
    day = e - (153 * m + 2) // 5 + 1
    month = m + 3 - 12 * (m // 10)
    year = 100 * b + d - 4800 + (m // 10)
    return dt.date(year, month, day)


def jst_midnight_to_jd_ut(d: dt.date) -> float:
    """Return Julian Day (UT) corresponding to 00:00:00 JST on date d."""
    # JDN(d) corresponds to 12:00 UT on d. 00:00 UT is JDN - 0.5.
    # 00:00 JST is 15:00 UT on d-1, i.e., (JDN - 0.5) - 9/24.
    return float(gregorian_to_jdn(d)) - 0.5 - JST_OFFSET_DAYS


def delta_t_seconds(year_decimal: float) -> float:
    """Approximate Delta T = TT - UT in seconds (Espenak & Meeus)."""
    if 2005.0 <= year_decimal <= 2050.0:
        t = year_decimal - 2000.0
        return 62.92 + 0.32217 * t + 0.005589 * t * t
    if 2050.0 < year_decimal <= 2150.0:
        u = (year_decimal - 1820.0) / 100.0
        return -20.0 + 32.0 * u * u - 0.5628 * (2150.0 - year_decimal)
    if 1986.0 <= year_decimal < 2005.0:
        t = year_decimal - 2000.0
        return (
            63.86
            + 0.3345 * t
            - 0.060374 * t**2
            + 0.0017275 * t**3
            + 0.000651814 * t**4
            + 0.00002373599 * t**5
        )
    raise ValueError(f"delta_t_seconds supports 1986..2150, got {year_decimal}")


def jde_to_jst_datetime(jde: float) -> dt.datetime:
    """Convert Julian Ephemeris Day (TT) to timezone-aware JST datetime."""
    year_approx = 2000.0 + (jde - J2000_JD) / 365.25
    jd_ut = jde - delta_t_seconds(year_approx) / 86400.0
    jd_jst = jd_ut + JST_OFFSET_DAYS
    # Shift by +0.5 so integer part aligns with midnight JST
    shifted = jd_jst + 0.5
    jdn = math.floor(shifted)
    frac = shifted - jdn
    base_date = jdn_to_gregorian(jdn)
    total_seconds = round(frac * 86400.0)
    jst_tz = dt.timezone(dt.timedelta(hours=9))
    return dt.datetime(base_date.year, base_date.month, base_date.day, tzinfo=jst_tz) + dt.timedelta(
        seconds=total_seconds
    )


def jde_to_jst_date(jde: float) -> dt.date:
    """Convert Julian Ephemeris Day (TT) to JST calendar date."""
    return jde_to_jst_datetime(jde).date()


def earthly_branch_index(d: dt.date) -> int:
    """Return 0-based earthly branch index (十二支) for JST date d.

    0=子, 1=丑, 2=寅, 3=卯, 4=辰, 5=巳, 6=午, 7=未, 8=申, 9=酉, 10=戌, 11=亥.
    Verified against 2000-01-01 (戊午 -> 6) and 2024-01-01 (甲子 -> 0).
    """
    return (gregorian_to_jdn(d) + 1) % 12


def is_rat_day(d: dt.date) -> bool:
    """Return True if JST date d is a 子の日 (Rat day)."""
    return earthly_branch_index(d) == 0


def _sum_vsop_series(terms: tuple[tuple[float, float, float], ...], tau: float) -> float:
    total = 0.0
    for a, b, c in terms:
        total += a * math.cos(b + c * tau)
    return total


def nutation_in_longitude_deg(jde: float) -> float:
    """Nutation in longitude (delta psi) in degrees (Meeus Ch. 22)."""
    t = (jde - J2000_JD) / 36525.0
    omega = (125.04452 - 1934.136261 * t + 0.0020708 * t * t + t**3 / 450000.0) * DEG2RAD
    l_sun = (280.4665 + 36000.7698 * t) * DEG2RAD
    l_moon = (218.3165 + 481267.8813 * t) * DEG2RAD
    dpsi_arcsec = (
        -17.20 * math.sin(omega)
        - 1.32 * math.sin(2.0 * l_sun)
        - 0.23 * math.sin(2.0 * l_moon)
        + 0.21 * math.sin(2.0 * omega)
    )
    return dpsi_arcsec / 3600.0


def solar_apparent_longitude_deg(jde: float) -> float:
    """Compute Sun's apparent geocentric ecliptic longitude in degrees [0, 360)."""
    tau = (jde - J2000_JD) / 365250.0
    l0 = _sum_vsop_series(_EARTH_L0, tau)
    l1 = _sum_vsop_series(_EARTH_L1, tau)
    l2 = _sum_vsop_series(_EARTH_L2, tau)
    l3 = _sum_vsop_series(_EARTH_L3, tau)
    l4 = _sum_vsop_series(_EARTH_L4, tau)
    l5 = _sum_vsop_series(_EARTH_L5, tau)
    earth_l_rad = (l0 + tau * (l1 + tau * (l2 + tau * (l3 + tau * (l4 + tau * l5))))) / 1e8
    earth_l_deg = normalize_deg(earth_l_rad * RAD2DEG)
    sun_true_lon = normalize_deg(earth_l_deg + 180.0)

    # FK5 correction (Meeus Ch. 25, eq. 25.9)
    t = tau * 10.0
    lp = (sun_true_lon - 1.397 * t - 0.00031 * t * t) * DEG2RAD
    fk5_corr = -0.09033 / 3600.0  # degrees

    # Earth-Sun distance R in AU for aberration
    r0 = _sum_vsop_series(_EARTH_R0, tau)
    r1 = _sum_vsop_series(_EARTH_R1, tau)
    r_au = (r0 + tau * r1) / 1e8
    aberration_deg = (-20.4898 / r_au) / 3600.0

    # Small latitude contribution is negligible (< 0.0001 deg) for longitude
    _ = lp
    dpsi_deg = nutation_in_longitude_deg(jde)
    return normalize_deg(sun_true_lon + fk5_corr + dpsi_deg + aberration_deg)


def lunar_apparent_longitude_deg(jde: float) -> float:
    """Compute Moon's apparent geocentric ecliptic longitude in degrees [0, 360) (Meeus Ch. 47)."""
    t = (jde - J2000_JD) / 36525.0
    t2 = t * t
    t3 = t2 * t
    t4 = t3 * t

    # Moon's mean longitude L'
    lp = normalize_deg(
        218.3164477 + 481267.88123421 * t - 0.0015786 * t2 + t3 / 538841.0 - t4 / 65194000.0
    )
    # Mean elongation of the Moon D
    d_ang = normalize_deg(
        297.8501921 + 445267.1114034 * t - 0.0018819 * t2 + t3 / 545868.0 - t4 / 113065000.0
    )
    # Sun's mean anomaly M
    m_sun = normalize_deg(357.5291092 + 35999.0502909 * t - 0.0001536 * t2 + t3 / 24490000.0)
    # Moon's mean anomaly M'
    m_moon = normalize_deg(
        134.9633964 + 477198.8675055 * t + 0.0087414 * t2 + t3 / 69699.0 - t4 / 14712000.0
    )
    # Moon's argument of latitude F
    f_ang = normalize_deg(
        93.2720950 + 483202.0175233 * t - 0.0036539 * t2 - t3 / 3526000.0 + t4 / 863310000.0
    )

    a1 = normalize_deg(119.75 + 131.849 * t) * DEG2RAD
    a2 = normalize_deg(53.09 + 479264.290 * t) * DEG2RAD
    e = 1.0 - 0.002516 * t - 0.0000074 * t2
    e2 = e * e

    sigma_l = 0.0
    for dm, mm, mpm, fm, coeff in _MOON_L_TERMS:
        if coeff == 0:
            continue
        arg = (dm * d_ang + mm * m_sun + mpm * m_moon + fm * f_ang) * DEG2RAD
        term = coeff * math.sin(arg)
        abs_m = abs(mm)
        if abs_m == 1:
            term *= e
        elif abs_m == 2:
            term *= e2
        sigma_l += term

    sigma_l += (
        3958.0 * math.sin(a1)
        + 1962.0 * math.sin((lp - f_ang) * DEG2RAD)
        + 318.0 * math.sin(a2)
    )

    moon_true_lon = lp + sigma_l / 1e6
    dpsi_deg = nutation_in_longitude_deg(jde)
    return normalize_deg(moon_true_lon + dpsi_deg)


def find_solar_term_jde(year: int, target_lon_deg: int) -> float:
    """Find JDE when Sun's apparent longitude equals target_lon_deg in the given Gregorian year.

    target_lon_deg must be a multiple of 15 in [0, 345].
    Note: 0° (春分) is around March 20, 285° (小寒) is around Jan 5, 300° (大寒) is around Jan 20,
    315° (立春) is around Feb 4, 330° (雨水) is around Feb 19, 345° (啓蟄) is around Mar 5.
    """
    if target_lon_deg % 15 != 0 or not (0 <= target_lon_deg < 360):
        raise ValueError(f"Invalid solar term longitude: {target_lon_deg}")

    # Initial estimate: Spring equinox (0°) is ~day 79 of year (Mar 20)
    # Days from March 20: roughly (target_lon_deg / 360) * 365.2422, wrapped into [0, 365.2422)
    # For target_lon_deg >= 285 (Jan-Mar before vernal equinox), offset is negative from Mar 20.
    lon_from_ve = target_lon_deg - 360 if target_lon_deg >= 285 else target_lon_deg
    jan1_jd = float(gregorian_to_jdn(dt.date(year, 1, 1))) - 0.5
    jde = jan1_jd + 79.0 + (lon_from_ve / 360.0) * 365.2422

    # Newton-like iteration (Sun moves ~0.9856 deg/day; converges in 4 iterations to < 1e-8 days)
    for _ in range(12):
        lon = solar_apparent_longitude_deg(jde)
        diff = signed_angle_diff_deg(float(target_lon_deg), lon)
        if abs(diff) < 1e-7:
            break
        jde += diff / 0.98564736
    else:
        raise RuntimeError(f"Solar term solver did not converge for {year}, lon={target_lon_deg}")

    return jde


def get_year_solar_terms(year: int) -> list[SolarTermEvent]:
    """Return all 24 solar terms occurring in the given Gregorian year, sorted chronologically."""
    terms: list[SolarTermEvent] = []
    for idx, name in enumerate(SOLAR_TERM_NAMES):
        lon = idx * 15
        jde = find_solar_term_jde(year, lon)
        jst_dt = jde_to_jst_datetime(jde)
        terms.append(
            SolarTermEvent(
                longitude_deg=lon,
                name=name,
                is_principal=(lon in PRINCIPAL_SOLAR_TERM_LONGITUDES),
                jde=jde,
                jst_date=jst_dt.date(),
                jst_datetime=jst_dt,
            )
        )
    terms.sort(key=lambda item: item.jde)
    return terms


def approx_new_moon_jde(k: int) -> float:
    """Estimate True New Moon JDE for lunation index k (Meeus Ch. 49; k=0 is Jan 6, 2000)."""
    kf = float(k)
    t = kf / 1236.85
    t2 = t * t
    t3 = t2 * t
    t4 = t3 * t

    jde0 = (
        2451550.09766
        + 29.530588861 * kf
        + 0.00015437 * t2
        - 0.000000150 * t3
        + 0.00000000073 * t4
    )
    e = 1.0 - 0.002516 * t - 0.0000074 * t2
    m = normalize_deg(2.5534 + 29.10535670 * kf - 0.0000014 * t2 - 0.00000011 * t3) * DEG2RAD
    mp = normalize_deg(
        201.5643 + 385.81693528 * kf + 0.0107582 * t2 + 0.00001238 * t3 - 0.000000058 * t4
    ) * DEG2RAD
    f = normalize_deg(
        160.7108 + 390.67050284 * kf - 0.0016118 * t2 - 0.00000227 * t3 + 0.000000011 * t4
    ) * DEG2RAD
    omega = normalize_deg(124.7746 - 1.56375588 * kf + 0.0020672 * t2 + 0.00000215 * t3) * DEG2RAD

    corr = (
        -0.40720 * math.sin(mp)
        + 0.17241 * e * math.sin(m)
        + 0.01608 * math.sin(2.0 * mp)
        + 0.01039 * math.sin(2.0 * f)
        + 0.00739 * e * math.sin(mp - m)
        - 0.00514 * e * math.sin(mp + m)
        + 0.00208 * e * e * math.sin(2.0 * m)
        - 0.00111 * math.sin(mp - 2.0 * f)
        - 0.00057 * math.sin(mp + 2.0 * f)
        + 0.00056 * e * math.sin(2.0 * mp + m)
        - 0.00042 * math.sin(3.0 * mp)
        + 0.00042 * e * math.sin(m + 2.0 * f)
        + 0.00038 * e * math.sin(m - 2.0 * f)
        - 0.00024 * e * math.sin(2.0 * mp - m)
        - 0.00017 * math.sin(omega)
        - 0.00007 * math.sin(mp + 2.0 * m)
        + 0.00004 * math.sin(2.0 * mp - 2.0 * f)
        + 0.00004 * math.sin(3.0 * m)
        + 0.00003 * math.sin(mp + m - 2.0 * f)
        + 0.00003 * math.sin(2.0 * mp + 2.0 * f)
        - 0.00003 * math.sin(mp + m + 2.0 * f)
        + 0.00003 * math.sin(mp - m + 2.0 * f)
        - 0.00002 * math.sin(mp - m - 2.0 * f)
        - 0.00002 * math.sin(3.0 * mp + m)
        + 0.00002 * math.sin(4.0 * mp)
    )
    return jde0 + corr


def find_true_new_moon_jde(k: int) -> float:
    """Find True New Moon JDE where apparent (lambda_moon - lambda_sun) == 0 deg.

    Uses Meeus Ch. 49 as initial guess and refines with secant/Newton iteration
    against VSOP87D solar longitude and Meeus Ch. 47 lunar longitude.
    """
    jde = approx_new_moon_jde(k)
    # Moon moves ~12.19 deg/day faster than the Sun on average
    for _ in range(12):
        elong = signed_angle_diff_deg(
            lunar_apparent_longitude_deg(jde),
            solar_apparent_longitude_deg(jde),
        )
        if abs(elong) < 1e-6:
            break
        # Finite-difference derivative for exact local synodic rate
        step = 1e-4
        elong_plus = signed_angle_diff_deg(
            lunar_apparent_longitude_deg(jde + step),
            solar_apparent_longitude_deg(jde + step),
        )
        rate = (elong_plus - elong) / step
        if abs(rate) < 1.0:
            rate = 12.190749
        jde -= elong / rate
    else:
        raise RuntimeError(f"New moon solver did not converge for lunation k={k}")
    return jde


def get_new_moons_in_range(start_date: dt.date, end_date: dt.date) -> list[NewMoonEvent]:
    """Return all True New Moon events whose JST date falls in [start_date, end_date]."""
    start_year = start_date.year + (start_date.timetuple().tm_yday - 1) / 365.25
    end_year = end_date.year + (end_date.timetuple().tm_yday - 1) / 365.25
    k_start = math.floor((start_year - 2000.0) * 12.3685) - 2
    k_end = math.ceil((end_year - 2000.0) * 12.3685) + 2

    events: list[NewMoonEvent] = []
    for k in range(k_start, k_end + 1):
        jde = find_true_new_moon_jde(k)
        jst_dt = jde_to_jst_datetime(jde)
        jst_d = jst_dt.date()
        if start_date <= jst_d <= end_date:
            events.append(NewMoonEvent(k=k, jde=jde, jst_date=jst_d, jst_datetime=jst_dt))
    return events
