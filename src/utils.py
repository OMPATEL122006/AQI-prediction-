from typing import Optional

# AQI buckets (India/US-style simplified thresholds)
AQI_BUCKETS = [
    (0, 50, "Good"),
    (51, 100, "Satisfactory"),
    (101, 200, "Moderate"),
    (201, 300, "Poor"),
    (301, 400, "Very Poor"),
    (401, 9999, "Severe"),
]


def aqi_to_category(aqi: Optional[float]) -> Optional[str]:
    """Map AQI numeric value to category string."""
    if aqi is None:
        return None
    try:
        aqi = float(aqi)
    except Exception:
        return None
    for low, high, label in AQI_BUCKETS:
        if low <= aqi <= high:
            return label
    return "Unknown"
