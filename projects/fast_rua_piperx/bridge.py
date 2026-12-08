#!/usr/bin/env python3
"""Compatibility entry point for the read-only observation bridge."""
from observation.bridge import (
    DEFAULT_ROOT, MODEL, READ_ONLY_METHODS, STATION_CAMERAS, StationUnavailable, infer,
    json_write, main, observations, request_body, save_observation, station_observations,
    station_timing, validate_response,
)


if __name__ == '__main__':
    raise SystemExit(main())
