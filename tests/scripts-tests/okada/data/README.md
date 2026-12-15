Reference data for the general-geometry case of the Okada tensor check.

- `fault_strike30_dip60_rake30.yaml`: the shipped fault with strike 30, dip 60, rake 30.
- `stations_strike30_dip60_rake30.txt`: Okada displacement of that fault at the 81 surface stations.

Regenerate from the repository root (only this step needs `okada4py`):

    cd scripts && uv run python -m okada reference ../tests/scripts-tests/okada/data/fault_strike30_dip60_rake30.yaml --no-surface --station-depths 0 --output-directory <scratch>
    cp <scratch>/stations.txt tests/scripts-tests/okada/data/stations_strike30_dip60_rake30.txt
