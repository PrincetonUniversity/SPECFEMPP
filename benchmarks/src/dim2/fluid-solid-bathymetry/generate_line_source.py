"""Write line_source.yaml: moment-tensor sources that form a plane P wave."""

SOURCE_SPACING = 100.0  # m
DOMINANT_FREQUENCY = 6.0  # Hz

# Sources along the bottom of the model, from left to right.
HORIZONTAL_COUNT = 197
HORIZONTAL_DEPTH = 720.0  # z in m
HORIZONTAL_DELAY = 5.309e-3  # s between neighbours: spacing * sin(angle) / vp
HORIZONTAL_FACTOR = 9.836e-10

# Sources along the left edge of the model, from bottom to top.
VERTICAL_COUNT = 37
VERTICAL_POSITION = 200.0  # x in m
VERTICAL_DELAY = 2.893e-2  # s between neighbours: spacing * cos(angle) / vp
VERTICAL_FACTOR = 1.805e-10

SOURCE_TEMPLATE = """\
    - moment-tensor:
        x: {x:.1f}
        z: {z:.1f}
        Mxx: 1.0
        Mzz: 1.0
        Mxz: 0.0
        angle: 0.0
        Ricker:
            factor: {factor}
            tshift: {time_shift:.6f}
            f0: {frequency}
"""


def line_sources():
    """Return the YAML text of all sources."""
    entries = []
    for index in range(HORIZONTAL_COUNT):
        entries.append(
            SOURCE_TEMPLATE.format(
                x=VERTICAL_POSITION + index * SOURCE_SPACING,
                z=HORIZONTAL_DEPTH,
                factor=HORIZONTAL_FACTOR,
                time_shift=index * HORIZONTAL_DELAY,
                frequency=DOMINANT_FREQUENCY,
            )
        )
    for index in range(VERTICAL_COUNT):
        entries.append(
            SOURCE_TEMPLATE.format(
                x=VERTICAL_POSITION,
                z=HORIZONTAL_DEPTH + (index + 1) * SOURCE_SPACING,
                factor=VERTICAL_FACTOR,
                time_shift=(index + 1) * VERTICAL_DELAY,
                frequency=DOMINANT_FREQUENCY,
            )
        )
    header = f"number-of-sources: {len(entries)}\nsources:\n"
    return header + "".join(entries)


if __name__ == "__main__":
    with open("line_source.yaml", "w") as source_file:
        source_file.write(line_sources())
