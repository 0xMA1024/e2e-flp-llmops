from typing import Any, Dict, List, Tuple
import re
import numpy as np
from fastmcp import FastMCP
import logging

# Configure module logger. Do not reconfigure root logger; add a handler
# only if none exists so we can see logs when running standalone.
logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.DEBUG)

# Create FastMCP instance for this module.
mcp = FastMCP(name="server_coord")


def _check_direct_distance(d1: str, d2: str, positions: Dict[str, Tuple[float, float]]) -> Tuple[Any, Any]:
    """Check for direct or near-direct connections between two doors.

    This mirrors the logic from the original Flask-based tool. It returns a
    tuple of (distance_or_None, path_or_None). The path value is kept for
    compatibility but is not used by the caller.

    Args:
        d1: Name of the first door.
        d2: Name of the second door.
        positions: Mapping from door name to (x, y) coordinates.

    Returns:
        A tuple where the first element is an integer distance or None and
        the second element is the path (list) or None.
    """
    x1, y1 = positions[d1]
    x2, y2 = positions[d2]

    if d1 == d2:
        return 0, [d1]

    # Same y -> straight horizontal distance (use coordinates, not name prefixes)
    # Use a small tolerance to avoid floating-point equality issues.
    if abs(y1 - y2) < 1e-6:
        return int(abs(x1 - x2)), [d1, d2]

    # If vertical offset is approximately 10, we can go via a midpoint
    if abs(abs(y1 - y2) - 10) < 1e-6:
        mid_y = (y1 + y2) / 2
        mid_point = (x1, mid_y)
        return int(abs(x1 - x2) + 10), [d1, mid_point, d2]

    return None, None


def _compute_shortest_distance(d1: str, d2: str, positions: Dict[str, Tuple[float, float]]) -> int:
    """Compute the shortest distance between two doors.

    The function first tries direct/near-direct shortcuts using
    `_check_direct_distance`. If no shortcut is found, it computes two
    candidate paths that go around the left or right boundary of a 0..100
    wide floor and returns the shorter one.

    Args:
        d1: Name of the first door.
        d2: Name of the second door.
        positions: Mapping from door name to (x, y) coordinates.

    Returns:
        The integer shortest distance.
    """
    shortcut_dist, _ = _check_direct_distance(d1, d2, positions)
    if shortcut_dist is not None:
        return int(shortcut_dist)

    x1, y1 = positions[d1]
    x2, y2 = positions[d2]

    left_dist = x1 + x2 + abs(y1 - y2)
    right_dist = (100 - x1) + (100 - x2) + abs(y1 - y2)

    return int(min(left_dist, right_dist))


@mcp.tool()
def matrix_calculation(layout_data: Dict[str, Any]) -> Dict[str, Any]:
    """Calculate a distance matrix from layout data.
    
    Args:
        layout_data: Parsed JSON-like layout dictionary.

    Returns:
        A dictionary with a single key "matrix" containing a 2D list of
        integers representing the distance matrix. Each row is a list of
        integer distances between doors. FastMCP expects structured tool
        outputs to be dict-like, so we wrap the matrix accordingly.
    """
    # Log input for easier tracing when called by Dify or tests
    logger.info("matrix_calculation called")
    logger.debug("input: %s", layout_data)

    # Accept either a wrapper object with a 'layout' key, or a flattened
    # layout dict (the one shown in incoming HTTP logs with keys
    # 'room_width','row_spacing','rows'). This makes the tool tolerant to
    # either caller convention.
    if not isinstance(layout_data, dict):
        raise ValueError("layout_data must be a JSON object (dict)")

    if "layout" in layout_data and isinstance(layout_data["layout"], dict):
        layout = layout_data["layout"]
        logger.debug("matrix_calculation: using nested 'layout' key")
    else:
        # Assume the payload itself is the layout dict
        layout = layout_data
        logger.debug("matrix_calculation: using top-level layout keys")

    # room_width corresponds to vertical size of a room
    room_height = layout.get("room_width")
    row_spacing = layout.get("row_spacing")

    doors: Dict[str, Tuple[float, float]] = {}

    for row in layout["rows"]:
        row_index = row["row_index"]
        lengths = row.get("room_lengths", [])
        door_defs = row.get("doors", [])

        y_top = (room_height + row_spacing) * row_index
        y_bottom = y_top + room_height

        # Build cumulative x positions from lengths
        x = 0.0
        # Precompute midpoints for each room in the row
        midpoints: List[float] = []
        for length in lengths:
            midpoints.append(x + length / 2.0)
            x += length

        # For each provided door definition, use the human-friendly
        # room_index as the door name and the provided side 'N'/'S'. If
        # door_defs is shorter or longer than lengths, we only use the
        # midpoints available.
        for i, d in enumerate(door_defs):
            name = d.get("room_index")
            side = d.get("side", "N")
            if not name:
                continue

            # Try to map a label like 'A2' to the room index by parsing the
            # trailing integer. If parsing fails, fall back to the order in
            # the doors list.
            m = re.search(r"(\d+)$", str(name))
            if m:
                idx = int(m.group(1)) - 1
            else:
                idx = i

            if idx < 0 or idx >= len(midpoints):
                # Out-of-range: skip this door
                logger.warning("door %s index %s out of range for midpoints (len=%d)", name, idx, len(midpoints))
                continue

            door_x = midpoints[idx]
            door_y = y_top if side.upper() == "N" else y_bottom
            doors[name] = (door_x, door_y)
            logger.debug("mapped door %s -> midpoint_index=%d, x=%.3f, side=%s", name, idx, door_x, side.upper())

    door_names: List[str] = list(doors.keys())
    positions = doors

    # Debug: log computed door positions
    logger.debug("computed door positions:")
    for k, v in doors.items():
        logger.debug("  %s: %s", k, v)

    n = len(door_names)
    matrix = np.zeros((n, n), dtype=int)

    for i in range(n):
        for j in range(n):
            matrix[i, j] = _compute_shortest_distance(door_names[i], door_names[j], positions)

    matrix_list = matrix.tolist()
    # Debug: log output summary
    logger.info("matrix_calculation completed: door_count=%d", len(door_names))
    return {"matrix": matrix_list}


if __name__ == "__main__":
    # Run as an MCP service that listens on the requested path.
    logger.info("starting MCP service for server_coord on /matrix_calculation")
    try:
        mcp.run(
            transport="streamable-http",
            host="172.17.0.1",
            port=5000,
            path="/matrix_calculation",
        )
    except Exception:
        logger.exception("MCP service failed to start")
        raise
