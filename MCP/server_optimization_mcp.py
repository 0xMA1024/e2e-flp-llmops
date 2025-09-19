
"""MCP wrapper for the Nevergrad layout optimization script.

Provides two MCP tools:
- ``run_optimization``: run multiple Nevergrad optimizers and return
    results & layout histories.
- ``plot_results``: save layout plots into the MCP/res folder.

The module is stateless: callers must provide the problem data as a
dictionary. This keeps the MCP simple to invoke from LLM/Dify callers.
"""

from fastmcp import FastMCP
from typing import Any, Dict, List, Optional
from collections.abc import Sequence
import nevergrad as ng
import numpy as np
import os
import shutil
from http.server import HTTPServer, SimpleHTTPRequestHandler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import logging
import time
import sys
import threading

# Configure root logging so messages appear under Uvicorn/fastmcp process logs
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)-8s %(message)s")

mcp = FastMCP(name="optimization")

# Module logger: keep output readable for CLI and MCP host
logger = logging.getLogger("server_optimization_mcp")
if not logger.handlers:
    handler = logging.StreamHandler(stream=sys.stdout)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handler.setFormatter(fmt)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = True

# Publish server state (started lazily by plot_results)
_publish_server_thread: Optional[threading.Thread] = None
_publish_server_started: bool = False
_PUBLISH_PORT = 8899


def _layout_cost_factory(transport_demand: np.ndarray, distance_matrix: np.ndarray, module_lengths: np.ndarray, room_lengths: np.ndarray):
    """Return a cost function that computes transport cost + capacity penalty.

    The cost function accepts a continuous code (array-like). The layout
    is taken as the argsort of the code. A heavy penalty is applied when a
    module is larger than 80% of the assigned room length.
    """
    num_modules = module_lengths.shape[0]

    def layout_cost(code):
        layout = np.argsort(code)
        penalty = 0.0
        initial_cost = np.sum(transport_demand * distance_matrix)
        for module_id, room_id in enumerate(layout):
            if module_lengths[module_id] > 0.8 * room_lengths[room_id]:
                penalty += 10 * initial_cost
        transport_cost = 0.0
        for i in range(num_modules):
            for j in range(num_modules):
                d = transport_demand[i, j]
                dist = distance_matrix[layout[i], layout[j]]
                transport_cost += d * dist
        return transport_cost + penalty

    return layout_cost


def _safe_parse_json_like(value: Any) -> Any:
    """Parse a JSON-like string into Python objects; pass through non-strings.

    Accepts JSON text, Python literal strings, or already-parsed lists. Raises
    ValueError on parse failure.
    """
    import json
    import ast
    if isinstance(value, str):
        s = value.strip()
        raw = s
        import re

        # 1) Remove JS single-line and multi-line comments
        s2 = re.sub(r"//.*?$", "", s, flags=re.MULTILINE)
        s2 = re.sub(r"/\*.*?\*/", "", s2, flags=re.DOTALL)

        # 2) Remove trailing commas before ] or }
        s2 = re.sub(r",\s*(?=[\]}])", "", s2)

        # 3) If the string looks like Python dict/list but uses single quotes,
        # try to convert simple single-quoted tokens to double-quoted JSON strings.
        if '"' not in s2 and "'" in s2:
            s2 = re.sub(r"'([^']*)'", lambda m: '"' + m.group(1).replace('"', '\\"') + '"', s2)

        # 4) Try json.loads on sanitized string. If extra data is present
        # (multiple JSON values concatenated), parse first value using
        # raw_decode and return it.
        try:
            return json.loads(s2)
        except json.JSONDecodeError as e_json:
            try:
                decoder = json.JSONDecoder()
                obj, end = decoder.raw_decode(s2)
                # If parsed object exists, return it (ignore trailing junk)
                return obj
            except Exception:
                # Fallback to ast.literal_eval on sanitized string then raw
                try:
                    return ast.literal_eval(s2)
                except Exception:
                    try:
                        return ast.literal_eval(raw)
                    except Exception as e_literal:
                        raise ValueError(f"Failed to parse string as JSON/literal; json_err={e_json}, literal_err={e_literal}; sanitized={s2!r}")
    return value


def _to_number(x: Any) -> float:
    """Coerce a value to int/float; raise ValueError if not numeric."""
    if isinstance(x, (int, float)):
        return x
    if isinstance(x, str):
        s = x.strip()
        if s == "":
            raise ValueError("Empty string is not a number")
        # Allow integer or float representations
        try:
            if '.' in s:
                return float(s)
            return int(s)
        except Exception:
            try:
                return float(s)
            except Exception:
                raise ValueError(f"Cannot convert {x!r} to number")
    raise ValueError(f"Unsupported numeric type: {type(x)!r}")


def _normalize_matrix(name: str, raw: Any, expected_n: Optional[int] = None) -> List[List[float]]:
    """Normalize and validate a 2D numeric matrix.

    - Accepts lists of lists or stringified JSON/python literals.
    - Ensures rows are lists of numbers and have equal length.
    - If expected_n is provided, enforces a square matrix of size expected_n.
    """
    if raw is None:
        raise ValueError(f"Missing required matrix '{name}'")
    parsed = _safe_parse_json_like(raw)
    if not isinstance(parsed, list):
        raise ValueError(f"{name} must be a list of rows")
    rows: List[List[float]] = []
    for i, row in enumerate(parsed):
        if not isinstance(row, list):
            raise ValueError(f"Row {i} of {name} is not a list")
        newrow: List[float] = []
        for j, v in enumerate(row):
            try:
                num = _to_number(v)
            except ValueError as e:
                raise ValueError(f"{name}[{i}][{j}] invalid: {e}")
            newrow.append(num)
        rows.append(newrow)
    if not rows:
        raise ValueError(f"{name} must have at least one row")
    row_lengths = {len(r) for r in rows}
    if len(row_lengths) != 1:
        raise ValueError(f"All rows in {name} must have the same length; got lengths {sorted(row_lengths)}")
    ncols = row_lengths.pop()
    if expected_n is not None:
        if len(rows) != expected_n or ncols != expected_n:
            raise ValueError(f"{name} must be square of size {expected_n}; got {len(rows)}x{ncols}")
    return rows


def _normalize_vector(name: str, raw: Any, expected_len: Optional[int] = None) -> List[float]:
    """Normalize and validate a 1D numeric list."""
    if raw is None:
        raise ValueError(f"Missing required vector '{name}'")
    parsed = _safe_parse_json_like(raw)
    if not isinstance(parsed, list):
        raise ValueError(f"{name} must be a list of numbers")
    vec: List[float] = []
    for i, v in enumerate(parsed):
        try:
            num = _to_number(v)
        except ValueError as e:
            raise ValueError(f"{name}[{i}] invalid: {e}")
        vec.append(num)
    if expected_len is not None and len(vec) != expected_len:
        raise ValueError(f"{name} must have length {expected_len}; got {len(vec)}")
    return vec


@mcp.tool()
def run_optimization(
    problem_data: Optional[Dict[str, Any]] = None,
    budget: int = 500,
    opt_names: Optional[Any] = None,
    room_lengths: Optional[Any] = None,
    module_lengths: Optional[Any] = None,
    door_positions: Optional[Any] = None,
    transport_demand: Optional[Any] = None,
    distance_matrix: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run multiple Nevergrad optimizers and return results.

    Args:
        {
        // List of selected optimization algorithm names to run. Use a single optimizer (e.g., ["the_name_of_optimizer"]) or ["All"] to run all available optimizers.
        "opt_names": [""],
        // List of room lengths. Each number represents the length of a room.
        "room_lengths": [40, 30, 30],
        // List of module lengths. Each number represents the length of a module to be assigned to a room.
        "module_lengths": [18, 21, 14],
        // Door positions for each room, grouped by rows. Each string is either "top" or "bottom".
        "door_positions": [
            ["top", "bottom", "bottom"]
        ],
        // Transport demand matrix. Each entry [i][j] is the transport demand from module i to module j.
        "transport_demand": [
            [0, 1, 2],
            [1, 0, 0],
            [2, 0, 0]
        ],
        // Distance matrix. Each entry [i][j] is the distance from room i to room j.
        "distance_matrix": [
            [0, 95, 115],
            [95, 0, 30],
            [115, 30, 0]
        ]
        }

    Returns:
        A dictionary containing the input problem data, per-optimizer
        results.
    """
    logger.info("run_optimization called with budget=%s", budget)
    logger.debug("Raw received problem_data type: %s", type(problem_data))

    # Expect a single dict argument `problem_data` with the inner keys.
    # This avoids generating per-key tool parameters which cause Dify to
    # strictly validate each key. The MCP will parse and normalize values
    # inside `problem_data` (including stringified arrays).
    logger.debug("Raw received problem_data type: %s", type(problem_data))

    # Support callers that pass the inner keys as flattened top-level kwargs
    # (some Dify adapters do this). Merge explicit kwargs into problem_data
    # with kwargs taking precedence.
    explicit = {}
    if opt_names is not None:
        explicit["opt_names"] = opt_names
    if room_lengths is not None:
        explicit["room_lengths"] = room_lengths
    if module_lengths is not None:
        explicit["module_lengths"] = module_lengths
    if door_positions is not None:
        explicit["door_positions"] = door_positions
    if transport_demand is not None:
        explicit["transport_demand"] = transport_demand
    if distance_matrix is not None:
        explicit["distance_matrix"] = distance_matrix

    if problem_data is None and explicit:
        logger.info("Assembling problem_data from flattened top-level keys")
        problem_data = explicit
    elif isinstance(problem_data, dict) and explicit:
        merged = dict(problem_data)
        merged.update(explicit)
        problem_data = merged

    if problem_data is None or not isinstance(problem_data, dict):
        raise ValueError("problem_data must be a dict containing the problem inputs")

    # Enforce the fixed budget requested by the user
    enforced_budget = 500

    # Read inputs from the provided JSON-like dict. `opt_names` must be
    # supplied inside `problem_data` by the caller (Dify will validate the
    # schema). This avoids type-coercion and keeps the API explicit.
    pd = problem_data
    chosen = pd.get("opt_names", None)

    # Defensive normalization: allow opt_names to be provided as a
    # JSON-like string (e.g. "['PSO']"), a single string 'PSO', a tuple,
    # or an actual list. Convert to a proper Python list for downstream
    # validation. This handles several Dify/LLM payload shapes.
    try:
        if isinstance(chosen, str):
            # Try to parse JSON-like strings safely
            try:
                parsed = _safe_parse_json_like(chosen)
                if isinstance(parsed, (list, tuple)):
                    chosen = list(parsed)
                else:
                    # Single string like 'PSO'
                    chosen = [str(parsed)]
            except Exception:
                # Fallback: comma-separated or single token
                if ',' in chosen:
                    chosen = [c.strip() for c in chosen.split(',') if c.strip()]
                else:
                    chosen = [chosen]
        elif isinstance(chosen, tuple):
            chosen = list(chosen)
        elif chosen is not None and not isinstance(chosen, list):
            # Single non-list item -> wrap as list
            chosen = [chosen]
    except Exception:
        # If normalization fails, keep original value and let the
        # existing validation raise a helpful error below.
        pass

    # Normalize and validate inputs (accepts stringified arrays too)
    try:
        room_lengths_list = _normalize_vector("room_lengths", pd.get("room_lengths"))
        module_lengths_list = _normalize_vector("module_lengths", pd.get("module_lengths"))
        transport_demand_list = _normalize_matrix("transport_demand", pd.get("transport_demand"), expected_n=len(module_lengths_list))
        distance_matrix_list = _normalize_matrix("distance_matrix", pd.get("distance_matrix"), expected_n=len(room_lengths_list))
    except Exception as e:
        logger.exception("Input validation failed: %s", e)
        raise

    room_lengths = np.array(room_lengths_list)
    module_lengths = np.array(module_lengths_list)
    transport_demand = np.array(transport_demand_list)
    distance_matrix = np.array(distance_matrix_list)

    logger.info("Problem: %d rooms, %d modules", len(room_lengths), len(module_lengths))

    # Optional: door positions as rows of 'top'/'bottom' strings. Accept
    # either a nested list-of-rows (e.g. [["top","bottom"],...]) or a
    # flat list (e.g. ["top","bottom",...]). The value may also be a
    # JSON-like string produced by LLMs, so parse it safely.
    door_positions_full = pd.get("door_positions") or pd.get("door_positions_full") or []
    # If a string was provided (e.g. '[["top","bottom"],...]'), parse it
    # into Python objects using our tolerant parser.
    try:
        if isinstance(door_positions_full, str):
            door_positions_full = _safe_parse_json_like(door_positions_full)
    except Exception:
        # leave as-is; downstream logic will handle defensive cases
        pass

    # Allowed optimizer names and default set
    all_opts = ["PSO", "TwoPointsDE", "CMA", "RandomSearch", "NGOpt", "Portfolio", "TBPSA"]

    # Interpret chosen optimizers: must be either a single selection or ["All"]
    if chosen is None:
        chosen = ["All"]
    if not isinstance(chosen, list) or len(chosen) == 0:
        print('chosen is not a list or empty: ', chosen)
        raise ValueError("problem_data['opt_names'] must be a non-empty list, e.g. ['PSO'] or ['All']")

    logger.debug("parsed opt_names candidate: %r", chosen)
    if len(chosen) == 1 and chosen[0] == "All":
        run_list = all_opts
    elif len(chosen) == 1:
        logger.debug("single optimizer requested: %s", chosen[0])
        if chosen[0] not in all_opts:
            raise ValueError(f"Unknown optimizer name: {chosen[0]}")
        run_list = [chosen[0]]
    else:
        raise ValueError("Only a single optimizer name may be supplied, or ['All'] to run all optimizers")

    instrum = ng.p.Array(shape=(len(module_lengths),)).set_bounds(0.0, 1.0)

    results: Dict[str, Any] = {}

    cost_fn = _layout_cost_factory(transport_demand, distance_matrix, module_lengths, room_lengths)

    # initial cost for reference
    initial_cost = float(np.sum(transport_demand * distance_matrix))
    logger.info("Initial transport cost (dot product) = %.2f", initial_cost)

    start_time = time.time()

    # Run selected optimizers
    logger.info("Will run optimizers: %s", run_list)
    run_start = time.time()
    curves: Dict[str, List[float]] = {}
    for name in run_list:
        opt_start = time.time()
        logger.info("Starting optimizer '%s' (budget=%s)", name, enforced_budget)
        Optim = ng.optimizers.registry.get(name)
        if Optim is None:
            results[name] = {"error": f"optimizer '{name}' not available"}
            continue

        opt = Optim(parametrization=instrum, budget=enforced_budget, num_workers=1)
        hist: List[float] = []
        try:
            opt.register_callback("tell", lambda *args: hist.append(args[-1]))
        except Exception:
            hist = []

        try:
            rec = opt.minimize(cost_fn)
            layout = np.argsort(rec.value)
            cost = float(cost_fn(rec.value))
        except Exception as e:
            logger.exception("Optimizer %s failed: %s", name, e)
            results[name] = {"error": str(e)}
            continue

        opt_elapsed = time.time() - opt_start
        logger.info("Finished optimizer '%s' in %.2fs, result cost=%.2f (history len=%d)", name, opt_elapsed, cost, len(hist))
        curves[name] = hist

        # Convert layout -> reordered_blocks and reordered_doors (flat then by rows)
        layout_list = list(map(int, layout.tolist()))

        # reordered_blocks: for each room index, which module length is placed there
        reordered_blocks = [0] * len(layout_list)
        for i, pos in enumerate(layout_list):
            reordered_blocks[pos] = int(module_lengths[i])

        # Flatten provided door positions and reorder according to layout.
        # `door_positions_full` may be a nested list of rows
        # (e.g. [["top","bottom"], ...]) or a flat list of tokens
        # (e.g. ["top","bottom",...]). Avoid iterating into characters
        # when a single string slipped through the inputs.
        flat_doors: List[Any] = []
        if door_positions_full:
            if isinstance(door_positions_full, list) and all(isinstance(r, list) for r in door_positions_full):
                for row in door_positions_full:
                    # Only extend if the row is itself a sequence of tokens
                    if isinstance(row, list):
                        flat_doors.extend(row)
            elif isinstance(door_positions_full, list):
                # Flat list of tokens (strings) — take as-is
                flat_doors = [x for x in door_positions_full]
            else:
                # Unexpected single token (non-list) — attempt to coerce
                # into a single-item list to avoid iterating a string
                flat_doors = [door_positions_full]

        reordered_doors: List[Any] = []
        if flat_doors:
            try:
                reordered_doors = [flat_doors[i] for i in layout_list]
            except Exception:
                reordered_doors = []

        # Reshape back into rows using counts from door_positions_full.
        # Compute block_structure defensively: if door_positions_full
        # is nested, use the lengths; if it's a flat list matching the
        # number of rooms, treat it as one token per room (singleton
        # grouping). If additional grouping information is present in
        # the input (e.g. 'module_lengths_rows'), prefer that to
        # determine row sizes.
        block_structure: List[int] = []
        if door_positions_full:
            if isinstance(door_positions_full, list) and all(isinstance(r, list) for r in door_positions_full):
                block_structure = [len(r) for r in door_positions_full]
            elif isinstance(door_positions_full, list) and all(not isinstance(r, list) for r in door_positions_full):
                # Flat list case: one room per token
                block_structure = [1] * len(door_positions_full)
            else:
                # Fallback: try to use module_rows if provided by caller
                ml_rows_raw = pd.get("module_lengths_rows") or pd.get("module_lengths_reordered_rows")
                try:
                    ml_rows = _safe_parse_json_like(ml_rows_raw) if ml_rows_raw is not None else None
                    if isinstance(ml_rows, list) and all(isinstance(r, list) for r in ml_rows):
                        block_structure = [len(r) for r in ml_rows]
                except Exception:
                    block_structure = []

        # Ensure block_structure sums to the number of rooms; otherwise
        # fallback to singleton-per-room grouping so reshaped_blocks has
        # exactly one entry per room.
        n_rooms = len(reordered_blocks)
        if not block_structure or sum(block_structure) != n_rooms:
            block_structure = [1] * n_rooms

        reshaped_blocks: List[List[int]] = []
        reshaped_doors: List[List[str]] = []
        idx = 0
        for count in block_structure:
            reshaped_blocks.append(reordered_blocks[idx: idx + count])
            if reordered_doors:
                reshaped_doors.append(reordered_doors[idx: idx + count])
            else:
                reshaped_doors.append([])
            idx += count

        # store per-optimizer result
        results[name] = {
            "layout": reordered_blocks,
            "layout_indices": layout_list,
            "layout_modules": reordered_blocks,
            "module_lengths": reordered_blocks,
            "total_cost": cost,
            "module_lengths_reordered": reordered_blocks,
            "module_lengths_reordered_rows": reshaped_blocks,
            "reordered_doors": reordered_doors,
            "reordered_doors_rows": reshaped_doors,
            # include algorithm name here (per-result)
            "algorithm": name,
        }
    # end for loop over optimizers

    total_elapsed = time.time() - run_start
    logger.info("Completed %d optimizer(s) in %.2fs", len(run_list), total_elapsed)

    # If user asked for all algorithms, sort results by total_cost ascending
    if len(run_list) > 1:
        # Build ordered dict by cost
        sortable = [(name, results[name]) for name in run_list if "total_cost" in results.get(name, {})]
        sortable.sort(key=lambda x: x[1]["total_cost"])  # ascending
        ordered_results: Dict[str, Any] = {name: info for name, info in sortable}
    else:
        ordered_results = {run_list[0]: results[run_list[0]]}

    # Determine a top-level module_lengths value that reflects the
    # reordered layout for the (first) selected algorithm. This makes
    # the MCP output directly usable: "module_lengths" becomes the
    # permuted module length list (position i contains the length of
    # the module placed at room i). We still keep the original under
    # "module_lengths_original" for reference.
    top_level_reordered = None
    if isinstance(ordered_results, dict) and len(ordered_results) > 0:
        # pick the first algorithm in the ordered results
        first_key = next(iter(ordered_results))
        first_info = ordered_results.get(first_key, {})
        top_level_reordered = first_info.get("module_lengths_reordered") or first_info.get("layout_modules")

    if top_level_reordered is None:
        top_level_reordered = module_lengths.tolist()

    # Log compact summary and the top-level permuted module lengths
    try:
        _log_summary(ordered_results)
        logger.info("Top-level permuted module_lengths: %s", list(map(int, top_level_reordered)) if top_level_reordered is not None else module_lengths.tolist())
    except Exception:
        logger.exception("Failed to log final summary")

    # If exactly one optimizer was requested, return a compact JSON with
    # only the fields the caller needs: initial_cost, total_cost,
    # layout_modules, and module_lengths_reordered_rows. This keeps the
    # MCP response minimal for single-algorithm requests while preserving
    # the full output when multiple algorithms were run.
    if len(run_list) == 1:
        key = next(iter(ordered_results))
        info = ordered_results.get(key, {})
        # Return a minimal compact summary for a single optimizer (no
        # nested 'results' mapping) to avoid duplicating large fields.
        compact = {
            "initial_cost": int(initial_cost) if np.isfinite(initial_cost) else initial_cost,
            "layout_modules": [int(x) for x in info.get("layout_modules", [])],
            "module_lengths_reordered_rows": [[int(y) for y in row] for row in info.get("module_lengths_reordered_rows", [])],
            "total_cost": int(info.get("total_cost", float('nan'))),
        }
        # Include algorithm at top-level when requested by caller expectations
        compact["algorithm"] = key
        return compact

    # Multi-algorithm summary: include a concise top-level summary for the
    # best algorithm plus the full ordered results mapping. Clean numeric
    # types for JSON consumers and avoid duplicating large fields.
    best_key = next(iter(ordered_results)) if ordered_results else ""
    best_info = ordered_results.get(best_key, {}) if best_key else {}

    # Build a compact per-algorithm summary for every optimizer run.
    # Each entry contains only the fields the caller needs so the MCP
    # response is easy to consume by LLMs or simple HTTP clients.
    all_compact: List[Dict[str, Any]] = []
    for name, info in ordered_results.items():
        try:
            entry = {
                "algorithm": name,
                "initial_cost": int(initial_cost) if np.isfinite(initial_cost) else initial_cost,
                "module_lengths_reordered_rows": [[int(y) for y in row] for row in info.get("module_lengths_reordered_rows", [])],
                "total_cost": int(info.get("total_cost", float('nan'))),
            }
        except Exception:
            entry = {
                "algorithm": name,
                "initial_cost": int(initial_cost) if np.isfinite(initial_cost) else initial_cost,
            }
        all_compact.append(entry)

    # Return a list of compact algorithm summaries under the 'results' key.
    return {"results": all_compact}


def _log_summary(ordered_results: Dict[str, Any]):
    """Log a compact summary of ordered_results (best-first)."""
    try:
        items = list(ordered_results.items())
        if not items:
            logger.info("No optimizer results to summarize")
            return
        logger.info("Top algorithms summary:")
        for name, info in items[:5]:
            logger.info("  %s -> total_cost=%.2f", name, float(info.get("total_cost", float('nan'))))
    except Exception:
        logger.exception("Failed to log summary of results")
        return


def draw_layout_with_blocks(row_widths: List[List[float]],
                            row_height: float,
                            row_spacing: float,
                            block_widths: List[List[float]],
                            door_positions: List[List[Optional[str]]],
                            cost: Any,
                            algo: str,
                            save_path: Optional[str] = None) -> str:
    """Draw layout rows with colored blocks and save a PNG file.

    This function draws a multi-row layout where each row is an outer
    rectangle containing zero or more inner blocks (modules). Door
    positions are shown as red markers. The generated PNG path is
    returned for downstream publishing.

    Args:
        row_widths: per-row list of outer cell widths (each row is a list).
        row_height: height (in drawing units) of each row's outer box.
        row_spacing: vertical spacing between rows.
        block_widths: per-row list of inner block widths (aligned to cells).
        door_positions: per-row list of "top"/"bottom"/None markers.
        cost: numeric or string cost to show in the title.
        algo: algorithm name to include in the title.
        save_path: optional path to write the PNG; if omitted the image
            is saved into the package `res/` folder with a timestamped name.

    Returns:
        Absolute path to the saved PNG file.
    """
    # Ensure serif font for visual parity with existing Visualization.py
    try:
        plt.rcParams.update({"font.family": "serif"})
    except Exception:
        pass

    # Coerce numeric drawing parameters: inputs may be strings or other
    # JSON types from LLM/Dify. Use _to_number for robust conversion and
    # provide sensible defaults on failure.
    try:
        row_height = float(_to_number(row_height))
    except Exception:
        logger.debug("Invalid row_height %r; using default 1.0", row_height)
        row_height = 1.0
    try:
        row_spacing = float(_to_number(row_spacing))
    except Exception:
        logger.debug("Invalid row_spacing %r; using default 2.0", row_spacing)
        row_spacing = 2.0

    # Prepare save path
    if save_path is None:
        base = os.path.dirname(__file__)
        save_dir = os.path.abspath(os.path.join(base, "..", "res"))
        os.makedirs(save_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"layout_{timestamp}.png"
        save_path = os.path.join(save_dir, filename)

    fig, ax = plt.subplots(figsize=(10, 6))
    color_list = ["teal", "limegreen", "lightsalmon", "skyblue", "violet"]

    # Defensive fallback: if row_widths missing, attempt to derive from blocks
    if not row_widths:
        if block_widths and any(block_widths):
            # coerce block_widths to list rows; guard against string
            # rows which would otherwise iterate into characters.
            safe_rows = []
            for r in block_widths:
                if isinstance(r, str):
                    try:
                        parsed = _safe_parse_json_like(r)
                        if isinstance(parsed, list):
                            safe_rows.append(parsed)
                            continue
                    except Exception:
                        pass
                if isinstance(r, list):
                    safe_rows.append(r)
                else:
                    safe_rows.append([r])
            row_widths = safe_rows
        else:
            row_widths = [[1.0]]

    # Coerce all row_widths to numeric values up-front. This prevents
    # later TypeErrors when inputs contain strings (common from LLMs).
    numeric_row_widths: List[List[float]] = []
    for r_idx, row in enumerate(row_widths):
        newrow: List[float] = []
        # If a row was supplied as a JSON-like string, attempt to parse
        # it into a list before iterating. This avoids treating the
        # string as a sequence of characters.
        if isinstance(row, str):
            try:
                parsed = _safe_parse_json_like(row)
                if isinstance(parsed, list):
                    row = parsed
                else:
                    row = [row]
            except Exception:
                row = [row]
        if not isinstance(row, list):
            # Unexpected single token -> wrap
            row = [row]
        for j, v in enumerate(row):
            try:
                newrow.append(float(_to_number(v)))
            except Exception:
                logger.debug("Non-numeric cell width at row %d idx %d: %r; using 1.0", r_idx, j, v)
                newrow.append(1.0)
        numeric_row_widths.append(newrow)

    # Ensure block widths and door positions are aligned to numeric rows
    num_rows = len(numeric_row_widths)

    for row_idx in range(num_rows):
        widths = numeric_row_widths[row_idx] if row_idx < len(numeric_row_widths) else []
        blocks = block_widths[row_idx] if row_idx < len(block_widths) else []
        doors = door_positions[row_idx] if row_idx < len(door_positions) else []
        # If blocks or doors were provided as JSON-like strings, parse them
        if isinstance(blocks, str):
            try:
                parsed_b = _safe_parse_json_like(blocks)
                if isinstance(parsed_b, list):
                    blocks = parsed_b
                else:
                    blocks = [blocks]
            except Exception:
                blocks = [blocks]
        if isinstance(doors, str):
            try:
                parsed_d = _safe_parse_json_like(doors)
                if isinstance(parsed_d, list):
                    doors = parsed_d
                else:
                    doors = [doors]
            except Exception:
                doors = [doors]
        # At this point `widths` are already numeric (from numeric_row_widths)
        # but `blocks` may still contain strings; coerce them here.
        widths_f: List[float] = list(widths)

        blocks_f: List[float] = []
        for i_b, b in enumerate(blocks):
            try:
                blocks_f.append(float(_to_number(b)))
            except Exception:
                logger.debug("Non-numeric block width at row %d idx %d: %r; using 0.0", row_idx, i_b, b)
                blocks_f.append(0.0)

        total_width = sum(widths_f) if widths_f else (sum(blocks_f) if blocks_f else 1.0)
        x_start = 0
        y = -row_idx * (row_height + row_spacing) - row_spacing * 1.2

        # Outer row rectangle
        outer_rect = patches.Rectangle((x_start, y), total_width, row_height,
                                       edgecolor="black", facecolor="white", linewidth=2)
        ax.add_patch(outer_rect)

        x = x_start
        for i, w in enumerate(widths_f):
            # Separator line between outer cells
            if i > 0:
                ax.plot([x, x], [y, y + row_height], color="steelblue", linewidth=2)

            # Draw block if available for this cell index
            if i < len(blocks_f):
                bw = float(blocks_f[i])
                block_x = x + (w - bw) / 2
                block_y = y + row_height * 0.2
                block_h = row_height * 0.6
                block_color = color_list[i % len(color_list)]

                rect = patches.Rectangle((block_x, block_y), bw, block_h,
                                         facecolor=block_color, edgecolor="black")
                ax.add_patch(rect)
                # Center label inside the block
                ax.text(block_x + bw / 2, block_y + block_h / 2, f"{int(bw)}",
                        color="black", ha="center", va="center", fontsize=10)

            # Door marker
            if i < len(doors) and doors[i] in ["top", "bottom"]:
                door_x = x + w / 2
                door_y = y + row_height if doors[i] == "top" else y
                ax.plot(door_x, door_y, "ro", markersize=6)

            x += w

    # Use numeric_row_widths for limits to avoid mixed-type issues
    ax.set_xlim(0, max([sum(row) for row in numeric_row_widths]) + 5)
    ax.set_ylim(-num_rows * (row_height + row_spacing), row_spacing)
    ax.set_aspect("equal")
    ax.axis("off")

    # Title matches Visualization.py style but includes algorithm label
    title_algo = f" Algorithm: {algo}" if algo else ""
    plt.title(f"Total Transport Cost: {cost}{title_algo}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    try:
        plt.savefig(save_path, dpi=600)
    finally:
        plt.close()

    return os.path.abspath(save_path)


@mcp.tool()
def plot_results(
    run_output: Optional[Dict[str, Any]] = None,
    algo: Optional[str] = None,
    door_positions: Optional[Any] = None,
    module_lengths_reordered_rows: Optional[Any] = None,
    room_lengths: Optional[Any] = None,
    row_spacing: Optional[Any] = None,
    row_width: Optional[Any] = None,
    total_cost: Optional[Any] = None,
    output_dir: Optional[str] = None,
) -> Dict[str, str]:
    """Create a layout plot from input JSON and save/publish a PNG.

    Tool-level JSON schema and example (authoritative for LLM/Dify callers):

    {
    "module_lengths": { "type": "array", "items": { "type": "array", "items": { "type": "number" } } },
    "room_lengths": { "type": "array", "items": { "type": "number" } },
    "door_positions": { "type": "array", "items": { "anyOf": [ { "type": "string" }, { "type": "array", "items": { "anyOf": [ { "type": "string" }, { "type": "null" } ] } } ] } },
    "row_width": { "type": "number" },
    "row_height": { "type": "number" },
    "row_spacing": { "type": "number" },
    "cost": { "type": ["number", "string"] },
    "algo": { "type": "string" }
    },


    Example:
    {
      "module_lengths": [[18,21,14],[16,5,10,35],[8,20,15,22]],
      "room_lengths": [40,30,30,20,20,15,45,15,30,25,30],
      "door_positions": ["top","bottom","bottom","bottom","bottom","bottom","top","top","top","bottom","top"],
      "row_width": 1,
      "row_spacing": 2,
      "cost": 100,
      "algo": "abc"
    }
    """
    # Accept flexible input shapes: callers may pass the full run_output
    # dict, or provide the fields as explicit top-level parameters. If
    # `run_output` is not provided assemble it from the explicit args.
    if run_output is None:
        assembled: Dict[str, Any] = {}
        if algo is not None:
            assembled["algo"] = algo
        if door_positions is not None:
            assembled["door_positions"] = door_positions
        if module_lengths_reordered_rows is not None:
            assembled["module_lengths_reordered_rows"] = module_lengths_reordered_rows
        if room_lengths is not None:
            assembled["room_lengths"] = room_lengths
        if row_spacing is not None:
            assembled["row_spacing"] = row_spacing
        if row_width is not None:
            assembled["row_width"] = row_width
        if total_cost is not None:
            assembled["total_cost"] = total_cost
        if assembled:
            run_output = assembled

    # Normalize: if caller passed a wrapper dict like {'output': {...}}
    if isinstance(run_output, dict) and len(run_output) == 1:
        # common wrappers: {'output': {...}}, {'run_output': {...}}
        k = next(iter(run_output))
        if isinstance(run_output[k], dict):
            run_output = run_output[k]

    # If run_output is a JSON string, attempt to parse
    if isinstance(run_output, str):
        try:
            import json as _json

            run_output = _json.loads(run_output)
        except Exception:
            # leave as-is and rely on downstream validation
            pass

    base = os.path.dirname(__file__)
    res_dir = os.path.abspath(os.path.join(base, "..", "res"))
    if output_dir is None:
        output_dir = res_dir
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Saving layout plots to %s", output_dir)

    module_rows = run_output.get("module_lengths_reordered_rows") or run_output.get("module_lengths_rows")
    if module_rows is None:
        ml = run_output.get("module_lengths") or run_output.get("module_lengths_original")
        if ml and isinstance(ml, list) and ml and isinstance(ml[0], list):
            module_rows = ml

    # Normalize module_rows into a list-of-lists. Input from LLMs may be
    # a JSON-like string, a list of JSON-like strings, or a flat list.
    def _normalize_rows_of_lists(val: Any) -> Optional[List[List[Any]]]:
        if val is None:
            return None
        # Parse top-level JSON-like string
        if isinstance(val, str):
            try:
                parsed = _safe_parse_json_like(val)
                val = parsed
            except Exception:
                # leave as string and treat below
                pass

        if isinstance(val, list):
            # If already a proper list-of-lists, return as-is
            if val and all(isinstance(r, list) for r in val):
                return val
            # Otherwise, coerce each element: parse strings to list when possible,
            # wrap scalars into singleton lists to indicate per-row items.
            out: List[List[Any]] = []
            for item in val:
                if isinstance(item, str):
                    try:
                        p = _safe_parse_json_like(item)
                        if isinstance(p, list):
                            out.append(p)
                            continue
                        else:
                            out.append([p])
                    except Exception:
                        out.append([item])
                elif isinstance(item, list):
                    out.append(item)
                else:
                    out.append([item])
            return out
        # If it's a scalar number, treat as a single-row with that scalar
        return [[val]]

    module_rows = _normalize_rows_of_lists(module_rows)

    # If module_rows is still None/empty but a flat module_lengths list is
    # available, attempt to split it into multiple rows so modules are not
    # all drawn in a single compressed row. Use a sqrt-based heuristic to
    # choose a sensible number of rows (e.g. 11 modules -> 3 rows of 4/4/3).
    if not module_rows:
        ml_flat = run_output.get("module_lengths") or run_output.get("module_lengths_reordered") or run_output.get("layout_modules")
        try:
            ml_flat = _safe_parse_json_like(ml_flat) if isinstance(ml_flat, str) else ml_flat
        except Exception:
            pass
        if isinstance(ml_flat, list) and ml_flat and not isinstance(ml_flat[0], list):
            # coerce to numbers
            flat_nums: List[float] = []
            for v in ml_flat:
                try:
                    flat_nums.append(float(_to_number(v)))
                except Exception:
                    flat_nums.append(0.0)

            import math
            n = len(flat_nums)
            rows = max(1, int(round(math.sqrt(n))))
            # Build row sizes: distribute remainder across first rows
            base = n // rows
            rem = n % rows
            sizes: List[int] = [base + (1 if i < rem else 0) for i in range(rows)]
            module_rows = []
            idx = 0
            for sz in sizes:
                module_rows.append([int(x) for x in flat_nums[idx: idx + sz]])
                idx += sz

            # Also group doors_rows and room_rows if they are flat lists
            if doors_rows and isinstance(doors_rows, list) and doors_rows and not isinstance(doors_rows[0], list):
                grouped = []
                idx = 0
                for r in module_rows:
                    count = len(r)
                    grouped.append(doors_rows[idx: idx + count])
                    idx += count
                doors_rows = grouped
            if room_rows and isinstance(room_rows, list) and room_rows and not isinstance(room_rows[0], list):
                grouped = []
                idx = 0
                for r in module_rows:
                    count = len(r)
                    grouped.append(room_rows[idx: idx + count])
                    idx += count
                room_rows = grouped

    room_rows = run_output.get("room_lengths")
    # Normalize room_rows: allow a JSON-like string, a flat list of
    # numeric tokens, or a list-of-lists. Coerce numeric tokens to numbers
    # so downstream drawing logic receives numeric widths.
    def _normalize_room_lengths(val: Any) -> Optional[Any]:
        if val is None:
            return None
        if isinstance(val, str):
            try:
                parsed = _safe_parse_json_like(val)
                val = parsed
            except Exception:
                # leave as original string list/fallback
                pass

        if isinstance(val, list):
            # list-of-lists -> coerce inner tokens to numbers
            if val and all(isinstance(r, list) for r in val):
                out: List[List[float]] = []
                for r in val:
                    rownums: List[float] = []
                    for v in r:
                        try:
                            rownums.append(float(_to_number(v)))
                        except Exception:
                            rownums.append(0.0)
                    out.append(rownums)
                return out
            # flat list -> coerce to numbers
            out_flat: List[float] = []
            for v in val:
                try:
                    out_flat.append(float(_to_number(v)))
                except Exception:
                    out_flat.append(0.0)
            return out_flat
        # scalar -> single-item flat list
        try:
            return [float(_to_number(val))]
        except Exception:
            return [0.0]

    room_rows = _normalize_room_lengths(room_rows)
    # If room_rows is a flat list and module_rows is present, group into rows
    if room_rows and isinstance(room_rows, list) and room_rows and (not isinstance(room_rows[0], list)):
        if module_rows:
            grouped = []
            idx = 0
            for r in module_rows:
                count = len(r)
                grouped.append(room_rows[idx: idx + count])
                idx += count
            room_rows = grouped

    doors_rows = run_output.get("reordered_doors_rows") or run_output.get("door_positions") or run_output.get("door_positions_rows")
    if doors_rows and isinstance(doors_rows, list) and doors_rows and not isinstance(doors_rows[0], list):
        if module_rows:
            grouped = []
            idx = 0
            for r in module_rows:
                count = len(r)
                grouped.append(doors_rows[idx: idx + count])
                idx += count
            doors_rows = grouped

    # Normalize doors_rows into rows-of-lists as well (strings may appear).
    if doors_rows is not None:
        try:
            doors_rows = _normalize_rows_of_lists(doors_rows)
        except Exception:
            # keep as-is and allow downstream fallback
            pass

    # Drawing dimensions: prefer explicit `row_height`, fall back to
    # legacy `row_width` field used by some callers.
    row_height = run_output.get("row_height", run_output.get("row_width", 1))
    row_spacing = run_output.get("row_spacing", 2)

    # Prefer total_cost when present (most optimizer outputs use this),
    # then initial_cost, then generic cost field, then 0.
    cost = run_output.get("total_cost", run_output.get("initial_cost", run_output.get("cost", 0)))
    algo = run_output.get("algo")
    if not algo:
        res = run_output.get("results", {})
        if isinstance(res, dict) and len(res) == 1:
            algo = next(iter(res))
        else:
            algo = ""

    if module_rows is None:
        module_rows = []
    if room_rows is None:
        room_rows = module_rows if module_rows else []
    if doors_rows is None:
        doors_rows = [[None for _ in row] for row in room_rows]

    try:
        layout_path = draw_layout_with_blocks(
            row_widths=room_rows,
            row_height=row_height,
            row_spacing=row_spacing,
            block_widths=module_rows,
            door_positions=doors_rows,
            cost=cost,
            algo=algo,
        )
    except Exception:
        logger.exception("Failed to create layout image using inline drawing helper")
        layout_path = ""

    logger.info("Saved layout image: %s", layout_path)

    # Inline publishing: copy the saved image into a web folder and lazily
    # start a simple HTTP server to serve it. This avoids importing an
    # external script at runtime and keeps the MCP self-contained.
    published_url = ""
    try:
        web_dir = os.path.abspath(os.path.join(base, ".."))
        # The res directory is already under web_dir/res
        target_dir = os.path.abspath(os.path.join(web_dir, "res"))
        os.makedirs(target_dir, exist_ok=True)

        # Copy file into target_dir (skip copy if already in target_dir)
        if layout_path and os.path.exists(layout_path):
            try:
                filename = os.path.basename(layout_path)
                src_dir = os.path.abspath(os.path.dirname(layout_path))
                tgt_dir = os.path.abspath(target_dir)
                if src_dir != tgt_dir:
                    shutil.copy(layout_path, target_dir)
                else:
                    logger.info("Layout image already in publish dir; skipping copy")

                # Start HTTP server once (thread-safe enough for this use)
                global _publish_server_started, _publish_server_thread
                if not _publish_server_started:
                    def _serve():
                        os.chdir(web_dir)
                        server = HTTPServer(("0.0.0.0", _PUBLISH_PORT), SimpleHTTPRequestHandler)
                        server.serve_forever()

                    _publish_server_thread = threading.Thread(target=_serve, daemon=True)
                    _publish_server_thread.start()
                    _publish_server_started = True
                    logger.info("Started embedded HTTP server serving %s on port %d", web_dir, _PUBLISH_PORT)

                published_url = f"http://172.17.0.1:{_PUBLISH_PORT}/res/{filename}"
                logger.info("Published layout image URL: %s", published_url)
                print(f"Published layout URL: {published_url}")
                return {"layout": published_url}
            except Exception:
                logger.exception("Failed to copy or publish layout image")
    except Exception:
        logger.exception("Unexpected error while publishing image")

    # Final fallback: return the local filesystem path (publishing unavailable)
    logger.info("Returning local layout path: %s", layout_path)
    print(f"Local layout path (no publish): {layout_path}")
    return {"layout": layout_path}


if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host="172.17.0.1",
        port=5001,
        path="/optimization",
    )
