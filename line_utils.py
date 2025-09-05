import logging
import math
from typing import Tuple

from constants import Line, LineList, Point, PointList

logger = logging.getLogger(__name__)

def find_middle_lines(horizontal_lines: LineList, width: int, height: int) -> LineList:
    middle_lines = []
    for line in horizontal_lines:
        if not is_line_in_the_middle(line, width, height):
            continue
        middle_lines.append(line)
    return middle_lines

def find_non_horizontal_lines(lines: LineList) -> LineList:
    non_horizontal_lines = []
    for line in lines:
        if is_line_horizontal(line):
            continue
        non_horizontal_lines.append(line)
    return non_horizontal_lines

def find_horizontal_lines(lines: LineList) -> LineList:
    horizontal_lines = []
    for line in lines:
        if not is_line_horizontal(line):
            continue
        horizontal_lines.append(line)
    return horizontal_lines

def is_line_horizontal(line: Line):
    x1, y1, x2, y2 = line
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    incline_radians = math.atan2(dy, dx)
    incline_degrees = math.degrees(incline_radians)
    return incline_degrees < 5

def is_line_in_the_middle(line: Line, width, height):
    x1, y1, x2, y2 = line
    rx = (x2 + x1) / 2 / width
    ry = (y2 + y1) / 2 / height
    if rx < 0.1 or rx > 0.9:
        return False
    if ry < 0.1 or ry > 0.9:
        return False
    return True

def get_line_angle_in_degrees(line: Line) -> float:
    """Calculates the angle of a line in degrees."""
    x1, y1, x2, y2 = line
    dx = x2 - x1
    dy = y2 - y1
    return math.degrees(math.atan2(dy, dx))

def are_lines_parallel(line1: Line, line2: Line, angle_tolerance: float = 3.0) -> bool:
    """Checks if two lines are parallel based on a given angle tolerance."""
    angle1 = get_line_angle_in_degrees(line1)
    normalized_angle1 = angle1 % 180
    angle2 = get_line_angle_in_degrees(line2)
    normalized_angle2 = angle2 % 180
    angle_diff = abs(normalized_angle1 - normalized_angle2)
    normalized_angle_diff = angle_diff % 180
    # logger.info(f"normalized_angle_diff: {normalized_angle_diff}")
    return normalized_angle_diff < angle_tolerance

def get_line_x_at_y(line: Line, y: int) -> int:
    a, b, c = get_standard_line_equation(line)
    return round(-(b * y + c) / a)

def get_standard_line_equation(line: Line) -> Tuple[float, float, float]:
    """
    Converts a line segment to the standard equation ax + by + c = 0.
    Returns the tuple (a, b, c).
    """
    x1, y1, x2, y2 = line
    a = y2 - y1
    b = x1 - x2
    c = -a * x1 - b * y1
    return a, b, c

def are_lines_next_to_each_other(line1: Line, line2: Line, distance_threshold: float = 10.0, angle_tolerance: float = 3.0) -> bool:
    """
    Determines if two lines are next to each other by checking for
    parallelism and a small distance between them.
    """
    # Step 1: Check if the lines are parallel
    if not are_lines_parallel(line1, line2, angle_tolerance):
        # logger.info("is not parallel")
        return False

    # Pick a point from the first line
    x0, y0 = line1[0], line1[1]

    # Get the coefficients (a, b, c) of the second line
    a, b, c = get_standard_line_equation(line2)

    # Use the point-to-line distance formula
    numerator = abs(a * x0 + b * y0 + c)
    denominator = math.sqrt(a**2 + b**2)

    # Avoid division by zero for points
    if denominator == 0:
        logger.info("denominator is 0")
        return False

    distance = numerator / denominator
    # logger.info(f"distance: {distance}, line1: {line1}, line2: {line2}")
    # Check if the distance is below the threshold
    return distance < distance_threshold

def extend_line_to_y_range(line: Line, new_y1: int, new_y2: int) -> Line:
    x1, y1, x2, y2 = line

    # Handle vertical lines (slope is undefined)
    if x1 == x2:
        return x1, new_y1, x1, new_y2

    # Calculate the slope (m)
    m = (y2 - y1) / (x2 - x1)

    # Handle horizontal lines (to avoid division by zero)
    if m == 0:
        return x1, new_y1, x2, new_y2

    # Calculate the y-intercept (c)
    c = y1 - m * x1

    # Calculate the new x-coordinates for the given new y-range
    new_x1 = round((new_y1 - c) / m)
    new_x2 = round((new_y2 - c) / m)

    return new_x1, new_y1, new_x2, new_y2

def find_lines_intersection(line1: Line, line2: Line) -> Point | None:
    a1, b1, c1 = get_standard_line_equation(line1)
    # logger.info(f"a1, b1, c1: {a1}, {b1}, {c1}")
    a2, b2, c2 = get_standard_line_equation(line2)
    # logger.info(f"a2, b2, c2: {a2}, {b2}, {c2}")

    # Calculate the determinant
    determinant = a1 * b2 - a2 * b1
    # logger.info(f"determinant: {determinant}")

    if determinant == 0:
        return None  # Lines are parallel or coincident

    x_intersection = round((b1 * c2 - b2 * c1) / determinant)
    y_intersection = round((a2 * c1 - a1 * c2) / determinant)

    return x_intersection, y_intersection

def merge_vertical_lines_with_other_lines(other_lines: LineList, vertical_lines: LineList) -> LineList:
    merged_vertical_lines = []
    for vertical_line in vertical_lines:
        group_lines = [line for line in other_lines if are_lines_next_to_each_other(vertical_line, line)]
        merged_vertical_lines.append(_join_vertical_lines(group_lines))
    return merged_vertical_lines

def find_given_number_of_vertical_lines(vertical_lines: LineList, number_of_lines: int) -> LineList:
    min_length = 0
    max_length = 600
    length = (max_length + min_length) // 2
    potential_vertical_lines = _find_long_enough_vertical_lines(vertical_lines, length)
    while len(potential_vertical_lines) != number_of_lines and min_length != max_length:
        if len(potential_vertical_lines) < number_of_lines:
            max_length = length
        else:
            min_length = length
        length = (max_length + min_length) // 2
        potential_vertical_lines = _find_long_enough_vertical_lines(vertical_lines, length)
    logger.info(f"Final length: {length}")
    return potential_vertical_lines

def _find_long_enough_vertical_lines(vertical_lines: LineList, min_length: int) -> LineList:
    long_enough_vertical_lines = []
    for line in vertical_lines:
        x1, y1, x2, y2 = line
        if abs(y2 - y1) < min_length:
            continue
        long_enough_vertical_lines.append(line)
    return _merge_vertical_lines(long_enough_vertical_lines)

def _merge_vertical_lines(vertical_lines: LineList) -> LineList:
    merged_vertical_lines = []
    while vertical_lines:
        group_lines = [vertical_lines.pop(0)]
        i = 0
        while i < len(vertical_lines):
            if are_lines_next_to_each_other(group_lines[0], vertical_lines[i]):
                group_lines.append(vertical_lines.pop(i))
            else:
                i += 1
        merged_vertical_lines.append(_join_vertical_lines(group_lines))
    return merged_vertical_lines

def _join_vertical_lines(group_lines: LineList) -> Line:
    # logger.info(f"merge_vertical_lines group_lines: {group_lines}")
    endpoints: PointList = ([ (x1, y1) for x1, y1, x2, y2 in group_lines ] + [ (x2, y2) for x1, y1, x2, y2 in group_lines ])
    min_y_point = min(endpoints, key=lambda point: point[1])
    max_y_point = max(endpoints, key=lambda point: point[1])
    return int(min_y_point[0]), int(min_y_point[1]), int(max_y_point[0]), int(max_y_point[1])

def _aggregate_vertical_lines(group_lines: LineList) -> LineList:
    # logger.info(f"aggregate_vertical_lines group_lines: {group_lines}")
    aggregated_lines = []
    endpoints: PointList = ([ (x1, y1) for x1, y1, x2, y2 in group_lines ] + [ (x2, y2) for x1, y1, x2, y2 in group_lines ])
    min_y_point = min(endpoints, key=lambda point: point[1])
    max_y_point = max(endpoints, key=lambda point: point[1])
    for line in group_lines:
        aggregated_lines.append(extend_line_to_y_range(line, min_y_point[1], max_y_point[1]))
    return aggregated_lines

def merge_horizontal_lines_with_other_lines(other_lines: LineList, horizontal_lines: LineList) -> LineList:
    merged_horizontal_lines = []
    for horizontal_line in horizontal_lines:
        group_lines = [line for line in other_lines if abs(line[1] - horizontal_line[1]) < 3]
        merged_horizontal_lines.append(_join_horizontal_lines(group_lines))
    return merged_horizontal_lines

def find_given_number_of_horizontal_lines(horizontal_lines: LineList, number_of_lines: int) -> LineList:
    min_length = 0
    max_length = 500
    length = (max_length + min_length) // 2
    potential_horizontal_lines = _find_long_enough_horizontal_lines(horizontal_lines, length)
    while len(potential_horizontal_lines) != number_of_lines and min_length != max_length:
        if len(potential_horizontal_lines) < number_of_lines:
            max_length = length
        else:
            min_length = length
        length = (max_length + min_length) // 2
        potential_horizontal_lines = _find_long_enough_horizontal_lines(horizontal_lines, length)
    logger.info(f"Final length: {length}")
    return potential_horizontal_lines

def _find_long_enough_horizontal_lines(horizontal_lines: LineList, min_length: int) -> LineList:
    long_enough_horizontal_lines = []
    for line in horizontal_lines:
        x1, y1, x2, y2 = line
        if abs(x2 - x1) < min_length:
            continue
        long_enough_horizontal_lines.append(line)
    return _merge_horizontal_lines(long_enough_horizontal_lines)

def _merge_horizontal_lines(horizontal_lines: LineList) -> LineList:
    merged_horizontal_lines = []
    if not horizontal_lines:
        return merged_horizontal_lines
    group_lines = [horizontal_lines[0]]
    for line in horizontal_lines:
        if line[1] - group_lines[0][1] < 5:
            group_lines.append(line)
            continue
        merged_horizontal_lines.append(_join_horizontal_lines(group_lines))
        group_lines.clear()
        group_lines.append(line)
    merged_horizontal_lines.append(_join_horizontal_lines(group_lines))
    return merged_horizontal_lines

def _join_horizontal_lines(group_lines: LineList) -> Line:
    # logger.info(f"group_lines: {group_lines}")
    min_x1 = min(line[0] for line in group_lines)
    min_y1 = min(line[1] for line in group_lines)
    max_x2 = max(line[2] for line in group_lines)
    max_y2 = max(line[3] for line in group_lines)
    y = (min_y1 + max_y2) // 2
    return int(min_x1), int(y), int(max_x2), int(y)

def _aggregate_horizontal_lines(group_lines: LineList) -> LineList:
    aggregated_lines = []
    min_x1 = min(line[0] for line in group_lines)
    min_y1 = min(line[1] for line in group_lines)
    max_x2 = max(line[2] for line in group_lines)
    max_y2 = max(line[3] for line in group_lines)
    aggregated_lines.append((min_x1, min_y1, max_x2, min_y1))
    aggregated_lines.append((min_x1, max_y2, max_x2, max_y2))
    return aggregated_lines

# bs / bm = ts / bs -> bs^2 = bm * ts
# ts / bs = tm / ts -> ts^2 = tm * bs -> ts^4 = tm^2 * bm * ts -> ts^3 = tm^2 * bm
def predict_net_line_y(lines: LineList) -> int:
    top_base_line = lines[0][1]
    top_service_line = lines[1][1]
    bot_service_line = lines[2][1]
    bot_base_line = lines[3][1]
    top_no_mans_land = top_service_line - top_base_line
    bot_no_mans_land = bot_base_line - bot_service_line
    return int((top_no_mans_land ** 2 * bot_no_mans_land) ** (1/3)) + lines[1][1]

