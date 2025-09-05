import cv2
import numpy as np
import logging
from constants import BGR_GREEN, BGR_RED, BGR_YELLOW, Color, LineList, PointList, Line
from line_utils import (
    find_lines_intersection,
    is_line_horizontal,
    are_lines_next_to_each_other,
    extend_line_to_y_range,
    get_line_angle_in_degrees,
    get_line_x_at_y,
    is_line_in_the_middle)
from validation_status import ValidationStatus

logger = logging.getLogger(__name__)

def detect_lines(image_path):
    image = cv2.imread(image_path)
    height, width, channels = image.shape
    logger.info(f"Image dimensions: {width}x{height}")

    lines = find_all_lines(image)

    key_horizontal_lines = try_find_key_horizontal_lines(lines, width, height)
    key_vertical_lines = find_key_vertical_lines(lines, width, height)
    key_points = find_key_points(key_horizontal_lines, key_vertical_lines)

    draw_key_lines(image, key_horizontal_lines, BGR_RED)
    draw_key_lines(image, key_vertical_lines, BGR_GREEN)
    draw_key_points(image, key_points, BGR_YELLOW)

    show_image(image)

def show_image(image) -> None:    # Display the results
    cv2.imshow("Detected Lines", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def find_all_lines(image) -> LineList:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150, apertureSize=3)
    cv2.imshow("Detected Edges", edges)
    line_groups = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=50, maxLineGap=10)
    logger.info(f"Number of lines: {len(line_groups)}")
    return [group[0] for group in line_groups if group.any()]

# 0-4---------6-1
# | |         | |
# | |         | |
# | 8----C----9 |
# | |    |    | |
# | |    |    | |
# +-+----+----+-+
# | |    |    | |
# | |    |    | |
# | A----D----B |
# | |         | |
# | |         | |
# 2-5---------7-3
def find_key_points(key_horizontal_lines: LineList, key_vertical_lines: LineList) -> PointList:
    key_points = [
        find_lines_intersection(key_horizontal_lines[0], key_vertical_lines[0]), # 0
        find_lines_intersection(key_horizontal_lines[0], key_vertical_lines[4]), # 1
        find_lines_intersection(key_horizontal_lines[4], key_vertical_lines[0]), # 2
        find_lines_intersection(key_horizontal_lines[4], key_vertical_lines[4]), # 3
        find_lines_intersection(key_horizontal_lines[0], key_vertical_lines[1]), # 4
        find_lines_intersection(key_horizontal_lines[4], key_vertical_lines[1]), # 5
        find_lines_intersection(key_horizontal_lines[0], key_vertical_lines[3]), # 6
        find_lines_intersection(key_horizontal_lines[4], key_vertical_lines[3]), # 7
        find_lines_intersection(key_horizontal_lines[1], key_vertical_lines[1]), # 8
        find_lines_intersection(key_horizontal_lines[1], key_vertical_lines[3]), # 9
        find_lines_intersection(key_horizontal_lines[3], key_vertical_lines[1]), # A
        find_lines_intersection(key_horizontal_lines[3], key_vertical_lines[3]), # B
        find_lines_intersection(key_horizontal_lines[1], key_vertical_lines[2]), # C
        find_lines_intersection(key_horizontal_lines[3], key_vertical_lines[2])] # D
    logger.info(f"key_points: {key_points}")
    return key_points

def draw_key_points(image, key_points: PointList, color: Color) -> None:
    for key_point in key_points:
        cv2.circle(image, key_point, 5, color, -1)

def try_find_key_horizontal_lines(lines: LineList, width: int, height: int) -> LineList:
    key_horizontal_lines = find_key_horizontal_lines(lines, width, height, 5)
    logger.info(f"5 key_horizontal_lines: {key_horizontal_lines}")
    if len(key_horizontal_lines) == 5:
        validation_result = validate_horizontal_lines(key_horizontal_lines, height, 5)
        if validation_result == ValidationStatus.MISSING_NET_LINE:
            key_horizontal_lines = find_key_horizontal_lines(lines, width, height, 4)
            logger.info(f"4 key_horizontal_lines: {key_horizontal_lines}")
            if len(key_horizontal_lines) == 4:
                validate_horizontal_lines(key_horizontal_lines, height, 4)
                net_y = predict_net_line_y(key_horizontal_lines)
                key_horizontal_lines.insert(2, (0, net_y, width, net_y))
    return key_horizontal_lines

# bs / bm = ts / bs -> bs^2 = bm * ts
# ts / bs = tm / ts -> ts^2 = tm * bs -> ts^4 = tm^2 * bm * ts -> ts^3 = tm^2 * bm
def predict_net_line_y(lines: LineList) -> int:
    top_no_mans_land = lines[1][1] - lines[0][1]
    bot_no_mans_land = lines[3][1] - lines[2][1]
    return int((top_no_mans_land ** 2 * bot_no_mans_land) ** (1/3)) + lines[1][1]

def find_key_horizontal_lines(lines: LineList, width: int, height: int, size: int) -> LineList:
    horizontal_lines = find_horizontal_lines(lines)
    middle_lines = find_middle_lines(horizontal_lines, width, height)
    sorted_middle_lines = sorted(middle_lines, key=lambda item: item[1])
    partial_key_lines = find_horizontal_key_lines(sorted_middle_lines, size)
    return merge_horizontal_middle_key_lines(sorted_middle_lines, partial_key_lines)

def find_horizontal_lines(lines: LineList) -> LineList:
    horizontal_lines = []
    for line in lines:
        if not is_line_horizontal(line):
            continue
        horizontal_lines.append(line)
    return horizontal_lines

def merge_horizontal_middle_key_lines(middle_lines: LineList, partial_key_lines: LineList) -> LineList:
    key_lines = []
    for partial_key_line in partial_key_lines:
        group_lines = [line for line in middle_lines if abs(line[1] - partial_key_line[1]) < 3]
        # key_lines.extend(aggregate_horizontal_lines(group_lines))
        key_lines.append(merge_horizontal_lines(group_lines))
    return key_lines

def aggregate_horizontal_lines(group_lines: LineList) -> LineList:
    aggregated_lines = []
    min_x1 = min(line[0] for line in group_lines)
    min_y1 = min(line[1] for line in group_lines)
    max_x2 = max(line[2] for line in group_lines)
    max_y2 = max(line[3] for line in group_lines)
    aggregated_lines.append((min_x1, min_y1, max_x2, min_y1))
    aggregated_lines.append((min_x1, max_y2, max_x2, max_y2))
    return aggregated_lines

def find_horizontal_key_lines(middle_lines: LineList, size: int) -> LineList:
    min_length = 0
    max_length = 500
    length = (max_length + min_length) // 2
    potential_key_lines = find_potential_horizontal_key_lines(middle_lines, length)
    while len(potential_key_lines) != size and min_length != max_length:
        if len(potential_key_lines) < size:
            max_length = length
        else:
            min_length = length
        length = (max_length + min_length) // 2
        potential_key_lines = find_potential_horizontal_key_lines(middle_lines, length)
    logger.info(f"Final length: {length}")
    return potential_key_lines

def find_potential_horizontal_key_lines(middle_lines: LineList, min_length: int) -> LineList:
    potential_key_lines = []
    for line in middle_lines:
        x1, y1, x2, y2 = line
        if abs(x2 - x1) < min_length:
            continue
        potential_key_lines.append(line)
    return merge_potential_horizontal_key_lines(potential_key_lines)

def merge_potential_horizontal_key_lines(potential_key_lines: LineList) -> LineList:
    merged_potential_key_lines = []
    group_lines = [potential_key_lines[0]]
    for line in potential_key_lines:
        # logger.info(f"Line: {line}")
        if line[1] - group_lines[0][1] < 5:
            group_lines.append(line)
            continue
        merged_potential_key_lines.append(merge_horizontal_lines(group_lines))
        group_lines.clear()
        group_lines.append(line)
    merged_potential_key_lines.append(merge_horizontal_lines(group_lines))
    return merged_potential_key_lines

def merge_horizontal_lines(group_lines: LineList) -> Line:
    min_x1 = min(line[0] for line in group_lines)
    min_y1 = min(line[1] for line in group_lines)
    max_x2 = max(line[2] for line in group_lines)
    max_y2 = max(line[3] for line in group_lines)
    y = (min_y1 + max_y2) // 2
    return int(min_x1), int(y), int(max_x2), int(y)

def validate_horizontal_lines(key_lines: LineList, height: int, size: int) -> ValidationStatus:
    top_base_line = key_lines[0][1]
    top_service_line = key_lines[1][1]
    if size == 5:
        half_court_line = key_lines[2][1]
        bot_service_line = key_lines[3][1]
        bot_base_line = key_lines[4][1]
    else:
        bot_service_line = key_lines[2][1]
        bot_base_line = key_lines[3][1]
        half_court_line = predict_net_line_y(key_lines)
    top_no_mans_land = top_service_line - top_base_line
    top_service_box = half_court_line - top_service_line
    bot_service_box = bot_service_line - half_court_line
    bot_no_mans_land = bot_base_line - bot_service_line
    # logger.info(f"top_base_line:    {top_base_line}")
    # logger.info(f"top_service_line: {top_service_line}")
    # logger.info(f"half_court_line:  {half_court_line}")
    # logger.info(f"bot_service_line: {bot_service_line}")
    # logger.info(f"bot_base_line:    {bot_base_line}")
    # logger.info(f"top_no_mans_land: {top_no_mans_land}")
    # logger.info(f"top_service_box:  {top_service_box}")
    # logger.info(f"bot_service_box:  {bot_service_box}")
    # logger.info(f"bot_no_mans_land: {bot_no_mans_land}")
    if not abs(height / 2 - half_court_line) / height < 0.2:
        logger.warning("net line is too far away from the middle of the image")
        return ValidationStatus.MISSING_NET_LINE
    if not (top_no_mans_land < top_service_box < bot_service_box < bot_no_mans_land):
        logger.error("The size of the court boxes are not correct")
        return ValidationStatus.WRONG_NO_MANS_LAND_AND_SERVICE_BOX_SIZE
    if not (0.5 < top_no_mans_land / top_service_box < 0.75):
        logger.error("Top 2 boxes ratio is not correct")
        return ValidationStatus.WRONG_TOP_NO_MANS_LAND_AND_TOP_SERVICE_BOX_RATIO
    if not (0.5 < top_service_box / bot_service_box < 0.75):
        logger.error("The 2 service boxes ratio is not correct")
        return ValidationStatus.WRONG_TOP_SERVICE_BOX_AND_BOTTOM_SERVICE_BOX_RATIO
    if not (0.5 < bot_service_box / bot_no_mans_land < 0.85):
        logger.error("Bottom 2 boxes ratio is not correct")
        return ValidationStatus.WRONG_BOTTOM_SERVICE_BOX_AND_BOTTOM_NO_MANS_LAND_RATIO
    return ValidationStatus.SUCCESS



def find_key_vertical_lines(lines: LineList, width: int, height: int) -> LineList:
    non_horizontal_lines = find_non_horizontal_lines(lines)
    middle_lines = find_middle_lines(non_horizontal_lines, width, height)
    sorted_middle_lines = sorted(middle_lines, key=lambda item: item[0])
    partial_key_lines = find_5_vertical_key_lines(sorted_middle_lines)
    key_vertical_lines = merge_vertical_middle_key_lines(sorted_middle_lines, partial_key_lines)
    logger.info(f"key_vertical_lines: {key_vertical_lines}")
    validate_vertical_lines(key_vertical_lines, width, height)
    return key_vertical_lines

def find_non_horizontal_lines(lines: LineList) -> LineList:
    non_horizontal_lines = []
    for line in lines:
        if is_line_horizontal(line):
            continue
        non_horizontal_lines.append(line)
    return non_horizontal_lines

def merge_vertical_middle_key_lines(middle_lines: LineList, partial_key_lines: LineList) -> LineList:
    key_lines = []
    for partial_key_line in partial_key_lines:
        group_lines = [line for line in middle_lines if are_lines_next_to_each_other(partial_key_line, line)]
        # key_lines.extend(aggregate_vertical_lines(group_lines))
        key_lines.append(merge_vertical_lines(group_lines))
    return key_lines

def find_5_vertical_key_lines(middle_lines: LineList) -> LineList:
    min_length = 0
    max_length = 600
    length = (max_length + min_length) // 2
    potential_key_lines = find_potential_vertical_key_lines(middle_lines, length)
    while len(potential_key_lines) != 5 and min_length != max_length:
        if len(potential_key_lines) < 5:
            max_length = length
        else:
            min_length = length
        length = (max_length + min_length) // 2
        potential_key_lines = find_potential_vertical_key_lines(middle_lines, length)
    logger.info(f"Final length: {length}")
    return potential_key_lines

def find_potential_vertical_key_lines(middle_lines: LineList, min_length: int) -> LineList:
    potential_key_lines = []
    for line in middle_lines:
        x1, y1, x2, y2 = line
        if abs(y2 - y1) < min_length:
            continue
        potential_key_lines.append(line)
    return merge_potential_vertical_key_lines(potential_key_lines)

def merge_potential_vertical_key_lines(potential_key_lines: LineList) -> LineList:
    merged_potential_key_lines = []
    while potential_key_lines:
        group_lines = [potential_key_lines.pop(0)]
        i = 0
        while i < len(potential_key_lines):
            if are_lines_next_to_each_other(group_lines[0], potential_key_lines[i]):
                group_lines.append(potential_key_lines.pop(i))
            else:
                i += 1
        merged_potential_key_lines.append(merge_vertical_lines(group_lines))
    return merged_potential_key_lines

def merge_vertical_lines(group_lines: LineList) -> Line:
    # logger.info(f"merge_vertical_lines group_lines: {group_lines}")
    endpoints: PointList = ([ (x1, y1) for x1, y1, x2, y2 in group_lines ] + [ (x2, y2) for x1, y1, x2, y2 in group_lines ])
    min_y_point = min(endpoints, key=lambda point: point[1])
    max_y_point = max(endpoints, key=lambda point: point[1])
    return int(min_y_point[0]), int(min_y_point[1]), int(max_y_point[0]), int(max_y_point[1])

def aggregate_vertical_lines(group_lines: LineList) -> LineList:
    # logger.info(f"aggregate_vertical_lines group_lines: {group_lines}")
    aggregated_lines = []
    endpoints: PointList = ([ (x1, y1) for x1, y1, x2, y2 in group_lines ] + [ (x2, y2) for x1, y1, x2, y2 in group_lines ])
    min_y_point = min(endpoints, key=lambda point: point[1])
    max_y_point = max(endpoints, key=lambda point: point[1])
    for line in group_lines:
        aggregated_lines.append(extend_line_to_y_range(line, min_y_point[1], max_y_point[1]))
    return aggregated_lines

def validate_vertical_lines(key_lines: LineList, width: int, height: int) -> ValidationStatus:
    left_doubles_line_angle = get_line_angle_in_degrees(key_lines[0])
    left_singles_line_angle = get_line_angle_in_degrees(key_lines[1])
    centre_line_angle = get_line_angle_in_degrees(key_lines[2])
    right_singles_line_angle = get_line_angle_in_degrees(key_lines[3])
    right_doubles_line_angle = get_line_angle_in_degrees(key_lines[4])
    # logger.info(f"left_doubles_line_angle:  {left_doubles_line_angle}")
    # logger.info(f"left_singles_line_angle:  {left_singles_line_angle}")
    # logger.info(f"centre_line_angle:        {centre_line_angle}")
    # logger.info(f"right_singles_line_angle: {right_singles_line_angle}")
    # logger.info(f"right_doubles_line_angle: {right_doubles_line_angle}")
    if not (left_doubles_line_angle > left_singles_line_angle > centre_line_angle > right_singles_line_angle > right_doubles_line_angle):
        logger.error("Vertical lines are not in the correct shape")
        return ValidationStatus.WRONG_ORDER_OF_VERTICAL_LINES
    if not (abs(90 - centre_line_angle) < 10):
        logger.error("Centre line is not vertical")
        return ValidationStatus.NON_VERTICAL_CENTRE_LINE
    if not (abs(180 - left_singles_line_angle - right_singles_line_angle) < 10):
        logger.error("The 2 singles lines are not in the correct shape")
        return ValidationStatus.ASYMMETRICAL_SINGLES_LINES
    if not (abs(180 - left_doubles_line_angle - right_doubles_line_angle) < 10):
        logger.error("The 2 doubles lines are not in the correct shape")
        return ValidationStatus.ASYMMETRICAL_DOUBLES_LINES
    left_doubles_line = get_line_x_at_y(key_lines[0], height // 2)
    left_singles_line = get_line_x_at_y(key_lines[1], height // 2)
    centre_line = get_line_x_at_y(key_lines[2], height // 2)
    right_singles_line = get_line_x_at_y(key_lines[3], height // 2)
    right_doubles_line = get_line_x_at_y(key_lines[4], height // 2)
    # logger.info(f"left_doubles_line:  {left_doubles_line}")
    # logger.info(f"left_singles_line:  {left_singles_line}")
    # logger.info(f"centre_line:        {centre_line}")
    # logger.info(f"right_singles_line: {right_singles_line}")
    # logger.info(f"right_doubles_line: {right_doubles_line}")
    left_doubles_alley = left_singles_line - left_doubles_line
    left_service_box = centre_line - left_singles_line
    right_service_box = right_singles_line - centre_line
    right_doubles_alley = right_doubles_line - right_singles_line
    # logger.info(f"left_doubles_alley:  {left_doubles_alley}")
    # logger.info(f"left_service_box:    {left_service_box}")
    # logger.info(f"right_service_alley: {right_service_box}")
    # logger.info(f"right_doubles_alley: {right_doubles_alley}")
    if not abs(width / 2 - centre_line) / width < 0.2:
        logger.error("Centre line is not near the centre")
        return ValidationStatus.MISSING_CENTRE_LINE
    if not abs(left_service_box - right_service_box) < 10:
        logger.error("The 2 service boxes are not the same")
        return ValidationStatus.DIFFERENT_SIZES_OF_LEFT_AND_RIGHT_SERVICE_BOXES
    if not abs(left_doubles_alley - right_doubles_alley) < 10:
        logger.error("The 2 doubles alley are not the same")
        return ValidationStatus.DIFFERENT_SIZES_OF_LEFT_AND_RIGHT_DOUBLES_ALLEIES
    if not (0.3 < left_doubles_alley / left_service_box < 0.4):
        logger.error("The ratio of doubles alley and service box is not correct")
        return ValidationStatus.WRONG_DOUBLES_ALLEY_AND_SERVICE_BOX_RATIO
    return ValidationStatus.SUCCESS

def draw_key_lines(image, key_lines: LineList, color: Color):
    for line in key_lines:
        x1, y1, x2, y2 = line
        cv2.line(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"{x1}, {y1}", (x1, y1 - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def find_middle_lines(horizontal_lines: LineList, width: int, height: int) -> LineList:
    middle_lines = []
    for line in horizontal_lines:
        if not is_line_in_the_middle(line, width, height):
            continue
        middle_lines.append(line)
    return middle_lines

