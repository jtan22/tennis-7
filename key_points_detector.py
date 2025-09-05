
import cv2
import numpy as np
import logging
from constants import BGR_GREEN, BGR_RED, BGR_YELLOW, LineList, PointList
from line_utils import (
    find_lines_intersection,
    get_line_angle_in_degrees,
    get_line_x_at_y,
    find_middle_lines,
    predict_net_line_y,
    find_horizontal_lines,
    merge_horizontal_lines_with_other_lines,
    find_given_number_of_horizontal_lines,
    find_non_horizontal_lines,
    merge_vertical_lines_with_other_lines,
    find_given_number_of_vertical_lines)
from validation_status import ValidationStatus

logger = logging.getLogger(__name__)

class KeyPointsDetector:
    """
    Detects key points and lines on a tennis court image.
    """
    def __init__(self, image_path: str):
        self.image = cv2.imread(image_path)
        self.height, self.width, self.channels = self.image.shape
        logger.info(f"Image dimensions: {self.width}x{self.height}")
        self.key_horizontal_lines = None
        self.key_vertical_lines = None
        self.key_points = None

    def detect(self):
        lines = self._find_all_lines()
        self.key_horizontal_lines = self._try_find_key_horizontal_lines(lines)
        self.key_vertical_lines = self._find_key_vertical_lines(lines)
        self.key_points = self._find_key_points()

    def show(self):
        for line in self.key_horizontal_lines:
            x1, y1, x2, y2 = line
            cv2.line(self.image, (x1, y1), (x2, y2), BGR_RED, 2)
            cv2.putText(self.image, f"{x1}, {y1}", (x1, y1 - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BGR_RED, 2, cv2.LINE_AA)
        for line in self.key_vertical_lines:
            x1, y1, x2, y2 = line
            cv2.line(self.image, (x1, y1), (x2, y2), BGR_GREEN, 2)
            cv2.putText(self.image, f"{x1}, {y1}", (x1, y1 - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BGR_GREEN, 2, cv2.LINE_AA)
        for key_point in self.key_points:
            cv2.circle(self.image, key_point, 5, BGR_YELLOW, -1)
        cv2.imshow("Detected Lines", self.image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def _find_all_lines(self) -> LineList:
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150, apertureSize=3)
        cv2.imshow("Detected Edges", edges)
        line_groups = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=50, maxLineGap=10)
        if line_groups is None:
            logger.warning("No lines detected.")
            return []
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
    def _find_key_points(self) -> PointList:
        key_points = [
            find_lines_intersection(self.key_horizontal_lines[0], self.key_vertical_lines[0]), # 0
            find_lines_intersection(self.key_horizontal_lines[0], self.key_vertical_lines[4]), # 1
            find_lines_intersection(self.key_horizontal_lines[4], self.key_vertical_lines[0]), # 2
            find_lines_intersection(self.key_horizontal_lines[4], self.key_vertical_lines[4]), # 3
            find_lines_intersection(self.key_horizontal_lines[0], self.key_vertical_lines[1]), # 4
            find_lines_intersection(self.key_horizontal_lines[4], self.key_vertical_lines[1]), # 5
            find_lines_intersection(self.key_horizontal_lines[0], self.key_vertical_lines[3]), # 6
            find_lines_intersection(self.key_horizontal_lines[4], self.key_vertical_lines[3]), # 7
            find_lines_intersection(self.key_horizontal_lines[1], self.key_vertical_lines[1]), # 8
            find_lines_intersection(self.key_horizontal_lines[1], self.key_vertical_lines[3]), # 9
            find_lines_intersection(self.key_horizontal_lines[3], self.key_vertical_lines[1]), # A
            find_lines_intersection(self.key_horizontal_lines[3], self.key_vertical_lines[3]), # B
            find_lines_intersection(self.key_horizontal_lines[1], self.key_vertical_lines[2]), # C
            find_lines_intersection(self.key_horizontal_lines[3], self.key_vertical_lines[2])  # D
        ]
        logger.info(f"key_points: {key_points}")
        return key_points

    def _try_find_key_horizontal_lines(self, lines: LineList) -> LineList:
        key_horizontal_lines = self._find_key_horizontal_lines(lines, 5)
        logger.info(f"5 key_horizontal_lines: {key_horizontal_lines}")
        if len(key_horizontal_lines) == 5:
            validation_result = self._validate_horizontal_lines(key_horizontal_lines)
            if validation_result == ValidationStatus.MISSING_NET_LINE:
                key_horizontal_lines = self._find_key_horizontal_lines(lines, 4)
                logger.info(f"4 key_horizontal_lines: {key_horizontal_lines}")
                if len(key_horizontal_lines) == 4:
                    self._validate_horizontal_lines(key_horizontal_lines)
                    net_y = predict_net_line_y(key_horizontal_lines)
                    key_horizontal_lines.insert(2, (0, net_y, self.width, net_y))
        return key_horizontal_lines

    def _find_key_horizontal_lines(self, lines: LineList, size: int) -> LineList:
        horizontal_lines = find_horizontal_lines(lines)
        middle_lines = find_middle_lines(horizontal_lines, self.width, self.height)
        sorted_middle_lines = sorted(middle_lines, key=lambda item: item[1])
        partial_key_lines = find_given_number_of_horizontal_lines(sorted_middle_lines, size)
        return merge_horizontal_lines_with_other_lines(sorted_middle_lines, partial_key_lines)

    def _find_key_vertical_lines(self, lines: LineList) -> LineList:
        non_horizontal_lines = find_non_horizontal_lines(lines)
        middle_lines = find_middle_lines(non_horizontal_lines, self.width, self.height)
        sorted_middle_lines = sorted(middle_lines, key=lambda item: item[0])
        partial_key_lines = find_given_number_of_vertical_lines(sorted_middle_lines, 5)
        key_vertical_lines = merge_vertical_lines_with_other_lines(sorted_middle_lines, partial_key_lines)
        logger.info(f"key_vertical_lines: {key_vertical_lines}")
        self._validate_vertical_lines(key_vertical_lines)
        return key_vertical_lines

    def _validate_vertical_lines(self, vertical_lines: LineList) -> ValidationStatus:
        left_doubles_line_angle = get_line_angle_in_degrees(vertical_lines[0])
        left_singles_line_angle = get_line_angle_in_degrees(vertical_lines[1])
        centre_line_angle = get_line_angle_in_degrees(vertical_lines[2])
        right_singles_line_angle = get_line_angle_in_degrees(vertical_lines[3])
        right_doubles_line_angle = get_line_angle_in_degrees(vertical_lines[4])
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
        left_doubles_line_x = get_line_x_at_y(vertical_lines[0], self.height // 2)
        left_singles_line_x = get_line_x_at_y(vertical_lines[1], self.height // 2)
        centre_line_x = get_line_x_at_y(vertical_lines[2], self.height // 2)
        right_singles_line_x = get_line_x_at_y(vertical_lines[3], self.height // 2)
        right_doubles_line_x = get_line_x_at_y(vertical_lines[4], self.height // 2)
        # logger.info(f"left_doubles_line:  {left_doubles_line_x}")
        # logger.info(f"left_singles_line:  {left_singles_line_x}")
        # logger.info(f"centre_line:        {centre_line_x}")
        # logger.info(f"right_singles_line: {right_singles_line_x}")
        # logger.info(f"right_doubles_line: {right_doubles_line_x}")
        left_doubles_alley = left_singles_line_x - left_doubles_line_x
        left_service_box = centre_line_x - left_singles_line_x
        right_service_box = right_singles_line_x - centre_line_x
        right_doubles_alley = right_doubles_line_x - right_singles_line_x
        # logger.info(f"left_doubles_alley:  {left_doubles_alley}")
        # logger.info(f"left_service_box:    {left_service_box}")
        # logger.info(f"right_service_alley: {right_service_box}")
        # logger.info(f"right_doubles_alley: {right_doubles_alley}")
        if not abs(self.width / 2 - centre_line_x) / self.width < 0.2:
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

    def _validate_horizontal_lines(self, horizontal_lines: LineList) -> ValidationStatus:
        top_base_line_y = horizontal_lines[0][1]
        top_service_line_y = horizontal_lines[1][1]
        if len(horizontal_lines) == 5:
            half_court_line_y = horizontal_lines[2][1]
            bot_service_line_y = horizontal_lines[3][1]
            bot_base_line_y = horizontal_lines[4][1]
        else:
            bot_service_line_y = horizontal_lines[2][1]
            bot_base_line_y = horizontal_lines[3][1]
            half_court_line_y = predict_net_line_y(horizontal_lines)
        top_no_mans_land = top_service_line_y - top_base_line_y
        top_service_box = half_court_line_y - top_service_line_y
        bot_service_box = bot_service_line_y - half_court_line_y
        bot_no_mans_land = bot_base_line_y - bot_service_line_y
        # logger.info(f"top_base_line:    {top_base_line_y}")
        # logger.info(f"top_service_line: {top_service_line_y}")
        # logger.info(f"half_court_line:  {half_court_line_y}")
        # logger.info(f"bot_service_line: {bot_service_line_y}")
        # logger.info(f"bot_base_line:    {bot_base_line_y}")
        # logger.info(f"top_no_mans_land: {top_no_mans_land}")
        # logger.info(f"top_service_box:  {top_service_box}")
        # logger.info(f"bot_service_box:  {bot_service_box}")
        # logger.info(f"bot_no_mans_land: {bot_no_mans_land}")
        if not abs(self.height / 2 - half_court_line_y) / self.height < 0.2:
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

