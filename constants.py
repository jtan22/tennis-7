from typing import List, Tuple, TypeAlias

Line = Tuple[int, int, int, int]
LineList: TypeAlias = List[Line]

Point = Tuple[int, int]
PointList = List[Point]

Color = Tuple[int, int, int]

BGR_YELLOW  = (0,   255, 255)
BGR_WHITE   = (255, 255, 255)
BGR_BLACK   = (0,   0,   0)
BGR_RED     = (0,   0,   255)
BGR_GREEN   = (0,   255, 0)
BGR_BLUE    = (255, 0,   0)
BGR_CYAN    = (255, 255, 0)
BGR_MAGENTA = (255, 0,   255)
