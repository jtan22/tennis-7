import logging
import colorlog
from key_points_detector import KeyPointsDetector

# Configure logging
def setup_root_logger():
    handler = colorlog.StreamHandler()
    handler.setFormatter(colorlog.ColoredFormatter(
        '%(log_color)s%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        log_colors={
            'DEBUG': 'cyan',
            'INFO': 'green',
            'WARNING': 'yellow',
            'ERROR': 'red',
            'CRITICAL': 'bold_red',
        }
    ))
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(handler)
    return root_logger

def main():
    setup_root_logger()

    main_logger = logging.getLogger(__name__)
    main_logger.info('Start processing')
    detector = KeyPointsDetector("sample-court-02.webp")
    detector.detect()
    detector.show()
    main_logger.info('Finish processing')

if __name__ == "__main__":
  main()

