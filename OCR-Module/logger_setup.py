import os
import logging
from datetime import datetime

def get_system_logger(module_name="StudentRAG"):
    """
    Creates and returns a logger that writes to both the terminal and a file.
    Creates a new timestamped log file for each session inside the 'logger' directory.
    """
    
    log_dir = "logger"
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(module_name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_file = os.path.join(log_dir, f"session_{timestamp}.log")

        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_formatter = logging.Formatter('%(asctime)s | [%(levelname)s] | %(filename)s:%(lineno)d | %(message)s')
        file_handler.setFormatter(file_formatter)

        console_handler = logging.StreamHandler()
        console_formatter = logging.Formatter('[%(levelname)s] %(message)s')
        console_handler.setFormatter(console_formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger