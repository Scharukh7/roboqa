"""
Loguru compatibility shim.
Uses loguru if installed, falls back to stdlib logging otherwise.
"""

try:
    from loguru import logger
except ImportError:
    import logging
    import sys

    # Create a loguru-compatible logger using stdlib
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    ))

    logger = logging.getLogger("roboqa")
    logger.addHandler(_handler)
    logger.setLevel(logging.DEBUG)

    # Add loguru-style methods that stdlib doesn't have
    if not hasattr(logger, "success"):
        logger.success = logger.info
    if not hasattr(logger, "critical"):
        logger.critical = logger.error
