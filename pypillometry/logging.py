"""
logging.py
==========

Logging functionality for pypillometry package.

This module provides comprehensive logging control for the pypillometry package,
including level management, context managers, and integration with external
libraries like cmdstanpy.
"""

from loguru import logger
import sys
import logging
from contextlib import contextmanager
from typing import Generator

__all__ = [
    "logging_disable", "logging_enable", "logging_set_level",
    "logging_get_level", "loglevel", "nologging", "initialize_logging",
]

# Configure cmdstanpy logging (disabled by default)
cmdstanpy_logger = logging.getLogger("cmdstanpy")
cmdstanpy_logger.disabled = True

# whether logging is enabled (see logging_enable/logging_disable)
_enabled = True


def logging_disable() -> None:
    """
    Disable logging for all pypillometry submodules.
    """
    global _enabled
    logger.disable("pypillometry")
    cmdstanpy_logger.disabled = True
    _enabled = False


def logging_enable() -> None:
    """
    Enable logging for all pypillometry submodules.
    """
    global _enabled
    logger.enable("pypillometry")
    _enabled = True


def _show_progress() -> bool:
    """Whether progress bars (e.g., of downloads) are shown: only if logging
    is enabled and the level is "DEBUG" or "INFO"."""
    return _enabled and logging_get_level() in ("DEBUG", "INFO")


#: the logging levels and short names for them
_LEVELS = ("TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL")
_LEVEL_ALIASES = {"DBG": "DEBUG", "WARN": "WARNING", "ERR": "ERROR", "CRIT": "CRITICAL"}


def _level_name(level) -> str:
    """The name of the logging level `level` (case ignored, short names such
    as "WARN" allowed); ValueError if there is none."""
    name = str(level).strip().upper()
    name = _LEVEL_ALIASES.get(name, name)
    if name not in _LEVELS:
        raise ValueError(f"unknown logging level {level!r}; use one of "
                         f"{', '.join(_LEVELS)} (or {', '.join(_LEVEL_ALIASES)})")
    return name


def logging_set_level(level="INFO") -> None:
    """
    Set the logging level for all pypillometry submodules.

    In the case of DEBUG, the logging for cmdstanpy is also enabled.

    Parameters
    ----------
    level : str
        The logging level: "DEBUG", "INFO", "WARNING", "ERROR" or "CRITICAL"
        (also "TRACE" and "SUCCESS"), case ignored; short names: "DBG",
        "WARN", "ERR", "CRIT".

    Raises
    ------
    ValueError
        if `level` is not a logging level (the current level is kept)
    """
    level = _level_name(level)
    logger.remove()
    logger_format = (
        "<green>pp: {time:HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        #"<cyan>{name}</cyan>:"
        "<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    )    
    logger.add(sys.stderr, format=logger_format, level=level)
    logging_enable()
    
    # Enable cmdstanpy logging during DEBUG level
    if level == "DEBUG":
        cmdstanpy_logger.disabled = False
    else:
        cmdstanpy_logger.disabled = True


def logging_get_level() -> str:
    """
    Get the current logging level for pypillometry.
    
    Returns
    -------
    str
        The current logging level as a string (e.g., "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL").
    """
    try:
        # Get the numeric level from loguru
        numeric_level = logger._core.min_level
        
        # Use loguru's level system to get the name
        for level_name in ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]:
            if logger.level(level_name).no == numeric_level:
                return level_name
        
        # Fallback for custom levels
        return f"LEVEL_{numeric_level}"
    except Exception:
        return "UNKNOWN"


@contextmanager
def loglevel(level: str) -> Generator[None, None, None]:
    """
    Temporarily set the logging level for pypillometry submodules.
    The original level is restored when exiting the context.

    Parameters
    ----------
    level : str
        The temporary logging level (see :func:`logging_set_level`, e.g.
        "DEBUG" or "WARN").

    Examples
    --------
    >>> with loglevel("DEBUG"):
    ...     # Code here will use DEBUG level logging
    ...     pass
    >>> # Back to original logging level
    """
    original_level = logging_get_level()  # This returns a string, not a float
    logging_set_level(level)
    try:
        yield
    finally:
        logging_set_level(original_level)


@contextmanager
def nologging() -> Generator[None, None, None]:
    """
    Temporarily disable logging for pypillometry submodules.
    Logging is re-enabled when exiting the context.

    Examples
    --------
    >>> with nologging():
    ...     # Code here will not produce any logs
    ...     pass
    >>> # Logging is re-enabled
    """
    was_enabled = _enabled
    logging_disable()
    try:
        yield
    finally:
        if was_enabled:
            logging_enable()


def initialize_logging() -> None:
    """
    Initialize logging with default settings.
    
    This function is called automatically when the package is imported.
    """
    logging_set_level("INFO")
