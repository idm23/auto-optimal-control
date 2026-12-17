"""The solver's log."""

import logging

logger = logging.getLogger(__name__)


class Log:
    """What a solve says as it goes.

    Parameters
    ----------
    verbose : bool or int
        1 logs each step, 2 also the active-set route's detail.
    """

    def __init__(self, verbose: bool | int = False) -> None:
        self.verbose = verbose

    def say(self, *args: str) -> None:
        """Log a line, when verbose.

        Parameters
        ----------
        *args : str
            Its parts.
        """
        if self.verbose:
            logger.info(" ".join(map(str, args)))

    def detail(self, *args: str) -> None:
        """Log a line of the active-set route's detail, when ``verbose`` is 2.

        Parameters
        ----------
        *args : str
            Its parts.
        """
        if self.verbose and self.verbose > 1:
            logger.info(" ".join(map(str, args)))
