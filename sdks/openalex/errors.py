"""Exceptions raised by the OpenAlex SDK."""


class OpenAlexError(Exception):
    """Base class of every error raised by the OpenAlex SDK."""


class OpenAlexAuthError(OpenAlexError):
    """The API key was rejected (HTTP 401/403)."""


class OpenAlexRequestError(OpenAlexError):
    """The API answered with an unexpected HTTP status.

    Attributes:
        status_code: HTTP status returned by the API.
        body: Raw response body (truncated) to help debugging.
    """

    def __init__(self, message: str, status_code: int, body: str = "") -> None:
        """Create the error.

        Args:
            message: Human readable description.
            status_code: HTTP status returned by the API.
            body: Raw response body.
        """
        super().__init__(message)
        self.status_code = status_code
        self.body = body[:2000]


class OpenAlexConnectionError(OpenAlexError):
    """The API could not be reached (network error or timeout)."""
