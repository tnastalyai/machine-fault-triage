"""Exceptions raised by the library."""


class TriageError(Exception):
    """Base class for every error raised by this library."""


class InvalidRequestError(TriageError):
    """A triage run was started with arguments that cannot be used."""


class ReportTooLargeError(InvalidRequestError):
    """A fault report is longer than the limit of a triage run."""


class EvidenceTooLargeError(InvalidRequestError):
    """The evidence of a triage run is longer than its limit, so the model was not called."""


class PhotosRejectedError(InvalidRequestError):
    """The photos of a fault report cannot be read: there is no reader, or they break the limits."""


class DatasetError(TriageError):
    """An evaluation dataset could not be loaded or contradicts itself."""


class IncomparableRunsError(TriageError):
    """Two evaluation runs cannot be compared because they used different datasets."""


class ModelCallError(TriageError):
    """A model adapter could not get an answer from its provider."""


class DocumentLoadError(TriageError):
    """A document file could not be turned into pages of text."""
