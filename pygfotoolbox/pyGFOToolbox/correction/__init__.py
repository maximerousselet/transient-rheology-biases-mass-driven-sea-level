from .gia_signal import correct_for_gia, gia_correction_url_file
from .low_degrees import read_low_degrees, replace_low_degrees, tn_correction_url_file

del low_degrees
del gia_signal

__all__ = [
    "correct_for_gia",
    "gia_correction_url_file",
    "read_low_degrees",
    "replace_low_degrees",
    "tn_correction_url_file",
]
