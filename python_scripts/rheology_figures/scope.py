"""
Declares the reproducible manuscript subset and the additional private comparison panels.
"""

PUBLIC_GROUPS = (
    ("4A", "4B", "S8"),
    ("S10",),
    ("S4", "S5", "S6", "S7"),
    ("S3", "S9"),
    ("2",),
    ("3",),
    ("1",),
    ("S1",),
    ("S2",),
)
PRIVATE_GROUPS = ()
AVAILABLE_COLLECTIONS = ("public",)
PUBLIC_FIGURES = tuple(number for group in PUBLIC_GROUPS for number in group)
FULL_FIGURES = PUBLIC_FIGURES + tuple(number for group in PRIVATE_GROUPS for number in group)
