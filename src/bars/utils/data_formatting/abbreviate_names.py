from __future__ import annotations


def abbreviate_names(names: list[str]) -> list[str]:
    """
    Abbreviates long names for better display.

    Parameters:
    names (list of str): A list of names to abbreviate.

    Returns:
    list of str: The abbreviated names.
    """
    result = []
    
    for name in names:
        parts = name.split("_")
        abbrev = "".join(part[0] for part in parts if part)
        result.append(abbrev)
    
    return result


names = [
    "this_is_an_example",
    "hello_world",
    "data_science_project"
]