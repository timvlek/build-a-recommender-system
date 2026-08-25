from __future__ import annotations

from typing import (
    Any, 
    Callable,
)
import numbers

def highlight_text(fn: Callable, properties: str | dict) -> Callable:
    """
    Creates a pandas Styler-compatible function that conditionally applies CSS styles.

    The returned function evaluates each value using the provided predicate `fn`.
    If the predicate returns True, CSS styling is applied using either:
      - a CSS string, or
      - a dictionary of CSS properties (converted to a CSS string)

    Parameters
    ----------
    fn : Callable
        A function that takes a single value and returns a boolean.
        Used to determine whether styling should be applied.
    properties : str | dict
        CSS styling to apply when `fn(val)` is True.
        - If str: must be a valid CSS string (e.g. "color: red; font-weight: bold;")
        - If dict: keys are CSS properties and values are CSS values
          (e.g. {"color": "red", "font-weight": "bold"})

    Returns
    -------
    Callable
        A function that takes a value and returns a CSS style string.
        This function is compatible with pandas Styler.map/applymap.
    """

    def style(val: Any) -> str:

        if isinstance(val, numbers.Number):

            # Check if the condition is satisfied for the current value
            if fn(val):

                if isinstance(val, numbers.Number):

                    # Case 1: user provided a dictionary of CSS properties
                    if isinstance(properties, dict):
                        # Convert dict → CSS string format
                        return "; ".join(f"{k}: {v}" for k, v in properties.items())

                    # Case 2: user provided a raw CSS string
                    if isinstance(properties, str):
                        return properties

            # If condition is not met, return no styling
            return ""
        
        return ""

    return style

# def highlight_significant_values(
#     val: Any,
#     threshold: float = 0.05, 
#     color: str = "red"
# ) -> str:
#     try:
#         if val < threshold:
#             return f"color: {color};"
#         return ""
#     except Exception:
#         return ""