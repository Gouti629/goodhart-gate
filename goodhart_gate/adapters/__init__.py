"""Task adapters. Importing this package registers case generators in core.GENERATORS.

The Eval Protocol adapter is imported on demand (goodhart_gate.adapters.evalprotocol)
because it needs the optional ``evalprotocol`` extra; importing this package must not
require it.
"""

from goodhart_gate.adapters import toolgym  # noqa: F401
