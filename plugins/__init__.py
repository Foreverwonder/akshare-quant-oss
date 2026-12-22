"""
Plugins Package
===============
Place custom strategy plugins in this directory.
Plugins are auto-discovered when you call PluginRegistry.discover_plugins(__path__[0]).
"""

from core.strategy.plugins import strategy_plugin

# Import example plugins to register them
from .example_plugins import ExampleBreakoutStrategy, ExampleRSIStrategy

__all__ = ["ExampleBreakoutStrategy", "ExampleRSIStrategy"]
