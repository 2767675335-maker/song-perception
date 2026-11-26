"""Load a model's optional dependencies only when that model is requested.

Song portability patch: retains the original registry keys and implementations.
"""
from importlib import import_module


class LazyRegistry(dict):
    def __init__(self, package, entries):
        super().__init__({key: None for key in entries})
        self.package = package
        self.entries = entries

    def __getitem__(self, key):
        value = super().__getitem__(key)
        if value is None:
            module, symbol = self.entries[key]
            value = getattr(import_module(module, self.package), symbol)
            self[key] = value
        return value
