from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ops_multi_modal")
except PackageNotFoundError:
    __version__ = "uninstalled"