"""alkalichi: susceptibility of hot alkali vapours from the optical Bloch equations."""

import jax

from alkalichi.precision import get_precision, set_precision, using_precision

jax.config.update("jax_enable_x64", True)  # float64 reference solver

__version__ = "0.1.0.dev0"
__all__ = ["get_precision", "set_precision", "using_precision"]
