"""Hospitality count modeling and forecasting platform."""
import warnings

# NumPy 2.5 deprecation raised from inside pandas datetime arithmetic.
warnings.filterwarnings("ignore", message="The 'generic' unit", category=DeprecationWarning)
