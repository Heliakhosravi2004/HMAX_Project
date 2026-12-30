import torch
import numpy as np
import scipy
import matplotlib
import sklearn
import neurosush.hmax as h

print("Environment is ready!")
print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("SciPy:", scipy.__version__)
print("HMAX module:", h.__name__)

print("Available Gabor filters:",
      len(h.serre2007_gabor_bank()))