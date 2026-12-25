"""The only research default is the complete SP-NODE model."""
from .runtime import SPNode

def load():
    return SPNode()
