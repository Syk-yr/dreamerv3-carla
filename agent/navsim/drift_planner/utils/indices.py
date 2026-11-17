# Minimal inference indices from the upstream DiffusionDrive/NAVSIM implementation.
class BoundingBox2DIndex:
    X = 0
    Y = 1
    POINT = slice(0, 2)
    HEADING = 2
    @classmethod
    def size(cls):
        return 5

class StateSE2Index:
    HEADING = 2
