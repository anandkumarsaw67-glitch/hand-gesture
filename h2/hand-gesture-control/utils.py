import math
import numpy as np

def calculate_distance(p1, p2):
    """Calculate Euclidean distance between two points (x, y)"""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

def calculate_angle(p1, p2, p3):
    """
    Calculate the angle between three points.
    p2 is the vertex.
    Returns angle in degrees (0 to 180).
    """
    a = np.array(p1[:2])
    b = np.array(p2[:2])
    c = np.array(p3[:2])
    
    ba = a - b
    bc = c - b
    
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return np.degrees(angle)

class Smoother:
    def __init__(self, smoothing_factor=0.15, dead_zone=2.5):
        """
        Smoothing factor: High value -> responsive but jittery. Low -> smooth but sluggish.
        Dead zone: Minimum pixel movement required to register a change, reducing micro-jitter.
        """
        self.base_smoothing_factor = smoothing_factor
        self.dead_zone = dead_zone
        self.prev_val = None
        
    def reset(self, new_val):
        """Reset the historical previous value to precisely match the target without drift."""
        self.prev_val = new_val

    def update(self, new_val):
        """Apply proportional exponential moving average and dead-zone for smoothing."""
        if self.prev_val is None:
            self.prev_val = new_val
            return new_val
        
        dx = new_val[0] - self.prev_val[0]
        dy = new_val[1] - self.prev_val[1]
        dist = math.hypot(dx, dy)
        
        if dist < self.dead_zone:
            # Ignore micro shakes
            return self.prev_val

        # Dynamic smoothing factor: faster movement = sharper response (closer to 1.0),
        # slower movement = smoother response (closer to base factor).
        dynamic_factor = min(1.0, self.base_smoothing_factor + (dist / 100.0) * 0.5)

        smooth_x = self.prev_val[0] + dynamic_factor * dx
        smooth_y = self.prev_val[1] + dynamic_factor * dy
        
        self.prev_val = (smooth_x, smooth_y)
        return self.prev_val
