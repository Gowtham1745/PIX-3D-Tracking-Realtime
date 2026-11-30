"""
MotionBridge Smoothing Filters

Provides Exponential Moving Average (EMA) and One-Euro filter implementations
for reducing jitter on landmarks and blendshapes.
"""

import math
import time
from typing import Optional
from dataclasses import dataclass, field
import numpy as np


@dataclass
class EMAFilter:
    """
    Exponential Moving Average filter for 1D, 2D, or 3D values.
    
    y[t] = alpha * x[t] + (1 - alpha) * y[t-1]
    
    Lower alpha = more smoothing, higher latency.
    Typical alpha: 0.1-0.5 for 30fps.
    """
    alpha: float = 0.3
    _value: Optional[np.ndarray] = field(default=None, repr=False)
    _initialized: bool = field(default=False, repr=False)

    def __post_init__(self):
        self.alpha = max(0.0, min(1.0, self.alpha))

    def update(self, value: np.ndarray) -> np.ndarray:
        """Update filter with new value and return smoothed result."""
        value = np.asarray(value, dtype=np.float32)
        
        if not self._initialized:
            self._value = value.copy()
            self._initialized = True
            return self._value
        
        # Handle shape changes gracefully
        if self._value.shape != value.shape:
            self._value = value.copy()
            return self._value
        
        self._value = self.alpha * value + (1.0 - self.alpha) * self._value
        return self._value

    def reset(self) -> None:
        """Reset filter state."""
        self._value = None
        self._initialized = False

    def get_value(self) -> Optional[np.ndarray]:
        """Get current smoothed value without updating."""
        return self._value.copy() if self._value is not None else None


@dataclass
class OneEuroFilter:
    """
    One-Euro Filter for adaptive smoothing.
    
    Combines low-pass filter with adaptive cutoff frequency based on
    signal derivative. Better preserves fast movements while smoothing jitter.
    
    Reference: "One Euro Filter" by G. Casiez et al. (2012)
    """
    min_cutoff: float = 1.0
    beta: float = 0.01
    d_cutoff: float = 1.0
    _prev_value: Optional[np.ndarray] = field(default=None, repr=False)
    _prev_derivative: Optional[np.ndarray] = field(default=None, repr=False)
    _prev_time: Optional[float] = field(default=None, repr=False)
    _initialized: bool = field(default=False, repr=False)

    def _alpha(self, cutoff: float, dt: float) -> float:
        """Compute smoothing factor from cutoff frequency and time delta."""
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def update(self, value: np.ndarray, timestamp: Optional[float] = None) -> np.ndarray:
        """Update filter with new value and optional timestamp."""
        value = np.asarray(value, dtype=np.float32)
        now = timestamp if timestamp is not None else time.time()
        
        if not self._initialized:
            self._prev_value = value.copy()
            self._prev_derivative = np.zeros_like(value)
            self._prev_time = now
            self._initialized = True
            return self._prev_value
        
        # Handle shape changes
        if self._prev_value.shape != value.shape:
            self._prev_value = value.copy()
            self._prev_derivative = np.zeros_like(value)
            self._prev_time = now
            return self._prev_value
        
        dt = now - self._prev_time
        if dt <= 0:
            dt = 1.0 / 60.0  # Fallback to 60fps
        
        # Estimate derivative
        derivative = (value - self._prev_value) / dt
        
        # Filter derivative with fixed cutoff
        d_alpha = self._alpha(self.d_cutoff, dt)
        filtered_derivative = (
            d_alpha * derivative + (1.0 - d_alpha) * self._prev_derivative
        )
        
        # Adaptive cutoff based on derivative magnitude
        cutoff = self.min_cutoff + self.beta * np.abs(filtered_derivative)
        
        # Filter value with adaptive cutoff
        alpha = self._alpha(cutoff, dt)
        filtered_value = alpha * value + (1.0 - alpha) * self._prev_value
        
        # Update state
        self._prev_value = filtered_value
        self._prev_derivative = filtered_derivative
        self._prev_time = now
        
        return filtered_value

    def reset(self) -> None:
        """Reset filter state."""
        self._prev_value = None
        self._prev_derivative = None
        self._prev_time = None
        self._initialized = False


class MultiEMAFilter:
    """
    Manages multiple EMA filters for arrays of landmarks/blendshapes.
    
    Each element gets its own filter instance for independent smoothing.
    """
    def __init__(self, num_elements: int, element_shape: tuple, alpha: float = 0.3):
        self.filters = [EMAFilter(alpha=alpha) for _ in range(num_elements)]
        self.element_shape = element_shape
        self._initialized = False

    def update(self, values: np.ndarray) -> np.ndarray:
        """
        Update all filters.
        
        Args:
            values: Array of shape (num_elements, *element_shape)
            
        Returns:
            Smoothed array of same shape
        """
        values = np.asarray(values, dtype=np.float32)
        
        if values.shape[0] != len(self.filters):
            # Recreate filters if count changes
            self.filters = [EMAFilter(alpha=self.filters[0].alpha) for _ in range(values.shape[0])]
        
        result = np.zeros_like(values)
        for i, (filt, val) in enumerate(zip(self.filters, values)):
            result[i] = filt.update(val)
        
        return result

    def reset(self) -> None:
        """Reset all filters."""
        for filt in self.filters:
            filt.reset()


class MultiOneEuroFilter:
    """
    Manages multiple One-Euro filters for arrays of landmarks/blendshapes.
    """
    def __init__(self, num_elements: int, element_shape: tuple, 
                 min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0):
        self.filters = [
            OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
            for _ in range(num_elements)
        ]
        self.element_shape = element_shape

    def update(self, values: np.ndarray, timestamp: Optional[float] = None) -> np.ndarray:
        """Update all filters."""
        values = np.asarray(values, dtype=np.float32)
        
        if values.shape[0] != len(self.filters):
            self.filters = [
                OneEuroFilter(min_cutoff=self.filters[0].min_cutoff,
                             beta=self.filters[0].beta,
                             d_cutoff=self.filters[0].d_cutoff)
                for _ in range(values.shape[0])
            ]
        
        result = np.zeros_like(values)
        for i, (filt, val) in enumerate(zip(self.filters, values)):
            result[i] = filt.update(val, timestamp)
        
        return result

    def reset(self) -> None:
        """Reset all filters."""
        for filt in self.filters:
            filt.reset()


def create_smoother(config) -> MultiEMAFilter | MultiOneEuroFilter:
    """
    Factory function to create appropriate smoother based on config.
    
    Args:
        config: SmoothingConfig instance
        
    Returns:
        Configured multi-filter instance
    """
    # Default sizes - will be resized on first update
    num_hands = 2
    hand_landmarks = 21
    face_blendshapes = 52
    
    if config.use_one_euro:
        return MultiOneEuroFilter(
            num_elements=max(num_hands * hand_landmarks, face_blendshapes),
            element_shape=(3,),
            min_cutoff=config.min_cutoff,
            beta=config.beta,
            d_cutoff=config.d_cutoff,
        )
    else:
        return MultiEMAFilter(
            num_elements=max(num_hands * hand_landmarks, face_blendshapes),
            element_shape=(3,),
            alpha=config.alpha,
        )


# Convenience functions for simple 1D/2D/3D smoothing
def ema_smooth(current: np.ndarray, previous: Optional[np.ndarray], alpha: float) -> np.ndarray:
    """Simple EMA smoothing for single values."""
    if previous is None:
        return current
    return alpha * current + (1.0 - alpha) * previous


def lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Linear interpolation between two values."""
    return a + t * (b - a)