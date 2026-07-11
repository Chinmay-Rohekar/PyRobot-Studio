"""
pose.py
-------

Defines the Pose class used throughout PyRobot Studio.

A Pose represents the position and orientation of an object in 3D
space using a 4×4 homogeneous transformation matrix.

Author : Sunilsing Rajput
Project: PyRobot Studio
"""

from __future__ import annotations
import numpy as np
from geometry.transformations import Transform


class Pose:
    """
    Represents a 3D pose.

    A pose consists of:

        • Position
        • Orientation

    stored internally as a 4×4 homogeneous transformation matrix.
    """

    # ==========================================================
    # Constructor
    # ==========================================================

    def __init__(self, transform: np.ndarray | None = None):
        """
        Parameters
        ----------
        transform : np.ndarray, optional

            4×4 homogeneous transformation matrix.

            If None, an identity transformation is created.
        """

        if transform is None:
            self._T = Transform.identity()

        else:

            if not Transform.is_valid(transform):
                raise ValueError("Invalid homogeneous transformation matrix.")

            self._T = transform.copy()

    # ==========================================================
    # Properties
    # ==========================================================

    @property
    def matrix(self) -> np.ndarray:
        """Return the complete transformation matrix."""
        return self._T.copy()

    @property
    def position(self) -> np.ndarray:
        """Return the XYZ position."""
        return Transform.position(self._T)

    @property
    def rotation(self) -> np.ndarray:
        """Return the 3×3 rotation matrix."""
        return Transform.rotation(self._T)

    @property
    def x(self) -> float:
        return float(self._T[0, 3])

    @property
    def y(self) -> float:
        return float(self._T[1, 3])

    @property
    def z(self) -> float:
        return float(self._T[2, 3])

    # ==========================================================
    # Methods
    # ==========================================================

    def copy(self) -> "Pose":
        """Return a deep copy of this pose."""
        return Pose(self._T)

    def inverse(self) -> "Pose":
        """Return the inverse pose."""
        return Pose(Transform.inverse(self._T))

    def transform(self, other: "Pose") -> "Pose":
        """
        Apply another pose to this pose.

        Equivalent to

            self * other
        """

        return Pose(self._T @ other.matrix)

    # ==========================================================
    # Operator Overloading
    # ==========================================================

    def __matmul__(self, other: "Pose") -> "Pose":
        """
        Pose multiplication using the @ operator.

        Example
        -------

        T03 = T01 @ T12
        """

        return self.transform(other)

    # ==========================================================
    # String Representation
    # ==========================================================

    def __repr__(self) -> str:

        return (
            f"Pose("
            f"x={self.x:.3f}, "
            f"y={self.y:.3f}, "
            f"z={self.z:.3f})"
        )