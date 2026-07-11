"""
transformations.py
------------------
This module provides utility functions for creating and manipulating
4x4 homogeneous transformation matrices used throughout PyRobot Studio.
"""

from __future__ import annotations
import numpy as np


class Transform:
    """
    Utility class for homogeneous transformation matrices.
    All angles are in radians.
    All distances are in millimetres.
    """

    # ==========================================================
    # Identity Transformation
    # ==========================================================

    @staticmethod
    def identity() -> np.ndarray:
        """Return a 4×4 identity transformation matrix."""
        return np.eye(4)

    # ==========================================================
    # Translation Matrices
    # ==========================================================

    @staticmethod
    def tx(distance: float) -> np.ndarray:
        """Translation along X-axis."""
        T = np.eye(4)
        T[0, 3] = distance
        return T

    @staticmethod
    def ty(distance: float) -> np.ndarray:
        """Translation along Y-axis."""
        T = np.eye(4)
        T[1, 3] = distance
        return T

    @staticmethod
    def tz(distance: float) -> np.ndarray:
        """Translation along Z-axis."""
        T = np.eye(4)
        T[2, 3] = distance
        return T

    @staticmethod
    def translate(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
        """
        Create a homogeneous translation matrix.

        Parameters
        ----------
        x : float
            Translation along X-axis.

        y : float
            Translation along Y-axis.

        z : float
            Translation along Z-axis.

        Returns
        -------
        np.ndarray
            4×4 homogeneous transformation matrix.
        """
        T = np.eye(4)
        T[0, 3] = x
        T[1, 3] = y
        T[2, 3] = z
        return T

    # ==========================================================
    # Rotation Matrices
    # ==========================================================

    @staticmethod
    def rx(angle: float) -> np.ndarray:
        """
        Rotation about X-axis.

        Parameters
        ----------
        angle : float
            Rotation angle in radians.
        """
        c = np.cos(angle)
        s = np.sin(angle)
        return np.array([
            [1, 0, 0, 0],
            [0, c, -s, 0],
            [0, s,  c, 0],
            [0, 0, 0, 1]
        ])

    @staticmethod
    def ry(angle: float) -> np.ndarray:
        """
        Rotation about Y-axis.
        """
        c = np.cos(angle)
        s = np.sin(angle)
        return np.array([
            [ c, 0, s, 0],
            [ 0, 1, 0, 0],
            [-s, 0, c, 0],
            [ 0, 0, 0, 1]
        ])

    @staticmethod
    def rz(angle: float) -> np.ndarray:
        """
        Rotation about Z-axis.
        """
        c = np.cos(angle)
        s = np.sin(angle)
        return np.array([
            [c, -s, 0, 0],
            [s,  c, 0, 0],
            [0,  0, 1, 0],
            [0,  0, 0, 1]
        ])

    # ==========================================================
    # Build Transform
    # ==========================================================

    @staticmethod
    @staticmethod
    def from_rotation_translation(
            rotation: np.ndarray,
            position: np.ndarray
    ) -> np.ndarray:
        """
        Construct a homogeneous transformation matrix
        from a rotation matrix and position vector.
        """
        T = np.eye(4)
        T[:3, :3] = rotation
        T[:3, 3] = position
        return T

    # ==========================================================
    # Extract Components
    # ==========================================================

    @staticmethod
    def position(T: np.ndarray) -> np.ndarray:
        """
        Return the position vector from a homogeneous transform.
        """
        return T[:3, 3].copy()

    @staticmethod
    def rotation(T: np.ndarray) -> np.ndarray:
        """
        Return the rotation matrix from a homogeneous transform.
        """
        return T[:3, :3].copy()

    # ==========================================================
    # Inverse Transformation
    # ==========================================================

    @staticmethod
    def inverse(T: np.ndarray) -> np.ndarray:
        """
        Compute the inverse of a homogeneous transformation matrix.
        """

        R = T[:3, :3]
        p = T[:3, 3]

        T_inv = np.eye(4)

        T_inv[:3, :3] = R.T
        T_inv[:3, 3] = -R.T @ p

        return T_inv

    # ==========================================================
    # Validation
    # ==========================================================

    @staticmethod
    def is_valid(T: np.ndarray, tolerance: float = 1e-6) -> bool:
        """
        Check whether a matrix is a valid homogeneous transformation.
        """
        if T.shape != (4, 4):
            return False

        if not np.allclose(T[3], [0, 0, 0, 1]):
            return False

        R = T[:3, :3]
        should_be_identity = R @ R.T

        if not np.allclose(should_be_identity, np.eye(3), atol=tolerance):
            return False

        if not np.isclose(np.linalg.det(R),1.0, atol=tolerance):
            return False

        return True