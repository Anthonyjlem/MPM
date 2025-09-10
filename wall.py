"""
Wall obstacle
"""


import taichi as ti
import taichi.math as tm


@ti.dataclass
class Wall:
    center: tm.vec2
    center_grid: tm.vec2  # center of wall in grid coordinates
    normal: tm.vec2
    vel: tm.vec2
    mu: float

    @ti.func
    def get_dist(self, position):
        """
        Computes the shortest distance from position to wall. Positive distance means the position is outside of the wall. Negative means the position is inside the wall (collision).

        Args:
            position: tm.vec2

        Returns:
            distance: float
        """
        normal = tm.normalize(self.normal)
        distance = tm.dot(position - self.center, normal)
        return distance

    @ti.func
    def get_dist_grid(self, grid_position):
        """
        Computes the shortest distance from position to wall. Positive distance means the position is outside of the wall. Negative means the position is inside the wall (collision).

        Args:
            position: tm.vec2

        Returns:
            distance: float
        """
        normal = tm.normalize(self.normal)
        distance = tm.dot(grid_position - self.center_grid, normal)
        return distance