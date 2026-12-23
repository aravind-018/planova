"""Public exports for Planova layout geometry foundation."""

from planova.layout.geometry import (
    DEFAULT_GRID_M,
    METRES_PER_FOOT,
    ft_to_m,
    grid_to_world,
    inset_rect,
    m_to_ft,
    make_rect_polygon,
    polygon_to_rect,
    rect_area_m2,
    rect_dimensions,
    rect_to_polygon,
    shared_edge_segment,
    snap_point,
    split_rect_horizontal,
    split_rect_vertical,
    world_to_grid,
)

__all__ = [
    "DEFAULT_GRID_M",
    "METRES_PER_FOOT",
    "ft_to_m",
    "grid_to_world",
    "inset_rect",
    "m_to_ft",
    "make_rect_polygon",
    "polygon_to_rect",
    "rect_area_m2",
    "rect_dimensions",
    "rect_to_polygon",
    "shared_edge_segment",
    "snap_point",
    "split_rect_horizontal",
    "split_rect_vertical",
    "world_to_grid",
]
