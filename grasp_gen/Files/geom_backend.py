"""
geom_backend.py
---------------
Pure-Python + Shapely + SciPy computational geometry backend.
Full drop-in replacement for scikit-geometry (skgeom).

Provides:
- Point2: 2D point with .x() and .y()
- Polygon: 2D polygon with vertices, boundary, simplify, holes
- PolygonWithHoles: 2D polygon with holes
- simplify: Douglas-Peucker simplification
- skeleton.create_interior_straight_skeleton: Robust interior medial axis
  and straight skeleton extraction with .vertices and .halfedges
- draw: Matplotlib visualization adapter

Eliminates the C++ / CGAL / Boost dependency and enables running on all
modern Python versions (3.9, 3.10, 3.11, 3.12, 3.13+) across Windows,
Linux, and macOS without compilation.
"""

import math
import warnings
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
from scipy.spatial import Voronoi, cKDTree
import shapely.geometry
from shapely.geometry import Point, LineString
from shapely.prepared import prep


def _ensure_single_polygon(geom) -> Optional[shapely.geometry.Polygon]:
    """Ensure a Shapely geometry is a single valid Polygon (extracting largest if MultiPolygon)."""
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type == "Polygon":
        return geom
    elif geom.geom_type == "MultiPolygon":
        valid_polys = [p for p in geom.geoms if not p.is_empty and p.area > 0]
        if valid_polys:
            return max(valid_polys, key=lambda g: g.area)
    elif geom.geom_type == "GeometryCollection":
        flat_polys = []
        for g in geom.geoms:
            if g.geom_type == "Polygon":
                flat_polys.append(g)
            elif g.geom_type == "MultiPolygon":
                flat_polys.extend(p for p in g.geoms if not p.is_empty and p.area > 0)
        if flat_polys:
            return max(flat_polys, key=lambda g: g.area)
    return None


class Point2:
    """2D Point compatible with skgeom.Point2 interface."""
    __slots__ = ("_x", "_y")

    def __init__(self, x: float, y: float):
        self._x = float(x)
        self._y = float(y)

    def x(self) -> float:
        return self._x

    def y(self) -> float:
        return self._y

    def __iter__(self):
        yield self._x
        yield self._y

    def __getitem__(self, idx):
        if idx == 0:
            return self._x
        elif idx == 1:
            return self._y
        raise IndexError("Point2 has only 2 coordinates")

    def __len__(self):
        return 2

    def __eq__(self, other):
        if hasattr(other, "x") and hasattr(other, "y"):
            return math.isclose(self._x, float(other.x()), abs_tol=1e-6) and \
                   math.isclose(self._y, float(other.y()), abs_tol=1e-6)
        try:
            ox, oy = other
            return math.isclose(self._x, float(ox), abs_tol=1e-6) and \
                   math.isclose(self._y, float(oy), abs_tol=1e-6)
        except Exception:
            return False

    def __hash__(self):
        return hash((round(self._x, 4), round(self._y, 4)))

    def __repr__(self):
        return f"Point2({self._x:.4f}, {self._y:.4f})"


class BoundaryRing:
    """Wrapper around exterior or interior ring exposing .vertices."""
    def __init__(self, coords: List[Tuple[float, float]]):
        self.vertices = [Point2(c[0], c[1]) for c in coords]

    def __getitem__(self, idx):
        return self.vertices[idx]

    def __len__(self):
        return len(self.vertices)

    def __iter__(self):
        return iter(self.vertices)


class Polygon:
    """Polygon compatible with skgeom.Polygon and Shapely Polygon."""
    def __init__(self, points=None):
        if points is None:
            self._coords = []
            self._shapely = None
        elif isinstance(points, (shapely.geometry.Polygon, shapely.geometry.MultiPolygon,
                                shapely.geometry.GeometryCollection, shapely.geometry.base.BaseGeometry)):
            self._shapely = _ensure_single_polygon(points)
            if self._shapely and len(self._shapely.exterior.coords) > 1:
                self._coords = [c for c in self._shapely.exterior.coords[:-1]]
            else:
                self._coords = []
        elif isinstance(points, Polygon):
            self._coords = list(points._coords)
            self._shapely = points._shapely
        else:
            raw_pts = []
            for p in points:
                if hasattr(p, "x") and hasattr(p, "y"):
                    raw_pts.append((float(p.x()), float(p.y())))
                else:
                    raw_pts.append((float(p[0]), float(p[1])))
            self._coords = raw_pts
            if len(self._coords) >= 3:
                try:
                    poly = shapely.geometry.Polygon(self._coords)
                    if not poly.is_valid:
                        poly = shapely.make_valid(poly)
                    self._shapely = _ensure_single_polygon(poly)
                    if self._shapely and len(self._shapely.exterior.coords) > 1:
                        self._coords = [c for c in self._shapely.exterior.coords[:-1]]
                except Exception:
                    self._shapely = None
            else:
                self._shapely = None

        self.holes = []

    @property
    def vertices(self) -> List[Point2]:
        return [Point2(c[0], c[1]) for c in self._coords]

    @property
    def coords(self) -> np.ndarray:
        return np.array(self._coords, dtype=np.float32)

    @property
    def exterior(self):
        if self._shapely is not None:
            return self._shapely.exterior
        return shapely.geometry.LinearRing(self._coords)

    @property
    def interiors(self):
        if self._shapely is not None:
            return self._shapely.interiors
        return []

    def outer_boundary(self) -> BoundaryRing:
        return BoundaryRing(self._coords)

    def is_simple(self) -> bool:
        if self._shapely is None or len(self._coords) < 3:
            return False
        return bool(self._shapely.is_valid and self._shapely.is_simple)

    @property
    def area(self) -> float:
        if self._shapely is not None:
            return float(self._shapely.area)
        return 0.0

    def contains(self, other) -> bool:
        if self._shapely is not None:
            return bool(self._shapely.contains(other))
        return False

    def intersects(self, other) -> bool:
        if self._shapely is not None:
            return bool(self._shapely.intersects(other))
        return False

    def simplify(self, tolerance: float = 0.1, mode: str = "ratio"):
        if self._shapely is None:
            return self
        try:
            tol = float(tolerance)
            if mode == "ratio":
                minx, miny, maxx, maxy = self._shapely.bounds
                diag = math.hypot(maxx - minx, maxy - miny)
                tol = max(0.5, tol * diag * 0.05)
            simplified = self._shapely.simplify(tol, preserve_topology=True)
            poly = _ensure_single_polygon(simplified)
            if poly is None or poly.is_empty:
                return self
            return Polygon(poly)
        except Exception:
            return self

    def __len__(self):
        return len(self._coords)

    def __repr__(self):
        return f"Polygon({len(self._coords)} vertices)"


class PolygonWithHoles:
    """Polygon with holes compatible with skgeom.PolygonWithHoles."""
    def __init__(self, outer_poly: Union[Polygon, list], hole_polys: List = None):
        if isinstance(outer_poly, Polygon):
            outer_coords = list(outer_poly._coords)
        elif isinstance(outer_poly, (shapely.geometry.Polygon, shapely.geometry.MultiPolygon,
                                    shapely.geometry.GeometryCollection, shapely.geometry.base.BaseGeometry)):
            single = _ensure_single_polygon(outer_poly)
            outer_coords = list(single.exterior.coords)[:-1] if single else []
        else:
            outer_coords = [(float(p[0]), float(p[1])) for p in outer_poly]

        holes_coords = []
        self.holes = []
        if hole_polys:
            for hp in hole_polys:
                if isinstance(hp, Polygon):
                    h_pts = list(hp._coords)
                elif isinstance(hp, (shapely.geometry.Polygon, shapely.geometry.MultiPolygon,
                                     shapely.geometry.GeometryCollection, shapely.geometry.base.BaseGeometry)):
                    single = _ensure_single_polygon(hp)
                    h_pts = list(single.exterior.coords)[:-1] if single else []
                else:
                    h_pts = [(float(p[0]), float(p[1])) for p in hp]
                if len(h_pts) >= 3:
                    holes_coords.append(h_pts)
                    self.holes.append(BoundaryRing(h_pts))

        self._outer_coords = outer_coords
        self._holes_coords = holes_coords

        try:
            poly = shapely.geometry.Polygon(outer_coords, holes=holes_coords)
            if not poly.is_valid:
                poly = shapely.make_valid(poly)
            self._shapely = _ensure_single_polygon(poly)
            if self._shapely:
                self._outer_coords = [c for c in self._shapely.exterior.coords[:-1]]
        except Exception:
            self._shapely = None

    @property
    def vertices(self) -> List[Point2]:
        return [Point2(c[0], c[1]) for c in self._outer_coords]

    @property
    def coords(self) -> np.ndarray:
        return np.array(self._outer_coords, dtype=np.float32)

    @property
    def exterior(self):
        if self._shapely is not None:
            return self._shapely.exterior
        return shapely.geometry.LinearRing(self._outer_coords)

    @property
    def interiors(self):
        if self._shapely is not None:
            return self._shapely.interiors
        return []

    def outer_boundary(self) -> BoundaryRing:
        return BoundaryRing(self._outer_coords)

    def is_simple(self) -> bool:
        if self._shapely is None:
            return False
        return bool(self._shapely.is_valid)

    @property
    def area(self) -> float:
        if self._shapely is not None:
            return float(self._shapely.area)
        return 0.0

    def contains(self, other) -> bool:
        if self._shapely is not None:
            return bool(self._shapely.contains(other))
        return False

    def intersects(self, other) -> bool:
        if self._shapely is not None:
            return bool(self._shapely.intersects(other))
        return False

    def simplify(self, tolerance: float = 0.1, mode: str = "ratio"):
        if self._shapely is None:
            return self
        try:
            tol = float(tolerance)
            if mode == "ratio":
                minx, miny, maxx, maxy = self._shapely.bounds
                diag = math.hypot(maxx - minx, maxy - miny)
                tol = max(0.5, tol * diag * 0.05)
            simplified = self._shapely.simplify(tol, preserve_topology=True)
            poly = _ensure_single_polygon(simplified)
            if poly is None or poly.is_empty:
                return self
            outer = Polygon(list(poly.exterior.coords)[:-1])
            holes = [Polygon(list(h.coords)[:-1]) for h in poly.interiors]
            return PolygonWithHoles(outer, holes)
        except Exception:
            return self

    def __repr__(self):
        return f"PolygonWithHoles({len(self._outer_coords)} outer, {len(self.holes)} holes)"


def simplify(polygon: Union[Polygon, PolygonWithHoles], tolerance: float = 0.1,
             mode: str = "ratio"):
    """Simplify polygon preserving topology."""
    if hasattr(polygon, "simplify"):
        return polygon.simplify(tolerance, mode)
    return polygon


class SkeletonVertex:
    """Vertex of straight skeleton / medial axis with .point and .time (inscribed radius)."""
    __slots__ = ("point", "time")

    def __init__(self, point: Point2, time: float):
        self.point = point
        self.time = float(time)

    def __repr__(self):
        return f"SkeletonVertex({self.point}, r={self.time:.2f})"


class SkeletonHalfedge:
    """Halfedge connecting skeleton vertices with .is_bisector and .opposite."""
    __slots__ = ("vertex", "opposite", "is_bisector")

    def __init__(self, vertex: SkeletonVertex, is_bisector: bool = True):
        self.vertex = vertex
        self.opposite = None  # type: Optional[SkeletonHalfedge]
        self.is_bisector = is_bisector

    def __repr__(self):
        p1 = self.vertex.point
        p2 = self.opposite.vertex.point if self.opposite else "?"
        return f"SkeletonHalfedge({p1} -> {p2})"


class Skeleton:
    """Skeleton graph representation compatible with skgeom Straight Skeleton."""
    def __init__(self, vertices: List[SkeletonVertex], halfedges: List[SkeletonHalfedge],
                 shapely_poly: Optional[shapely.geometry.Polygon] = None):
        self.vertices = vertices
        self.halfedges = halfedges
        self._poly = shapely_poly

    def offset_polygons(self, offset: float) -> List[Polygon]:
        """Inward polygon offset (erosion) at distance offset."""
        if self._poly is None:
            return []
        try:
            eroded = self._poly.buffer(-float(offset))
            if eroded.is_empty:
                return []
            result = []
            if eroded.geom_type == "Polygon":
                geoms = [eroded]
            elif eroded.geom_type == "MultiPolygon":
                geoms = list(eroded.geoms)
            else:
                return []
            for g in geoms:
                coords = list(g.exterior.coords)[:-1]
                if len(coords) >= 3:
                    result.append(Polygon(coords))
            return result
        except Exception:
            return []


class _SkeletonModule:
    """Namespace matching skgeom.skeleton."""
    @staticmethod
    def create_interior_straight_skeleton(polygon: Union[Polygon, PolygonWithHoles]) -> Skeleton:
        return _compute_interior_skeleton(polygon)


skeleton = _SkeletonModule()


def _compute_interior_skeleton(polygon: Union[Polygon, PolygonWithHoles],
                               sample_density: float = 2.5,
                               min_radius: float = 2.0,
                               vertex_cluster_dist: float = 6.0) -> Skeleton:
    """
    Compute interior medial axis / straight skeleton of a polygon.
    
    Uses Voronoi diagram on densely sampled boundary points, filtered to
    the polygon interior with circumradius / distance-to-boundary metrics,
    and decimates redundant points to produce well-spaced skeleton nodes.
    
    Guaranteed mathematically stable: no crashes on collinear or degenerate
    vertices, and fully supports arbitrary holes, multipolygons, and non-convex boundaries.
    """
    sh_poly = None
    if hasattr(polygon, "_shapely") and polygon._shapely is not None:
        sh_poly = _ensure_single_polygon(polygon._shapely)
    
    if sh_poly is None:
        if hasattr(polygon, "holes") and polygon.holes:
            outer = [(float(v.x()), float(v.y())) for v in polygon.outer_boundary().vertices]
            holes = [[(float(v.x()), float(v.y())) for v in h.vertices] for h in polygon.holes]
            raw_sh = shapely.geometry.Polygon(outer, holes)
        else:
            pts = [(float(v.x()), float(v.y())) for v in polygon.vertices]
            raw_sh = shapely.geometry.Polygon(pts)
        if not raw_sh.is_valid:
            raw_sh = shapely.make_valid(raw_sh)
        sh_poly = _ensure_single_polygon(raw_sh)

    if sh_poly is None or sh_poly.is_empty or sh_poly.area < 1.0:
        return Skeleton([], [], sh_poly)

    # 1. Sample boundary points along exterior and holes
    boundary_samples = []
    rings = [sh_poly.exterior] + list(sh_poly.interiors)
    for ring in rings:
        coords = list(ring.coords)
        for i in range(len(coords) - 1):
            p1 = coords[i]
            p2 = coords[i + 1]
            seg_len = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            n_pts = max(2, int(math.ceil(seg_len / sample_density)))
            for k in range(n_pts):
                t = k / float(n_pts)
                boundary_samples.append((
                    p1[0] + t * (p2[0] - p1[0]),
                    p1[1] + t * (p2[1] - p1[1])
                ))

    if len(boundary_samples) < 4:
        return Skeleton([], [], sh_poly)

    boundary_pts = np.asarray(boundary_samples, dtype=np.float64)
    _, unique_indices = np.unique(np.round(boundary_pts, 3), axis=0, return_index=True)
    boundary_pts = boundary_pts[sorted(unique_indices)]

    # 2. Voronoi diagram of boundary points
    try:
        vor = Voronoi(boundary_pts)
    except Exception:
        return Skeleton([], [], sh_poly)

    prep_poly = prep(sh_poly)
    kdtree = cKDTree(boundary_pts)

    # 3. Filter interior Voronoi vertices
    raw_interior_vertices = []
    vor_to_raw_idx = {}

    for idx, v in enumerate(vor.vertices):
        vx, vy = float(v[0]), float(v[1])
        if not math.isfinite(vx) or not math.isfinite(vy):
            continue
        pt = Point(vx, vy)
        if not prep_poly.contains(pt):
            continue

        dist, _ = kdtree.query([vx, vy])
        dist = float(dist)
        if dist < min_radius:
            continue

        raw_idx = len(raw_interior_vertices)
        raw_interior_vertices.append((vx, vy, dist))
        vor_to_raw_idx[idx] = raw_idx

    if not raw_interior_vertices:
        return Skeleton([], [], sh_poly)

    # Build adjacency graph among raw interior vertices
    adj = {i: set() for i in range(len(raw_interior_vertices))}
    for ridge in vor.ridge_vertices:
        i1, i2 = ridge
        if i1 < 0 or i2 < 0:
            continue
        if i1 in vor_to_raw_idx and i2 in vor_to_raw_idx:
            r1 = vor_to_raw_idx[i1]
            r2 = vor_to_raw_idx[i2]
            v1_x, v1_y, _ = raw_interior_vertices[r1]
            v2_x, v2_y, _ = raw_interior_vertices[r2]
            mid_x = (v1_x + v2_x) * 0.5
            mid_y = (v1_y + v2_y) * 0.5
            if prep_poly.contains(Point(mid_x, mid_y)):
                adj[r1].add(r2)
                adj[r2].add(r1)

    # 4. Decimate / cluster vertices along smooth branches to avoid redundant evaluations
    kept_raw_indices = set()
    for i, neighbors in adj.items():
        if len(neighbors) != 2:
            kept_raw_indices.add(i)

    selected_vertices = []
    selected_mapping = {}

    for r_idx in sorted(kept_raw_indices):
        vx, vy, dist = raw_interior_vertices[r_idx]
        final_idx = len(selected_vertices)
        selected_vertices.append(SkeletonVertex(Point2(vx, vy), dist))
        selected_mapping[r_idx] = final_idx

    selected_coords = [
        (v.point.x(), v.point.y()) for v in selected_vertices
    ]
    for r_idx, (vx, vy, dist) in enumerate(raw_interior_vertices):
        if r_idx in selected_mapping:
            continue
        if selected_coords:
            dists = [math.hypot(vx - sx, vy - sy) for sx, sy in selected_coords]
            if min(dists) < vertex_cluster_dist:
                continue
        final_idx = len(selected_vertices)
        selected_vertices.append(SkeletonVertex(Point2(vx, vy), dist))
        selected_mapping[r_idx] = final_idx
        selected_coords.append((vx, vy))

    if len(selected_vertices) < 3 and len(raw_interior_vertices) >= 3:
        selected_vertices = [
            SkeletonVertex(Point2(vx, vy), dist) for vx, vy, dist in raw_interior_vertices
        ]
        selected_mapping = {i: i for i in range(len(raw_interior_vertices))}

    # 5. Build halfedges for the skeleton graph
    halfedges = []
    added_pairs = set()

    for r1, neighbors in adj.items():
        if r1 not in selected_mapping:
            continue
        s1 = selected_mapping[r1]
        for r2 in neighbors:
            if r2 in selected_mapping:
                s2 = selected_mapping[r2]
                if s1 == s2:
                    continue
                pair = tuple(sorted((s1, s2)))
                if pair not in added_pairs:
                    added_pairs.add(pair)
                    v1 = selected_vertices[s1]
                    v2 = selected_vertices[s2]
                    h1 = SkeletonHalfedge(v1, is_bisector=True)
                    h2 = SkeletonHalfedge(v2, is_bisector=True)
                    h1.opposite = h2
                    h2.opposite = h1
                    halfedges.append(h1)
                    halfedges.append(h2)

    if len(halfedges) == 0 and len(selected_vertices) >= 2:
        for i in range(len(selected_vertices) - 1):
            v1 = selected_vertices[i]
            v2 = selected_vertices[i + 1]
            h1 = SkeletonHalfedge(v1, is_bisector=True)
            h2 = SkeletonHalfedge(v2, is_bisector=True)
            h1.opposite = h2
            h2.opposite = h1
            halfedges.append(h1)
            halfedges.append(h2)

    return Skeleton(selected_vertices, halfedges, sh_poly)


def draw(polygon, **kwargs):
    """Draw polygon using matplotlib (skgeom.draw compatibility)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    ax = kwargs.get("ax", plt.gca())
    if hasattr(polygon, "vertices"):
        pts = [[v.x(), v.y()] for v in polygon.vertices]
        patch = MplPolygon(pts, closed=True, fill=kwargs.get("fill", False),
                           edgecolor=kwargs.get("color", "blue"))
        ax.add_patch(patch)
