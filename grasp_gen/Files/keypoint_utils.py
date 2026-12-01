import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import math
import time
import random
from numpy.linalg import norm

# Computational geometry backend (geom_backend replaces skgeom with pure Python + Shapely + SciPy)
try:
    import geom_backend as sg
    from geom_backend import draw
except ImportError:
    import skgeom as sg
    from skgeom.draw import draw

import shapely.geometry
from shapely.geometry import LineString, Point, Polygon
from shapely.plotting import plot_polygon, plot_points


def polygon_to_vertices(polygon):
    # Check if the polygon has holes
    if hasattr(polygon, 'holes') and polygon.holes:
        outer_boundary = np.array([(v.x(), v.y()) for v in polygon.outer_boundary().vertices], dtype=np.float32).tolist()
        holes = []
        for hole in polygon.holes:
            hole_vertices = np.array([(v.x(), v.y()) for v in hole.vertices], dtype=np.float32).tolist()
            holes.append(hole_vertices)
        return outer_boundary, holes
    else:
        # Simple polygon
        return np.array([(v.x(), v.y()) for v in polygon.vertices], dtype=np.float32).tolist(), None


def vertices_to_polygon(vertices, holes=None):
    if holes is not None:
        outer_polygon = sg.Polygon([sg.Point2(x, y) for x, y in vertices])
        hole_polygons = []
        for hole in holes:
            hole_polygon = sg.Polygon([sg.Point2(x, y) for x, y in hole])
            hole_polygons.append(hole_polygon)
        return sg.PolygonWithHoles(outer_polygon, hole_polygons)
    else:
        return sg.Polygon([sg.Point2(x, y) for x, y in vertices])


def simplify_polygon2(polygon, max_iterations=25, max_points=100):
    new_poly = polygon
    iterations = 0

    while (not new_poly.is_simple() or not len(new_poly) < max_points) and iterations < max_iterations and len(
            new_poly) > 2:
        new_poly = sg.simplify(new_poly, 0.1, "ratio")
        iterations += 1

    return new_poly


def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def poly_iou(box1, box2):
    poly1 = shapely.geometry.Polygon(box1)
    poly2 = shapely.geometry.Polygon(box2)
    
    # Calculate the intersection area
    inter_area = poly1.intersection(poly2).area
    
    # Calculate the union area
    union_area = poly1.area + poly2.area - inter_area
    
    # Calculate the Intersection over Union
    iou = inter_area / union_area if union_area > 0 else 0.0
    return iou


def calc_angle_for_bb(p1, p2):
    angle = math.degrees(math.atan2(p1[1] - p2[1], p1[0] - p2[0]))
    if angle < 0:
        angle += 180
    return angle


def calculateDegree(ref_point, point1, point2):
    dx1, dy1 = point1[0] - ref_point[0], point1[1] - ref_point[1]
    dx2, dy2 = point2[0] - ref_point[0], point2[1] - ref_point[1]
    angle1 = math.degrees(math.atan2(dy1, dx1))
    angle2 = math.degrees(math.atan2(dy2, dx2))
    return abs(angle1 - angle2)


def four_courners_from_bb(p1, p2):
    x = (p1[0] + p2[0]) / 2
    y = (p1[1] + p2[1]) / 2
    theta = calc_angle_for_bb(p1, p2)
    half_width = (distance(p1, p2) + 5) / 2
    half_height = 0.25 * (distance(p1, p2) + 5)

    angle = theta * math.pi / 180.0
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    corner1 = [x - half_width * cos_a - half_height * sin_a,
               y - half_width * sin_a + half_height * cos_a]
    corner2 = [x + half_width * cos_a - half_height * sin_a,
               y + half_width * sin_a + half_height * cos_a]
    corner3 = [x + half_width * cos_a + half_height * sin_a,
               y + half_width * sin_a - half_height * cos_a]
    corner4 = [x - half_width * cos_a + half_height * sin_a,
               y - half_width * sin_a - half_height * cos_a]
    
    return [corner1, corner2, corner3, corner4]


def check_iou_in_list(vx, vy, vt, x, y, r):
    for i in range(len(vx)):
        iou = calculate_iou((vx[i], vy[i], vt[i]), (x, y, r))
        if iou > 0.75:
            return False
    return True


def check_iou_for_less_iou(vx, vy, vt, x, y, r):
    for i in range(len(vx)):
        iou = calculate_iou((vx[i], vy[i], vt[i]), (x, y, r))
        if iou > 0.5:
            return False
    return True


def calculate_iou(circle1, circle2):
    polygon1 = shapely.geometry.Point(circle1[0], circle1[1]).buffer(circle1[2])
    polygon2 = shapely.geometry.Point(circle2[0], circle2[1]).buffer(circle2[2])

    intersection_area = polygon1.intersection(polygon2).area
    union_area = polygon1.union(polygon2).area

    iou = intersection_area / union_area if union_area > 0 else 0.0
    return iou


def calculate_angle(p1, p2):
    x_diff = (p2[0] - p1[0])
    y_diff = (p2[1] - p1[1])
    radians = math.atan2(y_diff, x_diff)
    angle = math.degrees(radians)
    if angle < 0:
        angle += 180
    return angle % 180


def groupContours(shape_poly, c_x, c_y, hole_flag):
    vertices = []
    for poly in shape_poly: 
        x, y = poly.exterior.coords.xy
        for i in range(len(x)):
            vertices.append(((x[i], y[i]), (x[(i + 1) % len(x)], y[(i + 1) % len(x)])))
    groups = dict()
    for vertic in vertices:
        p1, p2 = vertic
        p1 = (float(p1[0]), float(p1[1]))
        p2 = (float(p2[0]), float(p2[1]))
        angle = calculate_angle(p1, p2)
        number_of_points = 50
        xs = np.linspace(p1[0], p2[0], number_of_points + 2)
        ys = np.linspace(p1[1], p2[1], number_of_points + 2)    
        if angle not in groups.keys():
            groups[angle] = set()
        for i in range(len(xs)):
            groups[angle].add((xs[i], ys[i]))         
    return groups


def find_closest_angle(groups, p1):
    total_dist = np.inf
    point_angle = 0
    for angle in groups.keys():
        dist = np.inf
        for p in groups[angle]:
            temp = ((p[0] - p1[0]) ** 2) + ((p[1] - p1[1]) ** 2)
            if temp <= dist:
                dist = temp
        if dist < total_dist:
            total_dist = dist
            point_angle = angle
    return point_angle


def angle_dif(d1, d2):
    if abs(d1 - d2) > 90:
        return 180 - abs(d1 - d2)
    else:
        return abs(d1 - d2)


def simplify_polygon(polygon):   
    if polygon.is_simple():
        return polygon
    if hasattr(polygon, "simplify"):
        simp = polygon.simplify(0.1, "ratio")
        if simp.is_simple():
            return simp
    points = [(float(point.x()), float(point.y())) for point in polygon.vertices]
   
    new_poly = polygon
    while not new_poly.is_simple() and len(points) > 3:
        dists = []
        for i in range(len(points)):
            dists.append((points[i][0] - points[(i + 1) % len(points)][0]) ** 2 +
                         (points[i][1] - points[(i + 1) % len(points)][1]) ** 2)
        dists = np.array(dists)
        m = np.argmin(dists)
        del points[m]
        new_poly = sg.Polygon(points)
    return new_poly


def drawCandidatesWithCircles(allContourPoints, finalCenters, radii, ax):
    contour_points_np = np.array(allContourPoints)
    ax.scatter(contour_points_np[:, 0], contour_points_np[:, 1], color='b', label='Contour Points', s=1)
    final_centers_np = np.array(finalCenters)  
    ax.scatter(final_centers_np[0, :], final_centers_np[1, :], color='r', label='Circle Centers', s=1)

    for i in range(finalCenters.shape[1]):
        circle = patches.Circle((finalCenters[0, i], finalCenters[1, i]), radii[i], linewidth=1, edgecolor='g', facecolor='none')
        ax.add_patch(circle)


def drawSkeleton(finalPolygon, straightSkeleton, res, poly_color, skel_color, ax):
    if hasattr(finalPolygon, 'holes') and finalPolygon.holes:
        outer_boundary = np.array([(np.float32(v.x()), np.float32(v.y())) for v in finalPolygon.outer_boundary().vertices], dtype=np.int32)
        holes = [np.array([(np.float32(v.x()), np.float32(v.y())) for v in hole.vertices], dtype=np.int32) for hole in finalPolygon.holes]
    else:
        holes = []
        outer_boundary = np.array([(np.float32(v.x()), np.float32(v.y())) for v in finalPolygon.vertices], dtype=np.int32)

    img = np.ones((res[0], res[1], 3), np.uint8) * 255

    cv2.fillPoly(img, [outer_boundary], color=poly_color)

    for hole in holes:
        cv2.fillPoly(img, [hole], color=(255, 255, 255))
        for i in range(hole.shape[0]):
            ax.plot([hole[i, 0], hole[(i + 1) % hole.shape[0], 0]], 
                    [hole[i, 1], hole[(i + 1) % hole.shape[0], 1]], 
                    color="b")

    ax.imshow(img)

    for h in straightSkeleton.halfedges:
        if h.is_bisector and h.opposite:
            p1, p2 = h.vertex.point, h.opposite.vertex.point
            ax.plot([p1.x(), p2.x()], [p1.y(), p2.y()], skel_color, lw=2)
    
    ax.set_axis_off()


def check_for_empty_gripper_space(p1, p2, poly_mask):
    circle_mask = np.zeros((poly_mask.shape[0], poly_mask.shape[1]), np.int8)
    
    new_p1, new_p2 = generatePointOnLine(p1, p2, 7)
    for i in range(3):
        cv2.circle(circle_mask, (int(new_p1[0]), int(new_p1[1])), 5, 1, -1)
        cv2.circle(circle_mask, (int(new_p2[0]), int(new_p2[1])), 5, 1, -1)
        new_p1, new_p2 = generatePointOnLine(new_p1, new_p2, 3)
    
    result = np.bitwise_and(poly_mask, circle_mask)
    contains_one = np.any(result)
    if contains_one:
        return False, p1, p2
    return True, p1, p2


def generatePointOnLine(point1, point2, dist):
    x1, y1 = point1  
    x2, y2 = point2  

    if x1 == x2:
        if y1 < y2:
            return (x1, y1 - dist), (x2, y2 + dist)
        else:
            return (x1, y1 + dist), (x2, y2 - dist)
    dx1 = -1 if x2 - x1 > 0 else 1
    dy1 = -1 if y2 - y1 > 0 else 1

    angle = calc_angle_for_bb(point1, point2)
    dx = abs(dist * math.cos((angle * np.pi) / 180))
    dy = abs(dist * math.sin((angle * np.pi) / 180))

    new_x1 = x1 + (dx * dx1)
    new_y1 = y1 + (dy * dy1)
    new_x2 = x2 + (-1 * dx * dx1)
    new_y2 = y2 + (-1 * dy * dy1)
    return (new_x1, new_y1), (new_x2, new_y2)


def create_points_on_segment(p1, p2, verticesCandidateDensity):
    angle = calculate_angle(p1, p2)
    points = get_points_on_line(p1[0], p1[1], p2[0], p2[1], verticesCandidateDensity)
    points_array = np.array(points)
    return angle, points_array


def get_points_on_line(x1, y1, x2, y2, n):
    points = []
    if n <= 1:
        return points
    for i in range(n):
        t = i / (n - 1)
        x = (1 - t) * x1 + t * x2
        y = (1 - t) * y1 + t * y2
        if (x == x1 and y == y1) or (x == x2 and y == y2):
            continue
        points.append((x, y))
    return points


def isHoleValid(mainPoly, holePolygon):
    if holePolygon.intersects(mainPoly) and not mainPoly.contains(holePolygon):
        return False
    return True
