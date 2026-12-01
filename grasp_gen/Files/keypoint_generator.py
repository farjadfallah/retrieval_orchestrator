import os
import cv2
import math
import numpy as np
import matplotlib.pyplot as plt
import shapely.geometry
from shapely.geometry import Point
from shapely.geometry.polygon import Polygon
from copy import deepcopy
import warnings

# Computational geometry backend (geom_backend replaces skgeom with pure Python + Shapely + SciPy)
try:
    import geom_backend as sg
    from geom_backend import draw
except ImportError:
    import skgeom as sg
    from skgeom.draw import draw

from keypoint_utils import *


class KeypointGeneration:
    def __init__(self, createSkeletonMap=False, SkeletonOffset=5, debugMode=False,
                 keypointLayout=False, layoutOnImg=False, considerGripperValidity=False,
                 middlePointsDist=40, angleWithCenterThresh=15,
                 orthogonalAngleThresh=30, parallelAngleThresh=20,
                 validContourSizeThresh=20, polygonCreationEpsilon=0.005,
                 minvalidPolyArea=200, verticesCandidateDensity=10):

        self.createSkeletonMap = createSkeletonMap
        self.SkeletonOffset = SkeletonOffset
        self.considerGripperValidity = considerGripperValidity
        self.debugMode = debugMode
        self.angleWithCenterThresh = angleWithCenterThresh
        self.orthogonalAngleThresh = orthogonalAngleThresh
        self.parallelAngleThresh = parallelAngleThresh
        self.validContourSizeThresh = validContourSizeThresh
        self.polygonCreationEpsilon = polygonCreationEpsilon
        self.minvalidPolyArea = minvalidPolyArea
        self.verticesCandidateDensity = verticesCandidateDensity
        self.middlePointsDist = middlePointsDist
        self.keypointLayout = keypointLayout
        self.layoutOnImg = layoutOnImg

    def makeGradiantSkeleton(self, poly, skeleton, resolution):
        array = np.zeros((resolution[0], resolution[1])) - 1

        if hasattr(poly, 'holes') and poly.holes:
            holes = [np.array([(np.float32(v.x()), np.float32(v.y())) for v in hole.vertices], dtype=np.float32) for hole in poly.holes]
        else:
            holes = []

        done = False
        offset = 1

        while not done:
            offset_polygons = skeleton.offset_polygons(offset * self.SkeletonOffset)
            if len(offset_polygons) == 0:
                done = True
                continue

            for offset_poly in offset_polygons:
                points = np.array([(v.x(), v.y()) for v in offset_poly.vertices], dtype=np.float32)
                mask = np.zeros((resolution[0], resolution[1]))
                cv2.fillPoly(mask, [points.astype(np.int32)], color=1)
                array[mask.astype(bool)] = offset * 0.1

            offset += 1
            if offset > 99:
                break

        valid_mask = array != -1
        if not np.any(valid_mask):
            return None
        min_value = np.min(array[valid_mask])
        max_value = np.max(array[valid_mask])
        if min_value == max_value == 0:
            return None

        array[valid_mask] = (array[valid_mask] - min_value) / (max_value - min_value)
        for hole in holes:
            cv2.fillPoly(array, [hole.astype(np.int32)], color=-1)
        return array

    def findMinDistanceToContourPoints(self, contour_points, centers):
        main_radius = np.inf
        chosen_point = None
        my_center = float(centers[0]), float(centers[1])
        for point in contour_points:
            point = np.reshape(point, (1, 2))
            my_points = point[0][0], point[0][1]
            dist = distance(my_points, my_center)
            if dist < main_radius:
                main_radius = dist
                chosen_point = my_points
        return chosen_point, main_radius

    def check_validity(self, p1, p2, c_x, c_y, contour_groups, ind1, ind2):
        angle1 = contour_groups[ind1]
        angle2 = contour_groups[ind2]
        deg = calculate_angle(p1, p2)
        if 90 - self.orthogonalAngleThresh <= angle_dif(deg, angle1) <= 90 + self.orthogonalAngleThresh and \
           90 - self.orthogonalAngleThresh <= angle_dif(deg, angle2) <= 90 + self.orthogonalAngleThresh:
            return True
        else:
            return False

    def process(self, points, center, contoursX, contoursY, contour_groups, invalid_mask, polies, indices, polyMask):
        n = len(points)
        if n < 2:
            return False, 0, 0
        idx = np.asarray(indices, dtype=np.int64)
        px = np.fromiter((p[0] for p in points), dtype=np.float64, count=n)
        py = np.fromiter((p[1] for p in points), dtype=np.float64, count=n)
        xc, yc = float(center[0]), float(center[1])
        ang_center = np.degrees(np.arctan2(py - yc, px - xc))
        group_angles = np.asarray(
            [contour_groups[k] for k in idx], dtype=np.float64)

        lo = 90.0 - self.orthogonalAngleThresh
        hi = 90.0 + self.orthogonalAngleThresh
        t_lo = 180.0 - self.angleWithCenterThresh
        t_hi = 180.0 + self.angleWithCenterThresh

        pair_i, pair_j = np.triu_indices(n, k=1)
        marked = invalid_mask[np.ix_(idx, idx)][pair_i, pair_j]
        fresh = ~marked
        sel_i, sel_j = pair_i[fresh], pair_j[fresh]
        if sel_i.size == 0:
            return False, 0, 0

        deg = np.abs(ang_center[sel_i] - ang_center[sel_j])
        seg = np.degrees(np.arctan2(py[sel_j] - py[sel_i],
                                    px[sel_j] - px[sel_i])) % 180.0
        d1 = np.abs(seg - group_angles[sel_i])
        d1 = np.where(d1 > 90.0, 180.0 - d1, d1)
        d2 = np.abs(seg - group_angles[sel_j])
        d2 = np.where(d2 > 90.0, 180.0 - d2, d2)
        ok = ((deg >= t_lo) & (deg <= t_hi)
              & (d1 >= lo) & (d1 <= hi)
              & (d2 >= lo) & (d2 <= hi))

        if not ok.all():
            fail = ~ok
            invalid_mask[idx[sel_i[fail]], idx[sel_j[fail]]] = True

        for k in np.flatnonzero(ok):
            p1, p2 = points[sel_i[k]], points[sel_j[k]]
            if self.considerGripperValidity:
                gripper_valid, _, _ = check_for_empty_gripper_space(
                    p1, p2, polyMask)
                if gripper_valid:
                    return True, p1, p2
                invalid_mask[idx[sel_i[k]], idx[sel_j[k]]] = True
            else:
                return True, p1, p2

        return False, 0, 0

    def keypoint(self, mask, contour_points, centers, radiuses, contour_groups, polies, finalPolygon):
        centersX = centers[0].astype('float64')
        centersY = centers[1].astype('float64')
        contoursX = np.array(contour_points)[:, 0].astype('float64')
        contoursY = np.array(contour_points)[:, 1].astype('float64')
        result = []
        invalid_mask = np.zeros((len(contoursX), len(contoursX)), dtype=bool)

        for i in range(len(centersX)):
            invalid_mask.fill(False)
            if radiuses[i] == 0:
                continue
            margin, valid, iterations = 0.0, 0, 0
            while iterations <= 50:
                dists = np.sqrt(np.power(centersX[i] - contoursX, 2) + np.power(centersY[i] - contoursY, 2))
                indices = np.where(dists <= radiuses[i] + margin)[0]
                x = contoursX[indices]
                y = contoursY[indices]
                points = list(zip(x, y))

                valid, point1, point2 = self.process(points, (centersX[i], centersY[i]), contoursX, contoursY, contour_groups, invalid_mask, polies, indices, mask)
                if valid:
                    result.append((point1, point2))
                    break
                elif len(points) == len(contoursX):
                    break
                else:
                    margin += 0.2

                iterations += 1
        return result

    def findGraspCircles(self, polygon, skeleton, allContourPoints):
        centersX, centersY, vt = [], [], []
        centersXMiddle, centersYMiddle = [], []
        vertices = []

        for v in skeleton.vertices:
            try:
                t_raw = float(v.time)
            except (TypeError, ValueError, OverflowError):
                continue
            if t_raw == 0 or not math.isfinite(t_raw):
                continue
            t_raw = min(t_raw, 1.0e30)
            centersX.append(np.float32(v.point.x()))
            centersY.append(np.float32(v.point.y()))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                vt.append(np.float32(t_raw))
            vertices.append((np.float32(v.point.x()), np.float32(v.point.y())))

        for h in skeleton.halfedges:
            if h.is_bisector and h.opposite:
                p1, p2 = h.vertex.point, h.opposite.vertex.point
                x1 = np.float32(p1.x())
                x2 = np.float32(p2.x())
                y1 = np.float32(p1.y())
                y2 = np.float32(p2.y())
                if distance((x1, y1), (x2, y2)) >= self.middlePointsDist and h.vertex.time > 0 and h.opposite.vertex.time > 0:
                    num_points = int(distance((x1, y1), (x2, y2)) // (self.middlePointsDist / 2)) + 1
                    for i in range(num_points):
                        t = i / (num_points - 1)
                        xMid = (1 - t) * x1 + t * x2
                        yMid = (1 - t) * y1 + t * y2
                        centersXMiddle.append(xMid)
                        centersYMiddle.append(yMid)

        middlePoints = np.array([centersXMiddle, centersYMiddle])
        return centersX, centersY, vt, middlePoints

    def findContourSize(self, x):
        x_size = [np.shape(x)[i] for i in range(3) if np.shape(x)[i] > 1]
        return x_size

    def seperateContours(self, threshold, img):
        contours, _ = cv2.findContours(threshold, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        saved_approx = []
        valid_contours = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if x < 10 or y < 10 or x + w > img.shape[1] - 10 or y + h > img.shape[0] - 10:
                continue
            if np.shape(contour)[0] > self.validContourSizeThresh:
                epsilon = self.polygonCreationEpsilon * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                saved_approx.append(approx)
                valid_contours.append(contour)
        return valid_contours, saved_approx

    def createContours(self, path):
        img = cv2.imread(path)
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, threshold = cv2.threshold(img_gray, 100, 255, cv2.THRESH_BINARY_INV)
        return self.seperateContours(threshold, img), threshold

    def createContourFromMask(self, mask):
        """Create contours from an in-memory grayscale mask."""
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        _, threshold = cv2.threshold(mask, 100, 255, cv2.THRESH_BINARY_INV)
        return self.seperateContours(threshold, mask), threshold

    def generatePairingPointsForPolyWithHoles(self, mainPolygon):
        contour_points = np.array([])
        contourGroups = []
        outer_poly = mainPolygon.outer_boundary()
        outer_boundary = [(np.float32(v.x()), np.float32(v.y())) for v in outer_poly.vertices]
        for i in range(len(outer_boundary)):
            angle, points_array = create_points_on_segment(
                outer_boundary[i], outer_boundary[(i + 1) % len(outer_boundary)], self.verticesCandidateDensity)
            if points_array.shape[0] == 0:
                continue

            contourGroups += [angle for _ in range(points_array.shape[0])]
            if contour_points.size == 0:
                contour_points = points_array
            else:
                contour_points = np.concatenate((contour_points, points_array), axis=0)

        for hole in mainPolygon.holes:
            hole_vertices = [(np.float32(v.x()), np.float32(v.y())) for v in hole.vertices]
            for i in range(len(hole_vertices)):
                angle, points_array = create_points_on_segment(
                    hole_vertices[i], hole_vertices[(i + 1) % len(hole_vertices)], self.verticesCandidateDensity)
                contourGroups += [angle for _ in range(points_array.shape[0])]
                if points_array.shape[0] == 0:
                    continue
                if contour_points.size == 0:
                    contour_points = points_array
                else:
                    contour_points = np.concatenate((contour_points, points_array), axis=0)

        return contour_points, contourGroups

    def generatePairingPointsForSimplePolygons(self, mainPolygon):
        contour_points = np.array([])
        contourGroups = []
        coords = mainPolygon.coords
        vertices_number = coords.shape[0]
        for i in range(vertices_number):
            p1 = coords[i, :]
            p2 = coords[(i + 1) % vertices_number, :]
            angle = calculate_angle(p1, p2)
            points = get_points_on_line(p1[0], p1[1], p2[0], p2[1], self.verticesCandidateDensity)
            points_array = np.array(points)
            contourGroups += [angle for _ in range(points_array.shape[0])]
            if points_array.shape[0] == 0:
                continue
            if contour_points.size == 0:
                contour_points = points_array
            else:
                contour_points = np.concatenate((contour_points, points_array), axis=0)

        return contour_points, contourGroups

    def createPairingPoints(self, mainPolygon):
        if hasattr(mainPolygon, 'holes') and mainPolygon.holes:
            return self.generatePairingPointsForPolyWithHoles(mainPolygon)
        else:
            return self.generatePairingPointsForSimplePolygons(mainPolygon)

    def createPolygons(self, contours, saved_approx):
        contours = np.array(contours, dtype=object)
        mainPolySize = self.findContourSize(saved_approx[0])
        mainPolyPoints = np.reshape(saved_approx[0], (mainPolySize[0], mainPolySize[1]))

        if mainPolyPoints.shape[0] < 4:
            warnings.warn("The polygon does not have enough points", UserWarning)
            return None, None

        mainPolygon = shapely.geometry.Polygon(mainPolyPoints)
        allPolygons = [mainPolygon]
        holeSGPolygons = []

        if np.shape(contours)[0] > 1:
            for i in range(np.shape(contours)[0] - 1):
                holePolyVeritcsNumber = self.findContourSize(saved_approx[i + 1])
                if holePolyVeritcsNumber[0] >= 3:
                    holePolygonPoints = np.reshape(saved_approx[i + 1], (holePolyVeritcsNumber[0], holePolyVeritcsNumber[1]))
                    holePolygon = shapely.geometry.Polygon(holePolygonPoints)
                    if self.minvalidPolyArea is not None and holePolygon.area < self.minvalidPolyArea:
                        continue
                    if not isHoleValid(mainPolygon, holePolygon):
                        continue

                    allPolygons.append(holePolygon)
                    holePolygon = sg.Polygon(holePolygonPoints)
                    holePolygon = simplify_polygon(holePolygon)
                    holeSGPolygons.append(holePolygon)

        if np.shape(contours)[0] <= 1 or len(allPolygons) == 1:
            mainPolyPoints = mainPolyPoints[::-1]
            finalPolygon = sg.Polygon(mainPolyPoints)
            finalPolygon = simplify_polygon(finalPolygon)
        else:
            mainPolyPoints = mainPolyPoints[::-1]
            main_poly = sg.Polygon(mainPolyPoints)
            main_poly = simplify_polygon(main_poly)
            finalPolygon = sg.PolygonWithHoles(main_poly, holeSGPolygons)

        return allPolygons, finalPolygon

    def generateGraspCirclesFromSkeleton(self, finalPolygon, straightSkeleton, allContourPoints):
        centersX, centersY, radii, middlesPoints = self.findGraspCircles(finalPolygon, straightSkeleton, allContourPoints)
        midllePointRadii = []

        for i in range(middlesPoints.shape[1]):
            _, radius = self.findMinDistanceToContourPoints(allContourPoints, [middlesPoints[0][i], middlesPoints[1][i]])
            midllePointRadii.append(radius)

        finalCenters = np.array([centersX, centersY])
        return finalCenters, radii, middlesPoints, midllePointRadii

    def filterGraspPosesWithIOU(self, results1, results2):
        results2 = list(set(results2))
        results_bb = []
        results = results1.copy()

        res1_bb = []
        res2_bb = []

        for res in results2:
            p1, p2 = res
            corners = four_courners_from_bb(p1, p2)
            res2_bb.append(corners)

        for res in results1:
            p1, p2 = res
            corners = four_courners_from_bb(p1, p2)
            res1_bb.append(corners)
            results_bb.append(corners)

        for i, corner2 in enumerate(res2_bb):
            ok = 1
            for corner1 in results_bb:
                if poly_iou(corner2, corner1) > 0.3:
                    ok = 0
                    break
            if ok == 1:
                results_bb.append(corner2)
                results.append(results2[i])

        return results

    def createSkeleton(self, polygon):
        return sg.skeleton.create_interior_straight_skeleton(polygon), polygon

    def returnGraspPoses(self, mask, save_dir=None, img_stem="image"):
        if isinstance(mask, str):
            (contours, saved_approx), binary_mask = self.createContours(mask)
        elif isinstance(mask, np.ndarray) and mask.ndim in (2, 3):
            (contours, saved_approx), binary_mask = self.createContourFromMask(mask)
        else:
            raise ValueError("Input must be a file path (str) or a 2D/3D NumPy array")

        if len(contours) == 0:
            raise ValueError("No valid contours found. Check the input file or mask.")

        allPolygons, finalPolygon = self.createPolygons(contours, saved_approx)

        if allPolygons is None:
            warnings.warn("Could not create any valid polygon", UserWarning)
            return [], None
        try:
            straightSkeleton, finalPolygon = self.createSkeleton(finalPolygon)
        except Exception as exc:
            warnings.warn(f"Skeleton creation failed: {exc}", UserWarning)
            return [], None

        allContourPoints, contourGroups = self.createPairingPoints(finalPolygon)

        try:
            finalCenters, radii, middlesPoints, midllePointRadii = self.generateGraspCirclesFromSkeleton(
                finalPolygon, straightSkeleton, allContourPoints)
        except Exception as exc:
            warnings.warn(f"Invalid Straight Skeleton: {exc}", UserWarning)
            return [], None

        mainGraspPoses = self.keypoint(binary_mask, allContourPoints, finalCenters, radii, contourGroups, allPolygons, finalPolygon)
        middleGraspPoses = self.keypoint(binary_mask, allContourPoints, middlesPoints, midllePointRadii, contourGroups, allPolygons, finalPolygon)
        finalGraspPoses = self.filterGraspPosesWithIOU(mainGraspPoses, middleGraspPoses)

        return_values = dict()
        if self.createSkeletonMap:
            skelMap = self.makeGradiantSkeleton(finalPolygon, straightSkeleton, binary_mask.shape)
            return_values["skeletonMap"] = skelMap

        return_values["mainGraspPoses"] = mainGraspPoses
        return_values["middleGraspPoses"] = middleGraspPoses
        return_values["graspPoses"] = finalGraspPoses
        return_values["allContourPoints"] = allContourPoints
        return_values["finalCenters"] = finalCenters
        return_values["middlesPoints"] = middlesPoints
        return_values["radii"] = radii
        return_values["midllePointRadii"] = midllePointRadii

        if self.debugMode:
            fig, axs = plt.subplots(1, 3, figsize=(15, 5))
            drawSkeleton(finalPolygon, straightSkeleton, binary_mask.shape, (0, 255, 0), "r", axs[0])
            axs[0].set_xlim(0, binary_mask.shape[1])
            axs[0].set_ylim(0, binary_mask.shape[0])
            axs[0].set_title("Skeleton")
            axs[0].invert_yaxis()

            drawCandidatesWithCircles(allContourPoints, finalCenters, radii, axs[1])
            drawCandidatesWithCircles(allContourPoints, middlesPoints, midllePointRadii, axs[1])
            axs[1].set_xlim(0, binary_mask.shape[1])
            axs[1].set_ylim(0, binary_mask.shape[0])
            axs[1].set_title("Candidates")
            axs[1].invert_yaxis()

            if self.createSkeletonMap and return_values.get("skeletonMap") is not None:
                axs[2].imshow(return_values["skeletonMap"])
                axs[2].set_title("Skeleton Map")
                axs[2].axis('off')

            plt.tight_layout()
            if save_dir:
                plt.savefig(os.path.join(save_dir, f"{img_stem}_skeleton_candidates.png"), bbox_inches="tight")
            plt.close()

        if self.keypointLayout:
            fig, ax = plt.subplots(figsize=(6, 6))
            if len(allContourPoints) > 0:
                ax.scatter(allContourPoints[:, 0], allContourPoints[:, 1], c='cyan', s=2, label='Contour Points')

            combined_centers_x = np.concatenate([finalCenters[0], middlesPoints[0]])
            combined_centers_y = np.concatenate([finalCenters[1], middlesPoints[1]])
            combined_radii = np.concatenate([radii, midllePointRadii])

            for i in range(len(combined_centers_x)):
                circle = plt.Circle((combined_centers_x[i], combined_centers_y[i]), combined_radii[i],
                                    color='green', fill=False, alpha=0.5, linestyle='--')
                ax.add_patch(circle)
            ax.scatter(combined_centers_x, combined_centers_y, c='green', s=10, marker='x', label='Search Centers')

            if finalGraspPoses:
                for grasp in finalGraspPoses:
                    p1, p2 = grasp
                    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], c='red', linewidth=2)
                    ax.scatter([p1[0], p2[0]], [p1[1], p2[1]], c='red', s=20, zorder=10)

                ax.plot([], [], c='red', linewidth=2, label='Final Grasps')

            ax.set_xlim(0, binary_mask.shape[1])
            ax.set_ylim(0, binary_mask.shape[0])
            ax.invert_yaxis()
            ax.set_aspect('equal')
            ax.legend(loc='upper right')
            ax.set_title("Grasp Generation Visualization")
            plt.tight_layout()
            if save_dir:
                plt.savefig(os.path.join(save_dir, f"{img_stem}_keypoint_layout.png"), bbox_inches="tight")
            plt.close()

        if self.layoutOnImg:
            if isinstance(mask, str):
                bg_image = cv2.imread(mask)
                if bg_image is None:
                    bg_image = np.dstack((binary_mask, binary_mask, binary_mask)) * 255
                else:
                    bg_image = cv2.cvtColor(bg_image, cv2.COLOR_BGR2RGB)
            else:
                mask_array = np.asarray(mask)
                if mask_array.ndim == 2:
                    if mask_array.max() <= 1:
                        mask_array = mask_array * 255
                    mask_array = np.asarray(mask_array, dtype=np.uint8)
                    bg_image = cv2.cvtColor(mask_array, cv2.COLOR_GRAY2RGB)
                elif mask_array.ndim == 3 and mask_array.shape[2] == 1:
                    gray_mask = mask_array[:, :, 0]
                    if gray_mask.max() <= 1:
                        gray_mask = gray_mask * 255
                    gray_mask = np.asarray(gray_mask, dtype=np.uint8)
                    bg_image = cv2.cvtColor(gray_mask, cv2.COLOR_GRAY2RGB)
                elif mask_array.ndim == 3 and mask_array.shape[2] == 3:
                    bg_image = cv2.cvtColor(mask_array, cv2.COLOR_BGR2RGB)
                elif mask_array.ndim == 3 and mask_array.shape[2] == 4:
                    bg_image = cv2.cvtColor(mask_array, cv2.COLOR_BGRA2RGBA)
                else:
                    raise ValueError(
                        f"Unsupported raw mask shape for visualization: {mask_array.shape}"
                    )

            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(bg_image)

            if len(allContourPoints) > 0:
                ax.scatter(allContourPoints[:, 0], allContourPoints[:, 1],
                           c='cyan', s=5, alpha=0.6, label='Contour Points')

            combined_centers_x = np.concatenate([finalCenters[0], middlesPoints[0]])
            combined_centers_y = np.concatenate([finalCenters[1], middlesPoints[1]])
            combined_radii = np.concatenate([radii, midllePointRadii])

            from matplotlib.collections import PatchCollection
            patches = []
            for i in range(len(combined_centers_x)):
                circle = plt.Circle((combined_centers_x[i], combined_centers_y[i]),
                                    combined_radii[i], fill=False, linewidth=1)
                patches.append(circle)

            p = PatchCollection(patches, edgecolors='green', facecolors='none', alpha=0.3, linestyle='--')
            ax.add_collection(p)

            if finalGraspPoses:
                for grasp in finalGraspPoses:
                    p1, p2 = grasp
                    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], c='red', linewidth=2.5, solid_capstyle='round')
                    ax.scatter([p1[0], p2[0]], [p1[1], p2[1]], c='yellow', edgecolors='red', s=40, zorder=10)

                ax.plot([], [], c='red', linewidth=2.5, label='Final Grasps')

            ax.set_title("Grasp Generation on Original Image")
            ax.axis('off')
            plt.legend(loc='upper right')
            plt.tight_layout()
            if save_dir:
                plt.savefig(os.path.join(save_dir, f"{img_stem}_layout_on_image.png"), bbox_inches="tight")
            plt.close()

        return return_values
