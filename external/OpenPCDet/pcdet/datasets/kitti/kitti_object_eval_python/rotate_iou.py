#####################
# Based on https://github.com/hongzhenwang/RRPN-revise
# Licensed under The MIT License
# Author: yanyan, scrin@foxmail.com
#####################
import math

import numba
import numpy as np


@numba.jit(nopython=True)
def div_up(m, n):
    return m // n + (m % n > 0)


@numba.njit(inline='always')
def trangle_area(a, b, c):
    return ((a[0] - c[0]) * (b[1] - c[1]) - (a[1] - c[1]) *
            (b[0] - c[0])) / 2.0


@numba.njit(inline='always')
def area(int_pts, num_of_inter):
    area_val = 0.0
    for i in range(num_of_inter - 2):
        area_val += abs(
            trangle_area(int_pts[:2], int_pts[2 * i + 2:2 * i + 4],
                         int_pts[2 * i + 4:2 * i + 6]))
    return area_val


@numba.njit(inline='always')
def sort_vertex_in_convex_polygon(int_pts, num_of_inter):
    if num_of_inter > 0:
        center = np.zeros(2, dtype=np.float32)
        for i in range(num_of_inter):
            center[0] += int_pts[2 * i]
            center[1] += int_pts[2 * i + 1]
        center[0] /= num_of_inter
        center[1] /= num_of_inter
        v = np.empty(2, dtype=np.float32)
        vs = np.empty(16, dtype=np.float32)
        for i in range(num_of_inter):
            v[0] = int_pts[2 * i] - center[0]
            v[1] = int_pts[2 * i + 1] - center[1]
            d = math.sqrt(v[0] * v[0] + v[1] * v[1])
            if d > 1e-12:
                v[0] = v[0] / d
                v[1] = v[1] / d
            else:
                v[0] = 0.0
                v[1] = 0.0
            if v[1] < 0:
                v[0] = -2 - v[0]
            vs[i] = v[0]
        j = 0
        temp = 0.0
        for i in range(1, num_of_inter):
            if vs[i - 1] > vs[i]:
                temp = vs[i]
                tx = int_pts[2 * i]
                ty = int_pts[2 * i + 1]
                j = i
                while j > 0 and vs[j - 1] > temp:
                    vs[j] = vs[j - 1]
                    int_pts[j * 2] = int_pts[j * 2 - 2]
                    int_pts[j * 2 + 1] = int_pts[j * 2 - 1]
                    j -= 1

                vs[j] = temp
                int_pts[j * 2] = tx
                int_pts[j * 2 + 1] = ty


@numba.njit(inline='always')
def line_segment_intersection(pts1, pts2, i, j, temp_pts):
    A = np.empty(2, dtype=np.float32)
    B = np.empty(2, dtype=np.float32)
    C = np.empty(2, dtype=np.float32)
    D = np.empty(2, dtype=np.float32)

    A[0] = pts1[2 * i]
    A[1] = pts1[2 * i + 1]

    B[0] = pts1[2 * ((i + 1) % 4)]
    B[1] = pts1[2 * ((i + 1) % 4) + 1]

    C[0] = pts2[2 * j]
    C[1] = pts2[2 * j + 1]

    D[0] = pts2[2 * ((j + 1) % 4)]
    D[1] = pts2[2 * ((j + 1) % 4) + 1]
    BA0 = B[0] - A[0]
    BA1 = B[1] - A[1]
    DA0 = D[0] - A[0]
    CA0 = C[0] - A[0]
    DA1 = D[1] - A[1]
    CA1 = C[1] - A[1]
    acd = DA1 * CA0 > CA1 * DA0
    bcd = (D[1] - B[1]) * (C[0] - B[0]) > (C[1] - B[1]) * (D[0] - B[0])
    if acd != bcd:
        abc = CA1 * BA0 > BA1 * CA0
        abd = DA1 * BA0 > BA1 * DA0
        if abc != abd:
            DC0 = D[0] - C[0]
            DC1 = D[1] - C[1]
            ABBA = A[0] * B[1] - B[0] * A[1]
            CDDC = C[0] * D[1] - D[0] * C[1]
            DH = BA1 * DC0 - BA0 * DC1
            if abs(DH) > 1e-12:
                Dx = ABBA * DC0 - BA0 * CDDC
                Dy = ABBA * DC1 - BA1 * CDDC
                temp_pts[0] = Dx / DH
                temp_pts[1] = Dy / DH
                return True
    return False


@numba.njit(inline='always')
def line_segment_intersection_v1(pts1, pts2, i, j, temp_pts):
    a = np.empty(2, dtype=np.float32)
    b = np.empty(2, dtype=np.float32)
    c = np.empty(2, dtype=np.float32)
    d = np.empty(2, dtype=np.float32)

    a[0] = pts1[2 * i]
    a[1] = pts1[2 * i + 1]

    b[0] = pts1[2 * ((i + 1) % 4)]
    b[1] = pts1[2 * ((i + 1) % 4) + 1]

    c[0] = pts2[2 * j]
    c[1] = pts2[2 * j + 1]

    d[0] = pts2[2 * ((j + 1) % 4)]
    d[1] = pts2[2 * ((j + 1) % 4) + 1]

    area_abc = trangle_area(a, b, c)
    area_abd = trangle_area(a, b, d)

    if area_abc * area_abd >= 0:
        return False

    area_cda = trangle_area(c, d, a)
    area_cdb = area_cda + area_abc - area_abd

    if area_cda * area_cdb >= 0:
        return False
    denom = area_abd - area_abc
    if abs(denom) <= 1e-12:
        return False
    t = area_cda / denom

    dx = t * (b[0] - a[0])
    dy = t * (b[1] - a[1])
    temp_pts[0] = a[0] + dx
    temp_pts[1] = a[1] + dy
    return True


@numba.njit(inline='always')
def point_in_quadrilateral(pt_x, pt_y, corners):
    ab0 = corners[2] - corners[0]
    ab1 = corners[3] - corners[1]

    ad0 = corners[6] - corners[0]
    ad1 = corners[7] - corners[1]

    ap0 = pt_x - corners[0]
    ap1 = pt_y - corners[1]

    abab = ab0 * ab0 + ab1 * ab1
    abap = ab0 * ap0 + ab1 * ap1
    adad = ad0 * ad0 + ad1 * ad1
    adap = ad0 * ap0 + ad1 * ap1

    return abab >= abap and abap >= 0 and adad >= adap and adap >= 0


@numba.njit(inline='always')
def quadrilateral_intersection(pts1, pts2, int_pts):
    num_of_inter = 0
    for i in range(4):
        if point_in_quadrilateral(pts1[2 * i], pts1[2 * i + 1], pts2):
            if num_of_inter < 8:
                int_pts[num_of_inter * 2] = pts1[2 * i]
                int_pts[num_of_inter * 2 + 1] = pts1[2 * i + 1]
                num_of_inter += 1
        if point_in_quadrilateral(pts2[2 * i], pts2[2 * i + 1], pts1):
            if num_of_inter < 8:
                int_pts[num_of_inter * 2] = pts2[2 * i]
                int_pts[num_of_inter * 2 + 1] = pts2[2 * i + 1]
                num_of_inter += 1
    temp_pts = np.empty(2, dtype=np.float32)
    for i in range(4):
        for j in range(4):
            has_pts = line_segment_intersection(pts1, pts2, i, j, temp_pts)
            if has_pts and num_of_inter < 8:
                int_pts[num_of_inter * 2] = temp_pts[0]
                int_pts[num_of_inter * 2 + 1] = temp_pts[1]
                num_of_inter += 1

    return num_of_inter


@numba.njit(inline='always')
def rbbox_to_corners(corners, rbbox):
    # generate clockwise corners and rotate it clockwise
    angle = rbbox[4]
    a_cos = math.cos(angle)
    a_sin = math.sin(angle)
    center_x = rbbox[0]
    center_y = rbbox[1]
    x_d = rbbox[2]
    y_d = rbbox[3]
    corners_x = np.empty(4, dtype=np.float32)
    corners_y = np.empty(4, dtype=np.float32)
    corners_x[0] = -x_d / 2
    corners_x[1] = -x_d / 2
    corners_x[2] = x_d / 2
    corners_x[3] = x_d / 2
    corners_y[0] = -y_d / 2
    corners_y[1] = y_d / 2
    corners_y[2] = y_d / 2
    corners_y[3] = -y_d / 2
    for i in range(4):
        corners[2 * i] = a_cos * corners_x[i] + a_sin * corners_y[i] + center_x
        corners[2 * i + 1] = -a_sin * corners_x[i] + a_cos * corners_y[i] + center_y


@numba.njit(inline='always')
def inter(rbbox1, rbbox2):
    corners1 = np.empty(8, dtype=np.float32)
    corners2 = np.empty(8, dtype=np.float32)
    intersection_corners = np.empty(16, dtype=np.float32)

    rbbox_to_corners(corners1, rbbox1)
    rbbox_to_corners(corners2, rbbox2)

    num_intersection = quadrilateral_intersection(corners1, corners2,
                                                  intersection_corners)
    sort_vertex_in_convex_polygon(intersection_corners, num_intersection)

    return area(intersection_corners, num_intersection)


@numba.njit(inline='always')
def devRotateIoUEval(rbox1, rbox2, criterion=-1):
    area1 = rbox1[2] * rbox1[3]
    area2 = rbox2[2] * rbox2[3]
    area_inter = inter(rbox1, rbox2)
    if criterion == -1:
        denom = area1 + area2 - area_inter
        return area_inter / denom if denom > 0.0 else 0.0
    elif criterion == 0:
        return area_inter / area1 if area1 > 0.0 else 0.0
    elif criterion == 1:
        return area_inter / area2 if area2 > 0.0 else 0.0
    else:
        return area_inter


@numba.njit(parallel=True)
def _rotate_iou_eval_cpu(boxes, query_boxes, criterion):
    N = boxes.shape[0]
    K = query_boxes.shape[0]
    iou = np.zeros((N, K), dtype=np.float32)
    for n in numba.prange(N):
        for k in range(K):
            iou[n, k] = devRotateIoUEval(query_boxes[k], boxes[n], criterion)
    return iou


def rotate_iou_gpu_eval(boxes, query_boxes, criterion=-1, device_id=0):
    """Rotated 2D box IoU evaluated with multi-threaded Numba CPU (driver-independent).

    Preserves the exact signature and numerical behavior of the original CUDA kernel
    so KITTI evaluation runs identically across CUDA 12/13 hosts without numba.cuda.

    Args:
        boxes (np.ndarray): [N, 5] rbboxes (cx, cy, w, l, clockwise angle).
        query_boxes (np.ndarray): [K, 5] rbboxes.
        criterion (int, optional): -1=IoU, 0=inter/query, 1=inter/box, else=inter area.
        device_id (int, optional): Unused (kept for API compatibility).

    Returns:
        np.ndarray: [N, K] overlap matrix matching boxes.dtype.
    """
    del device_id
    box_dtype = boxes.dtype
    boxes_f32 = np.ascontiguousarray(boxes, dtype=np.float32)
    query_f32 = np.ascontiguousarray(query_boxes, dtype=np.float32)
    N = boxes_f32.shape[0]
    K = query_f32.shape[0]
    if N == 0 or K == 0:
        return np.zeros((N, K), dtype=box_dtype)
    iou = _rotate_iou_eval_cpu(boxes_f32, query_f32, int(criterion))
    return iou.astype(box_dtype)
