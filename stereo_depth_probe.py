"""双目校正和视差计算，沿用 Manta 的 StereoProbe。"""

import math

import cv2
import numpy as np


EYE_SIZE = (1280, 720)
WORK_SIZE = (640, 360)


class StereoProbe:
    work_size = WORK_SIZE

    def __init__(self, calibration, work_size=WORK_SIZE):
        self.work_size = work_size
        with np.load(calibration, allow_pickle=False) as data:
            left_k, left_d, right_k, right_d, rotation, translation = (
                data[key] for key in ('kl', 'dl', 'kr', 'dr', 'r', 't')
            )
        self.rotation, right_rotation, _, right_proj, _ = cv2.fisheye.stereoRectify(
            left_k, left_d, right_k, right_d, EYE_SIZE, rotation, translation * 0.001,
            flags=cv2.CALIB_ZERO_DISPARITY, newImageSize=self.work_size, balance=0.0,
        )
        self.baseline = -right_proj[0, 3] / right_proj[0, 0]
        self.focal = (left_k[0, 0] + right_k[0, 0]) * self.work_size[0] / (2 * EYE_SIZE[0])
        # Use a common projection whose center points along the original left optical axis.
        self.center = np.array(self.work_size) / 2 - self.focal * self.rotation[:2, 2] / self.rotation[2, 2]
        projection = np.array([[self.focal, 0, self.center[0]], [0, self.focal, self.center[1]], [0, 0, 1]])
        self.left_maps = cv2.fisheye.initUndistortRectifyMap(
            left_k, left_d, self.rotation, projection, self.work_size, cv2.CV_16SC2,
        )
        self.right_maps = cv2.fisheye.initUndistortRectifyMap(
            right_k, right_d, right_rotation, projection, self.work_size, cv2.CV_16SC2,
        )
        max_disparity = math.ceil(self.focal * self.baseline / 0.25 / 16) * 16
        if not 0 < max_disparity < self.work_size[0] // 2:
            raise ValueError('Expected a calibrated horizontal stereo pair with positive left disparity')
        self.num_disparities = max(16, max_disparity)
        self.left_matcher = self.matcher(0)
        self.right_matcher = self.matcher(-self.num_disparities + 1)
        center_x, center_y = (size // 2 for size in self.work_size)
        radius = round(40 * self.work_size[0] / WORK_SIZE[0])
        self.rows, self.columns = np.mgrid[center_y-radius:center_y+radius+1, center_x-radius:center_x+radius+1]

    def matcher(self, min_disparity):
        return cv2.StereoSGBM_create(
            minDisparity=min_disparity, numDisparities=self.num_disparities, blockSize=5,
            P1=200, P2=800, disp12MaxDiff=1, uniquenessRatio=12, speckleWindowSize=50,
            speckleRange=2, preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def rectify_left(self, frame):
        return cv2.remap(frame[:, :EYE_SIZE[0]], *self.left_maps, cv2.INTER_LINEAR)

    def disparities(self, frame):
        left_raw, right_raw = np.hsplit(frame, 2)
        left = cv2.remap(cv2.cvtColor(left_raw, cv2.COLOR_BGR2GRAY), *self.left_maps, cv2.INTER_LINEAR)
        right = cv2.remap(cv2.cvtColor(right_raw, cv2.COLOR_BGR2GRAY), *self.right_maps, cv2.INTER_LINEAR)
        return self.left_matcher.compute(left, right) / 16.0, self.right_matcher.compute(right, left) / 16.0

    def measure_disparities(self, left_disparity, right_disparity, region=None):
        rows, columns = region if region is not None else (self.rows, self.columns)
        disparities = left_disparity[rows, columns]
        right_columns = np.rint(columns - disparities).astype(int)
        pixel_scale = self.work_size[0] / WORK_SIZE[0]
        matches = (right_columns >= 0) & (right_columns < self.work_size[0]) & (disparities > 0.5 * pixel_scale)
        rows, columns, disparities, right_columns = (
            values[matches] for values in (rows, columns, disparities, right_columns)
        )
        matches = np.abs(disparities + right_disparity[rows, right_columns]) <= pixel_scale
        rows, columns, disparities = (values[matches] for values in (rows, columns, disparities))
        if len(disparities) < 80:
            return None

        rays = np.column_stack((columns - self.center[0], rows - self.center[1], np.full(len(rows), self.focal)))
        rectified_xyz = rays * (self.baseline / disparities[:, None])
        camera_xyz = rectified_xyz @ self.rotation
        ranges = np.linalg.norm(camera_xyz, axis=1)
        # Clipping to the search limit cannot distinguish a close hull from a still closer one.
        # Keep those matches in the denominator so a patch of background cannot validate the box.
        required_support = max(80, math.ceil(len(ranges) * 0.65))
        in_range = ((disparities < self.num_disparities - 1) & np.isfinite(ranges)
                    & (ranges >= 0.25) & (ranges <= 5) & (camera_xyz[:, 2] > 0))
        if np.count_nonzero(in_range) < required_support:
            return None
        ranges, camera_xyz = ranges[in_range], camera_xyz[in_range]
        median_range = np.median(ranges)
        consistent = np.abs(ranges - median_range) <= max(0.08, median_range * 0.08)
        if np.count_nonzero(consistent) < required_support:
            return None
        return np.median(camera_xyz[consistent], axis=0).tolist()

def open_camera(device):
    camera = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f'Cannot open {device}')
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, EYE_SIZE[0] * 2)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, EYE_SIZE[1])
    camera.set(cv2.CAP_PROP_FPS, 30)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera
