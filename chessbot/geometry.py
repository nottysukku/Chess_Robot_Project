"""Board geometry: camera pixels <-> board coordinates <-> chess squares.

Board coordinates are measured in squares: (0,0) is the board corner shown at
the top-left of the camera image, (8,8) the opposite corner.  `rotation`
(0..3) says how the chess board is turned inside that frame:

    0: White at the bottom of the image, a-file on the left
    1: White on the left,   2: White at the top,   3: White on the right

The camera pose is recovered from the board homography so we can predict
where a standing piece appears.  A low camera makes tall pieces lean outward
by up to a square, and the move matcher needs to know that.
"""
import cv2
import numpy as np
import chess

# Approximate piece heights, in square widths (tall carved set).
PIECE_HEIGHT = {chess.PAWN: 1.0, chess.KNIGHT: 1.3, chess.BISHOP: 1.5,
                chess.ROOK: 1.1, chess.QUEEN: 1.7, chess.KING: 1.9}
BASE_RADIUS = 0.34   # piece footprint radius, in squares
MARGIN = 1.5         # squares of margin kept around the 8x8 area when warping
CROP_HEIGHT = 1.6    # fixed height used for dataset crops (must not depend on label)

BOARD_SRC = np.float32([[0, 0], [8, 0], [8, 8], [0, 8]])


def order_corners(pts):
    """Return the 4 points ordered TL, TR, BR, BL (image coordinates)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    return pts[np.argsort(ang)]


def _circle(center, r, n=20):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([center[0] + r * np.cos(a), center[1] + r * np.sin(a)], axis=1)


class BoardGeometry:
    def __init__(self, corners, frame_size, rotation=0):
        self.corners = order_corners(corners)
        self.frame_w, self.frame_h = int(frame_size[0]), int(frame_size[1])
        self.rotation = int(rotation) % 4
        self.H = cv2.getPerspectiveTransform(BOARD_SRC, np.float32(self.corners)).astype(np.float64)
        self.Hinv = np.linalg.inv(self.H)
        self._estimate_pose()
        self._mask_cache = {}
        self._cell = {}
        for sq in chess.SQUARES:
            col, row = chess.square_file(sq), 7 - chess.square_rank(sq)
            for _ in range(self.rotation):
                col, row = 7 - row, col
            self._cell[sq] = (col, row)
        self._square_at = {v: k for k, v in self._cell.items()}

    # ------------------------------------------------------------ pose
    def _estimate_pose(self):
        W, Hh = self.frame_w, self.frame_h
        cx, cy = W / 2.0, Hh / 2.0
        T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], float)
        Hc = T @ self.H
        h1, h2 = Hc[:, 0], Hc[:, 1]
        cands = []
        den = h1[2] * h2[2]
        if abs(den) > 1e-14:
            f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / den
            if f2 > 0:
                cands.append(np.sqrt(f2))
        den = h1[2] ** 2 - h2[2] ** 2
        if abs(den) > 1e-14:
            f2 = -(h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / den
            if f2 > 0:
                cands.append(np.sqrt(f2))
        cands = [f for f in cands if 0.45 * W < f < 3.0 * W]
        self.focal_estimated = bool(cands)
        f = float(np.exp(np.mean(np.log(cands)))) if cands else 0.8 * W
        self._set_pose(f)
        if not (2.5 < self.cam_height < 80):
            self.focal_estimated = False
            self._set_pose(0.8 * W)

    def _set_pose(self, f):
        cx, cy = self.frame_w / 2.0, self.frame_h / 2.0
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
        Kinv = np.linalg.inv(K)
        r1, r2, t = Kinv @ self.H[:, 0], Kinv @ self.H[:, 1], Kinv @ self.H[:, 2]
        lam = 2.0 / (np.linalg.norm(r1) + np.linalg.norm(r2))
        r1, r2, t = r1 * lam, r2 * lam, t * lam
        if t[2] < 0:
            r1, r2, t = -r1, -r2, -t
        r1 = r1 / np.linalg.norm(r1)
        r2 = r2 - r1 * (r1 @ r2)
        r2 = r2 / np.linalg.norm(r2)
        r3 = np.cross(r1, r2)
        R = np.column_stack([r1, r2, r3])
        C = -R.T @ t
        self.focal = f
        self.up = 1.0 if C[2] > 0 else -1.0
        self.cam_height = float(abs(C[2]))          # in squares
        self.cam_nadir = (float(C[0]), float(C[1]))  # board coords under the lens
        self.P = K @ np.column_stack([R, t])
        # Angle between the optical axis and straight down, in degrees.
        optical_axis = R.T @ np.array([0, 0, 1.0])
        self.tilt_deg = float(np.degrees(np.arccos(min(1.0, abs(optical_axis[2])))))

    def pose_report(self):
        return {
            "camera_height_squares": round(self.cam_height, 2),
            "nadir_board_xy": [round(self.cam_nadir[0], 2), round(self.cam_nadir[1], 2)],
            "tilt_deg": round(self.tilt_deg, 1),
            "focal_px": round(self.focal, 1),
            "focal_estimated": self.focal_estimated,
        }

    # ------------------------------------------------------------ squares
    def cell_of(self, sq):
        return self._cell[sq]

    def square_at(self, col, row):
        return self._square_at[(col, row)]

    def center_board(self, sq):
        col, row = self._cell[sq]
        return (col + 0.5, row + 0.5)

    def to_image(self, pts):
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def to_board(self, pts):
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.Hinv).reshape(-1, 2)

    def square_polygon_image(self, sq):
        col, row = self._cell[sq]
        return self.to_image([[col, row], [col + 1, row], [col + 1, row + 1], [col, row + 1]])

    def square_center_image(self, sq):
        return self.to_image([self.center_board(sq)])[0]

    def head_board(self, u, v, h):
        """Where the top of a piece of height h standing at (u,v) appears, in board coords."""
        X0 = self.P @ np.array([u, v, 0.0, 1.0])
        X1 = self.P @ np.array([u, v, self.up * h, 1.0])
        p = np.array([[X0[0] / X0[2], X0[1] / X0[2]], [X1[0] / X1[2], X1[1] / X1[2]]])
        b = self.to_board(p)
        return (u + b[1, 0] - b[0, 0], v + b[1, 1] - b[0, 1])

    def magnification(self, h):
        if self.cam_height <= h + 0.3:
            return 3.0
        return min(3.0, self.cam_height / (self.cam_height - h))

    # ------------------------------------------------------------ warping
    def canvas_size(self, pps):
        return int(round((8 + 2 * MARGIN) * pps))

    def canvas_matrix(self, pps):
        A = np.array([[pps, 0, MARGIN * pps], [0, pps, MARGIN * pps], [0, 0, 1]], float)
        return A @ self.Hinv

    def warp(self, frame, pps=48):
        n = self.canvas_size(pps)
        return cv2.warpPerspective(frame, self.canvas_matrix(pps), (n, n), flags=cv2.INTER_LINEAR)

    def valid_mask(self, pps=48):
        """Canvas pixels that come from inside the camera frame."""
        key = ("valid", pps)
        if key not in self._mask_cache:
            ones = np.full((self.frame_h, self.frame_w), 255, np.uint8)
            n = self.canvas_size(pps)
            m = cv2.warpPerspective(ones, self.canvas_matrix(pps), (n, n), flags=cv2.INTER_NEAREST)
            self._mask_cache[key] = m > 0
        return self._mask_cache[key]

    def to_canvas(self, pts_board, pps):
        return (np.asarray(pts_board, float) + MARGIN) * pps

    def footprint(self, sq, h, pps):
        """Boolean canvas mask where a piece of height h on `sq` is visible."""
        key = (sq, round(h, 2), pps)
        m = self._mask_cache.get(key)
        if m is not None:
            return m
        u, v = self.center_board(sq)
        hu, hv = self.head_board(u, v, h)
        rb = BASE_RADIUS
        rh = rb * self.magnification(h)
        pts = np.vstack([_circle((u, v), rb), _circle((hu, hv), rh)])
        hull = cv2.convexHull(np.float32(self.to_canvas(pts, pps))).astype(np.int32)
        n = self.canvas_size(pps)
        mask = np.zeros((n, n), np.uint8)
        cv2.fillConvexPoly(mask, hull, 1)
        m = mask.astype(bool)
        self._mask_cache[key] = m
        return m

    def base_disk(self, sq, pps, radius=0.3):
        key = ("disk", sq, pps, radius)
        m = self._mask_cache.get(key)
        if m is None:
            n = self.canvas_size(pps)
            mask = np.zeros((n, n), np.uint8)
            c = self.to_canvas([self.center_board(sq)], pps)[0]
            cv2.circle(mask, (int(round(c[0])), int(round(c[1]))), max(1, int(radius * pps)), 1, -1)
            m = mask.astype(bool)
            self._mask_cache[key] = m
        return m

    # ------------------------------------------------------------ crops
    def square_crop(self, frame, sq, size=96):
        """Upright crop of the piece standing on `sq`: base at the bottom, head at the top."""
        u, v = self.center_board(sq)
        hu, hv = self.head_board(u, v, CROP_HEIGHT)
        d = np.array([hu - u, hv - v])
        L = float(np.linalg.norm(d))
        up = d / L if L > 0.05 else np.array([0.0, -1.0])
        right = np.array([-up[1], up[0]])
        base = np.array([u, v])
        bottom = base - 0.75 * up
        top = base + up * max(L, 0.2) + 0.6 * up
        hw = 0.75
        rect = np.array([top - hw * right, top + hw * right, bottom + hw * right, bottom - hw * right])
        src = np.float32(self.to_image(rect))
        dst = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
        M = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(frame, M, (size, size), flags=cv2.INTER_AREA)


def refine_corners(frame, corners, max_shift=25):
    """Nudge 4 corners so the projected 9x9 grid lines sit on image edges."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.GaussianBlur(cv2.magnitude(gx, gy), (5, 5), 0)
    h, w = mag.shape

    t = np.linspace(0.15, 7.85, 70)
    lines = []
    for i in range(9):
        lines.append(np.stack([np.full_like(t, i), t], 1))
        lines.append(np.stack([t, np.full_like(t, i)], 1))
    board_pts = np.vstack(lines).astype(np.float64).reshape(-1, 1, 2)

    def score(c):
        H = cv2.getPerspectiveTransform(BOARD_SRC, np.float32(c))
        p = cv2.perspectiveTransform(board_pts, H).reshape(-1, 2)
        x = np.clip(p[:, 0], 0, w - 1.001)
        y = np.clip(p[:, 1], 0, h - 1.001)
        mx = cv2.remap(mag, x.astype(np.float32).reshape(1, -1), y.astype(np.float32).reshape(1, -1),
                       cv2.INTER_LINEAR)
        return float(mx.mean())

    start = order_corners(corners)
    best = start.copy()
    best_s = score(best)
    for step in (6, 3, 2, 1, 0.5):
        improved = True
        while improved:
            improved = False
            for i in range(4):
                for ax in range(2):
                    for sgn in (-1, 1):
                        c = best.copy()
                        c[i, ax] += sgn * step
                        if abs(c[i, ax] - start[i, ax]) > max_shift:
                            continue
                        s = score(c)
                        if s > best_s + 1e-6:
                            best, best_s, improved = c, s, True
    return best, best_s
