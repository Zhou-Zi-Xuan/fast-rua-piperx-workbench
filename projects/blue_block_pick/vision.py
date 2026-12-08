"""Localize the 25 mm cube and dark 50 mm box in the calibrated workspace."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAL = ROOT/'data/calibration/global/20261204_175220'


class CubeDepthError(ValueError):
    """A visible blue candidate has insufficient supporting height measurements."""


class WristAlignmentError(ValueError):
    """The current wrist image cannot confirm an open approach to the blue cube."""


def check_wrist_approach(bgr, gap_mm, width_mm, *, centered=False):
    """Check the visible cube footprint between the open fingers of this 640x480 wrist camera."""
    if (not isinstance(bgr, np.ndarray) or bgr.shape != (480, 640, 3) or bgr.dtype != np.uint8
            or not np.isfinite([gap_mm, width_mm]).all() or width_mm < 40):
        raise WristAlignmentError('下探对准：腕部画面规格异常或夹爪尚未充分张开')
    blue = cv.inRange(cv.cvtColor(bgr, cv.COLOR_BGR2HSV), (96, 100, 35), (128, 255, 255))
    contours = cv.findContours(blue, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    candidates = [c for c in contours if 4000 <= cv.contourArea(c) <= 45000]
    if len(candidates) != 1:
        raise WristAlignmentError(f'下探对准：腕部画面中的蓝块候选数为 {len(candidates)}')
    x, y, w, h = cv.boundingRect(candidates[0])
    if not .5 <= w/h <= 1.9 or cv.contourArea(candidates[0]) < .45*w*h:
        raise WristAlignmentError('下探对准：蓝块轮廓不完整')
    # The lower strip crosses both dark finger pads at all demonstrated open widths.
    dark = cv.cvtColor(bgr[408:435], cv.COLOR_BGR2GRAY) < 62
    columns = np.mean(dark & (blue[408:435] == 0), axis=0) > .7
    edges = []
    for low, high in ((0, 315), (355, 640)):
        changes = np.diff(np.r_[False, columns[low:high], False].astype(int))
        runs = np.flatnonzero(changes).reshape(-1, 2) + low
        fingers = [(a, b) for a, b in runs if b-a >= 16]
        if len(fingers) != 1:
            raise WristAlignmentError('下探对准：腕部图未能区分两指内缘')
        edges.append(fingers[0][1] if low == 0 else fingers[0][0])
    # Check that the two dark objects also match the reported opening on this mount (PiPER 30deg +20mm fwd).
    if abs((edges[1]-edges[0]) - (5.7*width_mm-5.)) > 45:
        raise WristAlignmentError('下探对准：图像中的指间距与夹爪开度不符')
    if min(x-edges[0], edges[1]-(x+w)) < 4:
        raise WristAlignmentError(f'下探对准：蓝块横向范围 {x}–{x+w} px，两指内缘 {edges[0]}–{edges[1]} px')
    center_offset = (x+w/2) - (edges[0]+edges[1])/2
    if centered and abs(center_offset) > w/4:
        raise WristAlignmentError(f'蓝块中心偏离两指中线 {center_offset:.0f} px，约为可见块宽的 {abs(center_offset)/w:.0%}')
    # At greater clearance the cube appears further up the tilted wrist view (PiPER 30deg +20mm fwd).
    expected_y = np.interp(gap_mm, [15, 25, 35, 50], [385, 345, 314, 280])
    if abs((y + h/2) - expected_y) > 55:
        raise WristAlignmentError('下探对准：蓝块在腕部画面中的前后位置超出示教范围')


def read_json(file):
    return json.loads(file.read_text())


def grasp_xy(block):
    xy = np.asarray(block[:2], dtype=float)
    distance = np.linalg.norm(xy)
    toward_base = .0055  # horizontal grasp correction toward the base, in metres
    if distance <= toward_base:
        raise ValueError('蓝块距底座过近，无法确定径向抓取补偿')
    return xy * (1 - toward_base / distance)


def blue_candidates(hsv, min_hue):
    mask = cv.inRange(hsv, (min_hue, 140, 82), (123, 255, 255))
    contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    result = []
    for contour in contours:
        center, sides, angle = cv.minAreaRect(contour)
        if min(sides) < 11 or max(sides) > 30 or max(sides)/min(sides) > 1.6:
            continue
        if cv.contourArea(contour) > .65*np.prod(sides):
            result.append((np.array(center), contour))
    return result


def box_candidates(rgb):
    # The inner wall forms a dark square, including at lighting levels where its
    # shadow joins the outer silhouette. Require repeated evidence across levels.
    gray = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY)
    groups = []
    for threshold in range(34, 103, 3):
        mask = cv.inRange(gray, 0, threshold)
        for contour in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            center, sides, angle = rect = cv.minAreaRect(contour)
            if min(sides) < 30 or max(sides) > 45 or max(sides)/min(sides) > 1.20:
                continue
            hull = cv.convexHull(contour)
            if cv.contourArea(hull) < .67*np.prod(sides):
                continue
            group = next((g for g in groups if np.linalg.norm(g[0][0]-np.array(center)) < 6), None)
            if group is None:
                group = []
                groups.append(group)
            group.append((np.array(center), contour, threshold))
    result = []
    for group in groups:
        if len({item[2] for item in group}) >= 4:
            center = np.median([p for p, _, _ in group], axis=0)
            _, contour, _ = min(group,key=lambda item: np.linalg.norm(item[0]-center))
            result.append((center, contour))
    return result


def points_on_plane(pixels, height, intrinsics, camera_to_base):
    pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
    rays = np.column_stack(((pixels[:, 0] - intrinsics['cx']) / intrinsics['fx'],
                            (pixels[:, 1] - intrinsics['cy']) / intrinsics['fy'],
                            np.ones(len(pixels)))) @ camera_to_base[:3, :3].T
    origin = camera_to_base[:3, 3]
    return origin + rays * ((height - origin[2]) / rays[:, 2])[:, None]


def fit_box_rim(rgb, seed_uv, height, k, transform):
    """Fit the nominal 50 mm outer rim in its horizontal plane."""
    x, y = np.rint(seed_uv).astype(int)
    left, top = max(0, x-34), max(0, y-34)
    patch = cv.cvtColor(rgb[top:y+35, left:x+35], cv.COLOR_BGR2GRAY)
    lines = cv.createLineSegmentDetector().detect(patch)[0]
    if lines is None:
        raise ValueError('未检测到清晰的方盒边缘')
    endpoints = lines.reshape(-1, 2) + [left, top]
    segments = points_on_plane(endpoints, height, k, transform)[:, :2].reshape(-1, 2, 2)
    vectors = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(vectors, axis=1)
    keep = (lengths >= .029) & (lengths <= .063)
    if keep.sum() < 3:
        raise ValueError('方盒清晰长边不足三条，无法定位盒口')
    directions = vectors[keep] / lengths[keep, None]
    midpoints = segments[keep].mean(axis=1)

    seed = points_on_plane(seed_uv, height, k, transform)[0, :2]
    grid = np.arange(-8, 9) * .001
    dx, dy = np.meshgrid(grid, grid)
    centers = seed + np.column_stack((dx.ravel(), dy.ravel()))
    half_side = .025
    best_score = np.inf
    best_fit = None
    for direction in directions:
        axes = np.array([direction, [-direction[1], direction[0]]])
        local = (midpoints - centers[:, None, :]) @ axes.T
        alignment = np.abs(directions @ axes.T)
        side_errors = []
        for along in (0, 1):
            for sign in (-1, 1):
                # Distance to the rim dominates. Prefer centered, parallel segments.
                cost = np.abs(local[:, :, 1-along] - sign * half_side)
                cost += .35 * np.abs(local[:, :, along]) + half_side * (1 - alignment[:, along])
                cost[:, alignment[:, along] < np.cos(np.deg2rad(9))] = np.inf
                side_errors.append(cost.min(axis=1))
        ranked = np.sort(side_errors, axis=0)
        scores = ranked[:3].mean(axis=0) + .2 * np.minimum(ranked[3], .005)
        scores += .1 * np.linalg.norm(centers - seed, axis=1)
        scores[ranked[2] > .004] = np.inf
        index = int(np.argmin(scores))
        if scores[index] < best_score:
            best_score = scores[index]
            best_fit = centers[index], axes
    if best_fit is None:
        raise ValueError('无法从三条不同的盒沿定位 50 mm 方盒，请检查盒口是否清晰')
    center, axes = best_fit
    corners = center + half_side * np.array([[-1,-1], [1,-1], [1,1], [-1,1]]) @ axes
    world = np.column_stack((np.vstack((center, corners)), np.full(5, height)))
    camera = (world - transform[:3, 3]) @ transform[:3, :3]
    pixels = camera[:, :2] / camera[:, 2:] * [k['fx'], k['fy']] + [k['cx'], k['cy']]
    return pixels[0], pixels[1:].astype(np.float32)


def square_yaw(contour, height, intrinsics, camera_to_base):
    """Fit square edges on the horizontal plane; return base yaw modulo 90 degrees."""
    points = points_on_plane(contour, height, intrinsics, camera_to_base)
    rectangle = cv.minAreaRect(points[:, :2].astype(np.float32))
    if min(rectangle[1]) < .008:
        raise ValueError('Insufficient square edge length for yaw estimation')
    return float(np.deg2rad((rectangle[2] + 45) % 90 - 45))


def save_review(folder, rgb, blues, boxes, scene=None, error=None):
    from PIL import Image, ImageDraw, ImageFont

    # The result uses the exact contours selected by the detector.
    source = Image.fromarray(cv.cvtColor(rgb, cv.COLOR_BGR2RGB))
    canvas = Image.new('RGB', (1040, 650), '#f6f6f2')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 20, index=2)
    def label(x, y, text):
        draw.text((x, y), text, font=font, fill='#192d38', anchor='lt')

    title = scene.get('placement_view', '识别轮廓与目标点') if scene else '识别轮廓'
    label(28, 24, f'全局相机  /  {folder.parent.name}  /  {title}')
    edge, rect, marker = '#63ffbe', '#ffbf48', '#ff64c5'
    if error:
        overview = source.copy()
        overlay = ImageDraw.Draw(overview)
        for center, contour in blues + boxes:
            points = [tuple(pt) for pt in contour.reshape(-1, 2).tolist()]
            overlay.line(points + points[:1], fill=edge, width=1)
        canvas.paste(overview, (28, 70))
        label(28, 570, f'识别未通过  /  蓝块候选 {len(blues)}  /  方盒候选 {len(boxes)}')
        label(28, 607, str(error))
    else:
        for column, (name, candidates, coord, span) in enumerate((
            ('蓝色物块', blues, 'block_top_m', 48), ('方盒开口', boxes, 'box_rim_m', 70)
        )):
            uv, contour = candidates[0]
            box = cv.minAreaRect(contour)
            outline = cv.boxPoints(box)
            if coord == 'box_rim_m':
                uv = np.array(scene['box_uv'])
                outline = np.array(scene['box_polygon_uv'])
            start = np.rint(uv - span / 2).astype(int)
            raw = source.crop((*start, *(start + span))).resize((232, 232), Image.Resampling.NEAREST)
            marked = raw.copy()
            overlay = ImageDraw.Draw(marked)
            def pixels(points):
                return [tuple(pt) for pt in ((points.reshape(-1, 2) - start + .5) * 232 / span)]
            for shape, color in ((contour, edge), (outline, rect)):
                points = pixels(shape)
                overlay.line(points + points[:1], fill=color, width=2)
            x, y = pixels(uv)[0]
            overlay.ellipse((x-8, y-8, x+8, y+8), outline='white', width=2)
            if coord == 'block_top_m' and 'placement_view' not in scene:
                x, y = pixels(np.array(scene['grasp_uv']))[0]
            overlay.line((x-5, y, x+5, y), fill=marker, width=2)
            overlay.line((x, y-5, x, y+5), fill=marker, width=2)
            left = 28 + column * 504
            label(left, 92, name)
            canvas.paste(raw, (left, 143))
            canvas.paste(marked, (left+244, 143))
            label(left, 389, '原图局部')
            label(left+244, 389, '识别结果')
            label(left, 445, f'视觉中心  ({uv[0]:.1f}, {uv[1]:.1f}) px')
            planning = 'placement_view' not in scene
            xy = np.array(scene['grasp_xy_m'] if planning and coord == 'block_top_m' else scene[coord][:2]) * 1000
            label(left, 486, f'{"目标" if planning else "中心"} XY  ({xy[0]:.1f}, {xy[1]:.1f}) mm')
            label(left, 527, '标称外沿  50 × 50 mm' if coord == 'box_rim_m' else
                  f'拟合框  {box[1][0]:.1f} × {box[1][1]:.1f} px')
        marker_label = '目标 XY' if 'placement_view' not in scene else '图像中心点'
        label(28, 599, f'绿线：分割轮廓       黄线：蓝块外框 / 方盒上沿       白圈：视觉中心       粉色十字：{marker_label}')
    path = folder / 'shape_review.png'
    canvas.save(path)
    print(f'识别对照图  {path.resolve()}', flush=True)


def detect(folder, *, inside=False):
    folder = Path(folder)
    rgb = cv.imread(str(folder/'color.png'))
    depth = cv.imread(str(folder/'depth.png'),cv.IMREAD_UNCHANGED)
    if rgb is None:
        raise ValueError(f'无法读取全局相机彩色图：{folder / "color.png"}')
    if depth is None or depth.shape != (480,640) or rgb.shape != (480,640,3):
        error = ValueError('Expected calibrated 640x480 aligned RGB-D')
        save_review(folder, rgb, [], [], error=error)
        raise error
    depth = depth * float((folder/'depth_scale.txt').read_text())
    k = read_json(CAL/'color_intrinsics.json')
    extr = read_json(CAL/'base_from_global.json')
    T = np.array(extr['T_base_from_global_color'])
    table_reference_z = extr['T_base_from_board'][2][3]
    v,u = np.indices(depth.shape)
    rays = np.stack([(u-k['cx'])/k['fx'],(v-k['cy'])/k['fy'],np.ones_like(u)],axis=-1) @ T[:3,:3].T
    xyz = T[:3,3] + rays * depth[:,:,None]
    hsv = cv.cvtColor(rgb, cv.COLOR_BGR2HSV)
    hue, saturation, value = cv.split(hsv)
    table_pixels = (np.abs(xyz[:,:,2] - table_reference_z) < .035) & (depth > 0)
    # Adapt the blue threshold only when a teal mat dominates the depth-supported tabletop.
    teal = table_pixels & (hue >= 68) & (hue <= 105) & (saturation > 100) & (value > 75)
    min_hue = 94
    if np.count_nonzero(teal) > max(180, np.count_nonzero(table_pixels) / 2):
        min_hue = max(min_hue, int(np.median(hue[teal])) + 4)
    blues = blue_candidates(hsv, min_hue)
    boxes = box_candidates(rgb)
    try:
        scene = locate(blues, boxes, rgb, xyz, depth, table_pixels, k, T, u, v, inside)
    except ValueError as exc:
        save_review(folder, rgb, blues, boxes, error=exc)
        raise
    save_review(folder, rgb, blues, boxes, scene=scene)
    detection = rgb.copy()
    cv.drawContours(detection, [blues[0][1]], -1, (0,255,255), 2)
    cv.polylines(detection, [np.array(scene['box_polygon_uv'], dtype=int)], True, (0,180,255), 2)
    cv.imwrite(str(folder/'detection.png'), detection)
    return scene


def locate(blues, boxes, rgb, xyz, depth, table_pixels, k, T, u, v, inside):
    if len(blues)!=1 or len(boxes)!=1:
        raise ValueError(f'全图需要唯一的蓝块和方盒，当前分别检测到 {len(blues)}、{len(boxes)} 个')
    (block_uv, block_shape), (box_uv, _) = blues[0], boxes[0]
    def table_height(center):
        distance = np.hypot(u-center[0], v-center[1])
        take = (distance>34)&(distance<65)&(depth>.45)&(depth<1.2)&table_pixels
        h = xyz[:,:,2][take]
        if len(h)<180 or np.percentile(h,75)-np.percentile(h,25)>.012:
            raise ValueError('Uncertain local tabletop height')
        return float(np.median(h))
    def intersect(uv,z):
        ray = T[:3,:3] @ np.array([(uv[0]-k['cx'])/k['fx'], (uv[1]-k['cy'])/k['fy'], 1.0])
        return T[:3,3]+(z-T[2,3])/ray[2]*ray
    table_block, table_box = table_height(block_uv), table_height(box_uv)
    c, r = np.rint(block_uv).astype(int)
    top = xyz[max(0,r-3):r+4, max(0,c-3):c+4, 2]
    valid = top[(top > table_block+.009) & (top < table_block+.046)]
    if len(valid) >= 25 and abs(np.median(valid)-table_block-.025) <= .012:
        block_z = float(np.median(valid))
    else:
        # Missing stereo samples at the center need not invalidate the whole face.
        # Use only the eroded blue contour and require a majority near nominal height.
        mask = np.zeros(depth.shape, np.uint8)
        cv.drawContours(mask, [block_shape], -1, 255, -1)
        interior = cv.erode(mask, np.ones((5,5),np.uint8)) > 0
        heights = xyz[:,:,2][interior & (depth > 0)] - table_block
        support = heights[np.abs(heights - .025) <= .012]
        if (len(support) < max(25, .55 * interior.sum()) or
                np.percentile(support,75) - np.percentile(support,25) > .008):
            observed = f'{1000*np.median(heights):.1f} mm' if len(heights) else '缺少深度'
            raise CubeDepthError(f'蓝块内部相对桌面的高度中位数为 {observed}，'
                                 f'与 25 mm 蓝块相符的像素为 {len(support)}/{interior.sum()}')
        block_z = table_block + float(np.median(support))
    block = intersect(block_uv, block_z)
    box_uv, box_shape = fit_box_rim(rgb, box_uv, table_box + .030, k, T)
    box=intersect(box_uv,table_box+.030)
    placement = {}
    if inside:
        # Fit both objects again after home. The model describes the outer rim,
        # so require a visible inset before accepting a top-view observation.
        center_margin = cv.pointPolygonTest(box_shape, tuple(block_uv), True)
        contour_margin = min(cv.pointPolygonTest(box_shape, tuple(map(float, pt)), True)
                             for pt in block_shape[:, 0])
        if center_margin < -2:
            status, view = 'outside', '放置失败，蓝块中心在盒外'
        elif contour_margin >= 3:
            status, view = 'inside_view', '俯视检查通过，蓝块轮廓位于盒内'
        else:
            status, view = 'uncertain', '蓝块靠近盒沿，未确认入盒'
        placement = dict(placement_status=status, placement_view=view)
    if not inside and np.linalg.norm(block[:2]-box[:2]) < .075:
        raise ValueError('Cube and box are too close for the approach')
    pick_xy = grasp_xy(block)
    cam = T[:3,:3].T @ (np.r_[pick_xy, block[2]] - T[:3,3])
    pick_uv = [k['cx'] + k['fx']*cam[0]/cam[2], k['cy'] + k['fy']*cam[1]/cam[2]]
    return dict(grasp_xy_m=pick_xy.tolist(), grasp_uv=pick_uv, block_uv=block_uv.tolist(),box_uv=box_uv.tolist(),block_top_m=block.tolist(),
                box_rim_m=box.tolist(),block_table_z_m=table_block,box_table_z_m=table_box,
                box_polygon_uv=box_shape.tolist(),
                block_yaw_rad=square_yaw(block_shape, block[2], k, T),
                box_yaw_rad=square_yaw(box_shape, box[2], k, T), **placement)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    print(json.dumps(detect(parser.parse_args().folder),indent=2))
