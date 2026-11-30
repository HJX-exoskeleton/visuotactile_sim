"""InTac console surface optics and SDK heatmap/vector presentation."""
import cv2
import numpy as np


def transverse_optical_height(height, span_mm, scale):
    """Adjust visible band separation along the short axis of an elongated press."""
    mass = float(height.sum())
    if scale == 1. or mass <= 0:
        return height
    rows, cols = np.indices(height.shape, dtype=np.float32)
    pitch = np.asarray(span_mm) / (np.array(height.shape[::-1]) - 1)
    xy = np.stack((cols, rows), axis=-1) * pitch
    weights = height / mass
    offsets = xy - (xy * weights[..., None]).sum(axis=(0, 1))
    covariance = np.einsum('ij,ija,ijb->ab', weights, offsets, offsets)
    variances, axes = np.linalg.eigh(covariance)
    # An almost circular contact has no identifiable transverse direction.
    elongation = np.clip(variances[1] / max(variances[0], 1e-7) - 1., 0., 1.)
    axis = axes[:, 0]
    shift = (offsets @ axis)[..., None] * axis * (1. / (1. + elongation * (scale - 1.)) - 1.)
    return cv2.remap(height, (cols + shift[..., 0] / pitch[0]).astype(np.float32),
                     (rows + shift[..., 1] / pitch[1]).astype(np.float32), cv2.INTER_LINEAR)


def surface_features(indent_mm, gel_mask, span_mm, transverse_scale=1., ridge_exponent_u=0., compression_surround_mm=0.):
    """Build a local photometric basis in the native gel grid orientation."""
    height = np.maximum(np.asarray(indent_mm, dtype=np.float32), 0)
    if transverse_scale != 1.:
        height = transverse_optical_height(height, span_mm, transverse_scale)
    mask = np.asarray(gel_mask, dtype=np.uint8)
    pitch_u = span_mm[0] / (height.shape[1] - 1)
    pitch_v = span_mm[1] / (height.shape[0] - 1)

    def blur(radius_mm):
        sigma_u, sigma_v = radius_mm / pitch_u, radius_mm / pitch_v
        weight = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma_u, sigmaY=sigma_v)
        numerator = cv2.GaussianBlur(height * mask, (0, 0), sigma_u, sigmaY=sigma_v)
        return numerator / np.maximum(weight, 1e-6)

    surface = blur(.38)
    dv, du = np.gradient(surface, pitch_v, pitch_u)
    # Remove the numerical slope caused by the gel's cut-out boundary.
    interior = cv2.erode(mask, np.ones((3, 3), np.uint8)).astype(bool)
    du = np.where(interior, du / .15, 0.)
    dv = np.where(interior, dv / .15, 0.)
    magnitude = np.hypot(du, dv)
    if ridge_exponent_u > 0:
        # Measured directional lighting concentrates near local slope maxima.
        # Compare slopes within ~2 mm, retaining absolute load dependence.
        radii = np.maximum(1, np.rint(2. / np.array([pitch_u, pitch_v])).astype(int))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, tuple(2 * radii + 1))
        peak = cv2.dilate(magnitude, kernel)
        cosine = np.clip(du / np.maximum(magnitude, 1e-6), -1., 1.)
        exponent = .5 * ridge_exponent_u * (1. + cosine)
        response = np.power(magnitude / np.maximum(peak, .12), exponent)
        du, dv, magnitude = du * response, dv * response, magnitude * response
    # Reflectance of an embossed surface responds to local relief within the
    # illuminated neighbourhood. A uniformly indented interior has no such contrast.
    compression = surface if compression_surround_mm == 0. else surface - blur(compression_surround_mm)
    features = np.stack((du, dv, magnitude, compression / .30,
                         np.maximum(blur(1.3) - surface, 0.) / .30), axis=-1)
    return np.clip(features * mask[..., None], -4., 4.).astype(np.float32, copy=False)


def image_basis(features, size):
    return cv2.resize(features, size, interpolation=cv2.INTER_LINEAR)


def render_raw(warped_frame, features, coefficients, camera_mask):
    """Render native uint8 BGR, keeping the unloaded image exactly at zero relief."""
    height, width = warped_frame.shape[:2]
    delta = image_basis(features @ coefficients, (width, height))
    image = np.rint(np.clip(warped_frame.astype(np.float32) + delta, 0., 255.)).astype(np.uint8)
    image[~camera_mask] = 20
    return image



VECTOR_LENGTH_GAIN = 2.0  # Display only; never rescale SDK/policy fields.

VECTOR_BACKGROUND = (42, 29, 19)  # BGR，低饱和深蓝 #131d2a


def pure_vector_colors(magnitude, scale):
    response = np.clip(np.asarray(magnitude)/max(float(scale), 1e-8), 0, 1)
    stops = (0., .5, .8, 1.)
    rgb = np.array([[113,133,158], [221,230,239], [255,204,102], [255,113,102]])
    return np.stack([np.interp(response, stops, rgb[:, i]) for i in (2, 1, 0)], axis=-1).astype(np.uint8)


def vector_colors(magnitude, scale):
    """参考 ANTA 分析报告 arrow_style 的白→黄→红幅值配色（BGR）。"""
    response = np.clip(np.asarray(magnitude)/max(float(scale), 1e-8), 0, 1)
    low = np.clip((response-.5)/.3, 0, 1)[..., None]
    high = np.clip((response-.8)/.2, 0, 1)[..., None]
    white, yellow, red = np.array([255.,255.,255.]), np.array([0.,255.,255.]), np.array([0.,0.,255.])
    return np.where((response <= .8)[..., None], white+(yellow-white)*low,
                    yellow+(red-yellow)*high).astype(np.uint8)


def enhance_heatmap_center(response, strength=.4):
    """Slightly lift existing signal inside each patch; preserve zeros and edges."""
    source = np.asarray(response, dtype=np.float32)
    support = (source > 0).astype(np.uint8)
    # Estimate each patch's overall centre, rather than the middle of a bright
    # ring's thin edge. Hulls define gain weights only: source zeros stay zero.
    footprint = np.zeros_like(support)
    contours, _ = cv2.findContours(support, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        cv2.fillConvexPoly(footprint, cv2.convexHull(contour), 1)
    count, labels = cv2.connectedComponents(footprint, connectivity=8)
    distance = cv2.distanceTransform(np.pad(footprint, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    peaks = np.zeros(count, dtype=np.float32)
    np.maximum.at(peaks, labels.ravel(), distance.ravel())
    weight = np.clip((distance-1.)/np.maximum(peaks[labels]-1., 1.), 0., 1.)
    weight = weight*weight*(3.-2.*weight)
    return source*(1.+strength*weight)


def tactile_views(snapshot, heatmap_gain=1., noise_floor=0., min_area=0, show_all_vectors=False, heatmap_gamma=1., vectors_only=False, colored_vectors=False, vector_color_scale=5., center_enhancement=0., subpixel_vectors=False, vector_length_gain=VECTOR_LENGTH_GAIN):
    # 仅缩放显示副本，检测器和原始压力数据不受影响。
    response = np.maximum(0., np.nan_to_num(snapshot.get('display_pressure', snapshot['pressure']))).astype(np.float32)
    if noise_floor > 0 or min_area > 0:
        std = snapshot.get('display_noise_std')
        gate = np.maximum(noise_floor, 3*std) if std is not None else noise_floor
        response = np.maximum(0., response-gate)
        response = cv2.medianBlur(response, 3)
        if min_area > 0:
            count, labels, stats, _ = cv2.connectedComponentsWithStats((response > 0).astype(np.uint8), connectivity=8)
            keep = np.zeros(count, dtype=bool)
            keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
            response[~keep[labels]] = 0
    if center_enhancement > 0 and not vectors_only:
        response = enhance_heatmap_center(response, center_enhancement)
    normalized = np.clip(response * heatmap_gain / 255., 0., 1.)
    # 平滑后再做幂次映射，避免映射之后重新模糊扩散出明亮边缘。
    normalized = cv2.GaussianBlur(normalized, (5, 5), .5)
    pressure = np.clip(np.power(normalized, heatmap_gamma) * 255., 0, 255).astype(np.uint8)
    heatmap = (np.full((*pressure.shape, 3), VECTOR_BACKGROUND, dtype=np.uint8) if vectors_only else
               cv2.applyColorMap(pressure, cv2.COLORMAP_JET))
    flow = np.nan_to_num(snapshot.get('display_flow', snapshot['flow']))
    h, w = pressure.shape
    magnitude = np.linalg.norm(flow, axis=2)
    colors = ((pure_vector_colors if vectors_only else vector_colors)(magnitude, vector_color_scale)
              if colored_vectors else None)
    for y in range(5, h, 15):
        for x in range(5, w, 15):
            dx, dy = flow[y, x] * vector_length_gain
            if not show_all_vectors and (noise_floor > 0 or min_area > 0) and (pressure[y, x] == 0 or np.hypot(dx, dy) < .2):
                continue  # 去噪背景不画抖动箭头，避免白点闪动。
            end = (int(np.clip(x+dx, 0, w-1)), int(np.clip(y+dy, 0, h-1)))
            color = (tuple(int(v) for v in colors[y, x]) if colors is not None else
                     (222, 211, 199) if vectors_only else (255, 255, 255))
            if vectors_only and np.hypot(dx, dy) < .2:
                # 零位移点保留，但降低对比度，避免满屏白点抢占注意力。
                cv2.circle(heatmap, (x, y), 1, (111, 91, 72), -1, lineType=cv2.LINE_AA)
            else:
                if subpixel_vectors:
                    # int(x+tiny_negative) formerly drew a full pixel to the
                    # left/up, regardless of how small the measured error was.
                    scale = 16
                    endpoint = (int(round(float(np.clip(x+dx,0,w-1))*scale)),
                                int(round(float(np.clip(y+dy,0,h-1))*scale)))
                    cv2.arrowedLine(heatmap,(x*scale,y*scale),endpoint,color,1,
                        line_type=cv2.LINE_AA,tipLength=.3,shift=4)
                else:
                    cv2.arrowedLine(heatmap, (x, y), end, color, 1,
                        line_type=cv2.LINE_AA if vectors_only else cv2.LINE_8, tipLength=.3)
    return snapshot['frame'], heatmap
