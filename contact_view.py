"""Image-only contact presentation; never used by the contact controller."""
import cv2
import numpy as np


OPTICAL_MODES = ('contact_contour', 'contact_detail', 'image_difference')


def press_highlight(frame, reference, *, full_frame=False):
    """Fixed-scale press comparison in the 640 x 480 real-camera viewport."""
    if frame.shape[:2] != (480, 640):
        frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_LINEAR)
    if reference.shape[:2] != (480, 640):
        reference = cv2.resize(reference, (640, 480), interpolation=cv2.INTER_LINEAR)
    delta = cv2.GaussianBlur(frame.astype(np.float32) - reference, (0, 0), 8.)
    if not full_frame:
        delta = delta[120:360, 60:524]
    change = np.abs(delta).mean(axis=2)
    levels = np.uint8(np.clip(change * (255. / 24.), 0, 255))
    return cv2.applyColorMap(levels, cv2.COLORMAP_INFERNO)


class EmptyImageReference:
    """Average distinct empty BGR frames, then freeze until explicit re-zero."""

    def __init__(self, frames=30):
        self.frames = frames
        self.count = 0
        self.last_id = None
        self.total = None
        self.image = None
        self.noise_profile = None
        self._samples = []
        self._sample_stride = max(1, (frames+11)//12)

    def update(self, frame, frame_id):
        if self.image is not None or frame is None or frame_id == self.last_id:
            return
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            return
        if self.total is None or self.total.shape != frame.shape:
            self.total = np.zeros(frame.shape, np.float32)
            self.count = 0
            self._samples = []
        self.total += frame
        self.last_id = frame_id
        self.count += 1
        if (self.count-1) % self._sample_stride == 0 or self.count == self.frames:
            self._samples.append(cv2.resize(frame, _analysis_size(frame), interpolation=cv2.INTER_AREA))
        if self.count >= self.frames:
            image = np.rint(self.total / self.count).astype(np.uint8)
            self.noise_profile = _calibrate_noise_profile(image, self._samples)
            self.image = image
            self.total = None
            self._samples = []


def _analysis_size(frame):
    h, w = frame.shape[:2]
    scale = min(1., 320/w, 240/h)
    return max(1, round(w*scale)), max(1, round(h*scale))


def _largest_region(binary):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    return labels == 1+np.argmax(stats[1:, cv2.CC_STAT_AREA]) if count > 1 else binary.astype(bool)


def _kernel(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _real_gel_roi(reference):
    """Conservative optical support from the empty image, not a contact mask.

    Suppress dark housing and the fixed, high-contrast rim near the outer edge.
    A uniformly dark or monochrome view remains usable; no assumed object shape.
    """
    h, w = reference.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2.)
    level = max(28., .28*float(np.quantile(gray[::3, ::3], .65)))
    bright = cv2.morphologyEx((gray > level).astype(np.uint8), cv2.MORPH_CLOSE, _kernel(9))
    valid = _largest_region(bright).astype(np.uint8)
    if np.mean(valid) < .15:
        return np.ones((h, w), bool)
    # Reflective housing can be attached to the bright gel in the thresholded image.
    # Trim only the boundary of the observed support, not the camera's entire border.
    valid = cv2.erode(valid, _kernel(29), borderType=cv2.BORDER_REPLICATE)
    if not valid.any():
        return _largest_region(bright)
    near = cv2.dilate(1-valid, _kernel(25)) > 0
    near[:, :8] = near[:, -8:] = True
    near[:8] = near[-8:] = True
    gradient = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    gradient_samples = gradient[::3, ::3][valid[::3, ::3] != 0]
    gradient_median = float(np.median(gradient_samples)) if len(gradient_samples) else 0.
    rim = (gradient > max(40., 3.5*gradient_median)) & near
    valid[cv2.dilate(rim.astype(np.uint8), _kernel(17)) != 0] = 0
    return _largest_region(valid)


def _contact_response(current, reference, valid):
    """Multiscale photometric change: reject common illumination and broad drift."""
    weights = valid.astype(np.float32)
    denominators = {}

    def smooth(values, sigma):
        if sigma == 11.:
            # Two box averages approximate sigma=11 at much lower cost than
            # a large Gaussian, which matters for two 50 Hz camera streams.
            return cv2.blur(cv2.blur(values, (27, 27)), (27, 27))
        return cv2.GaussianBlur(values, (0, 0), sigma)

    def blur(values, sigma):
        if sigma not in denominators:
            denominators[sigma] = np.maximum(smooth(weights, sigma), 1e-4)
        if values.ndim == 3:
            return smooth(values*weights[..., None], sigma)/denominators[sigma][..., None]
        return smooth(values*weights, sigma)/denominators[sigma]

    def absmean(values):
        return cv2.transform(np.abs(values), np.full((1, 3), 1/3., np.float32))

    # Smooth the signed residual before taking its magnitude: nearby positive/negative
    # particle changes cancel. Mask-aware smoothing prevents the housing/rim leaking in.
    signed = blur(current.astype(np.float32)-reference.astype(np.float32), 2.4)
    samples = signed[::4, ::4][valid[::4, ::4]]
    if len(samples):
        signed -= np.median(samples, axis=0)
    signed[~valid] = 0.
    energy = blur(absmean(signed), 2.5)
    contrast = blur(absmean(signed-blur(signed, 11.)), 2.5)
    ridge = np.maximum(energy-blur(energy, 11.), 0.)
    # Retain a small direct-change term for soft contacts with weak boundaries.
    response = blur(1.25*ridge + .60*contrast + .12*energy, 1.4)
    response[~valid] = 0.
    return response


def _detail_response(current, reference, valid):
    """Signed local luminance relief, at the scale of individual contact spots.

    The 3px blur suppresses colour particles and JPEG speckle; the 8px
    background removes the broader deformation/illumination field. Unlike
    absolute RGB energy, this retains the dark valleys between bright domes.
    """
    luminance = cv2.cvtColor(current.astype(np.float32)-reference.astype(np.float32),
                             cv2.COLOR_BGR2GRAY)
    weights = valid.astype(np.float32)
    weighted = luminance*weights
    def blur(sigma):
        return (cv2.GaussianBlur(weighted,(0,0),sigma) /
                np.maximum(cv2.GaussianBlur(weights,(0,0),sigma),1e-4))
    relief = blur(3.)-blur(8.)
    relief[~valid] = 0.
    return relief


def _calibrate_noise_profile(reference, samples):
    """Per-pixel empty envelopes: coarse RGB energy and signed local relief."""
    empty = cv2.resize(reference, _analysis_size(reference), interpolation=cv2.INTER_AREA)
    valid = _real_gel_roi(empty)
    if not samples or all(np.array_equal(sample, empty) for sample in samples):
        return np.zeros((*empty.shape[:2], 2), np.float32)
    responses = np.stack([_contact_response(sample, empty, valid) for sample in samples])
    details = np.stack([np.abs(_detail_response(sample,empty,valid)) for sample in samples])
    def envelope(values, factor, margin):
        limit = np.maximum(factor*values.max(axis=0), values.mean(axis=0)+2.8*values.std(axis=0))
        limit = cv2.dilate(limit, _kernel(5)) + margin
        limit[~valid] = 0.
        return limit
    return np.stack([envelope(responses,1.12,.18),envelope(details,1.15,.4)],axis=-1).astype(np.float32)


def _line_kernels():
    kernels = []
    for angle in np.arange(0., np.pi, np.pi/4):
        kernel = np.zeros((15,15), np.float32)
        dx, dy = 6*np.cos(angle), 6*np.sin(angle)
        cv2.line(kernel, (round(7-dx),round(7-dy)), (round(7+dx),round(7+dy)), 1., 2, cv2.LINE_8)
        kernels.append(kernel/kernel.sum())
    return kernels


_LINE_KERNELS = _line_kernels()


def _estimate_region(response, valid, noise_floor, min_area):
    if not valid.any():
        return np.zeros_like(valid)
    # A single bright spot (or many tiny disconnected spots) is insufficient.
    # Require distributed real evidence before any morphological expansion.
    gate = max(.85, .75*noise_floor)
    evidence = response > gate
    if np.count_nonzero(evidence) < max(24, min(8*min_area, .05*np.count_nonzero(valid))):
        return np.zeros_like(valid)
    peak = float(np.quantile(response[valid], .99))
    strong = max(gate, .32*peak)
    weak = .62*strong
    body = cv2.GaussianBlur(response, (0, 0), 3.5)
    support = ((response > weak) & (body > .55*weak)) | (body > weak)
    lower = cv2.morphologyEx(support.astype(np.uint8), cv2.MORPH_CLOSE, _kernel(13))
    lower = (cv2.GaussianBlur(lower.astype(np.float32), (0, 0), 2.5) > .45).astype(np.uint8)
    lower[~valid] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(lower, connectivity=8)
    seeds = np.bincount(labels[response > strong], minlength=count)
    actual_support = np.bincount(labels[support & valid], minlength=count)
    keep = ((stats[:, cv2.CC_STAT_AREA] >= max(24, 2.5*min_area)) &
            (actual_support >= max(12,min_area)) & (seeds >= max(8,.35*min_area)))
    keep[0] = False
    region = keep[labels]
    # Small enclosed noise holes go away; large parts of unobserved geometry
    # and real ring openings remain empty.
    _, holes, bounds, _ = cv2.connectedComponentsWithStats((~region).astype(np.uint8), connectivity=8)
    h, w = region.shape
    x, y, bw, bh, area = bounds.T
    fill = (area < min(2.4*min_area,240)) & (x > 0) & (y > 0) & (x+bw < w) & (y+bh < h)
    fill[0] = False
    return (region | fill[holes]) & valid


def _prepare_reference(frame, reference, mask, noise_profile):
    size = _analysis_size(frame)
    empty = cv2.resize(reference, size, interpolation=cv2.INTER_AREA)
    valid = (_real_gel_roi(empty) if mask is None else
             cv2.resize((mask > .5).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) != 0)
    noise = (None if noise_profile is None else
             cv2.resize(noise_profile.astype(np.float32), size, interpolation=cv2.INTER_LINEAR))
    return empty, valid, noise


def _estimate_detail(current, empty, valid, noise, noise_floor, min_area):
    """Track individual bright contact lobes; never close gaps between balls."""
    response = _detail_response(current, empty, valid)
    if noise is not None and noise.ndim == 3 and noise.shape[2] > 1:
        response -= noise[...,1]
    response = np.maximum(response,0.)
    # A small peak on the released gel is not a dome. Require both its
    # integrated spatial support and a definite local luminance excursion.
    weak = response >= max(1.5,noise_floor)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(weak.astype(np.uint8),connectivity=8)
    peaks = np.zeros(count,np.float32)
    np.maximum.at(peaks,labels.ravel(),response.ravel())
    keep = ((stats[:,cv2.CC_STAT_AREA] >= max(8,.25*min_area)) &
            (peaks >= max(4.,7.*noise_floor)))
    keep[0] = False
    region = keep[labels] & (response >= .24*peaks[labels])
    # Only close pixel-sized notches; never connect neighbouring domes.
    region = cv2.morphologyEx(region.astype(np.uint8),cv2.MORPH_CLOSE,_kernel(3)) != 0
    return response, region & valid


def _analyse(frame, prepared, noise_floor, min_area, mode='contact_contour'):
    empty, valid, noise = prepared
    h,w = empty.shape[:2]
    current = cv2.resize(frame, (w,h), interpolation=cv2.INTER_AREA)
    scaled_area = min_area*w*h/(320*240)
    if mode == 'contact_detail':
        return _estimate_detail(current,empty,valid,noise,noise_floor,scaled_area)
    response = _contact_response(current, empty, valid)
    if noise is not None:
        response = np.maximum(response-(noise[...,0] if noise.ndim == 3 else noise),0.)
    response = cv2.GaussianBlur(response,(0,0),1.1)
    # Pool along a few directions: elongated edge evidence is enhanced relative
    # to isolated particle speckles, without assuming a circle/triangle/CAD shape.
    lines = np.maximum.reduce([cv2.filter2D(response,-1,k) for k in _LINE_KERNELS])
    response = .6*response + .4*lines
    response[~valid] = 0.
    region = _estimate_region(response, valid, noise_floor, scaled_area)
    return response, region


def _waiting(frame):
    output = np.zeros_like(frame)
    cv2.putText(output, 'Waiting for empty reference', (12,30),cv2.FONT_HERSHEY_SIMPLEX,.55,(180,180,180),1,cv2.LINE_AA)
    return output


def _draw_contact(frame, response, region, mode, gain, gamma, noise_floor):
    if mode not in OPTICAL_MODES:
        raise ValueError('unknown optical contact mode')
    h,w=frame.shape[:2]
    output=np.zeros_like(frame)
    if not region.any():
        return output
    if mode=='contact_detail':
        # Each separated lobe retains its measured shape and smoothly shaded
        # centre; no assumed circle, sphere count or packing arrangement.
        gh,gw=region.shape
        contact=cv2.resize(region.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)!=0
        relief=cv2.resize(response,(w,h),interpolation=cv2.INTER_LINEAR)
        strength=np.power(np.clip(relief*gain/(3.*32.),0.,1.),gamma/2.5)
        colors=np.stack((65+150*strength,90+150*strength,35+190*strength),axis=-1).astype(np.uint8)
        output[contact]=colors[contact]
        contours,_=cv2.findContours(region.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        paths=[np.rint(cv2.approxPolyDP(c,.7,True)*np.array([w/gw,h/gh])).astype(np.int32) for c in contours]
        cv2.drawContours(output,paths,-1,(240,255,210),max(1,round(w/320)),cv2.LINE_AA)
    elif mode=='contact_contour':
        # Clean, high-contrast solid silhouette. No particle-wise brightness
        # texture inside the footprint. Simplify only small contour irregularities.
        gh,gw=region.shape
        contact=cv2.resize(region.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)!=0
        output[contact]=(75,105,42)
        contours,_=cv2.findContours(region.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        paths=[np.rint(cv2.approxPolyDP(c,1.0,True)*np.array([w/gw,h/gh])).astype(np.int32) for c in contours]
        cv2.drawContours(output,paths,-1,(255,247,180),max(1,round(w/320)),cv2.LINE_AA)
    else:
        # Fixed scale, no per-frame stretching of residual noise.
        diff=cv2.resize(response,(w,h),interpolation=cv2.INTER_LINEAR)
        contact=cv2.resize(region.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)!=0
        intensity=np.clip(np.maximum(diff-noise_floor*.35,0.)*gain/17.,0.,1.)
        values=np.rint(255*np.power(intensity,gamma/2.5)).astype(np.uint8)
        colors=cv2.applyColorMap(values,cv2.COLORMAP_TURBO)
        output[contact]=colors[contact]
    return output


class StableOpticalDisplay:
    """Per-camera display-only two-frame confirmation; no stale or repeated-frame vote."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.reference_key = None
        self.prepared = None
        self.reset_tracking()

    def reset_tracking(self):
        self.settings_key = None
        self.frame_id = None
        self.previous = None
        self.candidate = self.confirmed = self.response = None
        self.draw_key = self.drawn = None

    def render(self, frame, reference, mode, *, frame_id, reference_key=None,
               gain=3., gamma=2.5, noise_floor=2., min_area=100, mask=None,
               noise_profile=None, single_frame=False):
        if reference is None or reference.shape != frame.shape:
            self.reset()
            return _waiting(frame)
        key=(reference_key if reference_key is not None else (id(reference),id(noise_profile)),frame.shape)
        if key != self.reference_key:
            self.reset()
            self.reference_key=key
            self.prepared=_prepare_reference(frame,reference,mask,noise_profile)
        settings=(noise_floor,min_area,mode=='contact_detail')
        if settings != self.settings_key:
            self.reset_tracking()
            self.settings_key=settings
        if self.frame_id != frame_id or self.candidate is None:
            if self.frame_id is not None and frame_id < self.frame_id:
                self.previous=None
            response,candidate=_analyse(frame,self.prepared,noise_floor,min_area,mode)
            confirmed=np.zeros_like(candidate)
            if candidate.any() and self.previous is not None and self.previous.any():
                near=cv2.dilate(self.previous.astype(np.uint8),_kernel(7 if mode=='contact_detail' else 13))>0
                count,labels,stats,_=cv2.connectedComponentsWithStats(candidate.astype(np.uint8))
                overlap=np.bincount(labels[near],minlength=count)
                keep=overlap>=np.maximum(8,.20*stats[:,cv2.CC_STAT_AREA])
                keep[0]=False
                confirmed=keep[labels]
            self.previous=candidate
            self.candidate=candidate
            self.confirmed=confirmed
            self.response=response
            self.frame_id=frame_id
            self.draw_key=None
        draw_key=(mode,gain,gamma,single_frame)
        if draw_key != self.draw_key:
            visible=self.candidate if single_frame else self.confirmed
            self.drawn=_draw_contact(frame,self.response,visible,mode,gain,gamma,noise_floor)
            self.draw_key=draw_key
        return self.drawn
