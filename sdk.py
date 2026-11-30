"""InTac SDK image filters and the normal-pressure calculation used by its console."""
import cv2
import numpy as np


class SimFlowNoise:
    """InTac empty_flow_gaussian_v3, using the recorded right-camera preset."""
    def __init__(self):
        seed = 20261033
        self.rng = np.random.default_rng(seed)
        self.gain_rng = np.random.default_rng(seed + 997)
        self.previous = None

    def sample(self, mask):
        height, width = mask.shape
        coarse_shape = (max(2, round(height/4)), max(2, round(width/4)), 2)
        coarse = self.rng.normal(0, 1, coarse_shape).astype(np.float32)
        if self.previous is not None:
            coarse = .5*self.previous + np.sqrt(1-.5**2)*coarse
        self.previous = coarse
        field = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_LINEAR)
        std_px = .36
        field *= std_px*np.clip(self.gain_rng.normal(1., .03), .8, 1.2)
        mean = cv2.mean(field, mask=mask.astype(np.uint8))[:2]
        field -= .5*np.asarray(mean, np.float32)
        length = np.linalg.norm(field, axis=2, keepdims=True)
        field *= np.minimum(1., 3.8*std_px/np.maximum(length, 1e-12))
        return field


class KalmanFilter:
    """
    一维卡尔曼滤波器 - 处理单个通道数据
    """

    def __init__(self, process_noise=0.02, measurement_noise=0.1, warmup_frames=5):
        """
        参数:
            process_noise: 过程噪声方差 (默认0.01)
            measurement_noise: 测量噪声方差 (默认0.1)
            warmup_frames: 预热帧数 (默认5)
        """
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.warmup_frames = warmup_frames
        self.state = None  # 状态估计
        self.covariance = None  # 估计协方差
        self.frame_count = 0

    def apply(self, data: np.ndarray) -> np.ndarray:
        """
        处理单个通道的二维数据
        输入: (height, width) 数组
        输出: (height, width) 滤波后数组
        """
        # 初始化阶段
        if self.state is None:
            self.state = data.copy()
            self.covariance = np.full_like(data, 10.0)  # 初始大协方差
            self.frame_count = 1
            return data  # 第一帧直接返回原始数据

        # 预热阶段 - 使用简单平均
        if self.frame_count < self.warmup_frames:
            alpha = 1.0 / (self.frame_count + 1)
            self.state = (1 - alpha) * self.state + alpha * data

            # 更新帧计数
            self.frame_count += 1
            return self.state

        # 正常卡尔曼滤波
        # 预测步骤
        pred_state = self.state
        pred_covariance = self.covariance + self.process_noise

        # 更新步骤 (向量化计算)
        kalman_gain = pred_covariance / (pred_covariance + self.measurement_noise)
        self.state = pred_state + kalman_gain * (data - pred_state)
        self.covariance = (1 - kalman_gain) * pred_covariance

        # 更新帧计数
        self.frame_count += 1
        return self.state


class FlowProcessor:
    def _calculate_derivatives(self, flow) -> np.ndarray:
        """
        计算光流场的导数 (∂u/∂x 和 ∂v/∂y)

        Args:
            flow: 光流场，形状为 (height, width, 2)

        Returns:
            u_x: x方向导数 (∂u/∂x)
            v_y: y方向导数 (∂v/∂y)
        """
        if flow is None or flow.size == 0:
            return None, None

        # 提取 u 和 v 分量
        u = flow[..., 0]
        v = flow[..., 1]

        # 计算x方向导数 ∂u/∂x (使用中心差分)
        u_x = np.zeros_like(u)
        u_x[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / 2.0

        # 边界处理
        u_x[:, 0] = u[:, 1] - u[:, 0]
        u_x[:, -1] = u[:, -1] - u[:, -2]

        # 计算y方向导数 ∂v/∂y (使用中心差分)
        v_y = np.zeros_like(v)
        v_y[1:-1, :] = (v[2:, :] - v[:-2, :]) / 2.0

        # 边界处理
        v_y[0, :] = v[1, :] - v[0, :]
        v_y[-1, :] = v[-1, :] - v[-2, :]

        return np.stack([u_x, v_y], axis=-1)

    def _calculate_divergence(self, derivatives) -> np.ndarray:
        """
        计算光流场的散度场

        散度 = ∂u/∂x + ∂v/∂y，其中 u 是 x 方向的光流，v 是 y 方向的光流。

        Args:
            flow: 光流场，形状为 (height, width, 2)

        Returns:
            散度场，形状为 (height, width)
        """
        u_x, v_y = derivatives[..., 0], derivatives[..., 1]

        if u_x is None or v_y is None:
            return None

        # 计算散度
        divergence = u_x + v_y
        return divergence

    def _calculate_force_envelope(
        self,
        magnitude,
        min_force_threshold=2.0,
        max_force_threshold=24.0,
        morph_kernel_size=4,
        min_contour_area=5,
        return_contour=False,
    ):
        """
        获取施力物体的包络轮廓（优化力值较小时的包络大小）

        参数:
            magnitude: 形状为(height, width)的numpy数组
            min_force_threshold: 最小力值阈值 (绝对阈值)
            max_force_threshold: 最大力值阈值 (绝对阈值)
            morph_kernel_size: 形态学操作核大小
            min_contour_area: 最小轮廓面积 (小于此面积的轮廓将被过滤)
            return_contour: 是否返回轮廓线而非填充区域 (默认False)

        返回:
            uint8类型的二值图像 (0-255)，包络区域为255，背景为0
        """
        # 计算力的大小
        force_mag = magnitude.copy()

        # 自动计算最大力值阈值（如果未提供）
        if max_force_threshold is None:
            # 使用95%分位数而非最大值，避免极端值影响
            max_force_threshold = np.percentile(force_mag[force_mag > 0], 95)

        # 创建自适应阈值掩码
        mask = np.zeros_like(force_mag, dtype=np.uint8)

        # 应用双阈值：低于最小阈值的忽略，高于最大阈值的直接保留
        mask[
            (force_mag >= min_force_threshold) & (force_mag <= max_force_threshold)
        ] = 128
        mask[force_mag > max_force_threshold] = 255

        # 形态学操作（闭运算：先膨胀后腐蚀）
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size)
        )
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 提取轮廓
        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # 创建输出图像（全黑背景）
        output = np.zeros_like(mask)

        # 过滤小轮廓并绘制有效轮廓
        valid_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= min_contour_area:
                valid_contours.append(contour)

        if return_contour:
            # 绘制轮廓线（白色）
            cv2.drawContours(output, valid_contours, -1, 255, 1)
        else:
            # 填充轮廓区域（白色）
            cv2.drawContours(output, valid_contours, -1, 255, -1)

        return output

    def _calculate_normal_pressure(
        self,
        magnitude,
        divergence=None,
        edge_pressure_factor=2.5,
        center_enhancement=100,  # 降低默认值，因为现在依赖散度
        distance_decay=0.3,
        smoothing_radius=2.0,
        max_z_ratio=6,
        divergence_weight=0.5,  # 散度在压力计算中的权重
        divergence_smoothing_kernel=9,  # 散度高斯模糊核大小
        divergence_smoothing_sigma=-1,  # 散度高斯模糊sigma，-1表示自动计算
        morph_close_kernel=3,  # 形态学闭运算核大小
        final_smoothing=1.0,  # 最终输出的平滑程度
        **envelope_kwargs,
    ) -> np.ndarray:
        """
        高效法向压力估计算法 - 无迭代，无等高线伪影，结合散度解决中心盲区问题

        参数:
            magnitude: 形状为(height, width)的numpy数组，z方向力初步估计分布
            divergence: 形状为(height, width)的numpy数组，光流散度场
            edge_pressure_factor: 边缘压力增强因子 (默认1.2)
            center_enhancement: 中心区域压力增强 (默认1.5)
            distance_decay: 距离衰减系数 (默认0.5)
            smoothing_radius: 高斯平滑半径 (默认2.0)
            max_z_ratio: Z力与XY力模的最大允许比值 (默认3.0)
            divergence_weight: 散度在压力计算中的权重 (默认0.5)
            envelope_kwargs: 传递给calculate_force_envelope的参数

        返回:
            normal_pressure: 形状为(height, width)的numpy数组，法向压力分布估计
        """
        # 1. 计算XY力的模
        force_mag = magnitude.copy()
        
        # 2. 如果有散度数据，将其整合到力的估算中
        if divergence is not None:
            # 提取正散度（向外扩散）
            div_pos = np.maximum(divergence, 0)
            
            # 多尺度平滑+强形态学填充策略
            # 2.1 缩小分辨率 - 过滤高频噪声的关键
            h, w = div_pos.shape
            downscale_factor = 4  # 缩小到1/4
            small_h, small_w = h // downscale_factor, w // downscale_factor
            div_small = cv2.resize(div_pos, (small_w, small_h), interpolation=cv2.INTER_AREA)
            
            # 2.2 强力填坑 - 在小图上应用形态学闭运算
            kernel_size = 15  # 小图上的大核相当于大图上的超大核，效果更好
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            div_small = cv2.morphologyEx(div_small, cv2.MORPH_CLOSE, kernel)
            
            # 2.3 强力平滑 - 在小图上应用大核高斯模糊
            div_small = cv2.GaussianBlur(div_small, (15, 15), 0)
            
            # 2.4 放大回原尺寸
            div_smooth = cv2.resize(div_small, (w, h), interpolation=cv2.INTER_LINEAR)
            
            # 2.5 再次应用小核模糊，使边缘更自然
            div_smooth = cv2.GaussianBlur(div_smooth, (5, 5), 0)
            
            # 2.6 对平滑后的散度进行归一化
            div_max = np.max(div_smooth)
            if div_max > 0:
                normalized_div = div_smooth / div_max
            else:
                normalized_div = div_smooth
            
            # 2.7 计算基于散度的力贡献
            # 在受压中心，散度最大，因此给它较高权重
            divergence_force = normalized_div * np.max(force_mag) * 2 * divergence_weight
            
            # 2.8 组合光流幅值和散度（平滑过渡）
            force_mag = (1 - divergence_weight) * force_mag + divergence_force

        # 2. 获取力包络区域
        mask = self._calculate_force_envelope(force_mag, **envelope_kwargs)
        mask_bin = (mask > 0).astype(np.uint8)

        # 3. 计算距离变换（快速欧氏距离变换）
        dist_transform = cv2.distanceTransform(mask_bin, cv2.DIST_L2, 3)
        max_dist = np.max(dist_transform)

        # 避免除零错误
        if max_dist < 1e-6:
            return np.zeros_like(force_mag)

        # 4. 计算归一化距离场 (0-1范围)
        norm_dist = dist_transform / max_dist

        # 5. 创建距离权重场 (基于距离衰减函数)
        distance_weights = 1.0 - distance_decay * norm_dist**2

        # 6. 计算边缘压力场
        edge_mask = (mask > 0) & (dist_transform < 1.0)
        edge_pressure = np.zeros_like(force_mag)
        edge_pressure[edge_mask] = edge_pressure_factor * np.sqrt(force_mag[edge_mask])

        # 7. 创建基础压力场
        base_pressure = cv2.GaussianBlur(force_mag, (0, 0), smoothing_radius)

        # 8. 计算中心增强场
        center_weights = np.exp(-4 * (norm_dist - 1) ** 2)  # 高斯中心增强
        center_enhancement_field = center_enhancement * center_weights

        # 9. 组合压力场
        normal_pressure = base_pressure * distance_weights * (
            1 + center_enhancement_field
        ) + edge_pressure * (1 - distance_weights)
        
        # 10. 最终全局平滑，确保整体观感圆润
        if final_smoothing > 0:
            normal_pressure = cv2.GaussianBlur(normal_pressure, (0, 0), final_smoothing)

        # 10. 应用边缘压力约束
        normal_pressure[edge_mask] = np.maximum(
            normal_pressure[edge_mask], edge_pressure[edge_mask]
        )

        # 11. 应用全局约束
        # 下限约束: F_z ≥ ||F_xy||
        normal_pressure = np.maximum(normal_pressure, force_mag)

        # 上限约束: F_z ≤ max_z_ratio * ||F_xy||
        z_upper_bound = max_z_ratio * force_mag
        normal_pressure = np.minimum(
            normal_pressure, np.where(force_mag > 0, z_upper_bound, 0)
        )

        # 12. 最终平滑
        normal_pressure = cv2.GaussianBlur(
            normal_pressure, (0, 0), smoothing_radius * 0.8
        )

        # 13. 确保包络外区域压力为0
        normal_pressure[mask == 0] = 0

        return normal_pressure

    def __init__(self, reference, mask, *, temporal_filter=True, measurement_noise=None):
        self.mask = cv2.flip(mask.astype(np.uint8), 1).astype(bool)
        self.measurement_noise = measurement_noise
        self.reference = cv2.cvtColor(cv2.flip(reference, 1), cv2.COLOR_BGR2GRAY)
        self.filters = (KalmanFilter(), KalmanFilter(), KalmanFilter(measurement_noise=.13)) if temporal_filter else None
        self.dis = cv2.DISOpticalFlow_create()
        self.dis.setFinestScale(2)
        self.dis.setPatchSize(4)
        self.dis.setPatchStride(2)
        self.dis.setGradientDescentIterations(25)
        self.dis.setVariationalRefinementIterations(5)
        self.dis.setVariationalRefinementAlpha(20.0)
        self.dis.setVariationalRefinementDelta(5.0)
        self.dis.setVariationalRefinementGamma(10.0)

    def measure(self, image, *, noise_weight=1.):
        gray = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2GRAY)
        full = self.dis.calc(self.reference, gray, None)
        if self.measurement_noise is not None:
            full += self.measurement_noise.sample(self.mask)*noise_weight
        full[~self.mask] = 0
        xy = full[::2, ::2]
        flow = xy if self.filters is None else np.stack([f.apply(xy[..., i]) for i, f in enumerate(self.filters[:2])], axis=-1)
        divergence = self._calculate_divergence(self._calculate_derivatives(flow))
        pressure = self._calculate_normal_pressure(np.linalg.norm(flow, axis=2), divergence)
        if self.filters is not None:
            pressure = self.filters[2].apply(pressure)
        pressure = np.where(self.mask[::2, ::2], pressure, 0)
        return flow, pressure
