#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统一目标分割器抽象（TargetSegmenter）：解耦颜色阈值、桌面显著性与远程 GPU 开放词汇分割（SAM 2 / FastSAM / YOLOE）。

设计原则：
  1. 零破坏兼容：默认使用 HSVColorSegmenter("yellow")，与原版黄鸭基线 100% 数值一致；
  2. Ubuntu 端零额外依赖：RemoteHTTPSegmenter 仅用标准库 urllib + OpenCV，通过局域网调用 Windows GPU 分割服务；
  3. 失败安全：远程服务超时或不可达时可平滑回退至本地分割器，绝不中断控制闭环。
"""
from __future__ import annotations

import abc
import base64
import json
import urllib.error
import urllib.request
from typing import Sequence

import cv2
import numpy as np


# 常用颜色 HSV 预设（支持双区间，例如红色跨越 H=0/180 边界）
HSV_PRESETS: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "yellow": [((16, 75, 80), (40, 255, 255))],
    "yellow_rse": [((14, 70, 50), (42, 255, 255))],
    "red": [((0, 85, 65), (10, 255, 255)), ((168, 85, 65), (180, 255, 255))],
    "orange": [((8, 95, 80), (22, 255, 255))],
    "green": [((38, 65, 55), (86, 255, 255))],
    "blue": [((95, 75, 55), (132, 255, 255))],
    "purple": [((128, 55, 55), (165, 255, 255))],
    "cyan": [((82, 70, 60), (102, 255, 255))],
}


class TargetSegmenter(abc.ABC):
    """目标前景二值掩码分割器基类。"""

    name: str = "base"

    @abc.abstractmethod
    def segment(
        self,
        bgr: np.ndarray,
        prompt: str = "",
        uv_prior: tuple[float, float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """返回与 bgr 同分辨率的 uint8 二值掩码（前景 255，背景 0）。"""


class HSVColorSegmenter(TargetSegmenter):
    """零依赖 HSV 颜色分割器（默认黄鸭参数与历史基线严格一致）。"""

    def __init__(
        self,
        color: str = "yellow",
        ranges: Sequence[tuple[tuple[int, int, int], tuple[int, int, int]]] | None = None,
        morph_open: int = 5,
        morph_close: int = 5,
    ) -> None:
        self.color = color.lower().strip()
        if ranges is not None:
            self.ranges = [(np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8)) for lo, hi in ranges]
        else:
            preset = HSV_PRESETS.get(self.color, HSV_PRESETS["yellow"])
            self.ranges = [(np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8)) for lo, hi in preset]
        self.morph_open = int(morph_open)
        self.morph_close = int(morph_close)
        self.name = f"hsv:{self.color}"

    def segment(
        self,
        bgr: np.ndarray,
        prompt: str = "",
        uv_prior: tuple[float, float] | np.ndarray | None = None,
    ) -> np.ndarray:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
        for lo, hi in self.ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))
        if self.morph_open >= 3:
            k_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.morph_open, self.morph_open))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_o)
        if self.morph_close >= 3:
            k_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.morph_close, self.morph_close))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_c)
        return mask


class TabletopSaliencySegmenter(TargetSegmenter):
    """颜色无关的桌面显著前景分割器（Lab 局部桌面背景偏离 + 连通域尺寸筛选，适合多物体无 GPU 仿真与快速回退）。"""

    def __init__(self, delta_e_thresh: float = 18.0, min_sat_boost: float = 0.25) -> None:
        self.delta_e_thresh = float(delta_e_thresh)
        self.min_sat_boost = float(min_sat_boost)
        self.name = "saliency"

    def segment(
        self,
        bgr: np.ndarray,
        prompt: str = "",
        uv_prior: tuple[float, float] | np.ndarray | None = None,
    ) -> np.ndarray:
        h, w = bgr.shape[:2]
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # 用图像中下部区域（排除顶部天空/远景与底边夹爪）估计桌面主色
        roi = lab[int(0.28 * h) : int(0.86 * h), int(0.12 * w) : int(0.88 * w)].reshape(-1, 3)
        bg_med = np.median(roi, axis=0)
        diff = lab - bg_med[None, None, :]
        # 亮度与色度共同度量，兼顾低饱和度银灰/深色金属罐与彩色物体
        dist = np.sqrt(0.55 * (diff[:, :, 0] ** 2) + diff[:, :, 1] ** 2 + diff[:, :, 2] ** 2)
        sat_bonus = self.min_sat_boost * hsv[:, :, 1].astype(np.float32)
        fg = (dist + sat_bonus * 0.20) >= self.delta_e_thresh

        # 排除极暗黑色夹爪（V < 52 且 S < 70）及顶部天空远景（前 10% 行）
        dark_gripper = (hsv[:, :, 2] < 52) & (hsv[:, :, 1] < 70)
        fg = fg & (~dark_gripper)
        fg[: int(0.10 * h), :] = False
        fg[int(0.95 * h) :, :] = False

        mask = (fg.astype(np.uint8)) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

        # 剔除过大连通域（桌面/背景墙 > 18% 画面）、过小噪点（< 80 px）以及贴边低饱和夹爪手指
        n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = np.zeros_like(mask)
        max_area = int(0.18 * h * w)
        for idx in range(1, n_lbl):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < 80 or area > max_area:
                continue
            x0, y0 = int(stats[idx, cv2.CC_STAT_LEFT]), int(stats[idx, cv2.CC_STAT_TOP])
            bw, bh = int(stats[idx, cv2.CC_STAT_WIDTH]), int(stats[idx, cv2.CC_STAT_HEIGHT])
            # 排除紧贴顶边/左右整边的大块背景
            if y0 <= 2 and bh > int(0.30 * h):
                continue
            if bw > int(0.65 * w) or bh > int(0.65 * h):
                continue
            comp_mask = labels == idx
            # 排除紧贴底边或左右边缘的灰色/黑色夹爪手指（低饱和度且触边）
            touch_bottom_or_side = (y0 + bh >= int(0.92 * h)) or (x0 <= 3) or (x0 + bw >= w - 3)
            if touch_bottom_or_side:
                mean_sat = float(np.mean(hsv[:, :, 1][comp_mask]))
                if mean_sat < 45.0:
                    continue
            out[comp_mask] = 255
        return out


class RemoteHTTPSegmenter(TargetSegmenter):
    """远程 Windows GPU 开放词汇分割客户端（调用 SAM 2 / FastSAM / YOLOE HTTP /segment 接口）。"""

    def __init__(
        self,
        url: str = "http://192.168.136.1:8522/segment",
        default_prompt: str = "yellow duck",
        timeout_s: float = 6.0,
        jpeg_quality: int = 88,
        fallback: TargetSegmenter | None = None,
    ) -> None:
        self.url = url.strip()
        self.default_prompt = default_prompt.strip() or "object"
        self.timeout_s = float(timeout_s)
        self.jpeg_quality = int(jpeg_quality)
        self.fallback = fallback
        self.name = f"remote({self.default_prompt})"
        self.last_latency_ms: float = -1.0
        self.last_backend: str = ""

    def segment(
        self,
        bgr: np.ndarray,
        prompt: str = "",
        uv_prior: tuple[float, float] | np.ndarray | None = None,
    ) -> np.ndarray:
        use_prompt = prompt.strip() if prompt and prompt.strip() else self.default_prompt
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return self._fallback_segment(bgr, use_prompt, uv_prior)

        payload: dict[str, object] = {
            "prompt": use_prompt,
            "image_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
        }
        if uv_prior is not None:
            uv = np.asarray(uv_prior, dtype=np.float64).reshape(2)
            if np.all(np.isfinite(uv)):
                payload["uv_prior"] = [float(uv[0]), float(uv[1])]

        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self.last_latency_ms = float(data.get("latency_ms", -1.0))
            self.last_backend = str(data.get("backend", ""))
            mask_b64 = data.get("mask_b64")
            if not mask_b64:
                return np.zeros(bgr.shape[:2], dtype=np.uint8)
            raw = base64.b64decode(mask_b64)
            arr = np.frombuffer(raw, dtype=np.uint8)
            mask = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                return np.zeros(bgr.shape[:2], dtype=np.uint8)
            if mask.shape[:2] != bgr.shape[:2]:
                mask = cv2.resize(mask, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            return ((mask > 127).astype(np.uint8)) * 255
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return self._fallback_segment(bgr, use_prompt, uv_prior)

    def _fallback_segment(
        self,
        bgr: np.ndarray,
        prompt: str,
        uv_prior: tuple[float, float] | np.ndarray | None,
    ) -> np.ndarray:
        if self.fallback is not None:
            return self.fallback.segment(bgr, prompt=prompt, uv_prior=uv_prior)
        return np.zeros(bgr.shape[:2], dtype=np.uint8)


def build_segmenter(
    spec: str = "hsv:yellow",
    prompt: str = "",
    seg_url: str = "http://192.168.136.1:8522/segment",
) -> TargetSegmenter:
    """按配置字符串构造统一分割器。

    支持：
      - 'hsv:yellow' / 'hsv:red' / 'hsv:blue' / 'hsv:green' / 'hsv:orange'
      - 'saliency'（颜色无关桌面显著性）
      - 'remote' 或 'http://...'（Windows GPU SAM 2 / FastSAM / YOLOE 开放词汇服务，带自动回退）
    """
    s = (spec or "hsv:yellow").strip()
    low = s.lower()
    if low == "remote" or low.startswith("http://") or low.startswith("https://"):
        url = s if low.startswith("http") else seg_url
        fb = TabletopSaliencySegmenter()
        return RemoteHTTPSegmenter(url=url, default_prompt=prompt or "object", fallback=fb)
    if low in ("saliency", "auto"):
        return TabletopSaliencySegmenter()
    if low.startswith("hsv:"):
        color = low.split(":", 1)[1].strip() or "yellow"
        return HSVColorSegmenter(color=color)
    if low in HSV_PRESETS:
        return HSVColorSegmenter(color=low)
    return HSVColorSegmenter(color="yellow")
