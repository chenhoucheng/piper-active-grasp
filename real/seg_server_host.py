#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Windows GPU 开放词汇目标分割 HTTP 服务（与 rgbd_stream_host.py 并行运行，端口 8522）。

支持三种轻量高速后端（适配 RTX 3050 Ti 4GB 显存，单帧 ~25-45 ms）：
  - yoloe   : Ultralytics YOLOE-11s-seg（开放词汇文本提示 + 实例分割，推荐首选）
  - sam2    : Ultralytics SAM 2.1 Tiny（支持点提示 uv_prior 或中心显著前景精修）
  - fastsam : Ultralytics FastSAM-s（支持文本/点提示分割）

启动示例（Windows GPU 环境）：
  D:\杂七杂八\深度学习\.venv\Scripts\python.exe D:\杂七杂八\piper_active_grasp\real\seg_server_host.py --backend yoloe --port 8522
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class OpenVocabSegEngine:
    """线程安全的 GPU 开放词汇实例分割引擎。"""

    def __init__(self, backend: str = "yoloe", device: str = "0", conf: float = 0.12) -> None:
        self.backend_req = backend.lower().strip()
        self.device = device
        self.conf = float(conf)
        self.lock = threading.Lock()
        self.backend_name = "none"
        self.model: Any = None
        self._last_prompt: str = ""
        self._pe_cache: dict[str, Any] = {}
        self._load_model()

    def _load_model(self) -> None:
        import torch

        use_dev = self.device if torch.cuda.is_available() else "cpu"
        self.device = use_dev

        if self.backend_req == "yoloe":
            from ultralytics import YOLOE

            self.model = YOLOE("yoloe-11s-seg.pt")
            self.backend_name = f"yoloe-11s-seg({use_dev})"
            # 预热默认文本类别并缓存文本特征
            pe = self.model.get_text_pe(["yellow duck"])
            self._pe_cache["yellow duck"] = pe
            self.model.set_classes(["yellow duck"], pe)
            self._last_prompt = "yellow duck"
        elif self.backend_req == "sam2":
            from ultralytics import SAM

            self.model = SAM("sam2.1_t.pt")
            self.backend_name = f"sam2.1_t({use_dev})"
        elif self.backend_req == "fastsam":
            from ultralytics import FastSAM

            self.model = FastSAM("FastSAM-s.pt")
            self.backend_name = f"FastSAM-s({use_dev})"
        else:
            raise ValueError(f"不支持的分割后端: {self.backend_req}")

        # 预热一次前向推理以完成 CUDA 初始化
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        _ = self.segment(dummy, prompt="yellow duck")

    def _select_best_mask(
        self,
        masks_bin: list[np.ndarray],
        scores: list[float],
        uv_prior: list[float] | None,
        hw: tuple[int, int],
    ) -> np.ndarray:
        h, w = hw
        if not masks_bin:
            return np.zeros((h, w), dtype=np.uint8)

        best_mask = np.zeros((h, w), dtype=np.uint8)
        best_val = -1e9
        for m, sc in zip(masks_bin, scores):
            if m.shape[:2] != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            m_u8 = ((m > 0).astype(np.uint8)) * 255
            area = int(cv2.countNonZero(m_u8))
            if area < 60 or area > int(0.55 * h * w):
                continue
            ys, xs = np.nonzero(m_u8)
            cx, cy = float(np.mean(xs)), float(np.mean(ys))
            # 排除贴底边黑夹爪噪声
            if cy > h - 18:
                continue
            val = float(sc)
            if uv_prior is not None and len(uv_prior) == 2:
                dist = math.hypot(cx - float(uv_prior[0]), cy - float(uv_prior[1]))
                if dist > 220.0:
                    val -= 1.5
                val -= dist / 260.0
            else:
                # 无先验时略微偏好画面中央区域物体
                dist_c = math.hypot(cx - 0.5 * w, cy - 0.5 * h)
                val -= dist_c / 900.0
            if val > best_val:
                best_val = val
                best_mask = m_u8
        return best_mask

    def segment(
        self,
        bgr: np.ndarray,
        prompt: str = "object",
        uv_prior: list[float] | None = None,
    ) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        h, w = bgr.shape[:2]
        p_clean = (prompt or "object").strip()

        with self.lock:
            masks_bin: list[np.ndarray] = []
            scores: list[float] = []

            if self.backend_req == "yoloe":
                if p_clean != self._last_prompt:
                    names = [x.strip() for x in p_clean.split(",") if x.strip()] or ["object"]
                    key = ",".join(names)
                    if key not in self._pe_cache:
                        self._pe_cache[key] = self.model.get_text_pe(names)
                    self.model.set_classes(names, self._pe_cache[key])
                    self._last_prompt = p_clean
                results = self.model.predict(bgr, conf=self.conf, device=self.device, verbose=False)
                if (not results) or (results[0].masks is None):
                    # 俯拍小物体置信度偏低时自动放宽一次至 0.06
                    results = self.model.predict(bgr, conf=min(0.06, self.conf), device=self.device, verbose=False)
                if results and results[0].masks is not None:
                    m_arr = results[0].masks.data.detach().cpu().numpy()
                    c_arr = (
                        results[0].boxes.conf.detach().cpu().numpy()
                        if results[0].boxes is not None
                        else np.ones(len(m_arr))
                    )
                    for m_i, sc_i in zip(m_arr, c_arr):
                        masks_bin.append(m_i > 0.5)
                        scores.append(float(sc_i))

            elif self.backend_req == "sam2":
                pt = uv_prior if (uv_prior is not None and len(uv_prior) == 2) else [w * 0.5, h * 0.5]
                results = self.model.predict(
                    bgr, points=[pt], labels=[1], device=self.device, verbose=False
                )
                if results and results[0].masks is not None:
                    m_arr = results[0].masks.data.detach().cpu().numpy()
                    for m_i in m_arr:
                        masks_bin.append(m_i > 0.5)
                        scores.append(1.0)

            elif self.backend_req == "fastsam":
                kwargs: dict[str, Any] = {"device": self.device, "conf": self.conf, "verbose": False}
                if uv_prior is not None and len(uv_prior) == 2:
                    kwargs["points"] = [uv_prior]
                    kwargs["labels"] = [1]
                else:
                    kwargs["texts"] = p_clean
                results = self.model.predict(bgr, **kwargs)
                if results and results[0].masks is not None:
                    m_arr = results[0].masks.data.detach().cpu().numpy()
                    for m_i in m_arr:
                        masks_bin.append(m_i > 0.5)
                        scores.append(1.0)

            best_mask = self._select_best_mask(masks_bin, scores, uv_prior, (h, w))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return best_mask, latency_ms


def make_handler(engine: OpenVocabSegEngine):
    class SegHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.startswith("/health"):
                self._send_json(200, {"status": "ok", "backend": engine.backend_name})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if not self.path.startswith("/segment"):
                self._send_json(404, {"error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                img_bytes = base64.b64decode(req["image_b64"])
                bgr = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    self._send_json(400, {"error": "invalid_image"})
                    return
                prompt = str(req.get("prompt", "object"))
                uv_prior = req.get("uv_prior")
                mask, lat_ms = engine.segment(bgr, prompt=prompt, uv_prior=uv_prior)
                ok, png_buf = cv2.imencode(".png", mask)
                mask_b64 = base64.b64encode(png_buf.tobytes()).decode("ascii") if ok else ""
                area_px = int(cv2.countNonZero(mask))
                self._send_json(
                    200,
                    {
                        "backend": engine.backend_name,
                        "prompt": prompt,
                        "area_px": area_px,
                        "latency_ms": round(lat_ms, 1),
                        "mask_b64": mask_b64,
                    },
                )
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return SegHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="Windows GPU 开放词汇目标分割服务")
    ap.add_argument("--backend", choices=("yoloe", "sam2", "fastsam"), default="yoloe")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8522)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=0.12)
    args = ap.parse_args()

    print(f"[SEG] 正在加载 {args.backend} 模型至设备 {args.device} ...")
    engine = OpenVocabSegEngine(backend=args.backend, device=args.device, conf=args.conf)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[SEG] 服务已就绪: http://{args.host}:{args.port}/segment | backend={engine.backend_name}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[SEG] 正在关闭服务...")
        srv.server_close()


if __name__ == "__main__":
    main()
