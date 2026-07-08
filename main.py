import cv2
import numpy as np
from hik_camera import HikCamera

# ================= 配置区 =================
REF_MM = 30.0  # 真实瓶盖直径(mm)
CANNY_LOW = 120  # Canny低阈值（根据实际调整）
CANNY_HIGH = 450  # Canny高阈值
MIN_CIRCULARITY = 0.70  # 圆度阈值（已放宽）
MIN_AREA = 500  # 最小面积（过滤细小边缘噪声）


# ==========================================

class VisionSystem:
    def __init__(self):
        self.state = "PROMPT"
        self.scale = None
        self.ref_idx = -1
        self.shapes = []
        self.locked_frame = None
        self.debug_edges = None  # 边缘图用于调试

    def extract_valid_shapes(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
        self.debug_edges = edges.copy()

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        shapes = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_AREA:
                continue

            peri = cv2.arcLength(cnt, True)
            if peri == 0:
                continue

            circularity = 4 * np.pi * area / (peri * peri)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)

            # ✅ 矩形判定（含三边容错 + 旋转矩形）
            if len(approx) >= 3 and circularity < 0.85:
                rect = cv2.minAreaRect(cnt)
                box = cv2.boxPoints(rect)
                box = np.intp(box)
                (cx, cy), (w, h), angle = rect
                if w < h:
                    w, h = h, w
                    angle += 90
                shapes.append({
                    'type': 'rect',
                    'bbox': (int(cx), int(cy), float(w), float(h), float(angle)),
                    'box_pts': box,
                    'center': (int(cx), int(cy))
                })

            # ✅ 圆形判定：提高圆度阈值 + 面积填充率双重校验
            elif circularity >= 0.85:
                (cx, cy), r = cv2.minEnclosingCircle(cnt)
                if 10 < r < min(frame.shape[:2]) // 2:
                    # 面积填充率 = 轮廓面积 / 最小外接圆面积
                    # 真圆 ≈ 1.0，圆角矩形通常 < 0.92
                    circle_area = np.pi * r * r
                    fill_ratio = area / circle_area if circle_area > 0 else 0

                    if fill_ratio >= 0.90:
                        shapes.append({
                            'type': 'circle',
                            'params': (int(cx), int(cy), int(r)),
                            'center': (int(cx), int(cy)),
                            'circularity': circularity,
                            'fill_ratio': fill_ratio
                        })
        return shapes

    def draw_overlay(self, frame):
        display = frame.copy()
        for i, s in enumerate(self.shapes):
            is_ref = (i == self.ref_idx and self.scale is not None)
            color = (0, 255, 0) if is_ref else (0, 165, 255)
            thick = 3 if is_ref else 1

            if s['type'] == 'circle':
                cx, cy, r_px = s['params']
                cv2.circle(display, (cx, cy), r_px, color, thick)
                if self.scale:
                    d_mm = 2 * r_px * self.scale
                    label = f"[REF] D={d_mm:.2f}mm" if is_ref else f"D={d_mm:.2f}mm"
                else:
                    label = "Click me"
                cv2.putText(display, label, (cx - r_px, cy - r_px - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            elif s['type'] == 'rect' and self.scale:
                cx, cy, w_px, h_px, angle = s['bbox']
                box = s['box_pts']
                cv2.drawContours(display, [box], 0, color, thick)
                w_mm = w_px * self.scale
                h_mm = h_px * self.scale
                label = f"{w_mm:.1f}x{h_mm:.1f}mm {angle:.0f}°"
                cv2.putText(display, label, (int(cx) - 40, int(cy) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        return display


def main():
    sys = VisionSystem()

    # ✅ 替换原有的 cv2.VideoCapture(0)
    cap = cv2.VideoCapture(0)
    # cap = HikCamera(device_index=0)

    # if not cap.isOpened():
    #     print("❌ 相机初始化失败，程序退出")
    #     return

    # # 预热：丢弃前几帧以等待自动曝光稳定
    # for _ in range(15):
    #     cap.read()

    # print("=== MV-CA060-10GC 系统就绪 ===")
    # ... 后续代码保持不变 ...
    print("✅ 采用边缘检测方案：不依赖工件颜色（黑/白均可）")
    print("按 [SPACE] 定格 → 点击圆作为基准 → 再按 [SPACE] 进入实时测量")

    win_name = "Vision System | SPACE:Calibrate R:Reset Q:Quit"
    cv2.namedWindow(win_name)

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or sys.state != "SELECT":
            return
        for i, s in enumerate(sys.shapes):
            if s['type'] == 'circle':
                cx, cy, r = s['params']
                if (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2:
                    sys.ref_idx = i
                    sys.scale = REF_MM / (2 * r)
                    print(f"✅ 基准设定成功 | Scale = {sys.scale:.4f} mm/px")
                    break

    cv2.setMouseCallback(win_name, on_mouse)

    while True:
        key = cv2.waitKey(30) & 0xFF

        if key == ord(' '):
            if sys.state == "PROMPT":
                ret, frame = cap.read()
                if ret:
                    sys.locked_frame = frame.copy()
                    sys.shapes = sys.extract_valid_shapes(sys.locked_frame)
                    sys.state = "SELECT"
                    sys.ref_idx = -1
                    sys.scale = None
                    n_circles = len([s for s in sys.shapes if s['type'] == 'circle'])
                    print(f"📌 已定格 | 检测到 {n_circles} 个真圆")
                    if n_circles == 0:
                        print("⚠️ 未检出圆：请检查 Canny 阈值或光照均匀性")
                    else:
                        print("👉 请点击画面中的圆作为 3cm 基准")

            elif sys.state == "SELECT":
                if sys.scale is None:
                    print("⚠️ 请先点击一个圆作为基准")
                else:
                    sys.state = "LIVE"
                    print("🚀 进入实时测量模式")

            elif sys.state == "LIVE":
                ret, frame = cap.read()
                if ret:
                    sys.locked_frame = frame.copy()
                    sys.shapes = sys.extract_valid_shapes(sys.locked_frame)
                    sys.state = "SELECT"
                    sys.ref_idx = -1
                    sys.scale = None
                    print("🔄 重新校准中...")

        elif key == ord('r'):
            sys.state = "PROMPT"
            sys.locked_frame = None
            sys.shapes = []
            sys.scale = None
            sys.ref_idx = -1
            print("↩️ 已重置")

        elif key in [ord('q'), 27]:
            break

        # 渲染
        if sys.state == "PROMPT":
            ret, frame = cap.read()
            if ret:
                cv2.putText(frame, "Press SPACE to capture", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow(win_name, frame)

        elif sys.state == "SELECT":
            display = sys.draw_overlay(sys.locked_frame)
            cv2.putText(display, f"SELECT REF ({REF_MM}mm) | {len(sys.shapes)} shapes",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow(win_name, display)
            # 🔍 调试：显示边缘图（仅 SELECT 状态）
            if sys.debug_edges is not None:
                cv2.imshow("DEBUG Edges", sys.debug_edges)

        elif sys.state == "LIVE":
            ret, frame = cap.read()
            if ret:
                live_shapes = sys.extract_valid_shapes(frame)
                original_shapes = sys.shapes
                sys.shapes = live_shapes
                display = sys.draw_overlay(frame)
                sys.shapes = original_shapes

                cv2.putText(display, f"LIVE | Scale: {sys.scale:.4f} mm/px",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow(win_name, display)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()