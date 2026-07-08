import cv2
import numpy as np
from ctypes import *
from MvCameraControl_class import *
from MvErrorDefine_const import *


class HikCamera:
    """海康 MV-CA060-10GC 网口工业相机适配器"""

    def __init__(self, device_index=0):
        self.cap = None
        self.is_opened = False
        self.device_index = device_index
        self._open()

    def _open(self):
        # 1. 仅枚举 GigE 设备 (MV-CA060-10GC 为网口相机)
        stDeviceList = MV_CC_DEVICE_INFO_LIST()
        ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE, stDeviceList)
        if ret != MV_OK or stDeviceList.nDeviceNum == 0:
            print(f"❌ 未找到 GigE 网口相机 (Err: {ret})")
            return

        print(f"✅ 发现 {stDeviceList.nDeviceNum} 个 GigE 相机")
        if self.device_index >= stDeviceList.nDeviceNum:
            self.device_index = 0

        # 2. 创建句柄并打开
        self.cap = MvCamera()
        mvcc_dev_info = cast(
            stDeviceList.pDeviceInfo[self.device_index], POINTER(MV_CC_DEVICE_INFO)
        ).contents

        ret = self.cap.MV_CC_CreateHandle(mvcc_dev_info)
        if ret != MV_OK:
            print(f"❌ 创建句柄失败 (Err: {ret})")
            return

        ret = self.cap.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        if ret != MV_OK:
            print(f"❌ 打开相机失败 (Err: {ret})，请检查 IP 配置或是否被 MVS 占用！")
            return

        # 3. 【关键】GigE 相机必须设置最优包大小，否则极易丢帧
        # 兼容两种 Python SDK 版本：
        #   旧版: GetOptimalPacketSize() 无参，直接返回 int
        #   新版: GetOptimalPacketSize(byref(val)) 通过引用返回值
        try:
            packet_size = self.cap.MV_CC_GetOptimalPacketSize()
            if isinstance(packet_size, int) and packet_size > 0:
                # 旧版 SDK：直接返回整数
                pass
            else:
                # 如果返回值不是有效整数，尝试新版调用方式
                nParamValue = c_uint(0)
                self.cap.MV_CC_GetOptimalPacketSize(byref(nParamValue))
                packet_size = nParamValue.value
        except TypeError:
            # 兜底：强制使用新版带参调用
            nParamValue = c_uint(0)
            self.cap.MV_CC_GetOptimalPacketSize(byref(nParamValue))
            packet_size = nParamValue.value

        if packet_size and packet_size > 0:
            self.cap.MV_CC_SetIntValue("GevSCPSPacketSize", packet_size)
            print(f"📦 已设置 GigE 最优包大小: {packet_size} bytes")
        else:
            print("⚠️ 获取最优包大小失败，将使用默认值")

        # 4. 【关键】关闭触发模式，设为连续采集
        ret = self.cap.MV_CC_SetEnumValue("TriggerMode", MV_TRIGGER_MODE_OFF)
        if ret != MV_OK:
            print(f"⚠️ 设置触发模式失败 (Err: {ret})")

        # 5. 开始取流
        ret = self.cap.MV_CC_StartGrabbing()
        if ret != MV_OK:
            print(f"❌ 开始取流失败 (Err: {ret})")
            return

        self.is_opened = True
        print("🚀 MV-CA060-10GC 初始化成功")

    def read(self):
        """返回 (ret, frame)，frame 为 BGR numpy 数组"""
        if not self.is_opened or self.cap is None:
            return False, None

        stOutFrame = MV_FRAME_OUT()
        memset(byref(stOutFrame), 0, sizeof(MV_FRAME_OUT))

        # 超时时间设为 1000ms
        ret = self.cap.MV_CC_GetImageBuffer(stOutFrame, 1000)
        if ret != MV_OK:
            return False, None

        try:
            width = stOutFrame.stFrameInfo.nWidth
            height = stOutFrame.stFrameInfo.nHeight
            pixel_type = stOutFrame.stFrameInfo.enPixelType

            buf_addr = cast(stOutFrame.pBufAddr, POINTER(c_ubyte))
            img_data = np.ctypeslib.as_array(buf_addr, shape=(height, width))

            # MV-CA060-10GC 常见像素格式转换
            if pixel_type == PixelType_Gvsp_Mono8:
                bgr_frame = cv2.cvtColor(img_data, cv2.COLOR_GRAY2BGR)
            elif pixel_type == PixelType_Gvsp_BayerRG8:
                bgr_frame = cv2.cvtColor(img_data, cv2.COLOR_BAYER_RG2BGR)
            elif pixel_type == PixelType_Gvsp_BayerGB8:
                bgr_frame = cv2.cvtColor(img_data, cv2.COLOR_BAYER_GB2BGR)
            else:
                print(f"⚠️ 当前像素格式: {pixel_type}，请在 MVS 中切换为 Mono8 或 BayerRG8")
                bgr_frame = img_data.copy()

            return True, bgr_frame.copy()

        finally:
            # ⚠️ 必须释放缓冲区
            self.cap.MV_CC_FreeImageBuffer(stOutFrame)

    def release(self):
        if self.cap and self.is_opened:
            self.cap.MV_CC_StopGrabbing()
            self.cap.MV_CC_CloseDevice()
            self.cap.MV_CC_DestroyHandle()
            self.is_opened = False
            print("🛑 相机已安全关闭")

    def isOpened(self):
        return self.is_opened