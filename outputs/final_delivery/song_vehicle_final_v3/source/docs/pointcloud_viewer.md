# 离线交互式三维点云查看器

## 打开和操作

双击桌面 `Song-三维点云查看器/index.html`，或在浏览器打开 `outputs/pointcloud_viewer/epoch80/index.html`。页面已嵌入8个真实KITTI验证帧、全部Car真实框及第80轮已保存预测，不需要服务、网络或Open3D/Plotly依赖。

- 鼠标拖动旋转；滚轮缩放；Shift+拖动平移。
- 下拉框、上一/下一帧或左右方向键切换帧。
- 支持鸟瞰、侧视、恢复视角，开关点云、真实框、预测框及分数文字。
- 显示阈值0.1–1.0，可调节点大小和高度/距离/灰色点色。
- 导出当前点云视图PNG。

点云和框均为LiDAR坐标，x前、y左、z上，单位米。绿色是全部Car真实框，橙色是分数达到阈值的预测框；不是正确/错误标记。GT包含难度忽略和范围外目标，不能把框数当TP/FP/FN。

## 数据范围和精度

默认显示相机FOV与PointPillars范围的交集，范围x=[0,69.12]、y=[-39.68,39.68]、z=[-3,1]。这与完整360度雷达原始扫描不同。显示范围不限制GT框集合，因此部分真实框附近无显示点是可能的。

默认每帧最多30000点，超过时按frame_id+666固定随机抽样。现有8帧范围内均约1.7–1.9万点，无需抽样。点坐标显示舍入至毫米，框角点显示舍入至0.1毫米；原数据/模型/指标不变。完整预测保存在原result.pkl，这里仅供展示，不能将嵌入页面的显示坐标用于重新报告AP。

GT角点通过该帧原标定从相机坐标变换到LiDAR；预测使用完整精度result.pkl的boxes_lidar（几何中心、尺寸dx/dy/dz和heading）生成角点。朝向线仅表示局部前端，不说明方向预测正确。

所有数据内嵌单个HTML，不依赖fetch或CDN，因此可通过file://离线打开。浏览器使用Canvas绘制三维投影，没有新增CUDA推理；浏览器本身是否使用图形加速由浏览器决定。点云采用简单顺序绘制，框透视叠加，不模拟完整遮挡；拖动较慢时可重新导出较少点数，不要把显示速度当模型推理FPS。

## 重新导出

```bash
python tools/export_pointcloud_viewer.py --output outputs/pointcloud_viewer/another_run
python tools/export_pointcloud_viewer.py --samples 004537 002452 --max-points 15000 --output outputs/pointcloud_viewer/error_cases
python tools/export_pointcloud_viewer.py --point-scope range --output outputs/pointcloud_viewer/full_detection_range
```

支持通过--predictions传入其他已完成实验的可信result.pkl；验证预测帧完整覆盖val，不允许重复ID。--point-scope range展示检测范围内点云，不额外裁剪相机视野。不同输出目录不覆盖。

manifest.json记录原预测SHA256、划分SHA256、选择规则、点云范围与每帧显示点数。只能加载本项目生成的可信pickle。

## 验证状态

已生成8帧真实数据查看器，数据与框几何检查通过，33项Python自动测试通过。Node脚本检查初始化绘制调用、换帧循环、阈值、鸟瞰、旋转、缩放、重置逻辑通过：`node tests/viewer_interactions.cjs`。这些使用DOM/Canvas替身，不等于真实浏览器渲染测试。

当前代理会话Firefox无头启动崩溃，未取得浏览器截图，实际显示需在普通桌面浏览器打开验收。没有修改正在运行的训练或启动GPU模型。
