# 扫一扫 Pro — v2 方案（2026-12-10 哥确认）

> v1 方案见 SPEC-v1.md（点云 PLY/XYZ/OBJ、实时线框、颜色默认开）。
> v2 在 v1 基础上加三项，都是哥 2026-12-10 亲口定的：记录轨迹、自定义轨迹（两种都要）、实物照片与点云分屏匹配。

## v2 功能清单

1. **点云数据**（v1 已有）：扫房间 / 扫物件，实时线框，导出 PLY / XYZ / OBJ，颜色默认开。
2. **记录轨迹**（新）：扫描时记录手机走过的路线（相机位置 + 朝向，随时间采样），App 内回放轨迹线，导出轨迹文件。
   - 导出格式：TUM（每行 `timestamp tx ty tz qx qy qz qw`，evo / CloudCompare 可读）+ JSON（同结构数组），两种都给。
3. **自定义轨迹**（新，两种都要）：
   - A. **路线规划**：扫描前在地面上点设必经点（AR 射线落到检测到的平面上），按顺序生成路线；扫描时 AR 引导（到下一点的方向箭头 + 距离），到点（0.3m 内）自动切下一个；可跳过当前点、随时结束路线。
   - B. **轨迹参数设置**（设置页）：采样间隔（每帧 / 0.1s / 0.5s / 1s，默认 0.5s）、坐标系（扫描起点为原点，可一键重置原点）、导出格式（TUM / JSON，默认 TUM）、是否记录朝向（默认记）。
4. **实物照片与点云匹配**（新，分屏）：
   - 比对模式分屏：左边是已扫的点云渲染，右边是实物（实时相机画面或已拍照片）。
   - 拍照取样：拍一张实物照片，记录拍照时的相机位姿；分屏对照，确认拍的是同一个地方 / 物体。
   - 叠加：确认后可选叠加。App 内预览是照片半透明叠在点云渲染上；导出是把照片颜色按位姿写入点云顶点（PLY 带 RGB）。
   - 导出：叠加后的点云（PLY 带颜色）+ 原照片 JPG + 位姿 JSON 一起打包分享（文件 App / AirDrop）。
5. **菜单 / UI**（哥还没定，按默认先做）：底部两个 Tab（扫描 / 我的扫描），设置放右上角齿轮；深色专业风，扫描页黑底亮线框。哥随时改。

## 技术路线（新增部分）

- 轨迹：每帧 `ARFrame.camera.transform`（4x4 矩阵），按采样间隔存 `[timestamp, position, quaternion]`；TUM 按 `timestamp tx ty tz qx qy qz qw` 写文本。
- 路线规划：AR raycast 到 horizontal plane 落点，存 waypoint 数组（世界坐标）；引导用当前相机位置到下一点的向量算方向角 + 距离；到达阈值 0.3m。
- 分屏比对：SwiftUI 左右两栏，左 SCNView 渲染已扫点云（点云画成 SCNGeometry 的点），右 ARSCNView 实时画面或 UIImage 照片。
- 拍照取样：当前帧 `ARFrame.capturedImage` 存 JPG + `camera.transform` 存 JSON。
- 叠加着色：复用 ColorSampler 思路，对每个点云顶点用照片位姿投影到照片像素取 RGB；投影不到的点保留原色 / 灰色。
- 导出包：UIActivityViewController 一次分享多个文件（PLY + JPG + JSON）。

## 文件清单（新增 / 改动）

- `Sources/TrajectoryStore.swift`（新）：轨迹采样、存储、回放数据、TUM / JSON 导出
- `Sources/RoutePlanner.swift`（新）：必经点设置、路线顺序、引导计算（方向 + 距离 + 到达判断）
- `Sources/PhotoMatchView.swift`（新）：分屏比对、拍照取样、叠加确认
- `Sources/Exporters.swift`（改）：加 TUM / JSON 导出、打包分享多文件
- `Sources/ContentView.swift`（改）：加轨迹 / 路线 / 比对入口、设置页入口
- `Sources/MeshStore.swift`（改）：暴露已扫点云给比对页
- `Sources/ColorSampler.swift`（改）：加“用一张指定照片位姿给顶点着色”的接口（叠加导出用）

## 验收标准（新增）

5. 扫 30 秒，轨迹文件点数与采样间隔对得上（0.5s 采样 30 秒约 60 个点），TUM 能被 evo / CloudCompare 打开。
6. 设 3 个必经点，引导箭头方向和距离与实际一致，到点自动切换。
7. 分屏拍一张照片确认同一物体后叠加，PLY 里对应区域带上照片颜色；导出包里有 PLY + JPG + JSON 三个文件。

## 诚实说明

- 代码在云端 Linux 上写，没经过 Xcode 编译；Mac 上首次 build 联调再排错。
- 叠加着色精度取决于拍照位姿精度（ARKit 跟踪漂移），先以“同一物体颜色对得上”为验收，不承诺像素级贴合。
- LAS 仍放 v1.1（哥没改口）。
- Mac 上没有完整 Xcode（只有命令行工具），须从 App Store 下完整版才能编译装机。
