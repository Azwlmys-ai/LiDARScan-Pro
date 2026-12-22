# 扫一扫 Pro（LiDARScan Pro）

中文、免费、开源的 iPhone 激光雷达扫描 App。利用带 LiDAR 的 iPhone（Pro 机型）上的 ARKit 场景深度与网格重建，在手机本地完成空间扫描、稠密点云累积、轨迹记录与多格式导出，不依赖云端服务。

> 本项目为个人实验项目，功能迭代较快，部分能力仍在真机验证中；长距离扫描存在 ARKit 位姿漂移（倾斜、层高压缩等），App 内提供监测提示，但不能消除漂移本身。导出文件建议在目标软件中实开核对后再用于正式工作。

## 功能

### 扫描与点云
- 房间 / 物件两种扫描模式，实时线框与点云显示，Metal 实时点云渲染
- 稠密点云累积（体素融合），关键帧与模糊门控，保守飞点清理（原始点云不删除）
- 扫描质量反馈：走太快、太近、太远、跟踪不稳、可能漏扫等提示
- 拍摄引导与补洞提示（小地图、未覆盖区域提示）
- 倾斜漂移监测报警（下坠、掉高判据，含楼梯爬升豁免，避免爬楼误报）
- 跟踪中断 / 原点跳变后的断点补扫提示，跳变校正把新数据拉回原坐标系
- 自动保存与崩溃恢复；保存扫描到「我的扫描」，可重开、删除、导出
- 世界地图（ARWorldMap）保存失败时在保存与存档列表中明示：该存档重开后不能同坐标续扫、也不能 AR 原位对照

### 轨迹与回放
- 轨迹记录、自定义轨迹（必经点引导、轨迹参数设置）
- 分层渐进回放：三维轨迹与自动地图合并，逐层揭示已扫描区域，保留每 1 米等高线与高度标尺，轨迹按高度着色
- 回环校正（重访已扫区域时尝试拉回漂移；无同高闭合时作用有限）

### 模型与后处理（手机本地）
- 3D 模型查看（实心 / 线框、屋内 / 屋外视角）
- 多照片纹理图集、照片建模（Object Capture）
- 高斯泼溅风格的点云渲染（手机端轻量实现，非完整 3DGS 训练）
- 照片比对：左右分屏同步实时点云与视频，同机位对照，可叠加导出
- 全景拍摄与球面回放
- 演示分屏（扫描时同步显示点云视图）
- 数据集记录与回放（关键帧、位姿与深度，可导出 COLMAP 数据集）
- AR 现场工具：融合 / 点云切换、两点测量、原位标注、前后两次扫描差异对比

### 物体识别（可选）
- YOLO26n-seg 分割识别（设置页开关，默认关）：显示分割轮廓、中文类别、置信度与激光雷达距离，用户确认后才加入标注
- 官方模型为 COCO 类别，无工业设备专用类别；模型文件未随仓库提供，见下方编译须知

## 导出格式

导出菜单支持单格式导出与「全部导出」一键导出所有格式（逐个报进度，单个失败不中断，最后汇总分享）。

| 类别 | 格式 |
|---|---|
| 点云 | PLY（稠密 / 清理后 / 距离着色三种）、XYZ、E57、LAS、PCD、PTS |
| 网格 | OBJ、USDZ |
| 轨迹 | TUM、JSON |
| 数据包 | CAD 数据包；数据集 / COLMAP（需先开启数据集记录并有帧数据） |

点云导出保留真彩颜色；E57 / LAS / PCD / PTS 为 Z-up、单位米；COLMAP 保持 Y-up。

## 编译须知

- 需要 Mac + Xcode，目标 iOS 17.0+，真机须为带 LiDAR 的 iPhone（模拟器无激光雷达，只能排编译错误）
- 源码在 `Sources/`，共 12 个 Swift 文件：
  `LiDARScanApp.swift`、`ContentView.swift`、`ScannerView.swift`、`MeshStore.swift`、`Exporters.swift`、`ColorSampler.swift`、`TrajectoryStore.swift`、`RoutePlanner.swift`、`PhotoMatchView.swift`、`ModelViewer.swift`、`PanoramaCapture.swift`、`PanoramaViewer.swift`
- 工程文件由 `gen_project.py` 生成 `LiDARScan.xcodeproj/project.pbxproj`；脚本内输出路径为作者本地路径，运行前请改成你自己的工程目录。也可以在 Xcode 新建 iOS App 工程后把 12 个源文件与 `Assets.xcassets` 拖入，并添加相机权限说明 `NSCameraUsageDescription`
- Signing & Capabilities 中选择你自己的 Team，并把 Bundle ID 改成你自己的唯一标识
- 免费个人开发者证书 7 天过期，过期后 App 打不开，需重新插线编译装机续签；付费开发者账号无此限制
- YOLO 模型：`YOLO26nSeg.mlpackage` 未随仓库提供。编译前需自行从 Ultralytics 官方渠道下载 YOLO26n-seg 的 CoreML 模型，改名为 `YOLO26nSeg.mlpackage` 放到工程根目录，否则会因缺模型编译报错。不需要识别功能时，可自行移除工程中的模型引用与相关代码

## 许可证

本项目以 AGPL-3.0 发布，见 [LICENSE](LICENSE)。

YOLO 相关代码与模型遵循 Ultralytics 的 AGPL-3.0 条款。AGPL 具有强传染性：若要闭源发布或商用，需先移除 YOLO 部分或取得 Ultralytics 商业授权，并评估本项目其余代码的 AGPL 义务。
