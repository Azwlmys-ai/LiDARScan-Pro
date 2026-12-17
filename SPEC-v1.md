# 扫一扫 Pro（暂定名）— v1 方案

> 2026-12-09 晚，哥一句话“要不你给我开发一个”立的项。目标：中文界面、iPhone 激光雷达扫房间和物件、实时看网格、免费导出点云和网格，不用订阅。
> 本文件是 v1 的定稿方案 + 默认选择：哥回一句“就按默认做”即可开干；想改哪项只说那一项。

## v1 做什么（第一版就交付的）

- 中文界面；扫房间 / 扫物件两种模式（物件模式可去掉地面、墙面，只留目标）
- 扫描时实时显示网格（线框半透明）
- 导出三种格式，全部免费、离线、不用登录：
  - **PLY 点云**（ASCII，xyz + 颜色）
  - **XYZ 点云**（纯文本 xyz，每行一个点）
  - **OBJ 网格**（带三角面，可进 Blender / MeshLab / CloudCompare）
- 导出后走系统分享：存到“文件”App，或 AirDrop 发到 Mac
- 颜色开关：默认**带颜色**（每个点从摄像头画面采样真实颜色）；关掉就是纯几何点云，文件更小

## 两件事的默认答案（等哥一句话确认）

| 问题 | 默认答案 | 为什么这样定 |
|---|---|---|
| 点云要不要带颜色？ | **要，默认开，可关** | 哥要的是“既能成像又能出点云”，有颜色才分得清扫的是什么；关掉也不丢功能 |
| PLY 够不够，还是要 LAS？ | **v1 先 PLY + XYZ + OBJ，LAS 放 v1.1** | PLY/XYZ 是纯文本格式，写出来就一定能被 CloudCompare、MeshLab、Blender 打开；LAS 是二进制格式，须逐字节对规范写，写错打不开，v1.1 单独写 + 用 CloudCompare 实测验证后再开 |

> 如果哥的下游软件只认 LAS（或只要 LAS），回一句“就要 LAS”，v1 就改成先写 LAS 写入器、PLY 照常保留。

## 技术路线（已核对过 API，不是凭印象）

- `ARWorldTrackingConfiguration` + `sceneReconstruction = .meshWithClassification`，先 `supportsSceneReconstruction` 校验（iPhone 16 Pro 支持）
- 扫描结果是 `ARMeshAnchor`，顶点在 `geometry.vertices`（MTLBuffer，要按 stride/offset 逐个读），三角面在 `geometry.faces`，顶点是锚点局部坐标，**必须乘 `anchor.transform` 转世界坐标**再合并导出
- 实时显示：`SCNGeometrySource(buffer:vertexFormat:...)` + `SCNGeometryElement` 直接用 ARKit 的 buffer 建线框
- OBJ 导出：`ARMeshGeometry.toMDLMesh(device:transform:)` 转 ModelIO，`MDLAsset.export(to:)` 写 OBJ
- 颜色：导出时拿最后一帧 `ARFrame.capturedImage`，把每个世界坐标顶点投影回相机画面采样 RGB；投影不到的点填灰色

## 上线前要在 Mac 上做的三件事（哥配合）

1. Mac 上装 Xcode（没装要从 App Store 下，十几 GB）；Mac 现在离线，等唤醒后我去查装没装
2. 用哥自己的 Apple ID 在 Xcode 登录（这步哥自己来）；免费账号能装到自己手机，但证书 7 天过期、每周重签一次；有 99 美元/年付费开发者账号就没这事
3. iPhone 用数据线连 Mac，装上去就能用

## 验收标准（装上后这样验）

1. 扫一个小房间 30 秒，网格实时出现，不闪退
2. 导出 PLY，用 CloudCompare / MeshLab 打开，点数 > 1 万，位置和房间对得上
3. 同一份导出 OBJ 进 Blender，能看到三角面
4. 带颜色导出：点云里墙面、地板颜色分得清

## 文件清单

- `Sources/LiDARScanApp.swift` — App 入口
- `Sources/ContentView.swift` — 中文界面（开始/停止/导出/分享/颜色开关）
- `Sources/ScannerView.swift` — ARSCNView 封装 + 实时网格显示
- `Sources/MeshStore.swift` — 收集 mesh anchor、提世界坐标顶点和三角面
- `Sources/Exporters.swift` — PLY / XYZ / OBJ 写入
- `Sources/ColorSampler.swift` — 顶点投影到相机画面取颜色

## 诚实说明

- 这套代码是在云端 Linux 上写的，**没经过 Xcode 编译**，API 名字和流程已按公开资料核对过，但第一次在 Mac 上 build 一定会遇到小问题（签名、API 微调），属于正常联调，不是代码白写了
- LAS 写入器 v1 没写，原因见上表；要就单独立项写
- 精度口径：iPhone 激光雷达扫房间厘米级，扫小物件细节不如专业扫描仪；先扫个小房间验，再决定扫什么

## 下一步

哥回一句即可（三选一）：
- “就按默认做” → 我去 Mac 上建工程、编译、装机联调
- “就要 LAS” → v1 加 LAS 写入器再开干
- “不要颜色” → 颜色默认关，少一步采样
