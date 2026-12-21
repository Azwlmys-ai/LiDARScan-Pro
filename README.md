# 在 Mac 上建工程、编译、装机（给谬思思的操作清单）

> 注意：YOLO26n-seg 模型文件（`YOLO26nSeg.mlpackage`）未随本仓库提供。编译前需自行从 Ultralytics 官方渠道下载该模型并放入工程，否则会因缺模型编译报错。YOLO 相关代码遵循 AGPL-3.0，本项目整体以 AGPL-3.0 发布（见 LICENSE）。

## 前置（哥配合的三件事，见 SPEC-v1.md）

1. Mac 唤醒，查 Xcode 装没装：`xcode-select -p`，没装去 App Store 下
2. 哥在 Xcode 用自己的 Apple ID 登录（Preferences → Accounts）
3. iPhone 数据线连 Mac，手机上点“信任此电脑”

## 建工程

1. Xcode → Create New Project → iOS → App，语言 Swift、界面 SwiftUI
2. Product Name：`LiDARScan`（或哥定的名字），Organization Identifier 任意
3. 把 `Sources/` 里 9 个 .swift 文件拖进工程（勾 Copy items）：
   - v1：`LiDARScanApp.swift`、`ContentView.swift`、`ScannerView.swift`、`MeshStore.swift`、`Exporters.swift`、`ColorSampler.swift`
   - v2 新增：`TrajectoryStore.swift`（轨迹采样/存储/TUM/JSON 导出/回放）、`RoutePlanner.swift`（必经点/路线引导/规划页）、`PhotoMatchView.swift`（分屏比对/拍照取样/叠加导出）
4. Target → Info → 加权限说明：
   - `NSCameraUsageDescription`：扫描需要使用相机和激光雷达
5. Target → Signing & Capabilities：Team 选哥的 Apple ID（Personal Team），Bundle ID 唯一即可
6. Target → General → Deployment Info：iOS 17.0+；确认 `ARKit` 在 Linked Frameworks（Xcode 一般自动加）

## 编译联调

1. 先选模拟器 build 一次排语法错（ARKit 真机功能在模拟器上跑不了，只排编译）
2. 再选真机（iPhone 16 Pro）build，装机
3. 按 SPEC-v1.md 的验收标准实测：扫小房间 30 秒 → 导出 PLY → CloudCompare 打开验点数和位置 → OBJ 进 Blender
4. 免费账号证书 7 天过期：过期后重新插线 build 一次即可；有付费开发者账号则不用管

## 进展记录（2026-12-10）

- Xcode 27.2（27B52）已装好；工程文件已推到 Mac `~/Documents/LiDARScan/`（9 个 Swift 文件 + `LiDARScan.xcodeproj/project.pbxproj`，字节数逐个核对一致）。
- 首次启动 Xcode 要装组件：iOS 27.2 平台（16.64 GB）、watchOS 27.2 模拟器、开发者文档正在下载；下完才能编译。下载完重新打开工程，先编模拟器版排语法错，再真机装机。
- 2026-12-10 17:01 模拟器编译通过（Build Succeeded，目标 iPhone 18 Pro）：修了 3 处——Exporters.swift 里 MTLBuffer 不能直接给 MDLMesh，改走 MetalKit 的 MTKMeshBufferAllocator；TrajectoryStore.swift 里 SIMD4 没有 .xyz，改逐个取 x/y/z；RoutePlanner.swift 的 Coordinator 补 ARSessionDelegate 显式声明。至此 9 个文件全部编过，待核项里 ARMeshGeometry.classification、MDLMesh 签名、simd_quatf(float3x3)、raycastQuery 四项已验证通过。
- 模拟器跑起来了（Running LiDARScan on iPhone 18 Pro），主界面正常渲染：扫一扫、已扫点数/三角面/轨迹点、扫房间/扫物件、导出带颜色、记录轨迹、开始扫描、导出 PLY/XYZ/OBJ、底部两 Tab。模拟器无激光雷达，AR 画面是空白的，属预期。注意：截图里底部的“导出轨迹/回放轨迹”按钮疑似被悬浮 Tab 栏半遮，内容可能需要 ScrollView 或底部留白——真机验收时确认。
- 下一步真机：在 Xcode 里登 Apple ID、选 Personal Team；iPhone 16 Pro 数据线连 Mac、点信任；目标改成真机再跑。真机上再验收点云、轨迹、自定义轨迹、分屏照片匹配、颜色采样、轨迹回放相机摆位。
- 2026-12-10 真机第一次跑：目标已切到真机 iPhone（iOS 27.2.1）；Apple ID 已在 Xcode 里登录，Team 选了 Personal Team；自动签名一开始报缺 iOS Development 证书，重试后 Xcode 自己建好了证书，签名已通。真机 build 到 138/142 后 Xcode 弹“Developer Mode disabled”：须在 iPhone 上开开发者模式（设置 → 隐私与安全性 → 开发者模式 → 打开，手机会重启），开了再跑。注意：Xcode 27 里模拟器窗口在 Device Hub 应用里，不在旧 Simulator 应用里。
- 信任完第三轮：安装成功，但启动失败，报错“The application failed to launch.”（CoreDeviceError 10002，The request to open "com.libo.lidarscan" failed）。最可能的原因是启动那一刻手机锁屏了——Xcode 只能在手机解锁亮屏时拉起 App。用户直接点手机上的 App 图标，App 正常打开了（17:31）。
- 第四轮（手机已解锁、App 已在前台）：Cmd+R 后状态变“Running LiDARScan on iPhone”，调试器已挂上，App 在真机上跑起来了。下一步真机验收：点“开始扫描”看点云/点数、颜色、轨迹记录与导出。
- 2026-12-10 17:35 用户报两点：① 底部“导出轨迹/回放轨迹”按钮太低点不到；② 顺便换个图标。③ 随后又报“清空重扫”好像不管用。根因：① ScrollView 底部内容被 Tab 栏盖住——ContentView 扫描页 VStack 底部加了 100pt 留白；③ “清空重扫”只清了 MeshStore 的 chunks，没清 ARSession 里的 mesh anchor——扫描还开着时下一帧回调就把旧 mesh 加回来，画面上线框也没消失，看着像没反应。修法：MeshStore.reset() 递增 resetGeneration，ScannerView.updateUIView 检测到变化时删画面节点、重开 session 带 [.resetTracking, .removeExistingAnchors]；TrajectoryStore.reset() 顺带下次采样重定原点。图标：新画了深蓝底 + 青色点云房间角 + 扫描光束的 AppIcon（1024 PNG，Assets.xcassets/AppIcon.appiconset，pbxproj 已接 Resources 与 ASSETCATALOG_COMPILER_APPICON_NAME，gen_project.py 同步更新；图标没加“由谬思思生成”水印——加了会在 App 里露出来）。2026-12-10 17:41 新版 build 通过、已在真机跑起来，待用户验收三项；用户已确认线框可见。
- 2026-12-10 17:50 用户问“扫描后不是应该自动的3d成像吗”：扫的时候青色线框实时成像是对的，但停下后没有自动出可旋转的 3D 模型（当时没做）。已加 ModelViewer.swift：点“停止扫描”后自动弹出 3D 模型（实心 + 顶点颜色，可旋转缩放，实心/线框可切）；扫描页也加了“查看 3D 模型”按钮（没数据时不可点）。2026-12-10 17:56 新版 build 通过、已在真机跑起来，待用户验收自动成像。
- 2026-12-10 18:02 用户报：停扫后自动跳到 3D 页，什么都不显示、所有按钮不管用、完全死掉。实查：不是卡死，是 3D 页一打开就触发 Metal 顶点描述符断言崩溃（"None of the attributes set bufferIndex to 19, but MTLVertexDescriptor set buffer layout[19].stride(3)"），调试器拦住后 UI 冻在最后一帧，看着像死机。根因：ModelViewer 的颜色源用了 UInt8 三分量（步长 3 字节），Metal 不认。修法：颜色改 float4 RGBA（步长 16）。18:09 修复版 build 通过、已在真机跑起来（PID 1002），待用户重新扫一圈、点停止验收。
- 2026-12-10 18:17 用户报四点：① 3D 模型不像房子（点云实景对比图里形状正常）；② 3D 页线框模式打不开；③ 点云和实景的对比图要实时 1:1（摄像头对哪、点云实景对照就出现在哪）；④ 新增全景拍摄：准星提示拍照位置、按靶心拍、拼成完整立体图。修法：① ModelViewer 材质改双面 + 扫房间时相机放进屋里看远角（之前相机在屋外 6 米看盒子、墙面背面被剔除）；② 3D 页改持续渲染（isPlaying）+ 切换时打控制台日志可核；③ 扫描页加“实时显示”开关（线框/点云），点云模式每个顶点打点、1:1 贴在实景上。④ 全景用户已确认方案、准星改圆圈（圆环随对准进度填充、满了自动拍）：新文件 PanoramaCapture.swift（10 个方向：往右转一圈每 45° + 抬头/低头各一张；黄色靶心投影到屏幕、超界夹边缘；对准 4° 内停留 0.5 秒自动拍；可跳过/提前完成）+ PanoramaViewer.swift（照片按拍摄位姿排在球面 3 米处、球心拖动浏览；导出 pano_*.jpg + poses.json）。照片朝向用 .oriented(.right) 转正，待真机验证（若球面里照片是横的就改）。以上六个文件已推 Mac，Xcode 重建待用户批 Mac 控制授权（18:17、18:28 两次授权卡均超时未批）。
- 2026-12-10 18:34 用户回“再试一次”，授权通过，18:39 新版 build 通过、已在真机跑起来。中间修了三处编译错：① SCNMaterial 没有 pointSize 属性，点大小改着色器修饰器 `gl_PointSize = 4.0`；② CIImageRepresentationOption 没有 .quality 键，JPEG 改走 UIImage.jpegData(compressionQuality:)；③ simd_float3x3 没有从 float4x4 转的构造器，手动取旋转 3 列。待用户验收四项：3D 模型像不像房子、线框切换、点云模式、全景球面照片方向（若横的就改 .oriented 朝向）。
- 2026-12-10 18:45 用户反馈四点并已修好待装：① 3D 页线框仍黑屏——线框时加青色自发光（线条一定亮得出来），并显式指定 pointOfView；② 实心仍不像房子——3D 页默认改屋外看整盒（像个房子），房间模式加“屋外/屋内”视角切换（屋内宽视场 70°），打开 3D 页时打日志（点/面数、包围盒、相机位置）供下次核对；③ 全景回放棱角分明——照片改贴球面片（按透视光线方向贴到半径 3 米球面，不再是平板），材质 .constant 不压暗；④ 轨迹回放无退出按钮、不能播——加右上角“完成”退出、播放/暂停、进度条+时间、橙色小球沿轨迹走（到头循环）。ModelViewer.swift、PanoramaViewer.swift、TrajectoryStore.swift 已推 Mac；Mac 控制授权 18:45 前后超时未批，待用户回“再试一次”后重建装机。
- 2026-12-10 20:04 用户回“再试一次”，授权通过，20:05 新版 build 通过、已在真机跑起来。中间修了一处编译错：静态方法 placeCamera 在实例方法里须写 Self.placeCamera。待用户验收四项：3D 线框亮不亮、屋外视角像不像房子（可切屋内对比）、全景回放圆不圆、轨迹回放能不能播、有没有“完成”退出。
- 另：工程文件偶发“locked because the file does not exist”横条（文件本身在盘上，12,886 字节，Xcode 17:15 还往里写过 Team），点了 Unlock 后横条又出现过一次，不影响编译；若反复出现，关掉工程重开一次让 Xcode 重新读盘。
- 工程是云端手写的 project.pbxproj（objectVersion 56、iOS 17.0+、Bundle ID com.libo.lidarscan、相机权限已写进 build settings），不是 Xcode 模板生成的；若 Xcode 打不开工程，改走 GUI 新建工程再拖文件。

## 已知待核项（第一次 build 时逐项确认）

- `ARMeshGeometry.classification` 在当前 SDK 的可用性（若无此属性，MeshStore 里分类过滤改走“无分类全留”）
- `MDLMesh(vertexBuffer:vertexCount:descriptor:submeshes:)` 初始化签名
- 颜色采样在真机上的效果（投影不到的点填灰色是否过多）
- v2 新增（代码里标了“待 Mac 上核实”）：
  - `simd_quatf(float3x3)` 初始化签名（TrajectoryStore.swift）
  - `ARSCNView.raycastQuery(from:allowing:alignment:)` 签名（RoutePlanner.swift）
  - SceneKit 点渲染：`gl_PointSize` 着色器是否生效、`.point` 图元的 `SCNGeometryElement` 是否接受 `data: nil`（PhotoMatchView.swift）
  - 照片方向：`capturedImage` 的像素方向与 `intrinsics` 是否一致（ColorSampler.swift，以竖屏拍摄为准）
  - 轨迹回放 / 点云渲染的相机摆位在真机上的效果（包围盒算出来后是否看全）

## v2 联调补充（SPEC-v2.md 的验收 5–7）

- 扫 30 秒（0.5s 采样约 60 个点），导出的 TUM 用 evo / CloudCompare 打开验点数
- 设 3 个必经点，引导箭头方向和距离与实际一致，到点自动切换
- 分屏拍一张照片确认同一物体后叠加，PLY 里对应区域带上照片颜色；导出包里有 PLY + JPG + JSON 三个文件
- 注意：`ScannerView.swift` 在 v2 改了一处（SPEC-v2 文件清单之外）：Coordinator 加了每帧回调转发（轨迹记录 + 路线引导 + `MeshStore.lastFrame` 赋值），因为 ARSession 只有一个 delegate；同时修了 v1 的 latent bug——`lastFrame` 从未被赋值，颜色导出恒为灰色。
