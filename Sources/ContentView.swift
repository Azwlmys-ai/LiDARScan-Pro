import SwiftUI
import ARKit
import Combine
import UIKit
import simd

/// v2 中文主界面：底部两 Tab（扫描 / 我的扫描），设置放右上角齿轮
/// v1 功能原样保留：扫房间 / 扫物件、实时线框、PLY / XYZ / OBJ 导出、颜色开关
struct ContentView: View {
    @StateObject private var meshStore = MeshStore()
    @StateObject private var trajectoryStore = TrajectoryStore()
    @StateObject private var routePlanner = RoutePlanner()
    /// YOLO 试识别引擎（默认关，开关持久化；模型首次真扫描才懒加载）
    @StateObject private var recognizer = YOLORecognizer()
    @State private var objectRecognition = AppPreferences.objectRecognition
    @ObservedObject private var arDiagnostics = SharedARSession.shared.diagnostics
    @State private var isScanning = false
    /// 实时显示：false 线框 / true 点云（1:1 贴在实景上）
    // 设置持久化：初值从 AppPreferences 恢复（无键回旧默认），改动在
    // 下面的 onChange 里即时落盘；scanMode 恢复时 MeshStore.init 也读同一
    // 偏好同步 scanModeStorage，不是只改 Picker。
    @State private var pointCloud = AppPreferences.pointCloud
    @State private var exportColor = AppPreferences.exportColor
    @State private var scanMode: ScanMode = AppPreferences.scanMode
    @State private var floorProgress = AppPreferences.floorProgress
    @State private var miniMap = AppPreferences.miniMap
    @State private var blueGrid = AppPreferences.blueGrid
    /// 演示分屏（宣传片）：默认关；标记只存会话内坐标，不入档不识别
    @State private var demoSplit = AppPreferences.demoSplit
    @State private var confidenceColoring = AppPreferences.confidenceColoring
    /// Depth Pro 2 补洞开关（默认关，入口只在设置页，主页不加格子）
    @State private var depthFill = AppPreferences.depthFill
    @State private var demoMarkers: [SIMD3<Float>] = []
    @State private var miniMapCollapsed = false
    @State private var shareURLs: [URL] = []
    @State private var showShare = false
    @State private var statusText = "点「开始扫描」，慢慢走一圈"
    @State private var showSettings = false
    @State private var showRoutePlanner = false
    @State private var showPhotoMatch = false
    @State private var showReplay = false
    @State private var showModelViewer = false
    @State private var showPanorama = false
    @State private var showAROverlay = false
    @State private var showPhotoModeling = false
    @State private var showGaussian = false
    @State private var showSharp = false
    @State private var history: [ScanRecord] = []
    /// 正在后台导出（B5）：导出期间相关按钮禁用，状态文字显示导出中
    @State private var isExporting = false
    /// 导出格式选择（点唯一的“导出”按钮后弹出）
    @State private var showExportOptions = false
    /// 当前 Tab（0 扫描 / 1 我的扫描）。打开已保存扫描时要先切回扫描页，
    /// 让 ScannerView 真正出现在画面里、消费掉清空请求，见 prepareAndPresent。
    @State private var selectedTab = 0
    /// 磁盘上的已保存扫描（退出重开还在；进「我的扫描」时后台重读）
    @State private var savedScans: [SavedScanSummary] = []
    /// 「我的扫描」页自己的状态一行（读取/打开/导出/删除的结果都报在这里）
    @State private var savedStatusText = ""
    /// 正在保存扫描（抓定位地图 + 后台写档）：期间锁住会改当前数据的按钮
    @State private var isSavingScan = false
    /// 正在打开已保存扫描（后台读档 + 清空当前 + 等扫描画面确认重置）
    @State private var isOpeningSavedScan = false
    /// 正在对已保存扫描做文件操作（导出 PLY / 删除），防重复点击
    @State private var isSavedFileBusy = false
    /// 已保存列表刷新代数：只有最后一次发起的后台 list 结果能落到界面，
    /// 免得慢的旧结果盖掉保存/删除后的新列表
    @State private var savedListRefreshToken = 0
    /// 需要用户拍板的确认弹窗（建图没好仍要保存 / 打开会清空当前 / 删除存档）。
    /// 三个弹窗共用一个状态、只挂一个 .alert，免得多个 .alert 互相顶掉。
    @State private var pendingConfirmation: PendingConfirmation?
    /// 已读好、正在全屏 AR 对照的存档
    @State private var presentedSavedScan: PresentedSavedScan?
    /// 正在后台读取已保存扫描的融合模型（只读档，不碰当前扫描/AR 会话）
    @State private var isLoadingFusionModel = false
    /// 已读好、正在 sheet 里看的融合模型存档
    @State private var presentedFusionScan: PresentedSavedScan?
    /// 系统教练「重新开始」的确认弹窗（token 桥接见 body 的 onChange）
    @State private var showCoachingResetConfirmation = false
    /// 自动保存调度（2026-12-14）：后台串行写双槽，状态行显示最近一轮
    @StateObject private var autoSaver = ScanAutoSaver()
    @Environment(\.scenePhase) private var scenePhase
    /// 启动自动档检测跑完没有。没跑完前扫描相关按钮全锁：AR 会话启动时
    /// 本来就不自动跑（isScanning 初始为假），再锁住入口，恢复拍板前
    /// 不可能有新扫描数据混进来或把自动档盖掉。
    @State private var autoSaveCheckFinished = false
    @State private var autoSaveCheckStarted = false
    /// 发现可恢复自动档、等用户恢复/丢弃（或正在恢复）：期间同样全锁
    @State private var recoveryPending = false
    /// 自动保存探针定时器：每 2 秒问一次调度器（到点且变了才真写，
    /// 见 ScanAutoSaver.tick）。@State 只建一次，同轨迹回放的口径。
    @State private var autoSaveTimer =
        Timer.publish(every: 2, on: .main, in: .common).autoconnect()

    /// 当前扫描数据被锁：保存或打开存档进行中，开始/清空/保存等一律不能点，
    /// 免得快照被新扫描污染、或重置时序被中途的清空打乱
    private var isScanDataLocked: Bool {
        isSavingScan || isOpeningSavedScan || !autoSaveCheckFinished || recoveryPending
    }
    /// 已保存扫描的按钮能不能点（任一存档操作进行中、或正在保存当前扫描时都锁）
    private var isSavedActionLocked: Bool {
        isSavingScan || isOpeningSavedScan || isSavedFileBusy || isLoadingFusionModel
            || !autoSaveCheckFinished || recoveryPending
    }
    /// 扫描页是否真在前台：切到「我的扫描」、或设置/照片比对/3D 等任何
    /// sheet/cover 盖住都算不可见。YOLO 识别只在真可见时推理——只看
    /// 共享会话在不在扫描不够，照片比对 sheet 底下会话照样在扫。
    private var scanPageVisible: Bool {
        selectedTab == 0 && !showSettings && !showRoutePlanner && !showPhotoMatch
            && !showReplay && !showModelViewer && !showPanorama && !showAROverlay
            && !showPhotoModeling && !showGaussian && !showSharp
            && !showShare && presentedSavedScan == nil && presentedFusionScan == nil
    }
    /// HUD 闸门（第一批）：扫描页自己在扫且真可见才开。唯一 delegate 在
    /// 扫描页，照片比对扫描时帧照样转发进 MeshStore——不加闸门比对页
    /// 底下会乱震乱闪。消失/停止/进子页都让它落下，同步见 body。
    private var scanHUDEnabled: Bool { isScanning && scanPageVisible }
    /// 蓝格与 YOLO 二选一：YOLO 开着蓝格有效值压成关（偏好本身不动，
    /// 关 YOLO 自动回来），免得两层叠加花屏抢算力
    private func syncGuidanceOptions() {
        meshStore.setGuidanceOptions(floorProgress: floorProgress, miniMap: miniMap,
                                     blueGrid: blueGrid && !objectRecognition,
                                     demoSplit: demoSplit)
    }

    // body 拆两段（2026-12-23）：修饰符链太长，编译器类型检查超时，
    // 拆成 mainTabs + withLifecycleModifiers 两段分别推断
    var body: some View {
        withLifecycleModifiers(withChangeHandlers(mainTabs))
    }

    private var mainTabs: some View {
        NavigationStack {
            TabView(selection: $selectedTab) {
                scanTab
                    .tabItem { Label("扫描", systemImage: "viewfinder") }
                    .tag(0)
                historyTab
                    .tabItem { Label("我的扫描", systemImage: "square.stack") }
                    .tag(1)
            }
            .navigationTitle("扫一扫")
            // 扫描中真全屏：藏导航栏/Tab 栏（齿轮随导航栏一起藏），顺带
            // 消掉扫描中切 Tab 的会话并发。导航栏挂在 TabView 外层，隐藏
            // 修饰符挂 TabView 本身最稳；Tab 栏在 scanTab 里再挂一份，真机验。
            .toolbar(isScanning && selectedTab == 0 ? .hidden : .visible,
                     for: .navigationBar, .tabBar)
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button {
                        showSettings = true
                    } label: {
                        Label("设置", systemImage: "gearshape")
                    }
                }
            }
            .sheet(isPresented: $showSettings) {
                SettingsView(trajectoryStore: trajectoryStore, meshStore: meshStore,
                             arDiagnostics: arDiagnostics,
                             pointCloud: $pointCloud, exportColor: $exportColor,
                             objectRecognition: $objectRecognition,
                             floorProgress: $floorProgress, miniMap: $miniMap,
                             blueGrid: $blueGrid, demoSplit: $demoSplit,
                             trajectoryRecording: trajectoryRecordingBinding,
                             datasetRecording: datasetRecordingBinding,
                             isScanDataLocked: isScanDataLocked,
                             confidenceBinding: $confidenceColoring,
                             depthFillBinding: $depthFill,
                             isScanning: isScanning)
            }
            // B6：从规划页回来时，如果点了“开始引导”（isActive 为真），自动开始扫描
            .sheet(isPresented: $showRoutePlanner, onDismiss: {
                if routePlanner.isActive { isScanning = true }
            }) { RoutePlanningView(routePlanner: routePlanner) }
            // 照片比对本页实时扫描会长新点：关页补一轮自动保存
            // （页内靠定时探针，没变化时调度器自己跳过）
            .sheet(isPresented: $showPhotoMatch,
                   onDismiss: { autoSaver.requestSave() }) { PhotoMatchView(meshStore: meshStore) }
            // 自动地图要稠密点云（恢复的只读点云也在 meshStore 里）：
            // 回放页进页后台取一次快照建图，不观察、不改数据
            .sheet(isPresented: $showReplay) { TrajectoryReplayView(store: trajectoryStore, meshStore: meshStore) }
            .sheet(isPresented: $showModelViewer) { ModelViewerView(meshStore: meshStore, trajectoryStore: trajectoryStore, withColor: exportColor, confidenceColoring: confidenceColoring) }
            .sheet(isPresented: $showPanorama) { PanoramaCaptureView() }
            // 照片建模自带标题和关闭；独立采集会话，入口先停激光雷达
            // 扫描（同全景），关页不自动恢复扫描，用户自己再点开始
            .sheet(isPresented: $showPhotoModeling) { PhotoModelingView() }
            // 高斯原型内部是 maxHeight .infinity 的 Metal 画面：只放
            // sheet 的有界高度里，绝不塞无界 ScrollView；标题关闭这里补，
            // 进页不自动生成（页内点「生成高斯原型」才算）
            .sheet(isPresented: $showGaussian) {
                NavigationStack {
                    GaussianSplatPrototypeView(meshStore: meshStore)
                        .navigationTitle("高斯原型")
                        .navigationBarTitleDisplayMode(.inline)
                        .toolbar {
                            ToolbarItem(placement: .confirmationAction) {
                                Button("关闭") { showGaussian = false }
                            }
                        }
                }
            }
            .sheet(isPresented: $showSharp) {
                NavigationStack {
                    SharpEnhanceView()
                        .navigationTitle("SHARP增强")
                        .navigationBarTitleDisplayMode(.inline)
                        .toolbar {
                            ToolbarItem(placement: .confirmationAction) {
                                Button("关闭") { showSharp = false }
                            }
                        }
                }
            }
            // AR 对照里可能改了标注：关页补一轮（没变化自动跳过）
            .fullScreenCover(isPresented: $showAROverlay,
                             onDismiss: { autoSaver.requestSave() }) { AROverlayView(meshStore: meshStore) }
            // 已保存扫描的 AR 对照：读档成功、当前数据清完且重置被扫描画面
            // 确认消费之后才呈现（见 prepareAndPresent）；关掉后回「我的扫描」，
            // 列表状态原样还在，App 可继续用
            .fullScreenCover(item: $presentedSavedScan, onDismiss: {
                // 存档 AR 只是临时挂起轨迹采集；关掉就恢复用户偏好，
                // 下次真扫描从新原点接着记，不把开关永久关掉
                trajectoryStore.resumeAfterSavedScan()
                selectedTab = 1
                refreshSavedScans()
            }) { presented in
                SavedScanARView(loaded: presented.loaded)
            }
            // 已保存扫描的融合模型：纯只读看档，不清空当前扫描、不碰 AR 会话
            .sheet(item: $presentedFusionScan) { presented in
                SavedFusionModelView(scan: presented.loaded)
            }
            .sheet(isPresented: $showShare) { ShareSheetMulti(items: shareURLs) }
            .alert(Text(pendingConfirmation?.title ?? ""),
                   isPresented: Binding(get: { pendingConfirmation != nil },
                                        set: { if !$0 { pendingConfirmation = nil } }),
                   presenting: pendingConfirmation) { confirmation in
                confirmationButtons(for: confirmation)
            } message: { confirmation in
                Text(confirmation.message)
            }
            // 教练「重新开始」确认：Coordinator 只发 token（绝不走系统默认
            // 重置），确认才走现有清空路，取消什么都不动
            .confirmationDialog("重新开始会清空当前扫描",
                                isPresented: $showCoachingResetConfirmation,
                                titleVisibility: .visible) {
                Button("清空并重新开始", role: .destructive) { clearCurrentScan() }
                Button("取消", role: .cancel) {}
            } message: {
                Text("系统引导请求重新开始。确认会清空当前点云、轨迹和路线，清空后找不回来；取消则当前扫描原样保留。")
            }
        }
    }

    private func withChangeHandlers<V: View>(_ content: V) -> some View {
        content
            .onChange(of: arDiagnostics.resetRequestToken) { _, token in
                if token > 0 { showCoachingResetConfirmation = true }
            }
            .onChange(of: scanHUDEnabled) { _, enabled in
                meshStore.setHUDEnabled(enabled)
            }
            .onDisappear { meshStore.setHUDEnabled(false) }
            .onChange(of: scanMode) { _, _ in
                meshStore.scanMode = scanMode
                AppPreferences.scanMode = scanMode
            }
            .onChange(of: pointCloud) { _, value in AppPreferences.pointCloud = value }
            .onChange(of: exportColor) { _, value in AppPreferences.exportColor = value }
            .onChange(of: objectRecognition) { _, value in
                AppPreferences.objectRecognition = value
                recognizer.setEnabled(value)
                syncGuidanceOptions()
            }
            .onChange(of: floorProgress) { _, value in
                AppPreferences.floorProgress = value; syncGuidanceOptions()
            }
            .onChange(of: miniMap) { _, value in
                AppPreferences.miniMap = value; syncGuidanceOptions()
            }
            .onChange(of: blueGrid) { _, value in
                AppPreferences.blueGrid = value; syncGuidanceOptions()
            }
            .onChange(of: demoSplit) { _, value in
                AppPreferences.demoSplit = value; syncGuidanceOptions()
            }
            .onChange(of: confidenceColoring) { _, value in
                AppPreferences.confidenceColoring = value
            }
            .onChange(of: depthFill) { _, value in
                AppPreferences.depthFill = value
                // 关开关即清估算层：关了还留着紫点在 3D 里只会误导
                if !value { meshStore.clearDepthFill() }
            }
            .onChange(of: scanPageVisible) { _, visible in
                recognizer.setPageVisible(visible)
            }
    }

    private func withLifecycleModifiers<V: View>(_ content: V) -> some View {
        content
            .onAppear {
                recognizer.setEnabled(objectRecognition)
                recognizer.setPageVisible(scanPageVisible)
                meshStore.setHUDEnabled(scanHUDEnabled)
                syncGuidanceOptions()
                autoSaver.configure(meshStore: meshStore, trajectoryStore: trajectoryStore)
                checkAutoSaveOnce()
            }
            // 自动保存探针：调度器内部判到点/变化/闸门，这里只管叫醒它。
            // 恢复没拍板前不叫（数据为空本来也写不了，双保险）
            .onReceive(autoSaveTimer) { _ in
                if autoSaveCheckFinished && !recoveryPending { autoSaver.tick() }
            }
            // 失活/切后台尽快再存一轮（2026-12-14 那次就是后台被杀）：
            // 要一份后台任务时间把这轮写完，写完立刻还给系统。失活先来、
            // 后台紧跟时，调度器会把第二轮合并成「写完再看一眼」。
            .onChange(of: scenePhase) { _, phase in
                if phase != .active && autoSaveCheckFinished && !recoveryPending {
                    saveAutoSaveBeforeBackground()
                }
            }
            // B6：走完最后一个点时，扫描页状态文字显示“路线走完了”
            .onChange(of: routePlanner.finished) { _, done in
                if done { statusText = "路线走完了" }
            }
    }

    // MARK: - 扫描页

    private var scanTab: some View {
        // 全屏双态（第一批，生命周期不动）：ScannerView 永远是恒定第一层
        // 全屏，绝不建第二个 ARSCNView、不 if/else 各放一份（2026-12-11
        // 真机多 ARSCNView 崩过），只改上层。闲置不开相机（黑底明说点
        // 开始扫描）；2026-12-12 用户定的「全部功能按钮在主页」靠未扫描
        // 底部面板兼容，一个不藏。只有 AR 层和 YOLO 层忽略安全区——
        // YOLO 叠加与预览同尺寸，变换按选帧时视口算，尺寸对不上整帧
        // 不画，全屏后同尺寸应继续贴合（真机验边缘）；上层 UI 不忽略，
        // 胶囊自然在灵动岛下。
        ZStack {
            ZStack {
                ScannerView(meshStore: meshStore, isScanning: $isScanning, pointCloud: pointCloud,
                            trajectoryStore: trajectoryStore, routePlanner: routePlanner,
                            recognizer: recognizer, pageVisible: scanPageVisible,
                            onScanUnavailable: {
                                isScanning = false
                                statusText = "这台设备没有激光雷达，不能扫描；路线规划和全景仍可用"
                            })
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                if let overlay = recognizer.overlay {
                    YOLOOverlayView(frame: overlay)
                }
                if scanHUDEnabled, !arDiagnostics.coachingActive,
                   let blue = meshStore.blueGridFrame {
                    ScanBlueGridView(frame: blue)
                }
            }
            .ignoresSafeArea()

            if isScanning {
                scanningHUD
            } else {
                idleScanOverlay
            }

            // 保存全屏提示（2026-12-15）：抓定位地图会短暂开启相机、
            // 画面可能变黑，状态行在滚动面板底部看不见；说明必须盖在
            // 最上层且赶在恢复会话之前画出来（见 performSaveScan）
            if isSavingScan {
                VStack(spacing: 14) {
                    ProgressView()
                        .controlSize(.large)
                        .tint(.white)
                    Text(statusText)
                        .font(.headline)
                        .multilineTextAlignment(.center)
                        .foregroundColor(.white)
                }
                .padding(24)
                .frame(maxWidth: 340)
                .background(Color.black.opacity(0.82), in: RoundedRectangle(cornerRadius: 18))
                .padding(.horizontal, 24)
            }
        }
        .toolbar(isScanning ? .hidden : .visible, for: .tabBar)
        // 太快轻震：状态机（持续/武装/间隔）和 HUD 闸门都在 MeshStore，
        // 这里只认 token；sensoryFeedback 尊重系统触感设置
        .sensoryFeedback(.impact(weight: .light), trigger: meshStore.tooFastHapticToken)
    }

    /// 停止扫描（扫描中大按钮与面板按钮共用，行为与旧版一字不变）
    private func stopScanning() {
        isScanning = false
        statusText = "已停止，可导出"
        // 停止后自动存一轮：稍等一下让 ScannerView 把采集标志落下、
        // 在途那帧合并完（调度器自己还会等深度队列），存的是停扫全量
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) {
            self.autoSaver.requestSave()
        }
        if meshStore.pointCount > 0 || meshStore.densePointCount > 0 { showModelViewer = true }
    }

    /// 现有清空路（清空重扫按钮与教练「重新开始」确认共用）：清 store/
    /// 轨迹/路线，ScannerView 下一轮 update 消费 resetGeneration 重置会话
    private func clearCurrentScan() {
        recognizer.pause(clearRecent: true)
        demoMarkers.removeAll()
        meshStore.reset()
        trajectoryStore.reset()
        routePlanner.clear()
        // 主动清空连自动档一起清（恢复只读态清空也走这里，自动档
        // 从此不再提示）；清理排在自动保存串行队列里，在途写不复活
        autoSaver.clearAutoSave()
        statusText = "已清空，数据集和自动档一并清空"
    }

    // MARK: - 自动保存 / 崩溃恢复（2026-12-14）

    /// 启动只查一次自动档（后台全量验校验和）。查完前 isScanDataLocked
    /// 锁住扫描入口、AR 会话本来也不自动跑，恢复拍板前不会有新数据
    /// 混进来。两槽都坏就如实报，不悄悄当没这回事（坏档先留着，
    /// 下一轮自动保存会轮换盖掉）。
    private func checkAutoSaveOnce() {
        guard !autoSaveCheckStarted else { return }
        autoSaveCheckStarted = true
        DispatchQueue.global(qos: .userInitiated).async {
            let inspection = AutoSaveStore.inspect()
            DispatchQueue.main.async {
                self.autoSaveCheckFinished = true
                if let candidate = inspection.candidate {
                    self.recoveryPending = true
                    self.pendingConfirmation = .recoverAutoSave(candidate)
                } else if inspection.hasCorruptData {
                    self.statusText = "发现损坏的自动档（两份都验不过），恢复不了；开始新扫描后自动保存会盖掉它"
                    self.autoSaver.showStatus("自动保存：上次的自动档已损坏，恢复不了",
                                              failed: true)
                }
            }
        }
    }

    /// 用户点恢复：后台全量读（新槽坏了自动退旧槽），成功才注入
    /// 现有 store。恢复后自动档仍留在磁盘上——再被杀一次还能再恢复，
    /// 直到用户主动清空。只读范围在状态里一次说清，不许诺做不到的。
    private func recoverAutoSave() {
        statusText = "正在恢复自动档…"
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let loaded = try AutoSaveStore.loadBest()
                DispatchQueue.main.async {
                    self.meshStore.restoreRecoveredDense(
                        points: loaded.points, mode: loaded.candidate.mode,
                        voxel: loaded.voxel, focus: loaded.focus,
                        annotations: loaded.annotations)
                    self.trajectoryStore.restoreRecoveredSamples(loaded.trajectory)
                    self.scanMode = loaded.candidate.mode
                    self.recoveryPending = false
                    self.autoSaver.showStatus(
                        "已恢复自动档 \(ScanAutoSaver.timeText(loaded.candidate.savedAt)) · \(loaded.points.count) 点；自动档还留在手机里，清空重扫才会删")
                    var text = "恢复完成（只读）：可看 3D 稠密点云、导出 PLY/XYZ/E57/LAS/PCD/PTS 和轨迹、回放轨迹。没有定位地图和粗网格，不能接着扫、不能 AR 原位/照片比对、不能导 OBJ/USDZ 和融合、不能转「我的扫描」；导出完点「清空重扫」再扫新的"
                    if let warning = loaded.trajectoryWarning { text += "。\(warning)" }
                    self.statusText = text
                }
            } catch {
                DispatchQueue.main.async {
                    self.recoveryPending = false
                    self.statusText = "恢复自动档失败：\(error.localizedDescription)"
                    self.autoSaver.showStatus("自动保存：自动档恢复失败", failed: true)
                }
            }
        }
    }

    /// 用户点丢弃：清自动档，照常开始新扫描
    private func discardAutoSave() {
        recoveryPending = false
        autoSaver.clearAutoSave(status: "自动保存：上次的自动档已丢弃")
        statusText = "自动档已丢弃，点「开始扫描」慢慢走一圈"
    }

    /// 失活/切后台：要一份后台任务时间写完这一轮自动保存。
    /// 没数据/没变化时调度器立刻回调，后台任务随即还回去。
    private func saveAutoSaveBeforeBackground() {
        var taskID = UIBackgroundTaskIdentifier.invalid
        taskID = UIApplication.shared.beginBackgroundTask(withName: "扫描自动保存") {
            if taskID != .invalid {
                UIApplication.shared.endBackgroundTask(taskID)
                taskID = .invalid
            }
        }
        autoSaver.requestSave {
            if taskID != .invalid {
                UIApplication.shared.endBackgroundTask(taskID)
                taskID = .invalid
            }
        }
    }

    // MARK: - 扫描中 HUD（胶囊一次一句 + 准星 + 大停止）

    /// 胶囊仲裁结果：一次一句
    private struct ScanCapsule {
        let text: String
        var isAlert = false
        var isRoute = false
        var isNormal = false
    }

    /// 仲裁：会话失败/中断 > 教练激活时不出 > 跟踪/太快/太近/太远/
    /// 深度少（非 normal 反馈）> 路线引导 > 扫描正常（半透明常驻）
    private var scanCapsule: ScanCapsule? {
        if let alert = arDiagnostics.alertText, !alert.isEmpty {
            return ScanCapsule(text: alert, isAlert: true)
        }
        if arDiagnostics.coachingActive { return nil }
        if meshStore.scanFeedbackKind != .normal, !meshStore.scanFeedback.isEmpty {
            return ScanCapsule(text: meshStore.scanFeedback)
        }
        if routePlanner.isActive, let guidance = routePlanner.guidance {
            return ScanCapsule(
                text: "下一必经点：第 \(guidance.targetIndex + 1) 个 · \(guidance.angleDegrees >= 0 ? "往右" : "往左") \(Int(abs(guidance.angleDegrees)))° · \(String(format: "%.1f", guidance.distance)) 米",
                isRoute: true)
        }
        return ScanCapsule(text: meshStore.scanFeedback.isEmpty ? "扫描正常" : meshStore.scanFeedback,
                           isNormal: true)
    }

    private func capsuleView(_ capsule: ScanCapsule) -> some View {
        HStack(spacing: 10) {
            Text(capsule.text)
                .font(.subheadline.weight(.medium))
                .multilineTextAlignment(.center)
                .lineLimit(2)
            // 路线引导时保留「跳过」（旧主页能力，扫描中不丢）
            if capsule.isRoute {
                Button("跳过") { routePlanner.skipCurrent() }
                    .font(.subheadline.weight(.semibold))
                    .fixedSize()
            }
        }
        .foregroundColor(.white)
        .padding(.horizontal, 16)
        .padding(.vertical, 9)
        .background(capsule.isAlert ? Color.red.opacity(0.88)
                        : Color.black.opacity(capsule.isNormal ? 0.38 : 0.72),
                    in: Capsule())
    }

    /// 扫描中只有顶部胶囊、中心准星、底部大停止 + 稠密点数小字；
    /// 模式 Picker 藏（首帧已锁定，中途改本来就不生效）、诊断行藏
    /// （设置页有完整诊断，错误走 alertText）。教练激活时藏胶囊/准星/
    /// 计数，停止按钮保留。YOLO「加入标注」待定项 3 无明确建议：
    /// 只在真有带深度识别时出右下小按钮（能力保留、无识别不遮挡）。
    private var scanningHUD: some View {
        ZStack {
            if !arDiagnostics.coachingActive {
                // 准星在相机画面中心：普通模式真屏幕中心，演示分屏左半
                // 中心（相机画面被右半盖住一半，准星跟着挪到可见区中心）
                GeometryReader { geometry in
                    ScanCrosshairView(distance: meshStore.centerDistance,
                                      maxRange: meshStore.scanMode == .object ? 3.0 : 5.0,
                                      pulseToken: meshStore.dataPulseToken)
                        .offset(x: demoSplit ? -geometry.size.width / 4 : 0)
                }
                .ignoresSafeArea()
            }
            // 演示分屏右半：黑底点云同步揭示（2Hz 引导快照，真点降采样
            // 上限见 ScanGuidanceConfig.demoDrawCap）。教练激活时不画，
            // 免得盖住系统引导；底部留给停止/标记行和四张数据卡。
            if demoSplit, !arDiagnostics.coachingActive {
                GeometryReader { geometry in
                    HStack(spacing: 0) {
                        Spacer()
                        DemoSplitPanel(state: meshStore.guidanceState,
                                       pose: meshStore.demoPose,
                                       markers: demoMarkers).equatable()
                            .frame(width: geometry.size.width / 2,
                                   height: max(120, geometry.size.height - 168))
                    }
                }
                .ignoresSafeArea(edges: .top)
                .allowsHitTesting(false)
            }
            if miniMap, !demoSplit, !arDiagnostics.coachingActive,
               let guidance = meshStore.guidanceState {
                VStack {
                    Spacer()
                    HStack {
                        Spacer()
                        if miniMapCollapsed {
                            Button("地图") { miniMapCollapsed = false }
                                .font(.caption.weight(.semibold))
                                .padding(.horizontal, 10).padding(.vertical, 6)
                                .background(Color.black.opacity(0.62), in: Capsule())
                                .foregroundColor(.white)
                        } else {
                            ScanMiniMapView(state: guidance)
                                .onTapGesture { miniMapCollapsed = true }
                        }
                    }
                }
                .padding(.trailing, 12)
                .padding(.bottom, 176)
            }
            VStack(alignment: demoSplit ? .leading : .center, spacing: 10) {
                if let capsule = scanCapsule {
                    capsuleView(capsule)
                        .frame(maxWidth: demoSplit ? 196 : .infinity,
                               alignment: demoSplit ? .leading : .center)
                }
                if floorProgress, !demoSplit, !arDiagnostics.coachingActive,
                   let guidance = meshStore.guidanceState {
                    ScanFloorProgressView(state: guidance)
                }
                Spacer()
                if objectRecognition, !demoSplit, !arDiagnostics.coachingActive,
                   !recognizer.recentDepthItems.isEmpty {
                    HStack {
                        Spacer()
                        Button("加入标注（\(recognizer.recentDepthItems.count)）") {
                            addRecognitionsToAnnotations()
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                        .disabled(isScanDataLocked)
                    }
                }
                if pointCloud, !demoSplit, !arDiagnostics.coachingActive {
                    // 距离色带图例：与点云 shader 共用 ScanDistancePalette
                    let colorRange = ScanDistancePalette.range(for: meshStore.scanMode)
                    HStack(spacing: 6) {
                        Text("近 \(String(format: "%.1f", colorRange.near))米")
                        LinearGradient(colors: ScanDistancePalette.legendColors,
                                       startPoint: .leading, endPoint: .trailing)
                            .frame(width: 110, height: 8)
                            .clipShape(Capsule())
                        Text("\(String(format: "%.0f", colorRange.far))米 远")
                    }
                    .font(.caption2.weight(.medium))
                    .foregroundColor(.white)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 4)
                    .background(Color.black.opacity(0.55), in: Capsule())
                }
                if !demoSplit, !arDiagnostics.coachingActive {
                    Text("稠密点 \(meshStore.densePointCount)")
                        .font(.caption)
                        .foregroundColor(.white)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(Color.black.opacity(0.45), in: Capsule())
                    // 自动保存一行：扫着就能确认最近一轮落盘没有；
                    // 失败红底明说，不让用户以为有兜底其实没有
                    Text(autoSaver.statusText)
                        .font(.caption2)
                        .foregroundColor(.white)
                        .lineLimit(2)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(autoSaver.lastSaveFailed
                                        ? Color.red.opacity(0.88)
                                        : Color.black.opacity(0.45), in: Capsule())
                }
                HStack(spacing: 10) {
                    Button {
                        stopScanning()
                    } label: {
                        Text("停止扫描")
                            .font(.headline)
                            .frame(maxWidth: .infinity, minHeight: demoSplit ? 48 : 56)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.red)
                    .disabled(isScanDataLocked)
                    if demoSplit {
                        // 手动标记：钉当前相机位置（会话内序号，不保存、
                        // 不识别）；没拿到位姿时禁用，不编位置
                        Button {
                            if let camera = meshStore.guidanceState?.camera,
                               demoMarkers.count < 99 {
                                demoMarkers.append(camera)
                            }
                        } label: {
                            Text("标记 \(demoMarkers.count)")
                                .font(.headline)
                                .frame(minWidth: 92, minHeight: 48)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.orange)
                        .disabled(meshStore.guidanceState == nil || isScanDataLocked)
                    }
                }
                if demoSplit, !arDiagnostics.coachingActive {
                    DemoDataCards(state: meshStore.guidanceState,
                                  densePointCount: meshStore.densePointCount,
                                  feedbackKind: meshStore.scanFeedbackKind,
                                  feedback: meshStore.scanFeedback)
                }
            }
            .padding(.horizontal, demoSplit ? 10 : 16)
            .padding(.vertical, 10)
        }
    }

    /// 未扫描：全屏黑底 + 底部毛玻璃面板，原有全部功能（模式/开始/
    /// 保存导出清空/6 入口/计数/status/诊断/数据集/YOLO）一个不藏；
    /// 面板可滚动，小屏/大字体不溢出。
    private var idleScanOverlay: some View {
        GeometryReader { geometry in
            VStack(spacing: 6) {
                Text("未在扫描，点「开始扫描」开启相机")
                    .font(.subheadline)
                    .foregroundColor(.white.opacity(0.85))
                    .padding(.horizontal, 14)
                    .padding(.vertical, 7)
                    .background(Color.black.opacity(0.45), in: Capsule())
                    .padding(.top, 8)
                Spacer(minLength: 0)
                ScrollView {
                    VStack(spacing: 6) {
                    if !meshStore.scanFeedback.isEmpty {
                        Text(meshStore.scanFeedback)
                            .font(isScanning ? .headline : .subheadline)
                            .foregroundColor(isScanning ? .primary : .secondary)
                            .multilineTextAlignment(.center)
                            .lineLimit(2)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 5)
                            .frame(maxWidth: .infinity)
                            .background(isScanning ? Color.accentColor.opacity(0.15) : Color.clear)
                            .cornerRadius(8)
                    }

                    // 必要状态压成两行：计数一行 + 跟踪/会话诊断一行（含失败提示，
                    // 不藏错误）；网格块/门控/融合等细诊断在设置页「诊断」里
                    Text("稠密点 \(meshStore.densePointCount) · 面 \(meshStore.faceCount) · 轨迹 \(trajectoryStore.sampleCount) · 融合 \(meshStore.fusionFrameCount) 帧")
                        .font(.subheadline)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                    Text(arDiagnostics.text)
                        .font(.caption2)
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                        .minimumScaleFactor(0.75)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    // 自动保存状态常驻一行（最近一轮时间/点数，失败红字）
                    Text(autoSaver.statusText)
                        .font(.caption)
                        .foregroundColor(autoSaver.lastSaveFailed ? .red : .secondary)
                        .lineLimit(1)
                        .minimumScaleFactor(0.75)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    if meshStore.isRecoveredReadOnly {
                        Text("恢复的自动档（只读）：可看 3D、导出点云和轨迹；不能接着扫、AR 原位、照片比对、OBJ/USDZ、融合和「保存扫描」。导出完点「清空重扫」")
                            .font(.caption.weight(.medium))
                            .foregroundColor(.orange)
                            .lineLimit(3)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }

                    if routePlanner.isActive, let guidance = routePlanner.guidance {
                        HStack {
                            Text("下一必经点：第 \(guidance.targetIndex + 1) 个 · \(guidance.angleDegrees >= 0 ? "往右" : "往左") \(Int(abs(guidance.angleDegrees)))° · \(String(format: "%.1f", guidance.distance)) 米")
                            Spacer()
                            Button("跳过") { routePlanner.skipCurrent() }
                        }
                        .font(.subheadline)
                    }

                    // 唯一保留在主页的模式选择：开始扫描前必须选，一行紧凑。
                    // 线框/点云、颜色、轨迹、数据集、YOLO 等设置全在设置页。
                    Picker("模式", selection: $scanMode) {
                        Text("扫房间").tag(ScanMode.room)
                        Text("扫物件").tag(ScanMode.object)
                    }
                    .pickerStyle(.segmented)
                    .disabled(isScanDataLocked || meshStore.isRecoveredReadOnly)

                    // 演示分屏开关只在齿轮设置页（主页一屏点完，
                    // 2026-12-17 用户反馈菜单太长后从主页撤下）

                    if meshStore.datasetRecording || meshStore.datasetFrameCount > 0
                        || !meshStore.datasetStatus.isEmpty {
                        Text(datasetLine)
                            .font(.caption)
                            .foregroundColor(.secondary)
                            .lineLimit(2)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }

                    // YOLO 开关在设置页；开启时主页紧凑显示状态 + 加入标注，关闭不占地方
                    if objectRecognition {
                        HStack(spacing: 8) {
                            Text(recognizer.statusText)
                                .font(.caption)
                                .foregroundColor(.secondary)
                                .lineLimit(2)
                                .frame(maxWidth: .infinity, alignment: .leading)
                            Button("加入标注（\(recognizer.recentDepthItems.count)）") {
                                addRecognitionsToAnnotations()
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .disabled(recognizer.recentDepthItems.isEmpty || isScanDataLocked)
                        }
                    }

                    HStack(spacing: 10) {
                        Button(isScanning ? "停止扫描" : "开始扫描") {
                            if isScanning {
                                stopScanning()
                            } else {
                                isScanning = true
                                statusText = "正在扫描，慢慢移动手机…"
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        // 恢复只读态不能开始扫描（新原点和旧点云对不上）
                        .disabled(isScanDataLocked || meshStore.isRecoveredReadOnly)
                        Button("清空重扫") {
                            // 恢复数据清空前多一道确认：自动档会一起删，
                            // 没导出就找不回来（普通扫描保持原有行为）
                            if meshStore.isRecoveredReadOnly {
                                pendingConfirmation = .clearRecovered
                            } else {
                                clearCurrentScan()
                            }
                        }
                        .buttonStyle(.bordered)
                        .disabled(isScanDataLocked)
                        Button("导出") { showExportOptions = true }
                        .buttonStyle(.borderedProminent)
                        .disabled(isExporting || isScanDataLocked)
                        .confirmationDialog("选择导出格式", isPresented: $showExportOptions,
                                            titleVisibility: .visible) {
                            Button("全部导出（一键所有格式）") { exportAll() }
                            Button("PLY 原始稠密点云") { export(.ply) }
                            Button("PLY 清理点云") { export(.plyCleaned) }
                            Button("PLY 距离着色") { export(.plyDistanceColored) }
                            Button("XYZ 原始稠密点云") { export(.xyz) }
                            Button("E57 点云（BIM）") { export(.e57) }
                            Button("LAS 点云") { export(.las) }
                            Button("PCD 点云（PCL）") { export(.pcd) }
                            Button("PTS 点云") { export(.pts) }
                            // 恢复档没有粗网格/数据集，这四项不出现，
                            // 不让用户点进去吃一句对不上的报错
                            if !meshStore.isRecoveredReadOnly {
                                Button("OBJ 网格") { export(.obj) }
                                Button("USDZ 模型") { export(.usdz) }
                            }
                            Button("轨迹") { exportTrajectory() }
                            Button("平面尺寸清单") { exportRoomDimensions() }
                            // 恢复只读档也能导（稠密点+轨迹；无融合照片包里明说）
                            Button("CAD 数据包（电脑后处理）") { exportCADPackage() }
                            if !meshStore.isRecoveredReadOnly {
                                Button("数据集") { exportDataset() }
                                Button("COLMAP 数据集") { exportCOLMAP() }
                            }
                            Button("取消", role: .cancel) {}
                        }
                    }

                    Button {
                        requestSaveScan()
                    } label: {
                        Label(isSavingScan ? "正在保存扫描…" : "保存扫描",
                              systemImage: "square.and.arrow.down")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    // 恢复只读档仍不转「我的扫描」（无融合帧/粗网格，导出完清空；本次未改）
                    .disabled(meshStore.densePointCount == 0 || isScanDataLocked
                              || meshStore.isRecoveredReadOnly)

                    // 全部功能入口三列网格，不删、不藏进设置
                    LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible()), GridItem(.flexible())],
                              spacing: 6) {
                        entryButton("3D 模型", icon: "cube",
                                    disabled: meshStore.pointCount == 0 && meshStore.densePointCount == 0 && meshStore.fusionFrameCount == 0) {
                            isScanning = false; showModelViewer = true
                        }
                        entryButton("AR 对照", icon: "arkit",
                                    disabled: meshStore.densePointCount == 0
                                        || meshStore.isRecoveredReadOnly) {
                            isScanning = false; showAROverlay = true
                        }
                        // 照片比对进页就实时扫描、规划路线回来可能自动
                        // 开始扫描：恢复只读态两个都禁（全景是独立会话，
                        // 不碰扫描数据，照常可用）
                        entryButton("照片比对", icon: "photo.on.rectangle",
                                    disabled: meshStore.isRecoveredReadOnly) {
                            isScanning = false; showPhotoMatch = true
                        }
                        entryButton("全景拍摄", icon: "pano", disabled: false) {
                            isScanning = false; showPanorama = true
                        }
                        entryButton("规划路线", icon: "map",
                                    disabled: meshStore.isRecoveredReadOnly) {
                            isScanning = false; showRoutePlanner = true
                        }
                        entryButton("回放轨迹", icon: "play.circle", disabled: false) {
                            isScanning = false; showReplay = true
                        }
                        // 照片建模是独立会话、不碰扫描数据（同全景，恢复
                        // 只读态也可用）；先停激光雷达 AR 会话免得抢相机，
                        // 关页按全景原逻辑不自动恢复扫描
                        entryButton("照片建模", icon: "camera.viewfinder", disabled: false) {
                            isScanning = false; showPhotoModeling = true
                        }
                        // 高斯原型只读当前稠密点：当前扫描和崩溃恢复的
                        // 只读自动档（点在 MeshStore 里、无关键帧用点原色）
                        // 都能进能生成；无数据也点得开，页内中文明说
                        // 稠密点太少，不藏入口。进页不自动生成
                        entryButton("高斯原型", icon: "sparkles", disabled: false) {
                            isScanning = false; showGaussian = true
                        }
                        // SHARP 离线增强：选照片上传云端生成高斯回手机看，
                        // 不碰扫描数据；服务器地址/令牌在设置页
                        entryButton("SHARP增强", icon: "wand.and.stars", disabled: false) {
                            isScanning = false; showSharp = true
                        }
                    }
                    .disabled(isScanDataLocked)

                    Text(statusText)
                        .font(.footnote)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                        .foregroundColor(.secondary)
                        .multilineTextAlignment(.center)
                    }
                    .padding(.horizontal)
                    .padding(.vertical, 8)
                }
                .frame(maxHeight: max(240, geometry.size.height * 0.82))
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 20))
                .padding(.horizontal, 8)
                .padding(.bottom, 8)
            }
        }
    }

    /// 主页功能入口小按钮：图标 + 短中文，触摸区不小于 46pt 高
    private func entryButton(_ title: String, icon: String, disabled: Bool,
                             action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(spacing: 3) {
                Image(systemName: icon)
                Text(title).font(.caption).lineLimit(1)
            }
            .frame(maxWidth: .infinity, minHeight: 46)
        }
        .buttonStyle(.bordered)
        .disabled(disabled)
    }

    /// 用户确认后把最近一帧带深度识别写入现有标注系统（去重/上限在
    /// MeshStore 锁内原子判）；无深度识别根本不在 recentDepthItems 里，
    /// 不编三维位置。结果中文反馈加入几条、跳过几条。
    private func addRecognitionsToAnnotations() {
        let items = recognizer.recentDepthItems
        guard !items.isEmpty else {
            statusText = "还没有带深度的识别：打开 YOLO 识别、扫描时对准物体等它认出来"
            return
        }
        var added = 0, duplicate = 0, full = 0, invalid = 0
        for item in items {
            guard let position = item.worldPosition else { invalid += 1; continue }
            switch meshStore.appendRecognizedAnnotation(
                text: item.annotationText, position: position,
                generation: recognizer.recentGeneration) {
            case .added: added += 1
            case .duplicate: duplicate += 1
            case .full: full += 1
            case .invalid: invalid += 1
            }
        }
        var parts = ["识别标注：加入 \(added) 条"]
        if duplicate > 0 { parts.append("附近已有同类跳过 \(duplicate) 条") }
        if full > 0 { parts.append("标注已满跳过 \(full) 条") }
        if invalid > 0 { parts.append("已过期/不合法跳过 \(invalid) 条") }
        statusText = parts.joined(separator: "，") + "；保存扫描时会一起入档"
    }

    /// “记录轨迹”开关：开 = 开始记（同时定原点），关 = 停
    private var trajectoryRecordingBinding: Binding<Bool> {
        Binding(
            get: { trajectoryStore.isRecording },
            set: { on in
                if on { trajectoryStore.startRecording() } else { trajectoryStore.stopRecording() }
            }
        )
    }

    /// “记录数据集（含照片）”开关：状态与启停都归 MeshStore（默认关），
    /// 界面不另存一份 Bool，免得和 MeshStore 里的真实状态对不上
    private var datasetRecordingBinding: Binding<Bool> {
        Binding(
            get: { meshStore.datasetRecording },
            set: { on in meshStore.setDatasetRecording(on) }
        )
    }

    /// 数据集一行小字：帧数，有状态文字时拼在后面
    private var datasetLine: String {
        let base = "数据集：\(meshStore.datasetFrameCount) 帧"
        return meshStore.datasetStatus.isEmpty ? base : "\(base) · \(meshStore.datasetStatus)"
    }

    // MARK: - 我的扫描

    private var historyTab: some View {
        List {
            Section {
                if !savedStatusText.isEmpty {
                    Text(savedStatusText)
                        .font(.footnote)
                        .foregroundColor(.secondary)
                }
                if savedScans.isEmpty {
                    Text("还没有已保存扫描；扫描后在扫描页点「保存扫描」，退出重开也还在")
                        .foregroundColor(.secondary)
                }
                // 单条坏档只是 manifest 为 nil / 带错误文字，照样单独成行，
                // 不拖垮整份列表；能不能打开 AR 只看存储层的 canOpenAR
                // （缺轨迹/缩略图仍能开），有清单时仍可试导 PLY 救点云，也能删除
                ForEach(savedScans) { summary in
                    savedScanRow(summary)
                }
            } header: {
                HStack {
                    Text("已保存扫描")
                    Spacer()
                    Button("刷新") { refreshSavedScans() }
                        .font(.subheadline)
                        .disabled(isSavedActionLocked)
                }
            }

            Section("本次导出记录") {
                if history.isEmpty {
                    Text("还没有导出记录；扫描后点导出，这里会出现一条记录")
                        .foregroundColor(.secondary)
                }
                ForEach(history) { record in
                    VStack(alignment: .leading, spacing: 4) {
                        Text(record.name)
                            .font(.headline)
                        Text("\(record.date.formatted(date: .abbreviated, time: .shortened)) · \(record.detail)")
                            .font(.caption)
                            .foregroundColor(.secondary)
                        Button("分享") {
                            shareURLs = record.urls
                            showShare = true
                        }
                        .font(.subheadline)
                    }
                }
                .onDelete { history.remove(atOffsets: $0) }
            }
        }
        // 每次进「我的扫描」都后台重读磁盘：退出重开、刚保存完、刚删完都以磁盘为准
        .onAppear { refreshSavedScans() }
    }

    /// 一条已保存扫描：缩略图、日期、点数、模式、大小、建图状态（坏档显示错误）
    private func savedScanRow(_ summary: SavedScanSummary) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .top, spacing: 10) {
                SavedScanThumbnailView(url: summary.thumbnailURL)
                VStack(alignment: .leading, spacing: 3) {
                    if let manifest = summary.manifest {
                        Text(manifest.createdAt.formatted(date: .abbreviated, time: .shortened))
                            .font(.headline)
                        Text("\(manifest.pointCount) 个稠密点 · \(Self.savedModeText(manifest.mode)) · \(Self.fileSizeText(summary.sizeBytes))")
                            .font(.caption)
                            .foregroundColor(.secondary)
                        Text("建图状态：\(manifest.worldMappingStatus) · 轨迹点 \(manifest.trajectorySampleCount)")
                            .font(.caption)
                            .foregroundColor(.secondary)
                        Text(Self.savedFusionText(manifest.fusionFrameCount))
                            .font(.caption)
                            .foregroundColor(.secondary)
                        if manifest.hasWorldMap == false {
                            Text("无定位地图：不能同坐标续扫、不能 AR 原位对照；能看 3D、导 PLY\(manifest.worldMapFailureReason.map { "（\($0)）" } ?? "")")
                                .font(.caption.weight(.medium))
                                .foregroundColor(.orange)
                        }
                    } else {
                        Text("读不出来的存档")
                            .font(.headline)
                        Text("大小 \(Self.fileSizeText(summary.sizeBytes))")
                            .font(.caption)
                            .foregroundColor(.secondary)
                    }
                    if let errorText = summary.errorText, !errorText.isEmpty {
                        // 还能开 AR 的只是警告（如缺轨迹）用橙色，真坏档红色
                        Text(errorText)
                            .font(.caption)
                            .foregroundColor(summary.canOpenModel ? .orange : .red)
                    }
                }
                Spacer()
            }
            HStack(spacing: 10) {
                Button("AR 对照") { requestOpenSavedScan(summary) }
                    .buttonStyle(.borderedProminent)
                    .disabled(!summary.canOpenAR || isSavedActionLocked)
                // 3D 纯只读：不清空当前扫描、不碰 AR 会话，只认点云校验
                // （canOpenModel）。无地图降级档、无融合帧都照样看稠密
                // 点云，有融合帧可切融合；旧档地图损坏 load 会中文报错
                Button(isLoadingFusionModel ? "读取 3D…" : "3D 模型") { openSavedFusion(summary) }
                    .buttonStyle(.bordered)
                    .disabled(!summary.canOpenModel || isSavedActionLocked)
            }
            .controlSize(.small)
            HStack(spacing: 10) {
                // 有清单就让试：存档层导出只需要点云，世界地图/轨迹坏了也能把点云救出来，
                // 点云本身坏会中文报错；连清单都没有才禁用
                Button("导出 PLY") { exportSavedPLY(summary) }
                    .buttonStyle(.bordered)
                    .disabled(summary.manifest == nil || isSavedActionLocked)
                Button("删除", role: .destructive) {
                    pendingConfirmation = .deleteSaved(summary)
                }
                .buttonStyle(.bordered)
                .disabled(isSavedActionLocked)
            }
            .controlSize(.small)
        }
        .padding(.vertical, 2)
    }

    /// 存档融合帧数一行：nil 是旧档，0 是新档没采到帧，别混为一谈
    private static func savedFusionText(_ count: Int?) -> String {
        switch count {
        case nil: return "旧存档：没有融合数据"
        case .some(0): return "融合关键帧 0 帧"
        case .some(let n) where n > 0 && n <= 64:
            return "融合关键帧 \(n) 帧 · 激光雷达几何+照片贴图"
        case .some(let n): return "融合帧数异常（\(n)）"
        }
    }


    /// 存档里的模式字符串换成界面说法；不认识的原样显示，不猜
    private static func savedModeText(_ mode: String) -> String {
        switch mode {
        case "room": return "扫房间"
        case "object": return "扫物件"
        default: return mode
        }
    }

    /// 文件大小中文可读：按十进制字节 / KB / MB / GB（与系统文件大小口径一致）
    private static func fileSizeText(_ bytes: Int64) -> String {
        let value = Double(max(0, bytes))
        if value < 1000 { return "\(Int(value)) 字节" }
        if value < 1000 * 1000 { return String(format: "%.1f KB", value / 1000) }
        if value < 1000 * 1000 * 1000 { return String(format: "%.1f MB", value / (1000 * 1000)) }
        return String(format: "%.2f GB", value / (1000 * 1000 * 1000))
    }

    // MARK: - 保存扫描 / 已保存扫描流程

    /// 确认弹窗的按钮（三类确认共用一个 .alert，见 pendingConfirmation）
    @ViewBuilder
    private func confirmationButtons(for confirmation: PendingConfirmation) -> some View {
        switch confirmation {
        case .saveDespiteMapping:
            Button("取消", role: .cancel) {}
            Button("仍要保存") { performSaveScan() }
        case .openSaved(let summary, _):
            Button("取消", role: .cancel) {}
            Button("清空当前并打开", role: .destructive) { openSavedScan(summary) }
        case .deleteSaved(let summary):
            Button("取消", role: .cancel) {}
            Button("删除", role: .destructive) { deleteSavedScan(summary) }
        case .recoverAutoSave:
            Button("丢弃", role: .destructive) { discardAutoSave() }
            Button("恢复") { recoverAutoSave() }
        case .clearRecovered:
            Button("取消", role: .cancel) {}
            Button("清空并删自动档", role: .destructive) { clearCurrentScan() }
        case .saveResult:
            Button("知道了", role: .cancel) {}
        }
    }

    /// 点「保存扫描」：先看建图状态。建好了（.mapped）直接存；
    /// 没建好、或现在读不到状态（扫完点停止、会话暂停后 currentFrame
    /// 可能为 nil），先弹确认说清风险，绝不静默存一份以后可能认不出
    /// 位置的档；用户确认后 captureWorldMapForSave 会短暂恢复同一会话
    /// 取图（不收新点），停止扫描后照样能存。
    private func requestSaveScan() {
        guard !isScanDataLocked, !meshStore.isRecoveredReadOnly else { return }
        guard meshStore.densePointCount > 0 else {
            statusText = "还没有稠密点云，不能保存；先扫描，扫出稠密点再保存"
            return
        }
        let status = SharedARSession.shared.currentWorldMappingStatus
        if status == .mapped {
            performSaveScan()
        } else {
            pendingConfirmation = .saveDespiteMapping(status)
        }
    }

    /// 真保存。先把「短暂开启相机、不收新点、不是重新扫描」明说在
    /// 全屏保存提示里，等界面真画出来（0.35 秒）再调
    /// captureWorldMapForSave——2026-12-15 真机保存时短暂黑屏，用户
    /// 以为重启扫描；状态行在滚动面板底部，根本看不见。保存按钮只在
    /// 未扫描面板出现，会话通常已暂停，抓图必然短暂恢复同一会话
    /// （不 resetTracking / removeExistingAnchors，采集闸门关死）；
    /// 地图有限时抓图仍可能成功，所以不预先放弃地图。
    ///
    /// 定位地图不是保存的必备条件：抓图失败/超时/无特征点照样后台写
    /// 稠密点云、轨迹、融合帧和标注，存成明确无地图档（编码失败在
    /// 存储层同样降级）。结果一律弹窗（成功/降级成功/真失败），写清
    /// 时间、点数、有无地图和原因。存档写完并回读校验通过才清自动档；
    /// 写档失败自动档原样留着。保存后当前扫描原样留在内存里。
    private func performSaveScan() {
        guard !isScanDataLocked else { return }
        guard meshStore.densePointCount > 0 else {
            statusText = "还没有稠密点云，不能保存；先扫描，扫出稠密点再保存"
            pendingConfirmation = .saveResult(
                title: "保存失败",
                message: "还没有稠密点云，不能保存；先扫描，扫出稠密点再保存。")
            return
        }
        // 抓世界地图前显式停识别（取图恢复会话的帧不许喂识别）
        recognizer.pause(clearRecent: false)
        isSavingScan = true
        isScanning = false
        let sessionWasRunning = SharedARSession.shared.isSessionRunning
        statusText = sessionWasRunning
            ? "正在保存：抓定位地图，不收新点；画面可能短暂变化，不是重新扫描。抓不到也会保存点云…"
            : "正在保存：短暂开启相机抓定位地图，不收新点；画面可能短暂变黑，不是重新扫描。抓不到也会保存点云…"
        let generation = meshStore.currentGeneration
        // 模式用本轮锁定的 meshStore.scanMode，不是界面 Picker 的当前选择
        let mode = meshStore.scanMode
        let focus = meshStore.scanFocusPoint
        // 轨迹在点保存这一刻就快照；降级时 manifest 的建图状态记抓图前
        // 读到的实情（读不到就是「未知」），不编
        let samples = trajectoryStore.snapshot().samples
        let mappingBeforeCapture = SharedARSession.worldMappingStatusText(
            SharedARSession.shared.currentWorldMappingStatus)

        // 有地图和降级共用同一条写档路：同一冻结点取点云/融合/标注，
        // 代数前后都验，存储层全量回读校验；区别只在地图和原因
        func writeArchive(worldMap: ARWorldMap?, mappingText: String,
                          thumbnailJPEG: Data?, mapFailureReason: String?) {
            let store = self.meshStore
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    guard store.currentGeneration == generation else {
                        throw SavedScanUIFlowError.dataChanged
                    }
                    store.waitForPendingDepthProcessing()
                    let snapshot = store.denseSnapshot()
                    let fusionFrames = store.fusionSnapshot()
                    let annotations = store.annotationsSnapshot()
                    guard store.currentGeneration == generation else {
                        throw SavedScanUIFlowError.dataChanged
                    }
                    guard !snapshot.vertices.isEmpty else {
                        throw SavedScanUIFlowError.noDensePoints
                    }
                    guard snapshot.colors.count == snapshot.vertices.count else {
                        throw SavedScanUIFlowError.colorCountMismatch
                    }
                    let summary = try SavedScanStore.save(
                        vertices: snapshot.vertices, colors: snapshot.colors,
                        worldMap: worldMap, mode: mode, focus: focus,
                        worldMappingStatus: mappingText, trajectory: samples,
                        thumbnailJPEG: thumbnailJPEG,
                        fusionFrames: fusionFrames,
                        annotations: annotations,
                        worldMapFailureReason: mapFailureReason,
                        jumpCorrectionCount: store.jumpCorrections)
                    // 结果认存储层返回的 manifest：抓到了但编码失败也会在
                    // 那里降级，界面不许按自己的预期报「有地图」
                    let manifest = summary.manifest
                    let count = manifest?.pointCount ?? snapshot.vertices.count
                    let fusionCount = manifest?.fusionFrameCount ?? fusionFrames.count
                    let savedTime = ScanAutoSaver.timeText(manifest?.createdAt ?? Date())
                    let hasMap = manifest?.hasWorldMap == true
                    let reason = manifest?.worldMapFailureReason
                        ?? mapFailureReason ?? "定位地图抓取失败"
                    DispatchQueue.main.async {
                        self.isSavingScan = false
                        if hasMap {
                            self.statusText = "已保存扫描 \(savedTime)：\(count) 个稠密点、融合关键帧 \(fusionCount) 帧、有定位地图；当前扫描还留着，没清空"
                            self.pendingConfirmation = .saveResult(
                                title: "保存成功",
                                message: "\(savedTime) 已存进「我的扫描」：\(count) 个稠密点、轨迹 \(samples.count) 点、融合关键帧 \(fusionCount) 帧，有定位地图。能看 3D、AR 原位对照、导 PLY。当前扫描还留着，没清空。")
                        } else {
                            self.statusText = "已保存扫描 \(savedTime)：\(count) 个稠密点、融合关键帧 \(fusionCount) 帧、无定位地图；当前扫描还留着，没清空"
                            self.pendingConfirmation = .saveResult(
                                title: "已保存（无定位地图）",
                                message: "\(savedTime) 已存进「我的扫描」：\(count) 个稠密点、轨迹 \(samples.count) 点、融合关键帧 \(fusionCount) 帧。定位地图没存下（\(reason)），这份存档没有存全：重开不能同坐标续扫、也不能 AR 原位对照；能看 3D 点云\(fusionCount > 0 ? "和融合模型" : "")、导 PLY。当前扫描还留着，没清空。")
                        }
                        // 存档已写完并回读校验通过才清自动档（降级档同口径）；
                        // 数据没再变不重写，接着扫数据一变自动保存照常
                        self.autoSaver.clearAfterManualSave()
                        self.refreshSavedScans()
                    }
                } catch {
                    DispatchQueue.main.async {
                        self.isSavingScan = false
                        self.statusText = "保存失败：\(error.localizedDescription)。当前扫描还在，没清空"
                        self.pendingConfirmation = .saveResult(
                            title: "保存失败",
                            message: "\(error.localizedDescription)。当前扫描还在，没清空；自动档没有被这次保存清掉。")
                    }
                }
            }
        }

        // 先让全屏保存提示画出来，再恢复会话抓图，黑屏不抢在说明前面
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) {
            SharedARSession.shared.captureWorldMapForSave { result in
                // 约定 completion 回主线程
                switch result {
                case .failure(let error):
                    // 抓不到地图不再整份失败：降级写点云，原因原样入档+弹窗
                    self.statusText = "定位地图没抓到，正在保存点云、轨迹和融合帧…"
                    writeArchive(worldMap: nil, mappingText: mappingBeforeCapture,
                                 thumbnailJPEG: nil,
                                 mapFailureReason: error.localizedDescription)
                case .success(let captured):
                    self.statusText = "定位地图抓到了，正在写稠密点云…"
                    writeArchive(
                        worldMap: captured.worldMap,
                        mappingText: SharedARSession.worldMappingStatusText(captured.worldMappingStatus),
                        thumbnailJPEG: captured.thumbnailJPEG,
                        mapFailureReason: nil)
                }
            }
        }
    }

    /// 后台重读已保存列表；只有最后一次发起的结果能落到界面
    private func refreshSavedScans() {
        savedListRefreshToken += 1
        let token = savedListRefreshToken
        DispatchQueue.global(qos: .userInitiated).async {
            let list = SavedScanStore.list()
            DispatchQueue.main.async {
                guard token == self.savedListRefreshToken else { return }
                self.savedScans = list
            }
        }
    }

    /// 点一条存档的「AR 对照」：当前有任何数据（稠密点/网格点/轨迹点任一 >0）
    /// 必须先明确确认会清空当前扫描，绝不悄悄丢；没数据才直接打开。
    private func requestOpenSavedScan(_ summary: SavedScanSummary) {
        guard !isSavedActionLocked else { return }
        guard summary.canOpenAR else {
            savedStatusText = "这条存档不能打开 AR 对照\(summary.errorText.map { "：\($0)" } ?? "")；可以试导 PLY 或删除它"
            return
        }
        let dense = meshStore.densePointCount
        let mesh = meshStore.pointCount
        let trajectory = trajectoryStore.sampleCount
        if dense > 0 || mesh > 0 || trajectory > 0 {
            pendingConfirmation = .openSaved(
                summary,
                currentDataText: "稠密点 \(dense) · 网格点 \(mesh) · 轨迹点 \(trajectory)")
        } else {
            openSavedScan(summary)
        }
    }

    /// 后台读档。先读成功才动当前数据：读失败当前扫描原样还在。
    private func openSavedScan(_ summary: SavedScanSummary) {
        guard !isSavedActionLocked else { return }
        isOpeningSavedScan = true
        savedStatusText = "正在读取存档…当前扫描还没动"
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let loaded = try SavedScanStore.load(summary)
                DispatchQueue.main.async { self.prepareAndPresent(loaded) }
            } catch {
                DispatchQueue.main.async {
                    self.isOpeningSavedScan = false
                    self.savedStatusText = "打开失败：\(error.localizedDescription)。当前扫描没动"
                }
            }
        }
    }

    /// 读档成功后清空当前扫描、再呈现 AR 对照。重置时序是这里的要害：
    ///
    /// meshStore.reset() 本身不动 AR 会话，只把 @Published resetGeneration +1；
    /// 真正重置会话的是 ScannerView 下一轮 updateUIView 发现代数变了、
    /// 调 Coordinator.applyReset（先记 lastResetGeneration，再调
    /// SharedARSession.requestReset()，会话 epoch +1；跑着就立刻重开会话，
    /// 停着就留一个待重置标志、下次 acquire 时重开）。如果不等它消费就呈现
    /// SavedScanARView，扫描页之后补跑的那轮 update 会把已经用存档定位地图
    /// 启动的会话再重置掉。
    ///
    /// 只改 ContentView 能做到的可验证时序：
    /// 1. 先停扫描并切回扫描 Tab——ScannerView 必须真在画面里，SwiftUI 才会
    ///    给它跑 updateUIView（躲在「我的扫描」页后面不保证跑）；等一小会儿
    ///    让切页和停扫描的那轮更新先落地。
    /// 2. 记下重置前的会话 epoch，再清轨迹/路线/meshStore。
    /// 3. 轮询 epoch：requestReset 的唯一调用方是 applyReset，且 applyReset
    ///    先记 lastResetGeneration 才调它；epoch 另外只在已保存扫描会话
    ///    开始/结束时变，而等待期间存档页还没呈现、相关按钮全锁，没有别处
    ///    会推进它，所以 epoch 变了就证明 ScannerView 已消费这次清空、
    ///    之后不会再补重置。
    /// 4. 会话停着时 requestReset 只留待重置标志；呈现前用一次 acquire+release
    ///    把标志就地消费掉（acquire 会清标志、按重置重开，release 随即暂停），
    ///    不让它留给 SavedScanARView 的启动去踩。
    /// 5. 等满 3 秒 epoch 还没变就不呈现（宁可让用户再点一次，也不冒把存档
    ///    定位冲掉的险），并如实说明当前扫描已经清空。
    /// 这仍是靠 epoch 间接证明，不是正式契约：会话层日后若在别处推进
    /// epoch、或给 requestReset 加别的调用方，这个信号就变弱；更硬的保证
    /// 需要会话层提供「重置已消费」的正式信号。
    private func prepareAndPresent(_ loaded: LoadedSavedScan) {
        recognizer.pause(clearRecent: true)
        isScanning = false
        // 不等 ScannerView 下一轮 update 才停采集：先把共享会话的扫描页标志
        // 清掉，免得清空之后、重置被消费之前，旧会话的帧又往空 store 里塞点
        SharedARSession.shared.setScanning(false)
        selectedTab = 0
        statusText = "存档读好了，正在清空当前扫描并准备 AR 对照…"
        savedStatusText = "存档读好了，正在准备 AR 对照…"
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
            // 临时挂起（不改用户偏好）再清：存档坐标系的帧绝不能记进
            // 当前轨迹；AR 关掉/打开失败时 resumeAfterSavedScan 恢复
            self.trajectoryStore.suspendForSavedScan()
            self.trajectoryStore.reset()
            self.routePlanner.clear()
            let epochBefore = SharedARSession.shared.currentEpoch
            self.meshStore.reset()
            // 用户已确认清空当前扫描才走到这里：自动档一并清，
            // 下次启动不许再把这份已同意清掉的扫描提示恢复
            self.autoSaver.clearAutoSave()
            self.waitForScannerReset(epochBefore: epochBefore, attemptsLeft: 60) { consumed in
                self.isOpeningSavedScan = false
                guard consumed else {
                    self.trajectoryStore.resumeAfterSavedScan()
                    self.statusText = "当前扫描已清空，但扫描画面还没确认重置；为免把存档定位冲掉，这次没打开 AR，请回「我的扫描」再点一次「AR 对照」"
                    self.savedStatusText = "上次没等到扫描画面确认重置，AR 没打开；当前扫描已清空，可以再点一次「AR 对照」"
                    return
                }
                if SharedARSession.shared.hasPendingReset {
                    SharedARSession.shared.acquire()
                    SharedARSession.shared.release()
                }
                self.statusText = "当前扫描已清空，正在打开已保存扫描的 AR 对照…"
                self.savedStatusText = ""
                self.presentedSavedScan = PresentedSavedScan(loaded: loaded)
            }
        }
    }

    /// 轮询会话 epoch 等 ScannerView 消费清空请求（每 0.05 秒一次，见上）
    private func waitForScannerReset(epochBefore: Int, attemptsLeft: Int,
                                     completion: @escaping (Bool) -> Void) {
        if SharedARSession.shared.currentEpoch != epochBefore {
            completion(true)
            return
        }
        guard attemptsLeft > 0 else {
            completion(false)
            return
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) {
            self.waitForScannerReset(epochBefore: epochBefore,
                                     attemptsLeft: attemptsLeft - 1,
                                     completion: completion)
        }
    }

    /// 打开已保存扫描的 3D 模型：后台全量 load（融合深度/照片在此才读）。
    /// 纯只读——不清空当前扫描、不碰共享 AR 会话。无地图、无融合帧或
    /// 融合损坏都显示稠密点云并明说原因，不弹空模型。
    private func openSavedFusion(_ summary: SavedScanSummary) {
        guard !isSavedActionLocked else { return }
        guard summary.canOpenModel else {
            savedStatusText = "这条存档的点云读不出来，打不开 3D\(summary.errorText.map { "：\($0)" } ?? "")"
            return
        }
        isLoadingFusionModel = true
        savedStatusText = "正在读取 3D 模型…当前扫描和 AR 会话都不会动"
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let loaded = try SavedScanStore.load(summary)
                DispatchQueue.main.async {
                    self.isLoadingFusionModel = false
                    // 无融合帧也开：模型页默认稠密点云并明说原因。
                    // 无地图降级档主要靠这里看，不能因没融合帧再拦一次
                    self.savedStatusText = loaded.fusionFrames.isEmpty
                        ? (loaded.fusionWarning ?? "这份存档没有融合数据，显示原始点云")
                        : "3D 模型读好了：融合 \(loaded.fusionFrames.count) 帧，可切稠密点云"
                    self.presentedFusionScan = PresentedSavedScan(loaded: loaded)
                }
            } catch {
                DispatchQueue.main.async {
                    self.isLoadingFusionModel = false
                    self.savedStatusText = "打开 3D 模型失败：\(error.localizedDescription)。当前扫描没动"
                }
            }
        }
    }

    /// 已保存扫描导出 PLY：后台写，好了弹现有分享
    private func exportSavedPLY(_ summary: SavedScanSummary) {
        guard !isSavedActionLocked else { return }
        isSavedFileBusy = true
        savedStatusText = "正在导出 PLY…"
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let url = try SavedScanStore.exportPLY(summary)
                DispatchQueue.main.async {
                    self.isSavedFileBusy = false
                    self.savedStatusText = "PLY 已生成 \(url.lastPathComponent)，选存到文件或 AirDrop"
                    self.shareURLs = [url]
                    self.showShare = true
                }
            } catch {
                DispatchQueue.main.async {
                    self.isSavedFileBusy = false
                    self.savedStatusText = "导出 PLY 失败：\(error.localizedDescription)"
                }
            }
        }
    }

    /// 删除一条存档（确认弹窗之后）：后台删，删完刷新列表
    private func deleteSavedScan(_ summary: SavedScanSummary) {
        guard !isSavedActionLocked else { return }
        isSavedFileBusy = true
        savedStatusText = "正在删除存档…"
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                try SavedScanStore.delete(summary)
                DispatchQueue.main.async {
                    self.isSavedFileBusy = false
                    self.savedStatusText = "存档已删除"
                    self.refreshSavedScans()
                }
            } catch {
                DispatchQueue.main.async {
                    self.isSavedFileBusy = false
                    self.savedStatusText = "删除失败：\(error.localizedDescription)"
                    self.refreshSavedScans()
                }
            }
        }
    }

    /// B5：导出放后台队列执行（扫得多时主线程不卡），状态文字显示“正在导出…”、
    /// 导出期间按钮禁用，完成后回主线程弹出分享。
    /// T8/L5：「带颜色」标注只对真的按开关写逐点颜色的格式显示
    /// （PLY 类 + E57/LAS/PCD/PTS，见 writesColor），XYZ 只有坐标、
    /// OBJ/USDZ 不按这个开关写顶点色，标了是骗人。灰点比例仍只对
    /// PLY 类显示；清理 PLY 与新格式 grayRatio 恒为 nil，不误报灰点。
    private func export(_ format: ExportFormat) {
        guard !isExporting else { return }
        isExporting = true
        statusText = "正在导出…"
        let withColor = exportColor
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let (url, grayRatio) = try Exporters.export(meshStore: meshStore, format: format, withColor: withColor)
                DispatchQueue.main.async {
                    self.history.append(ScanRecord(name: url.lastPathComponent, date: Date(),
                                                   detail: "\(format.label)\(format.writesColor && (withColor || format == .plyDistanceColored) ? " · 带颜色" : "")", urls: [url]))
                    self.shareURLs = [url]
                    self.showShare = true
                    // P6 + T8/L5：灰点比例只对 PLY 类显示，例如“灰点 12%”；
                    // 稠密原始/清理都是同帧色、grayRatio 为 nil，不会误报灰点
                    let grayText = format.isPLY ? (grayRatio.map { " · 灰点 \($0)%" } ?? "") : ""
                    self.statusText = "已生成 \(url.lastPathComponent)，选存到文件或 AirDrop" + grayText
                    self.isExporting = false
                }
            } catch {
                DispatchQueue.main.async {
                    self.statusText = "导出失败：\(error.localizedDescription)"
                    self.isExporting = false
                }
            }
        }
    }

    /// 全部导出（2026-12-21 测试用）：后台依次导所有格式，逐个报进度，
    /// 单个失败不中断其余，最后汇总成功/失败数并一次分享全部文件。
    private func exportAll() {
        guard !isExporting else { return }
        isExporting = true
        let withColor = exportColor
        let recovered = meshStore.isRecoveredReadOnly
        let frameCount = meshStore.datasetFrameCount
        statusText = "正在全部导出…"
        DispatchQueue.global(qos: .userInitiated).async {
            var urls: [URL] = []
            var failures: [String] = []
            var jobs: [(String, () throws -> URL)] = []
            let formats: [ExportFormat] = [.ply, .plyCleaned, .plyDistanceColored,
                                           .xyz, .e57, .las, .pcd, .pts]
                + (recovered ? [] : [.obj, .usdz])
            for format in formats {
                jobs.append((format.label, {
                    try Exporters.export(meshStore: self.meshStore, format: format,
                                         withColor: withColor).url
                }))
            }
            jobs.append(("轨迹", { try Exporters.exportTrajectory(store: self.trajectoryStore) }))
            jobs.append(("平面尺寸清单", {
                try Exporters.exportRoomDimensions(meshStore: self.meshStore)
            }))
            jobs.append(("CAD 数据包", {
                try Exporters.exportCADPackage(meshStore: self.meshStore,
                                               trajectoryStore: self.trajectoryStore)
            }))
            if !recovered, frameCount > 0 {
                jobs.append(("数据集", { try self.meshStore.datasetExportURL() }))
                jobs.append(("COLMAP 数据集", {
                    try Exporters.exportCOLMAP(meshStore: self.meshStore)
                }))
            }
            for (index, job) in jobs.enumerated() {
                DispatchQueue.main.async {
                    self.statusText = "全部导出中 \(index + 1)/\(jobs.count)：\(job.0)…"
                }
                do { urls.append(try job.1()) }
                catch { failures.append("\(job.0)：\(error.localizedDescription)") }
            }
            DispatchQueue.main.async {
                self.isExporting = false
                if !urls.isEmpty {
                    self.history.append(ScanRecord(
                        name: "全部导出 \(urls.count) 个文件", date: Date(),
                        detail: "成功 \(urls.count)/\(jobs.count)"
                            + (failures.isEmpty ? "" : " · 失败 \(failures.count)"),
                        urls: urls))
                    self.shareURLs = urls
                    self.showShare = true
                }
                self.statusText = failures.isEmpty
                    ? "全部导出完成：\(urls.count) 个成功，选存到文件或 AirDrop"
                    : "全部导出完成：成功 \(urls.count) 个，失败 \(failures.count) 个（\(failures.joined(separator: "；"))）"
            }
        }
    }

    /// B5：轨迹导出同样放后台队列，完成后回主线程弹出分享。
    private func exportTrajectory() {
        guard !isExporting else { return }
        isExporting = true
        statusText = "正在导出轨迹…"
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let url = try Exporters.exportTrajectory(store: trajectoryStore)
                DispatchQueue.main.async {
                    self.history.append(ScanRecord(name: url.lastPathComponent, date: Date(),
                                                   detail: "轨迹 · \(self.trajectoryStore.sampleCount) 个点", urls: [url]))
                    self.shareURLs = [url]
                    self.showShare = true
                    self.statusText = "轨迹已生成 \(url.lastPathComponent)"
                    self.isExporting = false
                }
            } catch {
                DispatchQueue.main.async {
                    self.statusText = "导出轨迹失败：\(error.localizedDescription)"
                    self.isExporting = false
                }
            }
        }
    }

    /// 平面尺寸清单导出（后台拟合，见 Exporters.exportRoomDimensions）
    private func exportRoomDimensions() {
        guard !isExporting else { return }
        isExporting = true
        statusText = "正在拟合平面尺寸…"
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let url = try Exporters.exportRoomDimensions(meshStore: meshStore)
                DispatchQueue.main.async {
                    self.history.append(ScanRecord(name: url.lastPathComponent, date: Date(),
                                                   detail: "平面尺寸清单", urls: [url]))
                    self.shareURLs = [url]
                    self.showShare = true
                    self.statusText = "尺寸清单已生成 \(url.lastPathComponent)，选存到文件或 AirDrop"
                    self.isExporting = false
                }
            } catch {
                DispatchQueue.main.async {
                    self.statusText = "尺寸清单失败：\(error.localizedDescription)"
                    self.isExporting = false
                }
            }
        }
    }

    /// 数据集导出：无帧时只给中文提示、不调 datasetExportURL()。
    /// datasetExportURL() 可能同步等写队列落盘，放后台队列调，免得卡主线程；
    /// 拿到返回的 URL 后回主线程记导出记录，并把该 URL 交给现有 ShareSheet。
    /// 记录里只写点导出这一刻的帧数：若仍在记录，返回内容是否含之后新增的帧
    /// 由 MeshStore 的导出实现决定，界面不替它保证。
    private func exportDataset() {
        guard !isExporting else { return }
        let frameCount = meshStore.datasetFrameCount
        guard frameCount > 0 else {
            statusText = "数据集还没有帧：先打开「记录数据集（含照片）」再扫描"
            return
        }
        isExporting = true
        statusText = "正在准备数据集…"
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let url = try meshStore.datasetExportURL()
                DispatchQueue.main.async {
                    self.history.append(ScanRecord(name: url.lastPathComponent, date: Date(),
                                                   detail: "数据集（含照片） · 导出时 \(frameCount) 帧", urls: [url]))
                    self.shareURLs = [url]
                    self.showShare = true
                    self.statusText = "数据集已准备好 \(url.lastPathComponent)，选存到文件或 AirDrop"
                    self.isExporting = false
                }
            } catch {
                DispatchQueue.main.async {
                    self.statusText = "导出数据集失败：\(error.localizedDescription)"
                    self.isExporting = false
                }
            }
        }
    }

    /// CAD 数据包：彩色 PLY + 轨迹 + 关键帧照片 + manifest/README/
    /// 卷尺模板，整个文件夹分享。不是手机一键整屋 CAD——整屋要电脑
    /// lidar-to-cad + 照片 + 卷尺。75 万点级文本 PLY 要一会儿，后台跑、
    /// 状态行明说忙，失败中文报错且不留半成品（Exporters 内清理）。
    private func exportCADPackage() {
        guard !isExporting else { return }
        guard meshStore.densePointCount > 0 else {
            statusText = "还没稠密点云，先开始扫描走一圈再导 CAD 数据包"
            return
        }
        isExporting = true
        statusText = "正在打包 CAD 数据包（点多时要等一会儿）…"
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let url = try Exporters.exportCADPackage(meshStore: meshStore,
                                                         trajectoryStore: trajectoryStore)
                DispatchQueue.main.async {
                    self.history.append(ScanRecord(name: url.lastPathComponent, date: Date(),
                                                   detail: "CAD 数据包（电脑 lidar-to-cad 后处理，需照片+卷尺）", urls: [url]))
                    self.shareURLs = [url]
                    self.showShare = true
                    self.statusText = "CAD 数据包已准备好，选存到文件或 AirDrop；这不是整屋 CAD，电脑后处理还要照片和卷尺数"
                    self.isExporting = false
                }
            } catch {
                DispatchQueue.main.async {
                    self.statusText = "导出 CAD 数据包失败：\(error.localizedDescription)"
                    self.isExporting = false
                }
            }
        }
    }

    /// COLMAP 导出：数据集帧（照片 + ARKit 位姿/内参）+ 稠密点抽稀，
    /// 写成 images/ + sparse/0/ 文本模型文件夹。帧数为 0 只给中文提示；
    /// 复制照片与写文本都放后台队列，好了把整个文件夹交现有分享。
    private func exportCOLMAP() {
        guard !isExporting else { return }
        let frameCount = meshStore.datasetFrameCount
        guard frameCount > 0 else {
            statusText = "COLMAP 还没有帧：先打开「记录数据集（含照片）」再扫描"
            return
        }
        isExporting = true
        statusText = "正在准备 COLMAP 数据集…"
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let url = try Exporters.exportCOLMAP(meshStore: meshStore)
                DispatchQueue.main.async {
                    self.history.append(ScanRecord(name: url.lastPathComponent, date: Date(),
                                                   detail: "COLMAP 数据集 · 导出时 \(frameCount) 帧", urls: [url]))
                    self.shareURLs = [url]
                    self.showShare = true
                    self.statusText = "COLMAP 数据集已准备好 \(url.lastPathComponent)，选存到文件或 AirDrop"
                    self.isExporting = false
                }
            } catch {
                DispatchQueue.main.async {
                    self.statusText = "导出 COLMAP 失败：\(error.localizedDescription)"
                    self.isExporting = false
                }
            }
        }
    }
}



/// 演示分屏右半（2026-12-17 走动轮，照 Outpost DOT-POV）：相机后上方
/// 同向透视点云，真彩混青白 + 深度雾，青色小视锥+轨迹，菱形标记。
/// 数据是 2Hz 引导快照里的稠密真点降采样（上限 demoDrawCap，无支持
/// 数过滤）。参数用用户真存档（345327 点走廊）离线渲染定版：三轮
/// 焦距按面板高算，201pt 窄面板横向视场只有约 14 度，长焦隧道里
/// 近墙地面糊成白团、视锥横穿画面；四轮焦距改按面板宽（横向约
/// 44 度）、虚拟相机拉近、雾距缩短、点数减半，才认得出墙/地面/
/// 远端门洞。俯视娃娃屋/占用格彩虹条两版都认不出空间，已弃。
private struct DemoSplitPanel: View, Equatable {
    // 4 万点 Canvas 只随 2Hz 快照重绘；其它 @Published 触发的
    // body 重算靠 Equatable 跳过，免得拖卡左半相机画面
    static func == (lhs: DemoSplitPanel, rhs: DemoSplitPanel) -> Bool {
        lhs.markers == rhs.markers
            && lhs.pose == rhs.pose
            && lhs.state?.demoDuration == rhs.state?.demoDuration
            && lhs.state?.demoPoints.count == rhs.state?.demoPoints.count
            && lhs.state?.camera == rhs.state?.camera
    }
    let state: ScanGuidanceState?
    let pose: DemoPose?
    let markers: [SIMD3<Float>]

    /// 真彩提亮查表：min(1, (c/255)^0.75 * 1.3)，逐点查表免 pow
    private static let demoBrighten: [Double] = (0...255).map {
        min(1.0, pow(Double($0) / 255, 0.75) * 1.3)
    }

    var body: some View {
        ZStack(alignment: .topLeading) {
            Color.black
            Canvas { context, size in draw(context: &context, size: size) }
            VStack(alignment: .leading, spacing: 2) {
                Text("点云同步揭示")
                    .font(.caption.weight(.bold))
                Text(state == nil ? "等待跟踪…"
                     : "标记 \(markers.count) · 同向透视")
                    .font(.caption2)
                    .foregroundColor(.white.opacity(0.75))
            }
            .foregroundColor(.white)
            .padding(.horizontal, 10)
            .padding(.top, 48)
        }
        .overlay(alignment: .leading) {
            Rectangle().fill(Color.white.opacity(0.25)).frame(width: 1)
        }
    }

    private func draw(context: inout GraphicsContext, size: CGSize) {
        guard let state, !state.demoPoints.isEmpty else { return }
        // DOT-POV 同向透视（对照 Outpost 关键帧，四轮真数据定版）：
        // 虚拟相机在真相机后上方 1.2m/0.75m、与左半同向看，焦距按
        // 面板宽定（横向视场约 44 度；按高定在窄面板上只有约 14 度，
        // 是三轮白团的根因），纵向焦距放大 1.35 倍填高面板（轻微
        // 纵向拉伸，换画面不只占中间一条）。点色 = 真彩与青白各半
        // 再叠深度雾：纯青白分不清木地板/白墙/暗门洞，混真彩才认
        // 得出；雾距 3.5m（旧 10m 在室内等于没雾、全近白）。
        // 走动轮：位姿优先用 10Hz EMA 平滑通道（pose），点云仍是
        // 2Hz 快照；pose 还没来才退回快照位姿。21:04 走动真存档
        // (738910 点/275 轨迹/137s) 离线定版：后退 1.4m 升高 0.85m
        // 俯角约 13°、横向视场 50°、纵向焦距 x1.85 填高窄面板
        // (旧 44°/x1.35 上部约三成黑空、近墙糊边)。
        var fwd2 = pose?.forward ?? state.forward
        if simd_length(fwd2) < 0.1 { fwd2 = state.demoForward }
        if simd_length(fwd2) < 0.1 { fwd2 = SIMD2<Float>(0, -1) }
        fwd2 = simd_normalize(fwd2)
        let fwd = SIMD3<Float>(fwd2.x, 0, fwd2.y)
        let cam = pose?.camera ?? state.camera
        let back: Float = state.isObject ? 0.7 : 1.4
        let eye = cam - fwd * back + SIMD3<Float>(0, state.isObject ? 0.4 : 0.85, 0)
        let target = cam + fwd * (state.isObject ? 1.5 : 4)
            + SIMD3<Float>(0, state.isObject ? -0.3 : -0.5, 0)
        let f = simd_normalize(target - eye)
        let r = simd_normalize(simd_cross(f, SIMD3<Float>(0, 1, 0)))
        let u = simd_cross(r, f)
        let focal = Double(size.width) / 2 / tan(25.0 * Double.pi / 180)
        let focalY = focal * 1.85
        let centreX = Double(size.width) / 2
        let centreY = Double(size.height) * 0.41
        func project(_ p: SIMD3<Float>) -> (pt: CGPoint, z: Float)? {
            let rel = p - eye
            let z = simd_dot(rel, f)
            guard z > 0.2 else { return nil }
            return (CGPoint(x: centreX + focal * Double(simd_dot(rel, r) / z),
                            y: centreY - focalY * Double(simd_dot(rel, u) / z)), z)
        }
        // 点绘：8 档深度雾 x 真彩 4^3 量化分桶批量填充，远桶先画；
        // 点径随透视。真彩先提亮（查表免逐点 pow），量化只为分桶，
        // 颜色口径与离线定版渲染一致（真彩/青白各半 + 雾混灰）。
        var buckets: [Int: Path] = [:]
        for point in state.demoPoints {
            let rel = point.position - eye
            let z = simd_dot(rel, f)
            guard z > 0.45 else { continue }
            // 天花板遮挡：虚拟相机上方近处的高点裁掉，远处保留
            if !state.isObject, point.position.y > cam.y + 0.7, z <= 1.6 {
                continue
            }
            let x = centreX + focal * Double(simd_dot(rel, r) / z)
            let y = centreY - focalY * Double(simd_dot(rel, u) / z)
            guard x > -6, x < Double(size.width) + 6,
                  y > -6, y < Double(size.height) + 6 else { continue }
            let dist = simd_distance(point.position, cam)
            let fog = min(1.0, max(0.0, Double(dist - 0.4) / 4.5))
            let band = min(7, Int(fog * 8))
            let qr = min(3, Int(Self.demoBrighten[Int(point.color.x)] * 4))
            let qg = min(3, Int(Self.demoBrighten[Int(point.color.y)] * 4))
            let qb = min(3, Int(Self.demoBrighten[Int(point.color.z)] * 4))
            // 近墙压暗：距真相机 <0.7m 的点分三档压暗，走动贴墙时
            // 不再糊成白团盖住远处（离线走动序列验证）
            let nearIdx = dist < 0.45 ? 0 : (dist < 0.7 ? 1 : 2)
            let key = (((band * 4 + qr) * 4 + qg) * 4 + qb) * 3 + nearIdx
            let side = min(1.9, max(0.7, 1.9 / Double(z)))
            var path = buckets[key] ?? Path()
            path.addRect(CGRect(x: x - side / 2, y: y - side / 2,
                                width: side, height: side))
            buckets[key] = path
        }
        for key in buckets.keys.sorted(by: >) {
            let nearIdx = key % 3
            let colourKey = key / 3
            let band = colourKey / 64
            let fog = (Double(band) + 0.5) / 8
            let tc = [Double((colourKey / 16) % 4), Double((colourKey / 4) % 4),
                      Double(colourKey % 4)].map { ($0 + 0.5) / 4 }
            // 青白近端压低、真彩权重提到 0.6：旧各半+近端 0.94
            // 把白墙/木地板全洗成近白，分不清材质（走动轮）
            let mono = [0.62 + (0.26 - 0.62) * fog,
                        0.82 + (0.30 - 0.82) * fog,
                        0.88 + (0.32 - 0.88) * fog]
            let far = [0.26, 0.30, 0.32]
            let nearScale = [0.4, 0.7, 1.0][nearIdx]
            let rgb = (0..<3).map {
                min(1.0, (0.6 * tc[$0] + 0.4 * mono[$0]) * (1 - 0.55 * fog)
                    + far[$0] * 0.55 * fog) * nearScale
            }
            context.fill(buckets[key]!, with: .color(Color(
                red: rgb[0], green: rgb[1], blue: rgb[2])))
        }
        let cyan = Color(red: 0, green: 0.78, blue: 0.90)
        // 轨迹青线
        var trailPath = Path()
        var previous: SIMD3<Float>?
        // 轨迹只画最近 80 个样点：全程轨迹走动久了满屏青线横穿
        // 点云（21:04 存档 275 点实测），截尾后只作来路提示
        for p in state.demoTrail.suffix(80) {
            guard let pr = project(p) else { previous = nil; continue }
            if let prev = previous, simd_distance(p, prev) <= 1.5 {
                trailPath.addLine(to: pr.pt)
            } else {
                trailPath.move(to: pr.pt)
            }
            previous = p
        }
        context.stroke(trailPath, with: .color(cyan.opacity(0.55)), lineWidth: 1.4)
        // 视锥线框：相机点向前 1.1m 的小梯形（旧 2.3m 在窄面板上
        // 横穿整个画面、比点云还抢戏；淡化缩小，只作朝向提示）
        if let apex = project(cam) {
            let right3 = SIMD3<Float>(-fwd.z, 0, fwd.x)
            let corners = [cam + fwd * 0.8 - right3 * 0.32 + SIMD3<Float>(0, 0.22, 0),
                           cam + fwd * 0.8 + right3 * 0.32 + SIMD3<Float>(0, 0.22, 0),
                           cam + fwd * 0.8 + right3 * 0.32 - SIMD3<Float>(0, 0.22, 0),
                           cam + fwd * 0.8 - right3 * 0.32 - SIMD3<Float>(0, 0.22, 0)]
            var frustum = Path()
            for corner in corners {
                if let pr = project(corner) {
                    frustum.move(to: apex.pt); frustum.addLine(to: pr.pt)
                }
            }
            let projectedCorners = corners.compactMap { project($0)?.pt }
            if projectedCorners.count == 4 {
                frustum.move(to: projectedCorners[0])
                for pt in projectedCorners.dropFirst() { frustum.addLine(to: pt) }
                frustum.closeSubpath()
            }
            context.stroke(frustum, with: .color(cyan.opacity(0.4)), lineWidth: 1.0)
            // 菱形标记 + 竖杆到地面
            let sortedY = state.demoPoints.map { $0.position.y }.sorted()
            let floorY = sortedY[min(sortedY.count - 1,
                                     max(0, Int(Double(sortedY.count - 1) * 0.02)))]
            for (index, marker) in markers.enumerated() {
                guard let pr = project(marker) else { continue }
                if let ground = project(SIMD3<Float>(marker.x, floorY, marker.z)) {
                    var stem = Path()
                    stem.move(to: pr.pt); stem.addLine(to: ground.pt)
                    context.stroke(stem, with: .color(.orange.opacity(0.85)),
                                   lineWidth: 1.5)
                }
                var diamond = Path()
                diamond.move(to: CGPoint(x: pr.pt.x, y: pr.pt.y - 7))
                diamond.addLine(to: CGPoint(x: pr.pt.x + 5, y: pr.pt.y))
                diamond.addLine(to: CGPoint(x: pr.pt.x, y: pr.pt.y + 7))
                diamond.addLine(to: CGPoint(x: pr.pt.x - 5, y: pr.pt.y))
                diamond.closeSubpath()
                context.fill(diamond, with: .color(.orange))
                context.draw(Text("\(index + 1)").font(.system(size: 9, weight: .bold))
                                .foregroundColor(.orange),
                             at: CGPoint(x: pr.pt.x + 11, y: pr.pt.y))
            }
            context.fill(Path(ellipseIn: CGRect(x: apex.pt.x - 5, y: apex.pt.y - 5,
                                                width: 10, height: 10)),
                         with: .color(Color(red: 0.71, green: 0.94, blue: 0.98)))
            context.stroke(Path(ellipseIn: CGRect(x: apex.pt.x - 5, y: apex.pt.y - 5,
                                                  width: 10, height: 10)),
                           with: .color(cyan), lineWidth: 2)
        }
    }
}

/// 演示分屏底部四张数据卡：数字全真（楼层认不准写识别中，
/// 覆盖是相对启发式不报百分比，轨迹时长按引导轨迹首末时间戳）
private struct DemoDataCards: View {
    let state: ScanGuidanceState?
    let densePointCount: Int
    let feedbackKind: ScanFeedbackKind
    let feedback: String

    var body: some View {
        HStack(spacing: 6) {
            card(title: "楼层 / 高度", value: floorValue, detail: heightDetail)
            card(title: "稠密点", value: "\(densePointCount)", detail: "激光雷达实测")
            card(title: "轨迹", value: durationValue, detail: trailDetail)
            card(title: "状态", value: statusValue, detail: statusDetail)
        }
    }

    private func card(title: String, value: String, detail: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.caption2).foregroundColor(.white.opacity(0.7))
            Text(value).font(.subheadline.weight(.bold)).lineLimit(1)
                .minimumScaleFactor(0.7)
            Text(detail).font(.caption2).foregroundColor(.white.opacity(0.85))
                .lineLimit(1).minimumScaleFactor(0.7)
        }
        .foregroundColor(.white)
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 8)
        .padding(.vertical, 7)
        .background(Color.black.opacity(0.78),
                    in: RoundedRectangle(cornerRadius: 10))
    }

    private var floorValue: String {
        guard let state else { return "识别中" }
        if state.isObject { return "扫物件" }
        guard state.floorsRecognised, !state.floors.isEmpty else { return "识别中" }
        if let current = state.currentFloorIndex {
            return "相对第 \(current + 1) 层"
        }
        return "楼层之间"
    }

    private var heightDetail: String {
        guard let state else { return "相对起点 -- 米" }
        let recognised = state.floorsRecognised && !state.floors.isEmpty
        let floors = recognised ? "已识别 \(state.floors.count) 层 · " : ""
        return "\(floors)\(String(format: "%+.1f", state.relativeHeight)) 米"
    }

    private var durationValue: String {
        guard let state, state.demoDuration > 0 else { return "0:00" }
        let total = Int(state.demoDuration.rounded())
        return String(format: "%d:%02d", total / 60, total % 60)
    }

    private var trailDetail: String {
        guard let state else { return "轨迹点 0" }
        return "轨迹点 \(state.demoTrail.count)"
    }

    private var statusValue: String {
        if feedbackKind == .tracking { return "跟踪异常" }
        guard let state, let current = state.currentFloorIndex,
              state.floors.indices.contains(current) else {
            return feedbackKind == .normal ? "跟踪正常" : "扫描中"
        }
        return state.floors[current].label
    }

    private var statusDetail: String {
        feedback.isEmpty ? "扫描正常" : feedback
    }
}

/// 楼层进度条（2026-12-15）：相对起点高度 + 保守认层。认不准只说
/// 识别中；覆盖是 10cm 格数的相对启发式，不报整层百分比。
private struct ScanFloorProgressView: View {
    let state: ScanGuidanceState

    var body: some View {
        VStack(spacing: 2) {
            Text(headline).font(.caption.weight(.semibold))
            if !state.floors.isEmpty {
                Text(state.floors.map { "相对\($0.index + 1)层 \($0.label)" }
                        .joined(separator: " · "))
                    .font(.caption2)
                    .multilineTextAlignment(.center)
                    .lineLimit(3)
            }
        }
        .foregroundColor(.white)
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(Color.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 12))
    }

    private var headline: String {
        let height = String(format: "%+.1f", state.relativeHeight)
        if state.isObject { return "相对起点 \(height) 米" }
        guard state.floorsRecognised, !state.floors.isEmpty else {
            return "相对起点 \(height) 米 · 楼层识别中"
        }
        if let current = state.currentFloorIndex {
            return "相对起点 \(height) 米 · 已识别 \(state.floors.count) 层 · 当前相对第 \(current + 1) 层"
        }
        return "相对起点 \(height) 米 · 已识别 \(state.floors.count) 层 · 在楼层之间"
    }
}

/// 蓝格瞬态叠加：刚转过来还没收进去的可收表面。过期 0.35 秒、
/// 尺寸对不上整帧不画；不是查漏清单（收进去就消失）。
private struct ScanBlueGridView: View {
    let frame: ScanBlueGridFrame

    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.1)) { _ in
            GeometryReader { geometry in
                if ProcessInfo.processInfo.systemUptime - frame.timestamp
                        <= ScanGuidanceConfig.blueLifetime,
                   abs(geometry.size.width - frame.viewportSize.width) < 1,
                   abs(geometry.size.height - frame.viewportSize.height) < 1 {
                    Canvas { context, size in
                        for cell in frame.cells {
                            let rect = YOLOFrameGeometry.displayRect(
                                sensorNormalized: cell, transform: frame.displayTransform,
                                viewport: size)
                            guard rect.intersects(CGRect(origin: .zero, size: size)) else { continue }
                            context.fill(Path(rect), with: .color(Color.blue.opacity(0.18)))
                            context.stroke(Path(rect), with: .color(Color.blue.opacity(0.75)),
                                           lineWidth: 1)
                        }
                    }
                }
            }
        }
        .allowsHitTesting(false)
    }
}

/// 角落俯视小地图：本层已覆盖格 + 轨迹 + 当前位置/朝向，固定朝向
/// （X 向右、Z 向下，不是正北），全图自适应。空白不等于真洞。
private struct ScanMiniMapView: View {
    let state: ScanGuidanceState

    var body: some View {
        VStack(spacing: 2) {
            Canvas { context, size in
                draw(context: &context, size: size)
            }
            .frame(width: 124, height: 124)
            Text("本层小地图 · 空白不一定是洞")
                .font(.system(size: 8))
                .foregroundColor(.white.opacity(0.85))
        }
        .padding(6)
        .background(Color.black.opacity(0.62), in: RoundedRectangle(cornerRadius: 12))
    }

    private func draw(context: inout GraphicsContext, size: CGSize) {
        let cell = Double(state.mapCellSize)
        var xs: [Double] = [Double(state.camera.x)]
        var zs: [Double] = [Double(state.camera.z)]
        for c in state.mapCells { xs.append(Double(c.x) * cell); zs.append(Double(c.y) * cell) }
        for p in state.trail { xs.append(Double(p.x)); zs.append(Double(p.z)) }
        let minSpan = state.isObject ? 0.6 : 4.0
        var minX = xs.min() ?? 0, maxX = xs.max() ?? 0
        var minZ = zs.min() ?? 0, maxZ = zs.max() ?? 0
        if maxX - minX < minSpan { let m = (minX + maxX) / 2; minX = m - minSpan / 2; maxX = m + minSpan / 2 }
        if maxZ - minZ < minSpan { let m = (minZ + maxZ) / 2; minZ = m - minSpan / 2; maxZ = m + minSpan / 2 }
        let scale = min(Double(size.width) / (maxX - minX + cell),
                        Double(size.height) / (maxZ - minZ + cell))
        func point(_ x: Double, _ z: Double) -> CGPoint {
            CGPoint(x: (x - minX) * scale, y: (z - minZ) * scale)
        }
        let side = max(1.5, cell * scale)
        for c in state.mapCells {
            let p = point(Double(c.x) * cell, Double(c.y) * cell)
            context.fill(Path(CGRect(x: p.x, y: p.y, width: side, height: side)),
                         with: .color(Color.teal.opacity(0.85)))
        }
        var path = Path()
        var previous: SIMD3<Float>?
        for p in state.trail {
            let pt = point(Double(p.x), Double(p.z))
            // 跳变/换层残段断开，不连假直线
            if let prev = previous, simd_distance(p, prev) <= (state.isObject ? 0.5 : 1.5) {
                path.addLine(to: pt)
            } else {
                path.move(to: pt)
            }
            previous = p
        }
        context.stroke(path, with: .color(.white.opacity(0.9)), lineWidth: 1.5)
        let cam = point(Double(state.camera.x), Double(state.camera.z))
        let forwardLength = simd_length(state.forward)
        if forwardLength > 0.2 {
            let dir = state.forward / forwardLength
            var arrow = Path()
            arrow.move(to: cam)
            arrow.addLine(to: CGPoint(x: cam.x + Double(dir.x) * 14,
                                      y: cam.y + Double(dir.y) * 14))
            context.stroke(arrow, with: .color(.yellow), lineWidth: 2)
        }
        context.fill(Path(ellipseIn: CGRect(x: cam.x - 4, y: cam.y - 4, width: 8, height: 8)),
                     with: .color(.yellow))
    }
}

/// 中心准星（第一批）：距离用 MeshStore 的中心小块 centerDistance
/// （绝不用整帧中位数，背景会拉偏）。灰=无可靠深度，红 <0.35m 或
/// 超量程，黄=临界（0.35–0.50m / 量程 90%–100%，与反馈太远阈值
/// 对齐），绿=中间；约 5cm 迟滞在 UI 层（当前色带扩 5cm 还罩得住
/// 就不换色）防闪色。带距离小字，无深度明说、不编数。数据脉冲：
/// dataPulseToken 变一次，外圈扩散淡出一次（只视觉不震动）。
private struct ScanCrosshairView: View {
    let distance: Float?
    let maxRange: Float
    let pulseToken: Int

    private enum Band { case none, redNear, yellowNear, green, yellowFar, redFar }
    @State private var band: Band = .none

    private var color: Color {
        switch band {
        case .none: return .gray
        case .redNear, .redFar: return .red
        case .yellowNear, .yellowFar: return .yellow
        case .green: return .green
        }
    }

    var body: some View {
        ZStack {
            if pulseToken > 0 {
                ScanPulseRing(color: color).id(pulseToken)
            }
            Circle()
                .stroke(color, lineWidth: 2)
                .frame(width: 44, height: 44)
            ForEach(0..<4, id: \.self) { index in
                Rectangle()
                    .fill(color)
                    .frame(width: 2, height: 10)
                    .offset(y: -31)
                    .rotationEffect(.degrees(Double(index) * 90))
            }
            Circle()
                .fill(color)
                .frame(width: 4, height: 4)
            Text(distance.map { String(format: "%.2f 米", $0) } ?? "无可靠深度")
                .font(.caption2.weight(.medium))
                .foregroundColor(.white)
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(Color.black.opacity(0.45), in: Capsule())
                .fixedSize()
                .offset(y: 46)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .allowsHitTesting(false)
        .onAppear { band = nominalBand }
        .onChange(of: distance) { _, _ in updateBand() }
        .onChange(of: maxRange) { _, _ in band = nominalBand }
    }

    private var nominalBand: Band {
        guard let d = distance, d.isFinite else { return .none }
        if d < 0.35 { return .redNear }
        if d < 0.50 { return .yellowNear }
        if d <= maxRange * 0.9 { return .green }
        if d <= maxRange { return .yellowFar }
        return .redFar
    }

    private func updateBand() {
        guard let d = distance, d.isFinite else { band = .none; return }
        // 5cm 迟滞：当前色带两边各扩 0.05 还罩得住就不换
        let hysteresis: Float = 0.05
        let keeps: Bool
        switch band {
        case .none: keeps = false
        case .redNear: keeps = d < 0.35 + hysteresis
        case .yellowNear: keeps = d >= 0.35 - hysteresis && d < 0.50 + hysteresis
        case .green: keeps = d >= 0.50 - hysteresis && d <= maxRange * 0.9 + hysteresis
        case .yellowFar: keeps = d > maxRange * 0.9 - hysteresis && d <= maxRange + hysteresis
        case .redFar: keeps = d > maxRange - hysteresis
        }
        if !keeps { band = nominalBand }
    }
}

/// 收数据小脉冲的一圈：token 变就换 id 重建，出现即扩散淡出
private struct ScanPulseRing: View {
    let color: Color
    @State private var expanded = false

    var body: some View {
        Circle()
            .stroke(color, lineWidth: 2)
            .frame(width: 44, height: 44)
            .scaleEffect(expanded ? 2.2 : 1.0)
            .opacity(expanded ? 0 : 0.9)
            .onAppear {
                withAnimation(.easeOut(duration: 0.6)) { expanded = true }
            }
    }
}

/// 需要用户拍板的三类确认（共用 ContentView 的一个 .alert）
private enum PendingConfirmation: Identifiable {
    /// 建图没到 .mapped（或读不到状态）仍要保存
    case saveDespiteMapping(ARFrame.WorldMappingStatus?)
    /// 当前有数据，打开存档会清空当前扫描（附点确认那一刻的数据量）
    case openSaved(SavedScanSummary, currentDataText: String)
    case deleteSaved(SavedScanSummary)
    /// 启动发现未完成自动档（上次没手动保存/没清空就退出了）
    case recoverAutoSave(AutoSaveCandidate)
    /// 清空恢复的只读数据（自动档一并删，没导出就找不回来）
    case clearRecovered
    /// 保存结果（成功/无地图降级成功/真失败）：必须弹窗，状态行在
    /// 滚动面板底部，2026-12-15 真机失败原因就是这么没被看见的
    case saveResult(title: String, message: String)

    var id: String {
        switch self {
        case .saveDespiteMapping: return "save"
        case .openSaved(let summary, _): return "open-\(summary.id)"
        case .deleteSaved(let summary): return "delete-\(summary.id)"
        case .recoverAutoSave(let candidate): return "recover-\(candidate.sequence)"
        case .clearRecovered: return "clear-recovered"
        case .saveResult: return "save-result"
        }
    }

    var title: String {
        switch self {
        case .saveDespiteMapping(let status):
            return status == nil ? "读不到建图状态" : "定位地图还没建好"
        case .openSaved: return "打开会清空当前扫描"
        case .deleteSaved: return "删除这条存档？"
        case .recoverAutoSave: return "发现上次的自动档"
        case .clearRecovered: return "清空恢复的数据？"
        case .saveResult(let title, _): return title
        }
    }

    var message: String {
        switch self {
        case .saveDespiteMapping(let status):
            if status == nil {
                return "现在读不到定位地图的建图状态（可能已停止扫描、会话暂停了）。仍要保存的话，会短暂开启相机抓定位地图，不收新点，画面可能短暂变黑，不是重新扫描。抓到了以后也可能认不出位置；抓不到会照样保存点云、轨迹和融合帧，但存档不全：重开不能同坐标续扫、也不能 AR 原位对照（只能看 3D、导 PLY）。想提高认回机会就取消，开始扫描后慢慢环视已扫处，等建图好些再保存。"
            }
            return "定位地图还没建好（当前：\(SharedARSession.worldMappingStatusText(status))）。现在保存会短暂开启相机抓定位地图，不收新点，画面可能短暂变黑，不是重新扫描。抓到了以后也可能认不出位置；抓不到会照样保存点云、轨迹和融合帧，但存档不全：重开不能同坐标续扫、也不能 AR 原位对照（只能看 3D、导 PLY）。想提高认回机会就取消，慢慢环视已扫处，等建图好些再保存。"
        case .openSaved(_, let currentDataText):
            return "当前还有数据（\(currentDataText)）。打开已保存扫描会清空这些当前数据、停下轨迹记录，清空后找不回来；已保存的存档不受影响。要继续吗？"
        case .deleteSaved(let summary):
            if let manifest = summary.manifest {
                return "\(manifest.createdAt.formatted(date: .abbreviated, time: .shortened)) 保存的 \(manifest.pointCount) 个稠密点会一起删掉，删除后找不回来。"
            }
            return "这条读不出来的存档会删掉，删除后找不回来。"
        case .recoverAutoSave(let candidate):
            return "\(candidate.savedAt.formatted(date: .abbreviated, time: .shortened)) 自动保存的扫描还没处理：\(candidate.pointCount) 个稠密点 · \(candidate.mode == .room ? "扫房间" : "扫物件") · 轨迹点 \(candidate.trajectorySampleCount)。恢复后是只读的：可看 3D 点云、导出点云和轨迹；没有定位地图和粗网格，不能接着扫、AR 原位、照片比对、OBJ/USDZ、融合，也不能转「我的扫描」。丢弃会删掉自动档，找不回来。"
        case .clearRecovered:
            return "恢复的点云和手机里的自动档会一起删掉，没导出就找不回来。还没导的话先取消，导出完再清空。"
        case .saveResult(_, let message):
            return message
        }
    }
}

/// fullScreenCover(item:) 的包装（LoadedSavedScan 本身不是 Identifiable）
private struct PresentedSavedScan: Identifiable {
    let id = UUID()
    let loaded: LoadedSavedScan
}

/// 保存流程在界面层发现的问题（中文，直接进状态文字）
private enum SavedScanUIFlowError: LocalizedError {
    case dataChanged
    case noDensePoints
    case colorCountMismatch

    var errorDescription: String? {
        switch self {
        case .dataChanged: return "扫描数据在保存期间变了，这份没存"
        case .noDensePoints: return "稠密点云是空的"
        case .colorCountMismatch: return "稠密点和颜色数量对不上，这份没存"
        }
    }
}

/// 存档缩略图：后台读文件、读不到就显示占位图标，不在列表渲染时同步读盘
private struct SavedScanThumbnailView: View {
    let url: URL?
    @State private var image: UIImage?

    var body: some View {
        Group {
            if let image {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFill()
            } else {
                ZStack {
                    Color.secondary.opacity(0.15)
                    Image(systemName: "cube")
                        .foregroundColor(.secondary)
                }
            }
        }
        .frame(width: 64, height: 64)
        .clipped()
        .cornerRadius(8)
        .task(id: url) {
            image = nil
            guard let url else { return }
            let data = await Task.detached(priority: .utility) { try? Data(contentsOf: url) }.value
            guard !Task.isCancelled, let data else { return }
            image = UIImage(data: data)
        }
    }
}

enum ScanMode { case room, object }

enum ExportFormat {
    case ply, plyCleaned, plyDistanceColored, xyz, obj, usdz, e57, las, pcd, pts

    var label: String {
        switch self {
        case .ply: return "PLY 原始稠密点云"
        case .plyCleaned: return "PLY 清理点云"
        case .plyDistanceColored: return "PLY 距离着色"
        case .xyz: return "XYZ 原始稠密点云"
        case .obj: return "OBJ 网格"
        case .usdz: return "USDZ 模型"
        case .e57: return "E57 点云（BIM）"
        case .las: return "LAS 点云"
        case .pcd: return "PCD 点云（PCL）"
        case .pts: return "PTS 点云"
        }
    }

    /// 灰点比例只对 PLY 类出现（新格式退回网格取色也不算，grayRatio 恒 nil）
    var isPLY: Bool { self == .ply || self == .plyCleaned || self == .plyDistanceColored }

    /// T8：真的写逐点颜色的格式（多半按「导出带颜色」开关，距离
    /// 着色恒写色带），「带颜色」标注只对这些出现；XYZ/OBJ 2026-12-24 起写顶点色；USDZ 不写
    var writesColor: Bool {
        switch self {
        case .ply, .plyCleaned, .plyDistanceColored, .e57, .las, .pcd, .pts, .xyz, .obj: return true
        case .usdz: return false
        }
    }
}

/// 导出记录（只在本次打开 App 期间保留，退出 App 后清空；持久化放后续版本）
struct ScanRecord: Identifiable {
    let id = UUID()
    let name: String
    let date: Date
    let detail: String
    let urls: [URL]
}

/// 系统分享（存文件 / AirDrop），多个文件（轨迹包、叠加包用）
struct ShareSheetMulti: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ vc: UIActivityViewController, context: Context) {}
}

/// 设置页：扫描/识别/轨迹/数据集/导出全部设置类开关都在这里
/// （2026-12-12 从主页搬入，绑定与持久化键不变），外加细诊断
struct SettingsView: View {
    @ObservedObject var trajectoryStore: TrajectoryStore
    @ObservedObject var meshStore: MeshStore
    @ObservedObject var arDiagnostics: ARDiagnostics
    @Binding var pointCloud: Bool
    @Binding var exportColor: Bool
    @Binding var objectRecognition: Bool
    @Binding var floorProgress: Bool
    @Binding var miniMap: Bool
    @Binding var blueGrid: Bool
    @Binding var demoSplit: Bool
    var trajectoryRecording: Binding<Bool>
    var datasetRecording: Binding<Bool>
    var isScanDataLocked: Bool
    var confidenceBinding: Binding<Bool>
    var depthFillBinding: Binding<Bool>
    var isScanning: Bool
    @State private var depthFillShareURLs: [URL] = []
    @State private var showDepthFillShare = false
    @State private var depthFillExportError = ""
    @AppStorage("sharp.serverURL") private var sharpServerURL = ""
    @AppStorage("sharp.token") private var sharpToken = ""
    @Environment(\.dismiss) private var dismiss

    init(trajectoryStore: TrajectoryStore, meshStore: MeshStore,
         arDiagnostics: ARDiagnostics,
         pointCloud: Binding<Bool>, exportColor: Binding<Bool>,
         objectRecognition: Binding<Bool>, floorProgress: Binding<Bool>,
         miniMap: Binding<Bool>, blueGrid: Binding<Bool>,
         demoSplit: Binding<Bool>,
         trajectoryRecording: Binding<Bool>,
         datasetRecording: Binding<Bool>,
         isScanDataLocked: Bool,
         confidenceBinding: Binding<Bool>,
         depthFillBinding: Binding<Bool>,
         isScanning: Bool) {
        self.trajectoryStore = trajectoryStore
        self.meshStore = meshStore
        self.arDiagnostics = arDiagnostics
        self._pointCloud = pointCloud
        self._exportColor = exportColor
        self._objectRecognition = objectRecognition
        self._floorProgress = floorProgress
        self._miniMap = miniMap
        self._blueGrid = blueGrid
        self._demoSplit = demoSplit
        self.trajectoryRecording = trajectoryRecording
        self.datasetRecording = datasetRecording
        self.isScanDataLocked = isScanDataLocked
        self.confidenceBinding = confidenceBinding
        self.depthFillBinding = depthFillBinding
        self.isScanning = isScanning
    }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Picker("实时显示", selection: $pointCloud) {
                        Text("线框").tag(false)
                        Text("点云").tag(true)
                    }
                    .pickerStyle(.segmented)
                    Toggle("可信度着色（3D 稠密档）", isOn: confidenceBinding)
                } header: {
                    Text("扫描")
                } footer: {
                    Text("绿=实测（多帧看见无矛盾）、黄=估算（少帧或少量矛盾）、红=猜测（矛盾多或跟踪失效时段出生）；融合/高斯是推断生成。存档没存支持数，整团按估算黄显示。")
                }
                Section {
                    Toggle("YOLO 识别", isOn: $objectRecognition)
                } header: {
                    Text("识别")
                } footer: {
                    Text("COCO 通用类（人/椅子/桌子/电视等），没有墙、门、柜子和工业设备类，工业设备可能认错或认不出；距离是同帧激光雷达实测的可见表面，不是物体中心，不估尺寸。关闭立即停止推理并清除叠加。")
                }
                Section {
                    Toggle("楼层进度", isOn: $floorProgress)
                    Toggle("小地图", isOn: $miniMap)
                    Toggle("蓝格补扫提示", isOn: $blueGrid)
                    Toggle("演示分屏（录宣传片）", isOn: $demoSplit)
                } header: {
                    Text("扫描引导")
                } footer: {
                    Text("楼层是按停留高度认的相对层，不是真楼层号；覆盖偏少/继续补扫是按已扫格数的相对提示，不知道整层面积。小地图空白不一定是洞（弱回波、被挡住也会空白），点小地图可收起。蓝格只提示当前画面刚转过来还没收进去的可收表面，收进去就消失，不是查漏清单；YOLO 识别开着时蓝格自动停，关掉 YOLO 自动回来。演示分屏打开后左半是相机画面、右半黑底点云同向透视同步揭示（真彩混青白、带深度雾）、底部四张数据卡，标记按钮只在本次扫描里钉序号位置，不保存、不做语义识别。")
                }
                Section("轨迹") {
                    Toggle("记录轨迹", isOn: trajectoryRecording)
                        // 恢复只读态开记录会清轨迹，禁掉（存储层也硬挡）
                        .disabled(isScanDataLocked || meshStore.isRecoveredReadOnly)
                    Picker("采样间隔", selection: $trajectoryStore.settings.sampleInterval) {
                        ForEach(TrajectorySettings.SampleInterval.allCases) { interval in
                            Text(interval.rawValue).tag(interval)
                        }
                    }
                    Toggle("记录朝向", isOn: $trajectoryStore.settings.recordOrientation)
                    Picker("导出格式", selection: $trajectoryStore.settings.exportFormat) {
                        ForEach(TrajectorySettings.ExportFormat.allCases) { format in
                            Text(format.rawValue).tag(format)
                        }
                    }
                    Text("采样越密，轨迹文件越大；0.5 秒采样、扫 30 秒约 60 个点")
                        .font(.footnote)
                        .foregroundColor(.secondary)
                }
                Section("数据集") {
                    Toggle("记录数据集（含照片）", isOn: datasetRecording)
                        .disabled(isScanDataLocked)
                    if meshStore.datasetRecording || meshStore.datasetFrameCount > 0
                        || !meshStore.datasetStatus.isEmpty {
                        Text(meshStore.datasetStatus.isEmpty
                             ? "数据集：\(meshStore.datasetFrameCount) 帧"
                             : "数据集：\(meshStore.datasetFrameCount) 帧 · \(meshStore.datasetStatus)")
                            .font(.footnote)
                            .foregroundColor(.secondary)
                    }
                }
                Section("导出") {
                    Toggle("导出带颜色", isOn: $exportColor)
                    Text("保存扫描到「我的扫描」，以后能重新打开 AR 对照和融合模型；存稠密点云、融合关键帧（照片/深度）、定位地图、轨迹、标注和缩略图，不含粗网格和数据集")
                        .font(.footnote)
                        .foregroundColor(.secondary)
                }
                Section("坐标系") {
                    Button("重置原点") { trajectoryStore.resetOrigin() }
                    Text("原点默认是开始记录时的位置；重置后，以下一次采样位置为新原点")
                        .font(.footnote)
                        .foregroundColor(.secondary)
                    Text("坐标用 ARKit 世界轴，只减掉原点的平移、不跟着手机起始朝向旋转：+Y 竖直向上，高度就是相对原点的高度；X/Z 是水平面，方向由开始扫描时的世界坐标定，不是正北。")
                        .font(.footnote)
                        .foregroundColor(.secondary)
                }
                Section {
                    Toggle("Depth Pro 2 补洞（估算层）", isOn: depthFillBinding)
                    if depthFillBinding.wrappedValue {
                        Button(meshStore.depthFillBusy
                               ? "补洞推理中…" : "用最新关键帧补一帧") {
                            meshStore.runDepthFill()
                        }
                        .disabled(meshStore.depthFillBusy || isScanning
                                  || isScanDataLocked
                                  || meshStore.fusionFrameCount == 0)
                        if meshStore.depthFillPointCount > 0 {
                            Button("单独导出估算层 PLY") {
                                do {
                                    let url = try Exporters.exportDepthFillPLY(
                                        meshStore: meshStore)
                                    depthFillShareURLs = [url]
                                    depthFillExportError = ""
                                    showDepthFillShare = true
                                } catch {
                                    depthFillExportError =
                                        "导出失败：\(error.localizedDescription)"
                                }
                            }
                            Button("清除估算层", role: .destructive) {
                                meshStore.clearDepthFill()
                            }
                        }
                        Text(meshStore.depthFillStatus)
                            .font(.footnote).foregroundColor(.secondary)
                        if !depthFillExportError.isEmpty {
                            Text(depthFillExportError)
                                .font(.footnote).foregroundColor(.red)
                        }
                    }
                } header: {
                    Text("补洞（离线单帧）")
                } footer: {
                    Text("停扫后手动补：拿最新融合关键帧照片跑 Depth Pro 2，深度尺度用同帧激光高置信像素锚定，残差或尺度异常整帧拦截不补；只补激光低置信区、限深 5 米。补出点是估算层（3D 稠密档紫色），不进尺寸测量、不混入默认导出，单独导出文件头会标明估算。关开关即清除估算层。")
                }
                Section {
                    TextField("服务器地址", text: $sharpServerURL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .keyboardType(.URL)
                    SecureField("访问令牌", text: $sharpToken)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                } header: {
                    Text("SHARP增强（离线）")
                } footer: {
                    Text("选一张照片上传到云端 SHARP 生成高斯（约7分钟），瘦身到约20万个回手机看。云端是试用机、2027-03-15到期，断了不影响扫描本体。地址留空用内置地址；隧道重启地址会变，变了在这里改。")
                }
                Section("诊断") {
                    Text(arDiagnostics.text).font(.footnote).foregroundColor(.secondary)
                    Text(meshStore.denseInfo).font(.footnote).foregroundColor(.secondary)
                    Text(meshStore.meshDiagnostics).font(.footnote).foregroundColor(.secondary)
                    if !meshStore.gateDiagnostics.isEmpty {
                        Text(meshStore.gateDiagnostics).font(.footnote).foregroundColor(.secondary)
                    }
                    Text(meshStore.fusionStatus.isEmpty
                         ? "融合关键帧：\(meshStore.fusionFrameCount) 帧（激光雷达几何+照片贴图）"
                         : meshStore.fusionStatus)
                        .font(.footnote).foregroundColor(.secondary)
                }
            }
            .navigationTitle("设置")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") { dismiss() }
                }
            }
            .sheet(isPresented: $showDepthFillShare) {
                ShareSheetMulti(items: depthFillShareURLs)
            }
        }
    }
}
