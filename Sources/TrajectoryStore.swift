import ARKit
import AVFoundation
import Combine
import SceneKit
import simd
import SwiftUI

/// 轨迹采样设置（设置页可改）
struct TrajectorySettings {
    /// 采样间隔：nil = 每帧都记
    enum SampleInterval: String, CaseIterable, Identifiable {
        case everyFrame = "每帧"
        case tenth = "0.1 秒"
        case half = "0.5 秒"
        case one = "1 秒"
        var id: String { rawValue }
        var seconds: Double? {
            switch self {
            case .everyFrame: return nil
            case .tenth: return 0.1
            case .half: return 0.5
            case .one: return 1.0
            }
        }
    }

    enum ExportFormat: String, CaseIterable, Identifiable {
        case tum = "TUM"
        case json = "JSON"
        var id: String { rawValue }
    }

    var sampleInterval: SampleInterval = .half
    var recordOrientation: Bool = true
    var exportFormat: ExportFormat = .tum
}

/// 一个轨迹采样点：时间戳 + 相对原点的位置 + 朝向四元数，
/// 外加展示模式要的世界坐标和朝向有效性（2026-12-13 第一批前置）。
/// 相对位置/四元数口径和 TUM/JSON 导出一字不变；新字段只进存档。
struct TrajectorySample {
    let timestamp: TimeInterval
    let position: SIMD3<Float>
    let quaternion: simd_quatf
    /// 采样时相机的 AR 世界坐标（没减记录起点，和稠密点/标注同一坐标系）。
    /// nil = 旧存档没存过（起点平移找不回来，不能猜）或采样时坐标不是有限数
    let worldPosition: SIMD3<Float>?
    /// quaternion 能不能当真朝向用：关了记录朝向（四元数是恒等）或采样时
    /// 跟踪不正常为 false，展示飞行那时看场景中心、不拿假朝向飞
    let orientationValid: Bool

    /// 显式 init 给新字段默认值（let 带默认值就不进成员 init 了）：
    /// 旧构造点只传前三项照常编译
    init(timestamp: TimeInterval, position: SIMD3<Float>, quaternion: simd_quatf,
         worldPosition: SIMD3<Float>? = nil, orientationValid: Bool = true) {
        self.timestamp = timestamp
        self.position = position
        self.quaternion = quaternion
        self.worldPosition = worldPosition
        self.orientationValid = orientationValid
    }
}

/// 记录轨迹：扫描时按采样间隔收相机位姿；导出 TUM / JSON；回放画轨迹线。
/// 坐标系：原点默认是开始记录时的相机位置（扫描起点为原点），设置页可一键重置。
final class TrajectoryStore: ObservableObject {
    /// 设置页在主线程改；init 里订阅 $settings 同步把一份镜像写进锁里，record 和
    /// 后台导出的 snapshot() 只读锁内镜像，不跨线程碰 @Published 本体（H2）。
    /// 不用 didSet：@Published 的 didSet 在某些写入路径（如经投影/Binding 改）不保证触发，
    /// $settings 的 publisher 每次赋值都同步发新值（willSet 时机，传的就是新值）。
    @Published var settings = TrajectorySettings()
    @Published private(set) var isRecording = false
    @Published private(set) var sampleCount = 0
    @Published private(set) var lastPosition: SIMD3<Float>?

    /// 只在锁下访问（H2）：外面要数据一律走 snapshot()，不再直接读数组
    private var samples: [TrajectorySample] = []
    private var origin: simd_float4x4 = matrix_identity_float4x4
    private var pendingOriginCapture = false
    private var lastSampleTime: TimeInterval = 0
    private let lock = NSLock()
    /// 锁内镜像（H2）：mirroredSettings 由 $settings 订阅同步（初始值与 settings 同为默认）；
    /// mirroredRecording 是“在不在记”的权威状态，开始/停止时在锁下同步改，
    /// @Published isRecording 只是随后派回主线程给 UI 看的副本。
    private var mirroredSettings = TrajectorySettings()
    private var mirroredRecording = false
    /// 已保存 AR 打开期间的临时挂起：只挡采样，不改用户偏好/开关；
    /// 关掉存档或打开失败就恢复，下次真扫描按偏好继续记。
    private var suspendedForSavedScan = false
    /// 跟踪失效缺口（2026-12-24）：失效期间只记缺口、不记原始位置
    /// （旧逻辑把原点重置后的假位置记进轨迹，回放轨迹飞出去）。
    /// 缺口在 samples 里表现为时间不连续，回放按断段画。
    private var trackingGapCountStorage = 0
    private var inTrackingGap = false
    var trackingGapCount: Int {
        lock.lock(); defer { lock.unlock() }; return trackingGapCountStorage
    }
    /// 崩溃恢复的只读态（2026-12-14）：恢复的轨迹是旧坐标系的，
    /// 不采样新点、手动开记录也不许把恢复轨迹清掉；reset() 解除。
    private var recoveredReadOnly = false
    private var settingsCancellable: AnyCancellable?

    init() {
        // 恢复持久化设置：设置页三项 + 记录轨迹偏好。启动时 samples 本来
        // 就是空的，这里不清任何已有数据；偏好为开只把采集武装好并等
        // 第一帧真扫描定原点（Coordinator 只在 isScanningNow 时转发帧，
        // 路线/AR 页开着会话也不会提前定错原点）。
        let restoredSettings = AppPreferences.trajectorySettings
        settings = restoredSettings
        mirroredSettings = restoredSettings
        let restoredRecording = AppPreferences.trajectoryRecording
        mirroredRecording = restoredRecording
        isRecording = restoredRecording
        pendingOriginCapture = restoredRecording
        // 赋值线程（主线程）上同步更新锁内镜像；本类从不在持锁时改 settings，不会自死锁
        settingsCancellable = $settings.sink { [weak self] newSettings in
            guard let self = self else { return }
            self.lock.lock()
            self.mirroredSettings = newSettings
            self.lock.unlock()
            AppPreferences.trajectorySettings = newSettings
        }
    }

    /// 用户手动打开：偏好落盘，并按旧语义清掉已有轨迹、下一帧真扫描定新原点
    func startRecording() {
        lock.lock()
        // 恢复只读态：开记录会按旧语义清掉已有轨迹，恢复数据绝不能
        // 被一个开关抹掉；偏好也不改，清空重扫解除只读后用户再开
        if recoveredReadOnly { lock.unlock(); return }
        lock.unlock()
        AppPreferences.trajectoryRecording = true
        lock.lock()
        samples.removeAll()
        lastSampleTime = 0
        trackingGapCountStorage = 0
        inTrackingGap = false
        // 下一帧相机位置记为原点（扫描起点为原点）
        pendingOriginCapture = true
        mirroredRecording = true
        lock.unlock()
        DispatchQueue.main.async {
            self.isRecording = true
            self.sampleCount = 0
        }
    }

    /// 用户手动关闭：偏好落盘。存档 AR 不走这里（见 suspendForSavedScan），
    /// 免得临时停采把用户开关永久关掉。
    func stopRecording() {
        AppPreferences.trajectoryRecording = false
        lock.lock()
        mirroredRecording = false
        lock.unlock()
        DispatchQueue.main.async { self.isRecording = false }
    }

    /// 打开已保存 AR 前临时挂起采样（存档坐标系的帧不能进当前轨迹）；
    /// 不动偏好和开关显示。保存取图期间 Coordinator 本就挡帧，无需另挂。
    func suspendForSavedScan() {
        lock.lock()
        suspendedForSavedScan = true
        lock.unlock()
    }

    /// 存档 AR 关掉/打开失败后恢复：偏好为开就重新武装，下一帧真扫描
    /// 定新原点（打开存档时轨迹已 reset 清空，不会接上旧坐标）。
    func resumeAfterSavedScan() {
        lock.lock()
        suspendedForSavedScan = false
        if mirroredRecording && samples.isEmpty { pendingOriginCapture = true }
        lock.unlock()
    }

    /// 每帧由 ScannerView 的 Coordinator 转发调用。
    /// 注意：SharedARSession 的 delegateQueue 是 Apple 默认的主队列（L1），本函数在主线程跑；
    /// 但导出的 snapshot() 在后台读，所以 samples / 原点 / 镜像仍一律在锁下访问（H2）。
    /// 锁只罩住采样这点轻活（算个位置、append 一个点），不卡预览。
    /// correctedTransform：MeshStore 跳变校正后的位姿（与点云同坐标系）；
    /// 不传则用原始位姿（旧调用方）。跳变帧须先 ingestDepth 更新校正再记。
    func record(frame: ARFrame, correctedTransform: simd_float4x4? = nil) {
        lock.lock()
        defer { lock.unlock() }
        guard mirroredRecording, !suspendedForSavedScan, !recoveredReadOnly else { return }
        // 跟踪失效只记缺口：不采样、不定原点，恢复后第一帧立即采样，
        // samples 时间不连续即缺口（回放断段、展示飞行按间隔断段）
        guard frame.camera.trackingState == .normal else {
            if !inTrackingGap {
                inTrackingGap = true
                trackingGapCountStorage += 1
            }
            return
        }
        inTrackingGap = false
        let cfg = mirroredSettings
        let now = frame.timestamp
        if let interval = cfg.sampleInterval.seconds {
            guard now - lastSampleTime >= interval else { return }
        }
        let effectiveTransform = correctedTransform ?? frame.camera.transform
        if pendingOriginCapture {
            origin = effectiveTransform
            pendingOriginCapture = false
        }
        // 只减原点平移、保留 ARKit 世界轴（+Y 竖直向上）。之前乘 inverse(原点相机位姿)
        // 等于把轨迹转进起始相机坐标系：竖屏下相机 X 朝下、Y 朝右，高度跑到 X 轴上，
        // 轨迹整体躺倒、等高线无从谈起（2026-12-12 爬楼轨迹截图后修）。朝向同理用世界轴。
        let relative = effectiveTransform
        let position = SIMD3<Float>(relative.columns.3.x - origin.columns.3.x,
                                    relative.columns.3.y - origin.columns.3.y,
                                    relative.columns.3.z - origin.columns.3.z)
        let quaternion: simd_quatf
        if cfg.recordOrientation {
            // Swift 的 SIMD4 没有 .xyz 取分量，逐个取 x/y/z 拼 SIMD3
            let rotation = simd_float3x3(
                SIMD3<Float>(relative.columns.0.x, relative.columns.0.y, relative.columns.0.z),
                SIMD3<Float>(relative.columns.1.x, relative.columns.1.y, relative.columns.1.z),
                SIMD3<Float>(relative.columns.2.x, relative.columns.2.y, relative.columns.2.z))
            quaternion = simd_quatf(rotation)
        } else {
            quaternion = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        }
        // 世界坐标原样记（减起点之前）：中途重置原点只影响相对位置，
        // 世界坐标和点云永远同一坐标系，展示模式靠它对齐。跟踪失效
        // 已在入口只记缺口不采样（2026-12-24），到这里跟踪必正常；
        // 关了记录朝向四元数是恒等，朝向标无效。坐标不是有限数
        // 就记 nil（相对位置那时同样是坏数，保存层本来就会整份拒绝）。
        let world = SIMD3<Float>(relative.columns.3.x, relative.columns.3.y, relative.columns.3.z)
        samples.append(TrajectorySample(
            timestamp: now, position: position, quaternion: quaternion,
            worldPosition: (world.x.isFinite && world.y.isFinite && world.z.isFinite) ? world : nil,
            orientationValid: cfg.recordOrientation))
        lastSampleTime = now
        let count = samples.count
        DispatchQueue.main.async {
            self.sampleCount = count
            self.lastPosition = position
        }
    }

    /// 设置页“一键重置原点”：以下一次采样位置为新原点，之后采样的点都相对新原点
    func resetOrigin() {
        lock.lock()
        pendingOriginCapture = true
        lock.unlock()
    }

    func reset() {
        lock.lock()
        recoveredReadOnly = false
        samples.removeAll()
        lastSampleTime = 0
        trackingGapCountStorage = 0
        inTrackingGap = false
        // 清空后下一次采样重新定原点（否则新轨迹还相对旧原点，会整体偏移）
        pendingOriginCapture = true
        lock.unlock()
        DispatchQueue.main.async {
            self.sampleCount = 0
            self.lastPosition = nil
        }
    }

    /// 导出（后台队列）/ 回放用（H2）：samples 与设置在同一把锁下一起快照，
    /// 两者是同一时刻的；数组是值类型拷贝，拿到手之后记录再 append 也不影响这份。
    func snapshot() -> (samples: [TrajectorySample], settings: TrajectorySettings) {
        lock.lock()
        defer { lock.unlock() }
        return (samples, mirroredSettings)
    }

    /// 自动保存的便宜变化探针：条数 + 末点时间戳（只增不改的数组，
    /// 这两个对得上就没变；重置原点只影响之后的采样，旧采样不动）
    func autosaveProbe() -> (count: Int, lastTimestamp: TimeInterval?) {
        lock.lock(); defer { lock.unlock() }
        return (samples.count, samples.last?.timestamp)
    }

    /// 崩溃恢复注入（2026-12-14）：恢复轨迹进现有的回放/轨迹导出
    /// 路径。原点找不回来也不用找——采样里相对位置和世界坐标都存了；
    /// 只读态下不采样，所以 pendingOriginCapture 怎么设都不会被消费，
    /// reset() 时照旧重新武装。开关偏好不动。
    func restoreRecoveredSamples(_ restored: [TrajectorySample]) {
        lock.lock()
        recoveredReadOnly = true
        samples = restored
        lastSampleTime = restored.last?.timestamp ?? 0
        let count = samples.count
        let last = samples.last?.position
        lock.unlock()
        DispatchQueue.main.async {
            self.sampleCount = count
            self.lastPosition = last
        }
    }
}

/// 轨迹回放页（2026-12-22 合并）：原来的「自动地图」和「三维轨迹」
/// 合成一个「分层渐进」——各层地图按真实高度叠放、回放走到哪层亮哪层，
/// 三维轨迹线（按高度着色）、每 1 米等高线框、地面 1 米网格、右侧逐米
/// 标尺都在同一张画布上，不再一页平面转圈、一页全程全显；「回环校正」
/// 保留不动。下面是播放/暂停 + 进度条 + 时间，共用同一个 playTime；
/// 右上角“完成”退出。
struct TrajectoryReplayView: View {
    private enum Mode: String, CaseIterable, Identifiable {
        case layered = "分层渐进"
        case loop = "回环校正"
        var id: String { rawValue }
    }
    /// 初始化时就取快照（H2）：整页只看这一份，不在 onAppear 后再往空状态里塞，
    /// 回放期间就算后台还在记，画面和进度条也不会跟着变。
    private let samples: [TrajectorySample]
    /// 稠密点云只在进页后台建图时取一次快照（cleanedDenseSnapshot），
    /// 不观察、不跟扫描变化；崩溃恢复的只读点云在同一个 MeshStore 里，
    /// 所以恢复档照样能看地图。
    private let meshStore: MeshStore
    @Environment(\.dismiss) private var dismiss
    @State private var mode: Mode = .layered
    /// 建图结果挂在回放页上：切回环再切回来不重建（几十万点只算一次），
    /// 关页时 cancel，后台任务在检查点自己停。
    @StateObject private var autoMapLoader = AutoMapLoader()
    /// 回环结果也挂在回放页上：切走再切回来不重算，关页取消
    @StateObject private var loopModel = LoopClosureModel()
    @State private var isPlaying = false
    @State private var playTime: TimeInterval = 0
    /// 已知尺寸校准（2026-12-22）：1 真层高 / 2 真墙长，值米；
    /// 初值从偏好恢复，应用后重建分层并落盘
    @State private var calibrationKind: Int
    @State private var calibrationText: String

    init(store: TrajectoryStore, meshStore: MeshStore) {
        samples = store.snapshot().samples
        self.meshStore = meshStore
        let saved = AppPreferences.calibration
        _calibrationKind = State(initialValue: saved.kind == 2 ? 2 : 1)
        _calibrationText = State(initialValue: saved.value > 0
                                 ? String(format: "%.2f", saved.value) : "")
    }

    private var duration: TimeInterval {
        guard samples.count >= 2 else { return 0 }
        return samples.last!.timestamp - samples.first!.timestamp
    }

    private func applyCalibration() {
        guard let value = Double(calibrationText.replacingOccurrences(of: ",", with: ".")),
              (0.5...30).contains(value) else { return }
        AppPreferences.calibration = (calibrationKind, value)
        autoMapLoader.restart(samples: samples, meshStore: meshStore,
                              calibration: (calibrationKind, value))
    }

    /// 回放计时器必须放 @State：放 let 的话，View 结构体每次刷新都重建、
    /// 计时器跟着重建、永远攒不够 0.05 秒就播不动。@State 只建一次。
    @State private var timer = Timer.publish(every: 0.05, on: .main, in: .common).autoconnect()
    /// B2：按真实时间播——开始播放的时刻 + 起始 playTime，tick 时按真实流逝算，
    /// 不再每次 += 0.05 累加（累加会漂移，且到末尾自动回 0 循环，和按钮逻辑矛盾）
    @State private var playStartDate: Date?
    @State private var playStartTime: TimeInterval = 0

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                if samples.count < 2 {
                    ContentUnavailableView("轨迹点太少", systemImage: "point.topleft.down.curvedto.point.bottomright.up",
                                           description: Text("先扫一段再回来回放"))
                } else {
                    Picker("回放方式", selection: $mode) {
                        ForEach(Mode.allCases) { Text($0.rawValue).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .padding(.horizontal)
                    .padding(.vertical, 8)
                    if mode == .layered {
                        HStack(spacing: 8) {
                            Text("已知尺寸校准").font(.caption)
                            Picker("校准类型", selection: $calibrationKind) {
                                Text("真层高").tag(1)
                                Text("真墙长").tag(2)
                            }
                            .pickerStyle(.segmented).frame(width: 150)
                            TextField("米", text: $calibrationText)
                                .keyboardType(.decimalPad)
                                .textFieldStyle(.roundedBorder)
                                .frame(width: 76)
                            Button("应用") { applyCalibration() }.font(.caption)
                            Button("清除") {
                                calibrationText = ""
                                AppPreferences.calibration = (0, 0)
                                autoMapLoader.restart(samples: samples, meshStore: meshStore,
                                                      calibration: (0, 0))
                            }.font(.caption)
                        }
                        .padding(.horizontal)
                        .foregroundColor(AutoMapStyle.text)
                    }
                    if mode == .loop {
                        LoopClosureView(model: loopModel, samples: samples, meshStore: meshStore)
                    } else {
                        AutoMapReplayView(loader: autoMapLoader, playTime: playTime)
                    }
                    if mode != .loop {
                    HStack(spacing: 12) {
                        Button {
                            if isPlaying {
                                isPlaying = false
                            } else {
                                // 播完停在末尾；再点播放就从头开始
                                if playTime >= duration { playTime = 0 }
                                playStartTime = playTime
                                playStartDate = Date()
                                isPlaying = true
                            }
                        } label: {
                            Image(systemName: isPlaying ? "pause.fill" : "play.fill")
                                .font(.title2)
                        }
                        Slider(value: $playTime, in: 0...max(duration, 0.01))
                            .tint(mode == .layered ? AutoMapStyle.divider : Color.accentColor)
                        Text("\(String(format: "%.1f", playTime))s / \(String(format: "%.1f", duration))s")
                            .font(.footnote)
                            .foregroundColor(mode == .layered ? AutoMapStyle.text : Color.secondary)
                            .monospacedDigit()
                    }
                    .padding()
                    .foregroundColor(mode == .layered ? AutoMapStyle.text : Color.primary)
                    }
                }
            }
            .background(mode == .layered && samples.count >= 2 ? AutoMapStyle.panel : Color(.systemBackground))
            .preferredColorScheme(mode == .layered ? .dark : nil)
            .onAppear {
                // 进页就后台建图（默认就是地图）；轨迹太少不建
                if samples.count >= 2 {
                    autoMapLoader.start(samples: samples, meshStore: meshStore,
                                        calibration: AppPreferences.calibration)
                }
            }
            .onDisappear { autoMapLoader.cancel(); loopModel.cancel() }
            .navigationTitle("轨迹回放")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") { dismiss() }
                }
            }
            .onReceive(timer) { _ in
                guard isPlaying, duration > 0, let start = playStartDate else { return }
                // 按真实时间算：起始 playTime + 已经过的时间；播到末尾停在末尾，不循环
                let t = playStartTime + Date().timeIntervalSince(start)
                if t >= duration {
                    playTime = duration
                    isPlaying = false
                } else {
                    playTime = t
                }
            }
        }
    }
}

extension SCNGeometry {
    /// 用点列 + 线段下标建一条折线（轨迹回放、路线连线用）
    static func lineStrip(points: [SIMD3<Float>], indices: [UInt32], color: UIColor) -> SCNGeometry {
        var floats: [Float] = []
        floats.reserveCapacity(points.count * 3)
        for p in points { floats.append(contentsOf: [p.x, p.y, p.z]) }
        let vertexData = floats.withUnsafeBytes { Data($0) }
        let source = SCNGeometrySource(data: vertexData, semantic: .vertex, vectorCount: points.count,
                                       usesFloatComponents: true, componentsPerVector: 3,
                                       bytesPerComponent: MemoryLayout<Float>.size, dataOffset: 0,
                                       dataStride: MemoryLayout<Float>.size * 3)
        let indexData = indices.withUnsafeBytes { Data($0) }
        let element = SCNGeometryElement(data: indexData, primitiveType: .line,
                                         primitiveCount: indices.count / 2, bytesPerIndex: 4)
        let geometry = SCNGeometry(sources: [source], elements: [element])
        let material = SCNMaterial()
        material.diffuse.contents = color
        material.lightingModel = .constant
        geometry.materials = [material]
        return geometry
    }
}

/// 水平面 1 米网格（轨迹回放地面、3D 模型页地面共用）：线画在整数米坐标上，
/// 范围取包围盒外扩 1 米；范围过大时步长自动放大，免得线密成一片。
func sceneGridNode(minP: SIMD3<Float>, maxP: SIMD3<Float>, y: Float, color: UIColor) -> SCNNode {
    var step: Float = 1
    while max(maxP.x - minP.x, maxP.z - minP.z) / step > 40 { step *= 2 }
    let x0 = (floor((minP.x - 1) / step)) * step
    let x1 = (ceil((maxP.x + 1) / step)) * step
    let z0 = (floor((minP.z - 1) / step)) * step
    let z1 = (ceil((maxP.z + 1) / step)) * step
    var points: [SIMD3<Float>] = []
    var indices: [UInt32] = []
    func segment(_ a: SIMD3<Float>, _ b: SIMD3<Float>) {
        indices.append(UInt32(points.count)); points.append(a)
        indices.append(UInt32(points.count)); points.append(b)
    }
    var x = x0
    while x <= x1 + 0.001 { segment(SIMD3<Float>(x, y, z0), SIMD3<Float>(x, y, z1)); x += step }
    var z = z0
    while z <= z1 + 0.001 { segment(SIMD3<Float>(x0, y, z), SIMD3<Float>(x1, y, z)); z += step }
    return SCNNode(geometry: SCNGeometry.lineStrip(points: points, indices: indices, color: color))
}

/// 米数标签：文字画成图片贴小平面 + 广告牌约束（永远正对相机）。
/// 不用 SCNText：几何重、朝向还得自己转。
func sceneLabelNode(_ text: String, width: CGFloat) -> SCNNode {
    let size = CGSize(width: 200, height: 72)
    let image = UIGraphicsImageRenderer(size: size).image { _ in
        UIColor.black.withAlphaComponent(0.55).setFill()
        UIBezierPath(roundedRect: CGRect(origin: .zero, size: size), cornerRadius: 16).fill()
        let attrs: [NSAttributedString.Key: Any] = [
            .font: UIFont.systemFont(ofSize: 42, weight: .semibold),
            .foregroundColor: UIColor.white,
        ]
        let s = text as NSString
        let t = s.size(withAttributes: attrs)
        s.draw(at: CGPoint(x: (size.width - t.width) / 2, y: (size.height - t.height) / 2), withAttributes: attrs)
    }
    let plane = SCNPlane(width: width, height: width * 0.36)
    plane.firstMaterial?.diffuse.contents = image
    plane.firstMaterial?.lightingModel = .constant
    plane.firstMaterial?.isDoubleSided = true
    let node = SCNNode(geometry: plane)
    node.constraints = [SCNBillboardConstraint()]
    return node
}

/// 按包围盒对角线算看全的相机距离（竖直视场 60 度、留 15% 余量；
/// 之前按最大边摆位，爬楼那种又高又宽的模型会被裁掉一边）。
func sceneFitDistance(minP: SIMD3<Float>, maxP: SIMD3<Float>) -> Float {
    let radius = max(simd_length(maxP - minP) * 0.5, 0.3)
    return radius / tan(Float.pi / 6) * 1.15
}

// MARK: - 分层渐进回放（2026-12-14 自动地图，2026-12-22 合并三维轨迹）
//
// 原创的经典 ARPG 式「自动地图」看法（第三版配色，2026-12-14 用户
// 嫌第二版彩色搭配太丑、点名黑白或渐变后重做）：等角/菱形投影不变，
// 整体只剩黑、炭灰、银灰和冷白。两种可切换风格共用同一张中性灰
// 预渲染图——「黑白」硬边揭示、平坦干净；「渐变」按距轨迹远近柔和
// 衰减、路线由暗到亮、当前位置一小圈白色柔光，默认渐变。共用一张图
// 是刻意的：大扫描本来就吃内存，换风格不该把地图图内存翻倍。所有
// 图形都是代码现画的（系统字体 + 几何形状 + 程序噪点），不用任何
// 游戏的原图、字体、图标、纹理或素材——这个 App 有合同/商用可能，游戏素材一条不碰。
//
// 口径要说清：黑的地方只是「回放还没走到」，不是实测的未扫区域——
// 揭示范围是轨迹扫过的圆盘（半径 revealRadius），和当时激光雷达
// 真正照到哪无关；界面小字也这么写，不冒充查漏。
//
// 性能：进页后台算一次（楼层平台、墙体栅格、每层一张预渲染等角地图图、
// 抽稀后的轨迹段），回放每帧至多几次裁剪/模糊掩模 + 整图绘制 + 一条
// 不超过 5000 点的路径，绝不逐帧碰几十万原始点、也不逐帧遍历栅格。
// 内存有界：点云快照上限 70 万点且建图完即释放；地图图按层数分像素
// 预算（见 renderMap）；轨迹段和标记都有硬上限。关页取消任务，
// 构建在点云循环和层与层之间查 Task.isCancelled，停了就整份丢弃。
//
// 坐标：稠密点是 AR 世界坐标，所以地图优先用轨迹的世界坐标
// （worldPosition，中途重置原点也不跳）；世界坐标不足八成时点云
// 对不齐、如实降级成只画相对轨迹，绝不猜平移。崩溃恢复的采样和
// 点云都存了世界坐标，恢复只读态走同一条路。

/// 自动地图两种单色风格：黑白干净硬边，渐变按距离衰减（默认）
private enum AutoMapLook: String, CaseIterable, Identifiable {
    case mono = "黑白"
    case gradient = "渐变"
    var id: String { rawValue }
}

private enum AutoMapStyle {
    // 与 hidden_files/automap-v3-2026-12-14/automap_style.py 共用同一组
    // 投影/配色常数；合成预览和真机画布同口径，测试会解析核对。
    // 全部是黑、炭灰、银灰、冷白（只带极轻微冷灰，蓝通道不低于红）。
    /// 等角/菱形投影：u = (x-z)*isoHorizontal，v = (x+z)*isoVertical。
    /// 即俯视转 45°、纵向再压一半（2:1 菱形），单位仍是米。
    static let isoHorizontal = 0.70710678
    static let isoVertical = 0.35355339
    static let tileSize = 1.2
    static let wallOuterPerMetre = 0.098
    static let wallInnerPerMetre = 0.044
    static let monoOpacity = 1.0
    static let gradientOuterOpacity = 0.76
    static let gradientInnerOpacity = 0.40
    static let gradientInnerRadius = 1.65
    static let gradientEdgeBlurMetres = 0.36
    static let gradientInnerBlurMetres = 0.58
    static let gradientWashRadius = 1.5
    static let gradientWashBlurMetres = 0.62
    static let gradientWashOpacity = 0.08
    static let lightOpacity = 0.16
    static let pathBands = 7
    // 以下为 2026-12-22 分层渐进新增，不在 automap_style.py 镜像内：
    // 高度在屏幕上的投影系数（相对地图 scale；1.0 是真轴测，
    // 0.85 让相邻层错得开又不把整栋拉太高）
    static let heightFactor = 0.85
    /// 等高线框的克制青（原三维轨迹等高线同色系，压暗不抢墙线）
    static let contourRGB = (80, 200, 220)
    /// 三维轨迹按每 1 米高度档着色（原三维轨迹同口径，蓝→紫循环）
    static let bandRGBs: [(Int, Int, Int)] = [
        (60, 120, 255), (60, 200, 220), (70, 210, 110), (240, 220, 80),
        (245, 150, 60), (240, 80, 70), (180, 110, 240),
    ]

    static let backgroundRGB = (4, 4, 5)
    static let panelRGB = (13, 14, 16)
    static let dividerRGB = (78, 82, 88)
    static let textRGB = (229, 232, 237)
    static let dimRGB = (151, 157, 165)
    static let groundRGB = (24, 25, 28)
    static let groundDarkRGB = (19, 20, 23)
    static let groundLightRGB = (29, 30, 34)
    static let seamRGB = (12, 13, 15)
    static let speckDarkRGB = (15, 16, 18)
    static let speckLightRGB = (48, 50, 55)
    static let wallOuterRGB = (62, 65, 70)
    static let wallWeakRGB = (124, 128, 134)
    static let wallMidRGB = (171, 176, 183)
    static let wallStrongRGB = (214, 219, 226)
    static let wallBrightRGB = (240, 243, 247)
    static let markerRGB = (196, 201, 208)
    static let pathRGB = (154, 159, 166)
    static let pathShadowRGB = (42, 44, 48)
    static let pathDarkRGB = (96, 100, 106)
    static let pathBrightRGB = (238, 241, 246)
    static let playerRGB = (246, 248, 250)
    static let lightRGB = (235, 240, 246)
    static let startRGB = (174, 180, 188)
    static let endRGB = (232, 236, 242)

    static var background: Color { color(backgroundRGB) }
    static var panel: Color { color(panelRGB) }
    static var divider: Color { color(dividerRGB) }
    static var text: Color { color(textRGB) }
    static var dim: Color { color(dimRGB) }
    static var marker: Color { color(markerRGB) }
    static var path: Color { color(pathRGB) }
    static var pathShadow: Color { color(pathShadowRGB) }
    static var player: Color { color(playerRGB) }

    /// 灰阶插值（渐变轨迹分档用），f 夹到 0...1
    static func mix(_ a: (Int, Int, Int), _ b: (Int, Int, Int),
                    _ f: Double) -> (Int, Int, Int) {
        let t = min(max(f, 0), 1)
        return (Int((Double(a.0) + (Double(b.0) - Double(a.0)) * t).rounded()),
                Int((Double(a.1) + (Double(b.1) - Double(a.1)) * t).rounded()),
                Int((Double(a.2) + (Double(b.2) - Double(a.2)) * t).rounded()))
    }

    static func color(_ rgb: (Int, Int, Int), opacity: Double = 1) -> Color {
        Color(red: Double(rgb.0) / 255, green: Double(rgb.1) / 255,
              blue: Double(rgb.2) / 255, opacity: opacity)
    }

    static func uiColor(_ rgb: (Int, Int, Int), alpha: Double = 1) -> UIColor {
        UIColor(red: CGFloat(rgb.0) / 255, green: CGFloat(rgb.1) / 255,
                blue: CGFloat(rgb.2) / 255, alpha: CGFloat(alpha))
    }

    /// 世界 (x, z) 米 -> 等角 (u, v) 米。世界里的圆投影后是轴对齐椭圆
    /// （宽 2r、高 r），揭示和柔光都按这个画，不拿屏幕圆糊弄。
    static func project(x: Float, z: Float) -> CGPoint {
        CGPoint(x: Double(x - z) * isoHorizontal,
                y: Double(x + z) * isoVertical)
    }

    /// 世界包围盒四角投影后的等角包围盒（米）
    static func bounds(minX: Float, minZ: Float,
                       maxX: Float, maxZ: Float) -> CGRect {
        let corners = [project(x: minX, z: minZ), project(x: maxX, z: minZ),
                       project(x: maxX, z: maxZ), project(x: minX, z: maxZ)]
        let loU = corners.map { $0.x }.min()!
        let hiU = corners.map { $0.x }.max()!
        let loV = corners.map { $0.y }.min()!
        let hiV = corners.map { $0.y }.max()!
        return CGRect(x: loU, y: loV, width: hiU - loU, height: hiV - loV)
    }
}

/// 地图坐标系里的一个轨迹点：t 是相对回放起点的秒，y 竖直向上
private struct AutoMapPose {
    let t: TimeInterval
    let x: Float
    let y: Float
    let z: Float
}

/// 抽稀后的一小段轨迹（跳变/长间断处已断开，不会连成假直线）
private struct AutoMapPiece {
    let a: AutoMapPose
    let b: AutoMapPose
}

/// 上楼/下楼标记：pair 是下层下标（pair 与 pair+1 两层都画）
private struct AutoMapMarker {
    let pair: Int
    let up: Bool
    let t: TimeInterval
    let x: Float
    let z: Float
}

private struct AutoMapPage {
    let centerY: Float
    /// 高度跨度大却认不出楼层平台时的整幅图（不乱切）
    let isWhole: Bool
    let pieces: [AutoMapPiece]
    let minX: Float
    let minZ: Float
    let maxX: Float
    let maxZ: Float
    /// 预渲染等角地图图（炭灰地面 + 灰阶墙体，两种风格共用），盖住包围盒的等角投影
    let mapImage: UIImage?
    let wallCellCount: Int
}

private struct AutoMapData {
    let pages: [AutoMapPage]
    let markers: [AutoMapMarker]
    /// 全量地图轨迹（只拿来二分查当前位姿/方向，不逐帧遍历）
    let poses: [AutoMapPose]
    let duration: TimeInterval
    let endRevealT: TimeInterval
    /// 全轨迹手机高度范围（建图时算一次；右侧逐米标尺逐帧不遍历轨迹）
    let minY: Float
    let maxY: Float
    /// 全部层包围盒并集（分层全图/等高线框用，建图时算一次）
    let minX: Float
    let minZ: Float
    let maxX: Float
    let maxZ: Float
    /// 每个采样点为止到过的最低/最高手机高度（等高线只亮已到达的；
    /// 建图时算一次，回放二分查，不逐帧扫轨迹）
    let prefixMinY: [Float]
    let prefixMaxY: [Float]
    /// 降级说明（无点云/对不齐/没切出墙/楼层没认出），正常为 nil
    let note: String?

    func nearestPage(y: Float) -> Int {
        var best = 0
        for i in pages.indices where abs(pages[i].centerY - y) < abs(pages[best].centerY - y) {
            best = i
        }
        return best
    }

    /// 按回放时间二分插值当前位姿（口径同三维回放的 position(at:)）
    func pose(at time: TimeInterval) -> AutoMapPose {
        guard let first = poses.first, let last = poses.last else {
            return AutoMapPose(t: 0, x: 0, y: 0, z: 0)
        }
        let t = min(max(time, first.t), last.t)
        if t <= first.t { return first }
        if t >= last.t { return last }
        var lo = 0
        var hi = poses.count - 1
        while hi - lo > 1 {
            let mid = (lo + hi) / 2
            if poses[mid].t <= t { lo = mid } else { hi = mid }
        }
        let a = poses[lo], b = poses[hi]
        let span = b.t - a.t
        let f: Float = span > 0 ? Float((t - a.t) / span) : 0
        return AutoMapPose(t: t, x: a.x + (b.x - a.x) * f,
                           y: a.y + (b.y - a.y) * f, z: a.z + (b.z - a.z) * f)
    }

    /// 回放时刻为止到过的高度区间（等高线到达判定）
    func heightReached(at time: TimeInterval) -> (lo: Float, hi: Float) {
        guard let first = poses.first else { return (0, 0) }
        if time <= first.t { return (first.y, first.y) }
        var lo = 0
        var hi = poses.count - 1
        while hi - lo > 1 {
            let mid = (lo + hi) / 2
            if poses[mid].t <= time { lo = mid } else { hi = mid }
        }
        let idx = poses[hi].t <= time ? hi : lo
        return (prefixMinY[idx], prefixMaxY[idx])
    }

    /// 水平行进方向（轨迹差分，不是相机朝向；窗口逐步放大到有位移为止）
    func direction(at time: TimeInterval) -> SIMD2<Float>? {
        for window in [0.75, 1.5, 3.0, 6.0] as [TimeInterval] {
            let a = pose(at: time - window), b = pose(at: time + window)
            let d = SIMD2<Float>(b.x - a.x, b.z - a.z)
            if simd_length(d) >= 0.12 { return simd_normalize(d) }
        }
        return nil
    }
}

/// 后台建图调度：只建一次，关页可取消；取消后结果整份丢弃、不落界面
private final class AutoMapLoader: ObservableObject {
    @Published private(set) var data: AutoMapData?
    @Published private(set) var failed = false
    private var task: Task<Void, Never>?

    func start(samples: [TrajectorySample], meshStore: MeshStore,
               calibration: (kind: Int, value: Double) = (0, 0)) {
        guard task == nil, data == nil else { return }
        failed = false
        task = Task.detached(priority: .userInitiated) { [weak self] in
            let built = AutoMapBuilder.build(samples: samples, meshStore: meshStore,
                                             calibration: calibration)
            if Task.isCancelled { return }
            await MainActor.run {
                guard let self = self else { return }
                self.data = built
                self.failed = built == nil
                self.task = nil
            }
        }
    }

    func cancel() {
        task?.cancel()
        task = nil
    }

    /// 校准应用/清除后整图重建（旧任务取消、旧图丢弃）
    func restart(samples: [TrajectorySample], meshStore: MeshStore,
                 calibration: (kind: Int, value: Double)) {
        task?.cancel()
        task = nil
        data = nil
        failed = false
        start(samples: samples, meshStore: meshStore, calibration: calibration)
    }
}

/// 扫描中楼层提示 / CAD 数据包共用的保守认层入口（2026-12-15）：
/// 直接复用自动地图 detectFloors（floorMinRange 2.2m、floorMinSeparation
/// 2.0m、真停留平台才算一层），不另造一套口径。输入是世界坐标相机位姿，
/// 中心是手机高度中位数，只能叫相对第 N 层、不是真楼层号；认不准
/// recognised=false，调用方只报高度、不编层数。
extension AutoMapBuilder {
    static func detectFloorsForGuidance(_ poses: [AutoMapPose]) -> (centres: [Float], recognised: Bool) {
        detectFloors(poses)
    }
}

enum ScanFloorDetection {
    static func detect(poses: [(timestamp: TimeInterval, position: SIMD3<Float>)])
        -> (centres: [Float], recognised: Bool) {
        let clean = poses.filter {
            $0.position.x.isFinite && $0.position.y.isFinite && $0.position.z.isFinite
        }
        guard clean.count >= 2 else { return ([], false) }
        let t0 = clean[0].timestamp
        return AutoMapBuilder.detectFloorsForGuidance(clean.map {
            AutoMapPose(t: $0.timestamp - t0, x: $0.position.x,
                        y: $0.position.y, z: $0.position.z)
        })
    }
}

private enum AutoMapBuilder {
    // 与 hidden_files/automap-2026-12-14/automap_logic.py 的合成测试
    // 共用同一组常数；测试会解析本文件核对，改一边必须改另一边。
    static let revealRadius: Float = 3.5
    static let lightRadius: Float = 2.1
    static let baseCell: Float = 0.08
    static let maxDensePoints = 700000
    static let maxPathPoints = 5000
    static let minPathSpacing: Float = 0.18
    static let floorMinRange: Float = 2.2
    static let floorMinSeparation: Float = 2.0
    static let levelWindowRange: Float = 0.30
    static let clusterGap: Float = 0.6
    static let minDwell: TimeInterval = 3.0
    static let minPlateauPath: Float = 1.5
    static let minDwellLong: TimeInterval = 8.0
    static let sliceBelow: Float = 1.25
    static let sliceAbove: Float = 0.6
    static let bandHeight: Float = 2.4
    static let heightBin: Float = 0.15
    static let minCellPoints = 4
    static let minContiguousBins = 3
    static let strongCellPoints = 40
    static let cloudMargin: Float = 6.0
    static let maxFloors = 24

    static func build(samples: [TrajectorySample], meshStore: MeshStore,
                      calibration: (kind: Int, value: Double) = (0, 0)) -> AutoMapData? {
        guard samples.count >= 2 else { return nil }
        let t0 = samples[0].timestamp
        let worldSamples = samples.filter { $0.worldPosition != nil }
        let aligned = worldSamples.count >= 2
            && Double(worldSamples.count) >= Double(samples.count) * 0.8
        var poses: [AutoMapPose] = (aligned ? worldSamples : samples).compactMap { s in
            let p = aligned ? s.worldPosition! : s.position
            guard p.x.isFinite, p.y.isFinite, p.z.isFinite else { return nil }
            return AutoMapPose(t: s.timestamp - t0, x: p.x, y: p.y, z: p.z)
        }
        guard poses.count >= 2 else { return nil }
        var note: String?
        var points: [SIMD3<Float>] = []
        if aligned {
            // 清理后口径（高嫌疑飞点已按 MeshStore 的保守规则隐藏）；
            // 超过上限等距抽稀，原始数据一根汗毛不动
            points = meshStore.cleanedDenseSnapshot(maxPoints: maxDensePoints).vertices
            if points.isEmpty { note = "没有稠密点云，只显示轨迹" }
        } else {
            note = "轨迹缺世界坐标，点云对不齐，只显示轨迹"
        }
        if Task.isCancelled { return nil }

        // 已知尺寸校准（2026-12-22 借 blender-anything 给一个已知尺寸定尺）：
        // 真层高：先按原始轨迹认层距（表观层高），整栋 Y 按真/表观缩放，
        // 7 层档表观约 2.4 米、输真层高 3.0 就拉回；认不出两层不校准。
        // 真墙长：按点云/轨迹水平稳健跨度较大的一向缩放 XZ。
        // 缩放钳 0.7-1.5 防输错数把图拉爆；校准前后写进 note 明示。
        // 只改回放建图的副本，原始点云/轨迹/导出一根汗毛不动。
        if calibration.value > 0, calibration.kind == 1 || calibration.kind == 2 {
            let origin = poses[0]
            var scale: Float = 1
            var apparent: Float = 0
            if calibration.kind == 1 {
                let (rawCentres, rawRecognised) = detectFloors(poses)
                if rawRecognised, rawCentres.count >= 2 {
                    let diffs = zip(rawCentres, rawCentres.dropFirst())
                        .map { $1 - $0 }.sorted()
                    apparent = median(diffs)
                }
            } else {
                let basis: [SIMD3<Float>] = points.isEmpty
                    ? poses.map { SIMD3<Float>($0.x, $0.y, $0.z) } : points
                func span(_ axis: Int) -> Float {
                    let vs = basis.map { $0[axis] }.sorted()
                    guard vs.count > 20 else { return (vs.last ?? 0) - (vs.first ?? 0) }
                    return vs[Int(Double(vs.count - 1) * 0.995)]
                        - vs[Int(Double(vs.count - 1) * 0.005)]
                }
                apparent = max(span(0), span(2))
            }
            if apparent > 0.3 {
                scale = min(max(Float(calibration.value) / apparent, 0.7), 1.5)
            }
            if scale != 1 {
                if calibration.kind == 1 {
                    poses = poses.map {
                        AutoMapPose(t: $0.t, x: $0.x,
                                    y: origin.y + ($0.y - origin.y) * scale, z: $0.z)
                    }
                    points = points.map {
                        SIMD3<Float>($0.x, origin.y + ($0.y - origin.y) * scale, $0.z)
                    }
                } else {
                    poses = poses.map {
                        AutoMapPose(t: $0.t, x: origin.x + ($0.x - origin.x) * scale,
                                    y: $0.y, z: origin.z + ($0.z - origin.z) * scale)
                    }
                    points = points.map {
                        SIMD3<Float>(origin.x + ($0.x - origin.x) * scale, $0.y,
                                     origin.z + ($0.z - origin.z) * scale)
                    }
                }
                let label = calibration.kind == 1 ? "层高" : "墙长"
                let text = "已按真\(label) \(String(format: "%.2f", calibration.value)) 米校准（表观 \(String(format: "%.2f", Double(apparent))) 米 ×\(String(format: "%.2f", Double(scale)))，只改回放显示）"
                note = note.map { text + " · " + $0 } ?? text
            } else if note == nil {
                note = calibration.kind == 1
                    ? "层高校准没生效：认不出两层平台，先扫出两层再校准"
                    : "墙长校准没生效：水平跨度太小"
            }
        }

        let (detected, recognised) = detectFloors(poses)
        var centres = detected
        let ys = poses.map { $0.y }
        let path = decimatePath(poses)
        // 分层补带（2026-12-22，7 层真档实证）：爬楼不停留时平台认层
        // 只认出底部两层（中心 +0.78/+3.18 米），上面五层的墙体进不了
        // 任何一页、回放就像平面原地转圈。已认出至少两层（层距可信）
        // 且轨迹在认出范围外还真走了一大截时，按层距向外补虚拟层，
        // 每补一层都要那一带真走过（路程/停留达标），不凭空造层；
        // 一层都没认准（整幅）不补，漂移档不会被切成假楼层。
        if recognised, centres.count >= 2 {
            let diffs = zip(centres, centres.dropFirst()).map { $1 - $0 }.sorted()
            let spacing = min(max(median(diffs), 2.0), 3.6)
            func bandHasWalk(_ lo: Float, _ hi: Float) -> Bool {
                var length: Float = 0
                var time: TimeInterval = 0
                for (a, b) in zip(path, path.dropFirst()) where !isBreak(a, b) {
                    let mid = (a.y + b.y) / 2
                    if mid >= lo, mid < hi {
                        length += hypot(b.x - a.x, b.z - a.z)
                        time += b.t - a.t
                    }
                }
                return length >= minPlateauPath || time >= minDwellLong
            }
            var supplemented = false
            while let top = centres.last, ys.max()! - top > 1.8,
                  centres.count < maxFloors {
                let c = top + spacing
                guard bandHasWalk(top + spacing / 2, c + spacing / 2) else { break }
                centres.append(min(c, ys.max()! - 0.3))
                supplemented = true
            }
            while let bottom = centres.first, bottom - ys.min()! > 1.8,
                  centres.count < maxFloors {
                let c = bottom - spacing
                guard bandHasWalk(c - spacing / 2, bottom - spacing / 2) else { break }
                centres.insert(max(c, ys.min()! + 0.3), at: 0)
                supplemented = true
            }
            if supplemented, note == nil {
                note = "有楼层没认准平台，按约 \(String(format: "%.1f", Double(spacing))) 米高度分层"
            }
        }
        let whole = centres.count == 1 && !recognised
        if whole, note == nil {
            note = "楼层没认准，先整幅显示（不乱切层）"
        }
        // 轨迹包围盒外 6 米以上的点整批丢：房间档激光雷达最远 5 米，
        // 更远的多半是跟踪出错的飞点簇，还会把地图比例撑爆
        let minPX = poses.map { $0.x }.min()! - cloudMargin
        let maxPX = poses.map { $0.x }.max()! + cloudMargin
        let minPZ = poses.map { $0.z }.min()! - cloudMargin
        let maxPZ = poses.map { $0.z }.max()! + cloudMargin
        points = points.filter {
            $0.x.isFinite && $0.y.isFinite && $0.z.isFinite
                && $0.x >= minPX && $0.x <= maxPX && $0.z >= minPZ && $0.z <= maxPZ
        }
        let cell = max(baseCell, max(maxPX - minPX, maxPZ - minPZ) / 1200)

        // 轨迹段先分到各层（段中点离哪层中心近算哪层；楼梯段自然
        // 在层与层中点处换页，两层各留半截加上下楼标记）
        var piecesByPage: [[AutoMapPiece]] = Array(repeating: [], count: centres.count)
        for (a, b) in zip(path, path.dropFirst()) where !isBreak(a, b) {
            piecesByPage[nearest(centres, (a.y + b.y) / 2)].append(AutoMapPiece(a: a, b: b))
        }

        var pages: [AutoMapPage] = []
        var anyWalls = false
        for (idx, centre) in centres.enumerated() {
            if Task.isCancelled { return nil }
            let yLo: Float
            let yHi: Float
            if whole {
                yLo = ys.min()! - sliceBelow
                yHi = ys.max()! + sliceAbove
            } else {
                // 手机高度上下切：下 1.25 米多半够不到地面，上 0.6 米
                // 一般够不到门楣（约 2.1 米），门洞多半不会被门楣堵死；
                // 层距近时再夹到相邻层中点，两层切片永不重叠
                var lo = centre - sliceBelow
                var hi = centre + sliceAbove
                if idx > 0 { lo = max(lo, (centres[idx - 1] + centre) / 2) }
                if idx + 1 < centres.count { hi = min(hi, (centre + centres[idx + 1]) / 2) }
                yLo = lo
                yHi = hi
            }
            let cells = points.isEmpty ? [:] : wallCells(points, yLo: yLo, yHi: yHi, cell: cell)
            if Task.isCancelled { return nil }
            anyWalls = anyWalls || !cells.isEmpty
            // 包围盒：本层轨迹 + 本层墙体，外扩 1 米；本层没轨迹段
            // （只在楼梯上路过被并走之类）退回全轨迹，图不会塌成点
            let own = piecesByPage[idx].flatMap { [$0.a, $0.b] }
            let basis = own.isEmpty ? path : own
            var loX = basis.map { $0.x }.min()!
            var hiX = basis.map { $0.x }.max()!
            var loZ = basis.map { $0.z }.min()!
            var hiZ = basis.map { $0.z }.max()!
            for key in cells.keys {
                loX = min(loX, Float(key.i) * cell)
                hiX = max(hiX, Float(key.i + 1) * cell)
                loZ = min(loZ, Float(key.j) * cell)
                hiZ = max(hiZ, Float(key.j + 1) * cell)
            }
            loX -= 1; loZ -= 1; hiX += 1; hiZ += 1
            pages.append(AutoMapPage(
                centerY: centre, isWhole: whole, pieces: piecesByPage[idx],
                minX: loX, minZ: loZ, maxX: hiX, maxZ: hiZ,
                mapImage: renderMap(cells, cell: cell, minX: loX, minZ: loZ,
                                       maxX: hiX, maxZ: hiZ, pageCount: centres.count),
                wallCellCount: cells.count))
        }
        if !points.isEmpty, !anyWalls, note == nil {
            note = "点云里没切出可靠墙体，只显示轨迹"
        }

        // 上下楼标记用滞回：半层休息平台正好在两层中点，手机一晃
        // 就会连发上/下/上；干净穿过 ±0.35 米死区才算换了层
        var markers: [AutoMapMarker] = []
        for idx in 0..<max(centres.count - 1, 0) {
            let mid = (centres[idx] + centres[idx + 1]) / 2
            var state = 0
            for p in path {
                let side = p.y < mid - 0.35 ? -1 : (p.y > mid + 0.35 ? 1 : 0)
                if side != 0, state != 0, side != state {
                    markers.append(AutoMapMarker(pair: idx, up: side > 0,
                                                 t: p.t, x: p.x, z: p.z))
                }
                if side != 0 { state = side }
            }
        }
        markers = Array(markers.sorted { $0.t < $1.t }.prefix(32))

        // 终点传送点等回放真走到附近才亮（同层、揭示半径内），
        // 不提前剧透；环线扫描中途路过终点附近就那时亮，合乎揭示口径
        let end = poses.last!
        let endPage = nearest(centres, end.y)
        var endRevealT = end.t
        for p in path where nearest(centres, p.y) == endPage
            && hypot(p.x - end.x, p.z - end.z) <= revealRadius {
            endRevealT = p.t
            break
        }
        var prefixMinY: [Float] = []
        var prefixMaxY: [Float] = []
        prefixMinY.reserveCapacity(poses.count)
        prefixMaxY.reserveCapacity(poses.count)
        var runLo = poses[0].y
        var runHi = poses[0].y
        for p in poses {
            runLo = min(runLo, p.y)
            runHi = max(runHi, p.y)
            prefixMinY.append(runLo)
            prefixMaxY.append(runHi)
        }
        return AutoMapData(pages: pages, markers: markers, poses: poses,
                           duration: poses.last!.t - poses.first!.t,
                           endRevealT: endRevealT,
                           minY: ys.min()!, maxY: ys.max()!,
                           minX: pages.map { $0.minX }.min()!,
                           minZ: pages.map { $0.minZ }.min()!,
                           maxX: pages.map { $0.maxX }.max()!,
                           maxZ: pages.map { $0.maxZ }.max()!,
                           prefixMinY: prefixMinY, prefixMaxY: prefixMaxY,
                           note: note)
    }

    private static func nearest(_ centres: [Float], _ y: Float) -> Int {
        var best = 0
        for i in centres.indices where abs(centres[i] - y) < abs(centres[best] - y) { best = i }
        return best
    }

    private static func median(_ values: [Float]) -> Float {
        let s = values.sorted()
        guard !s.isEmpty else { return 0 }
        return s.count % 2 == 1 ? s[s.count / 2]
            : (s[s.count / 2 - 1] + s[s.count / 2]) / 2
    }

    /// 保守认楼层：楼层必须是一个真停留/走动过的高度平台。
    /// 总高差 < 2.2 米直接单层；认不出两个像样平台（连续爬坡、平台
    /// 太短、层数离谱）就回整幅，绝不按固定米数硬切。中心是平台上
    /// 手机高度的中位数，所以层名只能叫「相对第 N 层」，不是真楼层号。
    private static func detectFloors(_ poses: [AutoMapPose]) -> (centres: [Float], recognised: Bool) {
        let ys = poses.map { $0.y }
        if ys.max()! - ys.min()! < floorMinRange { return ([median(ys)], true) }
        // 抽到约 4Hz 再判（每帧采样时一小时几十万点，判平台用不着）
        var dec: [AutoMapPose] = [poses[0]]
        for p in poses.dropFirst() where p.t - dec.last!.t >= 0.25 { dec.append(p) }
        if dec.last!.t != poses.last!.t { dec.append(poses.last!) }
        let n = dec.count
        // 平滑高度（±2 点约 ±0.5 秒），压掉走路的上下晃
        var sm: [Float] = []
        sm.reserveCapacity(n)
        for i in 0..<n {
            let lo = max(0, i - 2), hi = min(n, i + 3)
            sm.append(dec[lo..<hi].reduce(Float(0)) { $0 + $1.y } / Float(hi - lo))
        }
        // 平台点：±4 点（约 2 秒）内平滑高度几乎不动；爬楼时 2 秒
        // 多半升 0.4 米以上，进不来
        var level: [Int] = []
        for i in 0..<n {
            let lo = max(0, i - 4), hi = min(n, i + 5)
            if sm[lo..<hi].max()! - sm[lo..<hi].min()! <= levelWindowRange { level.append(i) }
        }
        guard !level.isEmpty else { return ([median(ys)], false) }
        // 平台点按高度聚类，间隙 > 0.6 米断开
        let byY = level.sorted { sm[$0] < sm[$1] }
        var clusters: [[Int]] = [[byY[0]]]
        for i in byY.dropFirst() {
            if sm[i] - sm[clusters[clusters.count - 1].last!] > clusterGap {
                clusters.append([i])
            } else {
                clusters[clusters.count - 1].append(i)
            }
        }
        var plateaus: [(centre: Float, dwell: TimeInterval)] = []
        for cluster in clusters {
            let members = Set(cluster)
            var dwell: TimeInterval = 0
            var walked: Float = 0
            for i in cluster.sorted() where i + 1 < n {
                dwell += min(dec[i + 1].t - dec[i].t, 1.0)
                if members.contains(i + 1), dec[i + 1].t - dec[i].t <= 1.0 {
                    walked += min(hypot(dec[i + 1].x - dec[i].x,
                                        dec[i + 1].z - dec[i].z), 2.0)
                }
            }
            if dwell >= minDwell, (walked >= minPlateauPath || dwell >= minDwellLong) {
                plateaus.append((median(cluster.map { dec[$0].y }), dwell))
            }
        }
        // 近得不像两个楼层的平台（夹层、平台被晃成两簇）按停留时长并掉
        var merged: [(centre: Float, dwell: TimeInterval)] = []
        for p in plateaus.sorted(by: { $0.centre < $1.centre }) {
            if let last = merged.last, p.centre - last.centre < floorMinSeparation {
                let total = last.dwell + p.dwell
                merged[merged.count - 1] = (
                    (last.centre * Float(last.dwell) + p.centre * Float(p.dwell)) / Float(total),
                    total)
            } else {
                merged.append(p)
            }
        }
        guard merged.count >= 2, merged.count <= maxFloors else {
            return ([median(ys)], false)
        }
        return (merged.map { $0.centre }, true)
    }

    private struct CellKey: Hashable {
        let i: Int
        let j: Int
    }

    /// 墙体栅格：切成不超过 2.4 米的子带逐带判、再并集，免得下层
    /// 天花 + 上层地面落在同一格里凑出一条假竖线（整幅图尤其）。
    private static func wallCells(_ points: [SIMD3<Float>], yLo: Float, yHi: Float,
                                  cell: Float) -> [CellKey: Int] {
        var out: [CellKey: Int] = [:]
        var lo = yLo
        while lo < yHi - 0.000001 {
            let hi = min(lo + bandHeight, yHi)
            for (key, count) in wallCellsInBand(points, yLo: lo, yHi: hi, cell: cell) {
                out[key] = max(out[key] ?? 0, count)
            }
            if Task.isCancelled { return out }
            lo = hi
        }
        return out
    }

    /// 一带之内的墙格判定。关键是「竖直连续」不是「点多」：一格
    /// 8 厘米见方，要在 0.15 米一档的高度带里连着占满至少 3 档
    /// （墙、柜子、门框都行），地面/天花/桌面只有一两档、自动出局；
    /// 再要至少 4 个点、且有邻居（或自己密到 40 点的柱子），
    /// 孤立飞点簇和稀疏噪声过不了。原始点云不改，这只是地图画法。
    private static func wallCellsInBand(_ points: [SIMD3<Float>], yLo: Float, yHi: Float,
                                        cell: Float) -> [CellKey: Int] {
        var grid: [CellKey: (count: Int, mask: UInt32)] = [:]
        for (index, p) in points.enumerated() {
            if index & 0xFFFF == 0, Task.isCancelled { return [:] }
            guard p.y >= yLo, p.y < yHi else { continue }
            let key = CellKey(i: Int(floor(p.x / cell)), j: Int(floor(p.z / cell)))
            let bin = min(Int((p.y - yLo) / heightBin), 31)
            var st = grid[key] ?? (0, 0)
            st.count += 1
            st.mask |= UInt32(1) << UInt32(bin)
            grid[key] = st
        }
        var candidates: [CellKey: Int] = [:]
        for (key, st) in grid where st.count >= minCellPoints {
            var run = 0, best = 0, mask = st.mask
            while mask != 0 {
                run = mask & 1 == 1 ? run + 1 : 0
                best = max(best, run)
                mask >>= 1
            }
            if best >= minContiguousBins { candidates[key] = st.count }
        }
        return candidates.filter { key, count in
            if count >= strongCellPoints { return true }
            for di in -1...1 {
                for dj in -1...1 where di != 0 || dj != 0 {
                    if candidates[CellKey(i: key.i + di, j: key.j + dj)] != nil { return true }
                }
            }
            return false
        }
    }

    /// 轨迹抽稀：间距按总长自适应（长扫描自动变疏），另有 2 秒一条
    /// 保底（站着扫的时候揭示也要跟得上时间）；硬上限 5000 点，
    /// 超了等距再薄一遍（跳变在分段时重查，薄不掉断点）。
    private static func decimatePath(_ poses: [AutoMapPose]) -> [AutoMapPose] {
        var length: Float = 0
        for (a, b) in zip(poses, poses.dropFirst()) {
            let d = simd_length(SIMD3<Float>(b.x - a.x, b.y - a.y, b.z - a.z))
            if d <= 2.5 { length += d }
        }
        let spacing = max(minPathSpacing, length / Float(maxPathPoints - 500))
        var out: [AutoMapPose] = [poses[0]]
        for p in poses.dropFirst().dropLast() {
            let last = out.last!
            if simd_length(SIMD3<Float>(p.x - last.x, p.y - last.y, p.z - last.z)) >= spacing
                || p.t - last.t >= 2.0 {
                out.append(p)
            }
        }
        out.append(poses.last!)
        if out.count > maxPathPoints {
            let step = Int(ceil(Double(out.count - 1) / Double(maxPathPoints - 1)))
            var thinned = stride(from: 0, to: out.count, by: step).map { out[$0] }
            if thinned.last!.t != out.last!.t { thinned.append(out.last!) }
            out = thinned
        }
        return out
    }

    /// 跟踪跳变/失效缺口：断段，不连假直线（揭示和金线都按段画）。
    /// 失效期间只记缺口（2026-12-24），samples 时间差 >2 秒即缺口
    /// （正常采样间隔最长 1 秒），断段阈值随之从 15 秒收到 2 秒。
    private static func isBreak(_ a: AutoMapPose, _ b: AutoMapPose) -> Bool {
        hypot(b.x - a.x, b.z - a.z) > 2.5 || abs(b.y - a.y) > 1.5 || b.t - a.t > 2.0
    }

    /// 一层预渲染成一张等角图：炭灰地面（色块微差 + 板缝 +
    /// 确定性噪点，纯程序绘制、无纹理素材）+ 像素感灰阶墙体（格中心
    /// 连线的深灰外线 + 按点密度分四档的银灰到冷白内线，转角略粗，
    /// 门洞/断墙端点浅灰小帽；不描粗糊色块、不发霓虹光）。没切出墙也画
    /// 地面，降级页不是一片死黑。像素预算按层数分——等角图高只有
    /// 宽的一半，单层最长边 1600、24 层时约 650，RGBA 总量有界；
    /// 回放时整图绘制、靠裁剪揭示，帧成本和点数/格数无关。
    private static func renderMap(_ cells: [CellKey: Int], cell: Float,
                                  minX: Float, minZ: Float, maxX: Float, maxZ: Float,
                                  pageCount: Int) -> UIImage? {
        guard maxX > minX, maxZ > minZ else { return nil }
        let iso = AutoMapStyle.bounds(minX: minX, minZ: minZ, maxX: maxX, maxZ: maxZ)
        guard iso.width > 0, iso.height > 0 else { return nil }
        let maxDim = min(1600.0, max(640.0, 3200.0 / sqrt(Double(max(pageCount, 1)))))
        let ppm = min(110.0, maxDim / Double(max(iso.width, iso.height)))
        let size = CGSize(width: max(1, (Double(iso.width) * ppm).rounded()),
                          height: max(1, (Double(iso.height) * ppm).rounded()))
        func px(_ x: Float, _ z: Float) -> CGPoint {
            let p = AutoMapStyle.project(x: x, z: z)
            return CGPoint(x: (Double(p.x) - Double(iso.minX)) * ppm,
                           y: (Double(p.y) - Double(iso.minY)) * ppm)
        }
        func hash(_ i: Int, _ j: Int) -> Int {
            var h = UInt32(truncatingIfNeeded: i &* 374761393 &+ j &* 668265263)
            h = (h ^ (h >> 13)) &* 1274126177
            return Int(h ^ (h >> 16))
        }
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = false
        return UIGraphicsImageRenderer(size: size, format: format).image { ctx in
            let cg = ctx.cgContext
            cg.setShouldAntialias(false)   // 像素感：墙线和板缝不抹糊
            func polygon(_ points: [CGPoint]) {
                guard let first = points.first else { return }
                cg.beginPath()
                cg.move(to: first)
                for p in points.dropFirst() { cg.addLine(to: p) }
                cg.closePath()
            }

            // 地面：1.2 米一块（大图自适应放大，块数有界），
            // 每块按坐标哈希取三档炭灰之一，同图每次画都一样
            let tile = max(Float(AutoMapStyle.tileSize),
                           max(maxX - minX, maxZ - minZ) / 90)
            let shades = [AutoMapStyle.groundRGB, AutoMapStyle.groundDarkRGB,
                          AutoMapStyle.groundRGB, AutoMapStyle.groundLightRGB]
            var i = 0
            var x = minX
            while x < maxX - 0.000001 {
                var j = 0
                var z = minZ
                while z < maxZ - 0.000001 {
                    let x1 = min(x + tile, maxX), z1 = min(z + tile, maxZ)
                    cg.setFillColor(AutoMapStyle.uiColor(shades[hash(i, j) % 4]).cgColor)
                    polygon([px(x, z), px(x1, z), px(x1, z1), px(x, z1)])
                    cg.fillPath()
                    z += tile
                    j += 1
                }
                x += tile
                i += 1
            }
            cg.setStrokeColor(AutoMapStyle.uiColor(AutoMapStyle.seamRGB, alpha: 0.78).cgColor)
            cg.setLineWidth(1)
            cg.beginPath()
            x = minX
            while x <= maxX + 0.000001 {
                cg.move(to: px(x, minZ))
                cg.addLine(to: px(x, maxZ))
                x += tile
            }
            var z = minZ
            while z <= maxZ + 0.000001 {
                cg.move(to: px(minX, z))
                cg.addLine(to: px(maxX, z))
                z += tile
            }
            cg.strokePath()
            // 细微噪点：确定性 LCG，数量按面积但硬上限 5000
            var seed: UInt64 = 0x9E3779B97F4A7C15
            func rnd() -> Double {
                seed = seed &* 6364136223846793005 &+ 1442695040888963407
                return Double(seed >> 33) / Double(1 << 31)
            }
            let speckles = Int(min(5000.0, Double(maxX - minX) * Double(maxZ - minZ) * 17))
            for _ in 0..<speckles {
                let p = px(minX + Float(rnd()) * (maxX - minX),
                           minZ + Float(rnd()) * (maxZ - minZ))
                let light = rnd() < 0.38
                let r: CGFloat = rnd() < 0.8 ? 1 : 2
                cg.setFillColor(AutoMapStyle.uiColor(
                    light ? AutoMapStyle.speckLightRGB : AutoMapStyle.speckDarkRGB,
                    alpha: 0.51).cgColor)
                cg.fill(CGRect(x: p.x, y: p.y, width: r, height: r))
            }

            guard !cells.isEmpty else { return }
            let counts = cells.values.sorted()
            let med = Double(counts[counts.count / 2])
            // 格中心连线：东/南邻居直连；斜墙在无正交邻居时连对角，
            // 免得斜墙断成一串孤点。端点（门洞/断墙/家具头）和转角
            // 顺手记下，画的时候略加重。只是画法，不认语义门。
            var segments: [(CellKey, CellKey, Int)] = []
            var ends: [CellKey] = []
            var corners: [CellKey] = []
            for (key, count) in cells {
                let east = CellKey(i: key.i + 1, j: key.j)
                let south = CellKey(i: key.i, j: key.j + 1)
                let hasEast = cells[east] != nil
                let hasSouth = cells[south] != nil
                let hasWest = cells[CellKey(i: key.i - 1, j: key.j)] != nil
                let hasNorth = cells[CellKey(i: key.i, j: key.j - 1)] != nil
                if let c = cells[east] { segments.append((key, east, min(count, c))) }
                if let c = cells[south] { segments.append((key, south, min(count, c))) }
                let southEast = CellKey(i: key.i + 1, j: key.j + 1)
                if !hasEast, !hasSouth, let c = cells[southEast] {
                    segments.append((key, southEast, min(count, c)))
                }
                let northEast = CellKey(i: key.i + 1, j: key.j - 1)
                if !hasEast, !hasNorth, let c = cells[northEast] {
                    segments.append((key, northEast, min(count, c)))
                }
                let degree = [hasEast, hasSouth, hasWest, hasNorth].filter { $0 }.count
                if degree <= 1 {
                    ends.append(key)
                } else if degree == 2, !((hasEast && hasWest) || (hasNorth && hasSouth)) {
                    corners.append(key)
                }
            }
            let outer = CGFloat(max(3.0, min(9.0, ppm * AutoMapStyle.wallOuterPerMetre)))
            let inner = CGFloat(max(1.6, min(4.5, ppm * AutoMapStyle.wallInnerPerMetre)))
            func centre(_ key: CellKey) -> CGPoint {
                px((Float(key.i) + 0.5) * cell, (Float(key.j) + 0.5) * cell)
            }
            cg.setLineCap(.square)
            cg.setLineJoin(.miter)
            cg.setStrokeColor(AutoMapStyle.uiColor(AutoMapStyle.wallOuterRGB).cgColor)
            cg.setLineWidth(outer)
            cg.beginPath()
            for (a, b, _) in segments {
                cg.move(to: centre(a))
                cg.addLine(to: centre(b))
            }
            cg.strokePath()
            // 孤格和接头补一块，免得线与线之间漏底
            cg.setFillColor(AutoMapStyle.uiColor(AutoMapStyle.wallOuterRGB).cgColor)
            for key in cells.keys {
                let p = centre(key)
                cg.fill(CGRect(x: p.x - outer / 2, y: p.y - outer * 0.36,
                               width: outer, height: outer * 0.72))
            }
            // 内线按点密度分四档灰阶（相对本层中位数）：稀疏回波中灰，
            // 密墙银灰到冷白。黑白风格靠它分强弱，渐变风格再叠距离衰减。
            func tier(_ count: Int) -> Int {
                let r = Double(count) / max(med, 1)
                return r < 0.55 ? 0 : (r < 1.1 ? 1 : (r < 2.2 ? 2 : 3))
            }
            let tiers = [AutoMapStyle.wallWeakRGB, AutoMapStyle.wallMidRGB,
                         AutoMapStyle.wallStrongRGB, AutoMapStyle.wallBrightRGB]
            for (index, rgb) in tiers.enumerated() {
                cg.setStrokeColor(AutoMapStyle.uiColor(rgb).cgColor)
                cg.setLineWidth(inner)
                cg.beginPath()
                for (a, b, c) in segments where tier(c) == index {
                    cg.move(to: centre(a))
                    cg.addLine(to: centre(b))
                }
                cg.strokePath()
            }
            cg.setFillColor(AutoMapStyle.uiColor(AutoMapStyle.wallStrongRGB).cgColor)
            for key in corners {
                let p = centre(key), r = inner * 0.95
                polygon([CGPoint(x: p.x, y: p.y - r), CGPoint(x: p.x + r * 1.5, y: p.y),
                         CGPoint(x: p.x, y: p.y + r), CGPoint(x: p.x - r * 1.5, y: p.y)])
                cg.fillPath()
            }
            cg.setFillColor(AutoMapStyle.uiColor(AutoMapStyle.markerRGB, alpha: 0.92).cgColor)
            for key in ends {
                let p = centre(key), r = max(1.8, inner * 0.9)
                polygon([CGPoint(x: p.x, y: p.y - r), CGPoint(x: p.x + r * 1.4, y: p.y),
                         CGPoint(x: p.x, y: p.y + r), CGPoint(x: p.x - r * 1.4, y: p.y)])
                cg.fillPath()
            }
        }
    }
}

/// 分层渐进页：信息行（层/高度/时间 + 选层/复位）+ 分层画布 +
/// 口径小字。每帧成本见 draw 注释：裁剪揭示 + 预渲染等角图 + 抽稀点线。
private struct AutoMapReplayView: View {
    @ObservedObject var loader: AutoMapLoader
    let playTime: TimeInterval
    /// 视频离线渲染时只留地图和信息行，不把按钮/风格选择器录进去
    private let exportMode: Bool
    /// nil = 相机跟着回放高度走；有值 = 手动钉住某层看（其余层仍叠放）
    @State private var manualPage: Int?
    @State private var zoom: CGFloat = 1
    @State private var zoomStart: CGFloat?
    @State private var pan: CGSize = .zero
    @State private var panStart: CGSize?
    /// 默认渐变（距离衰减更有层次）；黑白是干净硬边的另一档
    @State private var look: AutoMapLook
    @StateObject private var videoExporter = AutoMapVideoExporter()

    init(loader: AutoMapLoader, playTime: TimeInterval,
         exportMode: Bool = false, look: AutoMapLook = .gradient) {
        self.loader = loader
        self.playTime = playTime
        self.exportMode = exportMode
        _look = State(initialValue: look)
    }

    var body: some View {
        if let data = loader.data {
            map(data)
        } else if loader.failed {
            VStack(spacing: 10) {
                Text("分层地图没建出来").foregroundColor(AutoMapStyle.text)
                Text("轨迹数据不够或坐标有坏数；切「回环校正」还能看")
                    .font(.caption).foregroundColor(AutoMapStyle.dim)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else {
            VStack(spacing: 12) {
                ProgressView().tint(AutoMapStyle.divider)
                Text("正在绘制分层地图…")
                    .font(.system(.subheadline, design: .serif))
                    .foregroundColor(AutoMapStyle.text)
                Text("点云只在进页时算一次，几十万点要等一小会儿")
                    .font(.caption).foregroundColor(AutoMapStyle.dim)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    @ViewBuilder
    private func map(_ data: AutoMapData) -> some View {
        let current = data.pose(at: playTime)
        let currentPage = data.nearestPage(y: current.y)
        let pageIndex = min(max(manualPage ?? currentPage, 0), data.pages.count - 1)
        let page = data.pages[pageIndex]
        let onStairs = data.pages.count > 1
            && abs(current.y - data.pages[currentPage].centerY) > 0.75
        VStack(spacing: 6) {
            HStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(floorText(data, pageIndex: pageIndex, onStairs: onStairs && manualPage == nil))
                        .font(.system(.headline, design: .serif))
                        .foregroundColor(AutoMapStyle.text)
                    Text("高度 \(String(format: "%+.1f", Double(current.y - data.poses[0].y))) 米 · \(timeText(playTime)) / \(timeText(data.duration))")
                        .font(.caption).foregroundColor(AutoMapStyle.dim)
                        .monospacedDigit()
                }
                Spacer()
                if !exportMode, data.pages.count > 1 {
                    Menu {
                        Button("跟着回放换层") { manualPage = nil }
                        ForEach(data.pages.indices, id: \.self) { i in
                            Button("相对第 \(i + 1) 层") { manualPage = i }
                        }
                    } label: {
                        Label("选层", systemImage: "list.bullet").font(.caption)
                    }
                }
                if !exportMode {
                    Button("复位") { zoom = 1; pan = .zero; manualPage = nil }
                        .font(.caption)
                }
            }
            .foregroundColor(AutoMapStyle.text)
            .padding(.horizontal, 14)
            Canvas { context, size in
                draw(context, size: size, data: data, pageIndex: pageIndex,
                     currentPage: currentPage, current: current)
            }
            .background(AutoMapStyle.background)
            .overlay(alignment: .top) {
                Rectangle().fill(AutoMapStyle.divider.opacity(0.65)).frame(height: 1)
            }
            .overlay(alignment: .bottom) {
                Rectangle().fill(AutoMapStyle.divider.opacity(0.65)).frame(height: 1)
            }
            .overlay(alignment: .topTrailing) {
                if !exportMode { Picker("地图风格", selection: $look) {
                    ForEach(AutoMapLook.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                .frame(width: 124)
                .padding(8)
                }
            }
            .gesture(dragGesture.simultaneously(with: magnifyGesture))
            .onTapGesture(count: 2) { zoom = 1; pan = .zero; manualPage = nil }
            Text(noteText(data, page: page))
                .font(.caption2)
                .foregroundColor(AutoMapStyle.dim)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 14)
            if !exportMode { videoExportRow(data) }
        }
        .background(AutoMapStyle.panel)
        .sheet(isPresented: Binding(
            get: { videoExporter.finishedURL != nil },
            set: { if !$0 { videoExporter.finishedURL = nil } })) {
            if let url = videoExporter.finishedURL { ShareSheetMulti(items: [url]) }
        }
        .alert("视频导出失败", isPresented: Binding(
            get: { videoExporter.errorText != nil },
            set: { if !$0 { videoExporter.errorText = nil } })) {
            Button("知道了", role: .cancel) {}
        } message: {
            Text(videoExporter.errorText ?? "")
        }
    }

    /// 视频导出行：规格和倍速点之前就写清；导出中给进度和取消。
    /// 视频跟着高度分层展开、结尾拉远全图、沿用当前黑白/渐变风格，
    /// 不带手动缩放/平移/钉层（免得导出来只剩一角）。
    @ViewBuilder
    private func videoExportRow(_ data: AutoMapData) -> some View {
        let plan = AutoMapVideoExporter.plan(duration: data.duration)
        if let progress = videoExporter.progress {
            HStack(spacing: 10) {
                ProgressView(value: progress).tint(AutoMapStyle.divider)
                Text("正在生成视频 \(Int((progress * 100).rounded()))%")
                    .font(.caption).foregroundColor(AutoMapStyle.text)
                    .monospacedDigit()
                Button("取消") { videoExporter.cancel() }.font(.caption)
            }
            .padding(.horizontal, 14)
        } else {
            HStack(spacing: 10) {
                Button {
                    let chosenLook = look
                    let loader = loader
                    let startT = data.poses[0].t
                    videoExporter.start(duration: data.duration) { time in
                        let renderer = ImageRenderer(content:
                            AutoMapReplayView(loader: loader, playTime: startT + time,
                                              exportMode: true, look: chosenLook)
                                .frame(width: 360, height: 640)
                                .background(AutoMapStyle.panel)
                                .preferredColorScheme(.dark))
                        renderer.scale = 2
                        return renderer.uiImage
                    }
                } label: {
                    Label("导出回放视频", systemImage: "film").font(.caption)
                }
                Text("MP4 720×1280 · 20 帧/秒 · 约 \(String(format: "%.0f", plan.totalSeconds)) 秒（约 \(String(format: "%.1f", plan.speed)) 倍速，结尾停 1 秒）")
                    .font(.caption2).foregroundColor(AutoMapStyle.dim)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 14)
        }
    }

    private func floorText(_ data: AutoMapData, pageIndex: Int, onStairs: Bool) -> String {
        if data.pages.count == 1 {
            return data.pages[0].isWhole ? "整幅地图" : "分层渐进"
        }
        var text = "相对第 \(pageIndex + 1) 层 / 共 \(data.pages.count) 层"
        if onStairs { text += " · 楼梯中" }
        if manualPage != nil { text += "（手动看）" }
        return text
    }

    private func noteText(_ data: AutoMapData, page: AutoMapPage) -> String {
        var parts: [String] = []
        if let note = data.note { parts.append(note) }
        if page.wallCellCount > 0 { parts.append("灰阶线是点云切出的墙体轮廓") }
        parts.append("各层按真实高度叠放、走到哪层亮哪层；青框是每 1 米等高线（相对起点手机高度），右侧标尺同口径；彩线是三维轨迹按高度着色；白十字是当前位置；黑色是回放还没走到，不是没扫到的检测")
        if !exportMode { parts.append("双指缩放 · 拖动平移 · 双击复位") }
        return parts.joined(separator: " · ")
    }

    private func timeText(_ t: TimeInterval) -> String {
        let s = Int(max(t, 0).rounded())
        return String(format: "%d:%02d", s / 60, s % 60)
    }

    private var dragGesture: some Gesture {
        DragGesture(minimumDistance: 4)
            .onChanged { value in
                if panStart == nil { panStart = pan }
                let base = panStart ?? .zero
                pan = CGSize(width: base.width + value.translation.width,
                             height: base.height + value.translation.height)
            }
            .onEnded { _ in panStart = nil }
    }

    private var magnifyGesture: some Gesture {
        MagnifyGesture()
            .onChanged { value in
                if zoomStart == nil { zoomStart = zoom }
                zoom = min(max((zoomStart ?? 1) * value.magnification, 0.8), 8)
            }
            .onEnded { _ in zoomStart = nil }
    }

    // MARK: 画布（分层渐进，2026-12-22 合并三维轨迹）

    /// 一张画布画全部层：每层预渲染地图按真实高度竖直错开叠放，
    /// 回放走到哪层亮哪层（揭示仍是轨迹扫过的圆盘并集），没走到的层
    /// 只露下一层淡框；三维轨迹线按真实高度投影、每 1 米一档着色；
    /// 每 1 米等高线框只亮已到达的高度（下一米淡框当目标）；地面
    /// 1 米网格在最低层。相机默认跟着当前高度走（爬楼时整栋往下沉、
    /// 新层从上方展开），播到最后 8% 平滑拉远成全图分层；手动选层
    /// 时钉住那层看。性能有界：轨迹段总数 ≤5000 只遍历一遍，离焦点
    /// 超过两层的地图只画一遍不叠模糊，画布外的层整层跳过，
    /// 绝不逐帧碰原始点云。
    private func draw(_ context: GraphicsContext, size: CGSize, data: AutoMapData,
                      pageIndex: Int, currentPage: Int, current: AutoMapPose) {
        let originY = data.poses[0].y
        let focusPage = data.pages[pageIndex]
        let globalIso = AutoMapStyle.bounds(minX: data.minX, minZ: data.minZ,
                                            maxX: data.maxX, maxZ: data.maxZ)
        let focusIso = AutoMapStyle.bounds(minX: focusPage.minX, minZ: focusPage.minZ,
                                           maxX: focusPage.maxX, maxZ: focusPage.maxZ)
        guard globalIso.width > 0, globalIso.height > 0,
              focusIso.width > 0, focusIso.height > 0 else { return }
        // 右侧留 62 点给逐米高度标尺，地图不钻到标尺底下
        let mapWidth = max(size.width - 62, 80)
        let heightFactor = CGFloat(AutoMapStyle.heightFactor)
        // 单层尺度留出上下各一层的错位空间；全图尺度装下整栋高度
        let layerScale = min((mapWidth - 16) / max(focusIso.width, 1),
                             (size.height - 20) / max(focusIso.height + 5.2 * heightFactor, 1))
        let stackScale = min((mapWidth - 16) / globalIso.width,
                             (size.height - 20) / max(globalIso.height
                                 + CGFloat(data.maxY - data.minY) * heightFactor, 1))
        var endBlend: CGFloat = 0
        if manualPage == nil, data.duration > 0 {
            let s = min(max((playTime / data.duration - 0.92) / 0.08, 0), 1)
            endBlend = CGFloat(s * s * (3 - 2 * s))
        }
        let scale = (layerScale + (stackScale - layerScale) * endBlend) * zoom
        let midY = (data.minY + data.maxY) / 2
        let focusY = manualPage != nil ? focusPage.centerY
            : current.y + (midY - current.y) * Float(endBlend)
        let centreX = manualPage != nil ? (focusPage.minX + focusPage.maxX) / 2
            : current.x + ((data.minX + data.maxX) / 2 - current.x) * Float(endBlend)
        let centreZ = manualPage != nil ? (focusPage.minZ + focusPage.maxZ) / 2
            : current.z + ((data.minZ + data.maxZ) / 2 - current.z) * Float(endBlend)
        let centreIso = AutoMapStyle.project(x: centreX, z: centreZ)
        let screenCentre = CGPoint(x: mapWidth / 2 + pan.width,
                                   y: size.height / 2 + pan.height)
        // 等角/菱形投影 + 高度竖直错位。ARKit 朝向是会话起始方向，
        // 不是真北，所以不画指北针冒充；比例尺沿地图轴画斜段。
        let toScreen: (Float, Float, Float) -> CGPoint = { x, y, z in
            let p = AutoMapStyle.project(x: x, z: z)
            return CGPoint(x: screenCentre.x + (p.x - centreIso.x) * scale,
                           y: screenCentre.y + (p.y - centreIso.y) * scale
                               - CGFloat(y - focusY) * heightFactor * scale)
        }
        func sheetCorners(_ page: AutoMapPage) -> [CGPoint] {
            [toScreen(page.minX, page.centerY, page.minZ),
             toScreen(page.maxX, page.centerY, page.minZ),
             toScreen(page.maxX, page.centerY, page.maxZ),
             toScreen(page.minX, page.centerY, page.maxZ)]
        }
        func sheetPath(_ corners: [CGPoint]) -> Path {
            var out = Path()
            out.move(to: corners[0])
            for p in corners.dropFirst() { out.addLine(to: p) }
            out.closeSubpath()
            return out
        }
        func sheetRect(_ page: AutoMapPage) -> CGRect {
            let iso = AutoMapStyle.bounds(minX: page.minX, minZ: page.minZ,
                                          maxX: page.maxX, maxZ: page.maxZ)
            return CGRect(
                x: screenCentre.x + (iso.minX - centreIso.x) * scale,
                y: screenCentre.y + (iso.minY - centreIso.y) * scale
                    - CGFloat(page.centerY - focusY) * heightFactor * scale,
                width: iso.width * scale, height: iso.height * scale)
        }
        func blurPoints(_ metres: Double) -> CGFloat {
            min(max(CGFloat(metres) * scale, 5), 26)
        }
        // 同一张中性灰预渲染图画两种风格：黑白硬裁剪；渐变掩模模糊叠层
        func drawMap(_ image: UIImage, mask: Path, rect: CGRect,
                     opacity: Double, blur: CGFloat?) {
            context.drawLayer { layer in
                var c = layer
                if let blur = blur {
                    c.clipToLayer { m in
                        m.addFilter(.blur(radius: blur))
                        m.fill(mask, with: .color(.white))
                    }
                } else {
                    c.clip(to: mask)
                }
                c.opacity = opacity
                c.draw(Image(uiImage: image).interpolation(.low), in: rect)
            }
        }

        // 地面 1 米网格（原三维轨迹同口径，画在最低整数米高度；
        // 范围过大步长自动放大，线数有界）
        let gridBounds = endBlend < 0.5
            ? (data.pages[0].minX, data.pages[0].minZ,
               data.pages[0].maxX, data.pages[0].maxZ)
            : (data.minX, data.minZ, data.maxX, data.maxZ)
        var gridStep: Float = 1
        while max(gridBounds.2 - gridBounds.0,
                  gridBounds.3 - gridBounds.1) / gridStep > 40 { gridStep *= 2 }
        var grid = Path()
        var gx = floor(gridBounds.0 / gridStep) * gridStep
        while gx <= gridBounds.2 + 0.001 {
            grid.move(to: toScreen(gx, floor(data.minY), gridBounds.1))
            grid.addLine(to: toScreen(gx, floor(data.minY), gridBounds.3))
            gx += gridStep
        }
        var gz = floor(gridBounds.1 / gridStep) * gridStep
        while gz <= gridBounds.3 + 0.001 {
            grid.move(to: toScreen(gridBounds.0, floor(data.minY), gz))
            grid.addLine(to: toScreen(gridBounds.2, floor(data.minY), gz))
            gz += gridStep
        }
        context.stroke(grid, with: .color(AutoMapStyle.divider.opacity(0.35)),
                       lineWidth: 1)

        // 每 1 米等高线框（相对起点手机高度，原三维轨迹口径不变）：
        // 已到达的亮、下一米淡框、更远的不画（黑的才是没走到）；
        // 框的范围随结尾拉远从焦点层平滑扩到全图，不跳变
        let reached = data.heightReached(at: playTime)
        let contourMinX = focusPage.minX + (data.minX - focusPage.minX) * Float(endBlend)
        let contourMinZ = focusPage.minZ + (data.minZ - focusPage.minZ) * Float(endBlend)
        let contourMaxX = focusPage.maxX + (data.maxX - focusPage.maxX) * Float(endBlend)
        let contourMaxZ = focusPage.maxZ + (data.maxZ - focusPage.maxZ) * Float(endBlend)
        let metreRange = Double(data.maxY - data.minY)
        let contourLabelStep = metreRange <= 8 ? 1 : 2
        var metre = Int(ceil(Double(data.minY - originY)))
        let topMetre = Int(floor(Double(data.maxY - originY)))
        while metre <= topMetre {
            let y = originY + Float(metre)
            let isReached = y <= reached.hi + 0.01 && y >= reached.lo - 0.01
            let isNext = (y > reached.hi && y <= reached.hi + 1.01)
                || (y < reached.lo && y >= reached.lo - 1.01)
            if isReached || isNext {
                let corners = [toScreen(contourMinX, y, contourMinZ),
                               toScreen(contourMaxX, y, contourMinZ),
                               toScreen(contourMaxX, y, contourMaxZ),
                               toScreen(contourMinX, y, contourMaxZ)]
                context.stroke(sheetPath(corners),
                               with: .color(AutoMapStyle.color(
                                   AutoMapStyle.contourRGB,
                                   opacity: isReached ? 0.38 : 0.12)),
                               lineWidth: 1)
                if metre % contourLabelStep == 0 {
                    label(context, metre == 0 ? "0m" : String(format: "%+dm", metre),
                          at: CGPoint(x: corners[1].x + 4, y: corners[1].y),
                          color: AutoMapStyle.color(AutoMapStyle.contourRGB,
                                                    opacity: isReached ? 0.85 : 0.4))
                }
            }
            metre += 1
        }

        // 各层地图底到顶叠放揭示；已走轨迹段顺手收集给三维轨迹线
        var allWalked: [AutoMapPiece] = []
        let canvasRect = CGRect(origin: .zero, size: size)
            .insetBy(dx: -90, dy: -90)
        for idx in data.pages.indices {
            let page = data.pages[idx]
            let pieces = walkedPieces(page)
            allWalked.append(contentsOf: pieces)
            let corners = sheetCorners(page)
            if pieces.isEmpty, idx != currentPage {
                // 只露相邻未展开层的淡框当目标，更远的层保持黑（没走到）；
                // 当前层在 t=0 段为空也要画（靠当前位置揭示圆盘亮脚下）
                if abs(idx - pageIndex) == 1 || idx == pageIndex {
                    context.stroke(sheetPath(corners),
                                   with: .color(AutoMapStyle.dim.opacity(0.45)),
                                   style: StrokeStyle(lineWidth: 1, dash: [5, 5]))
                    label(context, "第\(idx + 1)层未展开",
                          at: CGPoint(x: corners[3].x + 4, y: corners[3].y + 10),
                          color: AutoMapStyle.dim.opacity(0.8))
                }
                continue
            }
            let dim = idx == pageIndex ? 1.0
                : max(0.42, 0.80 - 0.13 * Double(abs(idx - pageIndex)))
            let rect = sheetRect(page)
            if rect.intersects(canvasRect), let image = page.mapImage {
                // 揭示圆盘在本层平面上：路径先纵向拉回未压扁坐标按
                // 真实半径描粗线再压回去，半径不掺假（同旧自动地图）
                let layerCentreY = screenCentre.y
                    - CGFloat(page.centerY - focusY) * heightFactor * scale
                let stretch = CGAffineTransform(a: 1, b: 0, c: 0, d: 2,
                                                tx: 0, ty: -layerCentreY)
                let squash = CGAffineTransform(a: 1, b: 0, c: 0, d: 0.5,
                                               tx: 0, ty: layerCentreY * 0.5)
                let walked = path(pieces) { x, z in
                    toScreen(x, page.centerY, z)
                }
                func revealPath(_ radius: Double) -> Path {
                    var out = walked.applying(stretch).strokedPath(StrokeStyle(
                        lineWidth: CGFloat(radius * 2) * scale,
                        lineCap: .round, lineJoin: .round)).applying(squash)
                    if idx == currentPage {
                        out.addPath(ellipse(
                            centre: toScreen(current.x, page.centerY, current.z),
                            radius: CGFloat(radius) * scale))
                    }
                    return out
                }
                let reveal = revealPath(Double(AutoMapBuilder.revealRadius))
                if look == .mono || abs(idx - pageIndex) > 2 {
                    // 远层只画一遍：模糊叠层留给焦点附近，帧成本有界
                    drawMap(image, mask: reveal, rect: rect,
                            opacity: (look == .mono
                                ? AutoMapStyle.monoOpacity
                                : AutoMapStyle.gradientOuterOpacity) * dim,
                            blur: nil)
                } else {
                    drawMap(image, mask: reveal, rect: rect,
                            opacity: AutoMapStyle.gradientOuterOpacity * dim,
                            blur: blurPoints(AutoMapStyle.gradientEdgeBlurMetres))
                    drawMap(image,
                            mask: revealPath(AutoMapStyle.gradientInnerRadius),
                            rect: rect,
                            opacity: AutoMapStyle.gradientInnerOpacity * dim,
                            blur: blurPoints(AutoMapStyle.gradientInnerBlurMetres))
                    context.drawLayer { layer in
                        var c = layer
                        c.addFilter(.blur(radius: blurPoints(
                            AutoMapStyle.gradientWashBlurMetres)))
                        c.fill(revealPath(AutoMapStyle.gradientWashRadius),
                               with: .color(AutoMapStyle.color(
                                   AutoMapStyle.lightRGB,
                                   opacity: AutoMapStyle.gradientWashOpacity * dim)))
                    }
                }
            }
            // 层板边框 + 层名（焦点层最亮，往下逐层压暗）
            context.stroke(sheetPath(corners),
                           with: .color(AutoMapStyle.text.opacity(
                               idx == pageIndex ? 0.75 : 0.35 * dim)),
                           lineWidth: idx == pageIndex ? 1.6 : 1)
            label(context,
                  "第\(idx + 1)层 \(String(format: "%+.1f", Double(page.centerY - originY)))m",
                  at: CGPoint(x: corners[3].x + 4, y: corners[3].y + 10),
                  color: AutoMapStyle.text.opacity(dim))
        }

        // 当前位置白色柔光只给渐变，落在当前层平面上
        if look == .gradient {
            let centre = toScreen(current.x, data.pages[currentPage].centerY,
                                  current.z)
            let radius = CGFloat(AutoMapBuilder.lightRadius) * scale
            context.fill(ellipse(centre: centre, radius: radius),
                         with: .radialGradient(
                            Gradient(colors: [
                                AutoMapStyle.color(AutoMapStyle.lightRGB,
                                                   opacity: AutoMapStyle.lightOpacity),
                                AutoMapStyle.color(AutoMapStyle.lightRGB, opacity: 0.06),
                                .clear]),
                            center: centre, startRadius: 0, endRadius: radius * 0.85))
        }

        // 三维轨迹线：已走部分按真实高度投影、每 1 米一档着色
        // （原三维轨迹口径）；没走到的不画，不提前剧透整条路线
        context.stroke(path3D(allWalked, toScreen: toScreen),
                       with: .color(AutoMapStyle.pathShadow.opacity(0.65)),
                       style: StrokeStyle(lineWidth: 3.6, lineCap: .round,
                                          lineJoin: .round))
        var bands: [Int: [AutoMapPiece]] = [:]
        for piece in allWalked {
            let band = Int(floor(Double((piece.a.y + piece.b.y) / 2 - originY)))
            bands[band, default: []].append(piece)
        }
        for (band, subset) in bands {
            let palette = AutoMapStyle.bandRGBs
            let rgb = palette[((band % palette.count) + palette.count) % palette.count]
            context.stroke(path3D(subset, toScreen: toScreen),
                           with: .color(AutoMapStyle.color(rgb)),
                           style: StrokeStyle(lineWidth: 2.4, lineCap: .round,
                                              lineJoin: .round))
        }

        for marker in data.markers
        where playTime >= marker.t
            && abs(marker.pair - pageIndex) <= 2 {
            let y = (data.pages[marker.pair].centerY
                + data.pages[marker.pair + 1].centerY) / 2
            stairs(context, at: toScreen(marker.x, y, marker.z),
                   text: marker.up ? "上楼" : "下楼")
        }
        endpoint(context,
                 at: toScreen(data.poses[0].x, data.poses[0].y, data.poses[0].z),
                 text: "起", color: AutoMapStyle.color(AutoMapStyle.startRGB))
        if playTime >= data.endRevealT {
            endpoint(context,
                     at: toScreen(data.poses.last!.x, data.poses.last!.y,
                                  data.poses.last!.z),
                     text: "终", color: AutoMapStyle.color(AutoMapStyle.endRGB))
        }
        // 当前位置垂线落到当前层平面，高度一眼对得上层板
        var drop = Path()
        drop.move(to: toScreen(current.x, current.y, current.z))
        drop.addLine(to: toScreen(current.x,
                                  data.pages[currentPage].centerY, current.z))
        context.stroke(drop, with: .color(AutoMapStyle.player.opacity(0.5)),
                       lineWidth: 1)
        player(context, data: data,
               at: toScreen(current.x, current.y, current.z),
               toScreen: toScreen)
        scaleBar(context, size: size, scale: scale)
        heightRuler(context, size: size, data: data, current: current)
    }

    /// 本层已走轨迹段（正在走的那一段按时间截断）。点数上限见抽稀，
    /// 每帧建得起；渐变路线分档也用这一份，不重复遍历原始采样。
    private func walkedPieces(_ page: AutoMapPage) -> [AutoMapPiece] {
        var out: [AutoMapPiece] = []
        for piece in page.pieces {
            if piece.a.t >= playTime { continue }
            let end: AutoMapPose
            if piece.b.t <= playTime {
                end = piece.b
            } else {
                let span = piece.b.t - piece.a.t
                let f: Float = span > 0 ? Float((playTime - piece.a.t) / span) : 0
                end = AutoMapPose(t: playTime,
                                  x: piece.a.x + (piece.b.x - piece.a.x) * f,
                                  y: piece.a.y + (piece.b.y - piece.a.y) * f,
                                  z: piece.a.z + (piece.b.z - piece.a.z) * f)
            }
            out.append(AutoMapPiece(a: piece.a, b: end))
        }
        return out
    }

    /// 轨迹段连成路径（接得上就连着画，断段/换层/分档边界处抬笔）
    private func path(_ pieces: [AutoMapPiece],
                      toScreen: (Float, Float) -> CGPoint) -> Path {
        var out = Path()
        var previous: AutoMapPose?
        for piece in pieces {
            if let p = previous, p.t == piece.a.t, p.x == piece.a.x, p.z == piece.a.z {
                out.addLine(to: toScreen(piece.b.x, piece.b.z))
            } else {
                out.move(to: toScreen(piece.a.x, piece.a.z))
                out.addLine(to: toScreen(piece.b.x, piece.b.z))
            }
            previous = piece.b
        }
        return out
    }

    /// 三维轨迹段连成路径（端点用真实高度投影；接得上连着画，
    /// 跳变/分档边界处抬笔）
    private func path3D(_ pieces: [AutoMapPiece],
                        toScreen: (Float, Float, Float) -> CGPoint) -> Path {
        var out = Path()
        var previous: AutoMapPose?
        for piece in pieces {
            if let p = previous, p.t == piece.a.t,
               p.x == piece.a.x, p.y == piece.a.y, p.z == piece.a.z {
                out.addLine(to: toScreen(piece.b.x, piece.b.y, piece.b.z))
            } else {
                out.move(to: toScreen(piece.a.x, piece.a.y, piece.a.z))
                out.addLine(to: toScreen(piece.b.x, piece.b.y, piece.b.z))
            }
            previous = piece.b
        }
        return out
    }

    /// 世界圆在等角下的样子：宽 2r、高 r 的椭圆
    private func ellipse(centre: CGPoint, radius: CGFloat) -> Path {
        Path(ellipseIn: CGRect(x: centre.x - radius, y: centre.y - radius / 2,
                               width: radius * 2, height: radius))
    }

    private func diamond(centre: CGPoint, radius: CGFloat) -> Path {
        var p = Path()
        p.move(to: CGPoint(x: centre.x, y: centre.y - radius))
        p.addLine(to: CGPoint(x: centre.x + radius * 1.35, y: centre.y))
        p.addLine(to: CGPoint(x: centre.x, y: centre.y + radius))
        p.addLine(to: CGPoint(x: centre.x - radius * 1.35, y: centre.y))
        p.closeSubpath()
        return p
    }

    private func label(_ context: GraphicsContext, _ text: String,
                       at point: CGPoint, color: Color) {
        context.draw(Text(text)
                        .font(.system(size: 12, weight: .bold, design: .serif))
                        .foregroundStyle(color),
                     at: point, anchor: .leading)
    }

    /// 楼梯标记：浅灰菱形 + 三道踏步横线 + 上楼/下楼（原创几何）
    private func stairs(_ context: GraphicsContext, at p: CGPoint, text: String) {
        context.fill(diamond(centre: p, radius: 9),
                     with: .color(Color(red: 0.07, green: 0.07, blue: 0.08)))
        context.stroke(diamond(centre: p, radius: 9),
                       with: .color(AutoMapStyle.marker), lineWidth: 1.6)
        var steps = Path()
        for k in [CGFloat(-4), 0, 4] {
            let half = 6 - abs(k) * 0.6
            steps.move(to: CGPoint(x: p.x - half, y: p.y + k))
            steps.addLine(to: CGPoint(x: p.x + half, y: p.y + k))
        }
        context.stroke(steps, with: .color(AutoMapStyle.marker), lineWidth: 1.4)
        label(context, text, at: CGPoint(x: p.x + 15, y: p.y),
              color: AutoMapStyle.marker)
    }

    /// 起点/终点：克制的小菱形环 + 中心点 + 一个汉字
    private func endpoint(_ context: GraphicsContext, at p: CGPoint,
                          text: String, color: Color) {
        context.stroke(diamond(centre: p, radius: 8), with: .color(color),
                       lineWidth: 1.6)
        context.fill(Path(ellipseIn: CGRect(x: p.x - 2.2, y: p.y - 2.2,
                                            width: 4.4, height: 4.4)),
                     with: .color(color))
        label(context, text, at: CGPoint(x: p.x + 13, y: p.y), color: color)
    }

    /// 当前位置：白十字（黑描边）+ 行进方向小箭头。方向取轨迹
    /// 前后一小段的三维位移再投影，爬楼时箭头在画面上真往上指；
    /// 方向算不出时只有十字。
    private func player(_ context: GraphicsContext, data: AutoMapData,
                        at p: CGPoint,
                        toScreen: (Float, Float, Float) -> CGPoint) {
        var direction: CGPoint?
        for window in [0.75, 1.5, 3.0, 6.0] as [TimeInterval] {
            let a = data.pose(at: playTime - window)
            let b = data.pose(at: playTime + window)
            let pa = toScreen(a.x, a.y, a.z)
            let pb = toScreen(b.x, b.y, b.z)
            let d = CGPoint(x: pb.x - pa.x, y: pb.y - pa.y)
            if hypot(d.x, d.y) >= 8 {
                direction = d
                break
            }
        }
        if let d = direction {
            let n = hypot(d.x, d.y)
            let u = CGPoint(x: d.x / n, y: d.y / n)
            let tip = CGPoint(x: p.x + u.x * 21, y: p.y + u.y * 21)
            var arrow = Path()
            arrow.move(to: p)
            arrow.addLine(to: tip)
            let angle = atan2(Double(u.y), Double(u.x))
            for side in [2.75, -2.75] {
                arrow.move(to: tip)
                arrow.addLine(to: CGPoint(x: tip.x + CGFloat(cos(angle + side)) * 8,
                                          y: tip.y + CGFloat(sin(angle + side)) * 8))
            }
            context.stroke(arrow, with: .color(Color(red: 0.02, green: 0.02, blue: 0.03)),
                           style: StrokeStyle(lineWidth: 4, lineCap: .round,
                                              lineJoin: .round))
            context.stroke(arrow, with: .color(AutoMapStyle.player),
                           style: StrokeStyle(lineWidth: 2.2, lineCap: .round,
                                              lineJoin: .round))
        }
        var cross = Path()
        cross.move(to: CGPoint(x: p.x - 9, y: p.y))
        cross.addLine(to: CGPoint(x: p.x + 9, y: p.y))
        cross.move(to: CGPoint(x: p.x, y: p.y - 9))
        cross.addLine(to: CGPoint(x: p.x, y: p.y + 9))
        context.stroke(cross, with: .color(Color(red: 0.02, green: 0.02, blue: 0.03)),
                       lineWidth: 4.5)
        context.stroke(cross, with: .color(AutoMapStyle.player), lineWidth: 2.2)
        context.fill(Path(ellipseIn: CGRect(x: p.x - 2, y: p.y - 2,
                                            width: 4, height: 4)),
                     with: .color(AutoMapStyle.text))
    }

    /// 右侧逐米高度标尺（2026-12-15 加；2026-12-22 起与画布里
    /// 每 1 米等高线框同口径并存）：每 1 米一刻度（相对起点手机
    /// 高度），长刻度是各层中心，白三角是当前高度。底衬半透明
    /// 深色，黑白和渐变都看得清；地图区已让出这 62 点。
    private func heightRuler(_ context: GraphicsContext, size: CGSize,
                             data: AutoMapData, current: AutoMapPose) {
        let originY = data.poses[0].y
        var lo = Double(data.minY - originY) - 0.5
        var hi = Double(data.maxY - originY) + 0.5
        if hi - lo < 2 { let mid = (lo + hi) / 2; lo = mid - 1; hi = mid + 1 }
        // 正常界面右上角有风格选择器，标尺从它下面开始；视频里没选择器
        let top: CGFloat = exportMode ? 26 : 62
        let bottom = size.height - 18
        guard bottom - top > 60 else { return }
        let axisX = size.width - 16
        func yFor(_ metres: Double) -> CGFloat {
            bottom - CGFloat((metres - lo) / (hi - lo)) * (bottom - top)
        }
        context.fill(Path(roundedRect: CGRect(x: size.width - 60, y: top - 18,
                                              width: 58, height: bottom - top + 28),
                          cornerRadius: 7),
                     with: .color(AutoMapStyle.color(AutoMapStyle.panelRGB, opacity: 0.82)))
        context.draw(Text("高度").font(.system(size: 10, weight: .bold))
                        .foregroundStyle(AutoMapStyle.dim),
                     at: CGPoint(x: size.width - 31, y: top - 9), anchor: .center)
        var axis = Path()
        axis.move(to: CGPoint(x: axisX, y: top))
        axis.addLine(to: CGPoint(x: axisX, y: bottom))
        context.stroke(axis, with: .color(AutoMapStyle.divider), lineWidth: 1.2)
        // 每 1 米一刻度；米数标签按跨度抽疏，免得高楼挤成一团
        let range = hi - lo
        let labelStep = range <= 20 ? 1 : (range <= 40 ? 2 : (range <= 90 ? 5 : 10))
        var ticks = Path()
        var metre = Int(ceil(lo))
        while Double(metre) <= hi {
            let y = yFor(Double(metre))
            ticks.move(to: CGPoint(x: axisX - 6, y: y))
            ticks.addLine(to: CGPoint(x: axisX, y: y))
            if metre % labelStep == 0 {
                context.draw(Text(metre == 0 ? "0" : String(format: "%+d", metre))
                                .font(.system(size: 9)).foregroundStyle(AutoMapStyle.dim),
                             at: CGPoint(x: axisX - 9, y: y), anchor: .trailing)
            }
            metre += 1
        }
        context.stroke(ticks, with: .color(AutoMapStyle.dim), lineWidth: 1)
        // 认出的楼层中心：冷白长刻度（整幅/单层也标，就是那一层）
        var floors = Path()
        for page in data.pages {
            let y = yFor(Double(page.centerY - originY))
            floors.move(to: CGPoint(x: axisX - 12, y: y))
            floors.addLine(to: CGPoint(x: axisX + 4, y: y))
        }
        context.stroke(floors, with: .color(AutoMapStyle.text), lineWidth: 2)
        // 当前高度：白三角指向轴线 + 一道细线
        let cy = yFor(Double(current.y - originY))
        var marker = Path()
        marker.move(to: CGPoint(x: axisX + 3, y: cy))
        marker.addLine(to: CGPoint(x: axisX + 12, y: cy - 6))
        marker.addLine(to: CGPoint(x: axisX + 12, y: cy + 6))
        marker.closeSubpath()
        context.fill(marker, with: .color(AutoMapStyle.player))
        var line = Path()
        line.move(to: CGPoint(x: axisX - 12, y: cy))
        line.addLine(to: CGPoint(x: axisX + 3, y: cy))
        context.stroke(line, with: .color(AutoMapStyle.player), lineWidth: 1.4)
    }

    /// 比例尺：沿地图 X 轴的斜段。等角下 1 米的屏幕长随方向变，
    /// 横条标米数是撒谎，所以斜段 + 明说「沿地图轴」。
    private func scaleBar(_ context: GraphicsContext, size: CGSize, scale: CGFloat) {
        let metres = [1, 2, 5, 10, 20].first { CGFloat($0) * scale * 0.79 >= 46 } ?? 20
        let dx = CGFloat(metres) * CGFloat(AutoMapStyle.isoHorizontal) * scale
        let dy = CGFloat(metres) * CGFloat(AutoMapStyle.isoVertical) * scale
        let origin = CGPoint(x: 18, y: size.height - 16 - dy)
        let end = CGPoint(x: origin.x + dx, y: origin.y + dy)
        var bar = Path()
        bar.move(to: origin)
        bar.addLine(to: end)
        for p in [origin, end] {
            bar.move(to: CGPoint(x: p.x - 2.5, y: p.y + 5))
            bar.addLine(to: CGPoint(x: p.x + 2.5, y: p.y - 5))
        }
        context.stroke(bar, with: .color(AutoMapStyle.dim), lineWidth: 1.4)
        label(context, "\(metres) 米（沿地图轴）",
              at: CGPoint(x: end.x + 8, y: end.y), color: AutoMapStyle.dim)
    }
}

/// 轨迹回放视频导出（2026-12-15 用户要求）：离线逐帧渲染分层渐进，
/// 不录屏、不要任何新权限。每帧复用建图时预渲染好的地图图和抽稀
/// 轨迹段（ImageRenderer 画同一个 AutoMapReplayView），绝不逐帧碰
/// 几十万原始点；帧数有硬上限（最长 24 秒动画 + 1 秒结尾停留，
/// 20 帧/秒共 500 帧），逐帧 autoreleasepool 释放，内存不随扫描
/// 长度涨。H.264 MP4 720×1280，码率 3 Mbps；有进度、可取消，
/// 取消/失败删半成品，成功交现有分享面板。
@MainActor
private final class AutoMapVideoExporter: ObservableObject {
    @Published private(set) var progress: Double?
    @Published var finishedURL: URL?
    @Published var errorText: String?
    private var task: Task<Void, Never>?

    static let fps = 20
    static let width = 720
    static let height = 1280
    static let holdSeconds = 1.0

    struct Plan {
        let animationSeconds: Double
        let speed: Double
        var totalSeconds: Double { animationSeconds + holdSeconds }
        var frameCount: Int {
            max(2, Int((animationSeconds * Double(fps)).rounded()))
                + Int(holdSeconds * Double(fps))
        }
    }

    /// 时长口径：短扫描接近原速，长扫描自动加速，动画最长 24 秒。
    /// 例：30 秒扫描→6 秒（5 倍速）；402 秒→24 秒（约 16.8 倍速）。
    static func plan(duration: TimeInterval) -> Plan {
        let d = max(duration, 0.1)
        let animation = min(24.0, max(min(d, 6.0), d / 12.0))
        return Plan(animationSeconds: animation, speed: d / animation)
    }

    func start(duration: TimeInterval,
               render: @escaping @MainActor (TimeInterval) -> UIImage?) {
        guard task == nil else { return }
        errorText = nil
        finishedURL = nil
        progress = 0
        task = Task { [weak self] in
            await self?.export(duration: duration, render: render)
            self?.task = nil
            self?.progress = nil
        }
    }

    func cancel() { task?.cancel() }

    private struct ExportError: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    private func export(duration: TimeInterval,
                        render: @escaping @MainActor (TimeInterval) -> UIImage?) async {
        let plan = Self.plan(duration: duration)
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd'T'HHmmss"
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("trajectory-\(formatter.string(from: Date())).mp4")
        try? FileManager.default.removeItem(at: url)
        do {
            let writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
            let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: Self.width,
                AVVideoHeightKey: Self.height,
                AVVideoCompressionPropertiesKey: [
                    AVVideoAverageBitRateKey: 3_000_000,
                    AVVideoExpectedSourceFrameRateKey: Self.fps,
                    AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
                ],
            ])
            input.expectsMediaDataInRealTime = false
            let adaptor = AVAssetWriterInputPixelBufferAdaptor(
                assetWriterInput: input,
                sourcePixelBufferAttributes: [
                    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                    kCVPixelBufferWidthKey as String: Self.width,
                    kCVPixelBufferHeightKey as String: Self.height,
                ])
            guard writer.canAdd(input) else {
                throw ExportError(message: "视频编码器不接受这个规格")
            }
            writer.add(input)
            guard writer.startWriting() else {
                throw ExportError(message: writer.error?.localizedDescription ?? "视频文件打不开")
            }
            writer.startSession(atSourceTime: .zero)

            let animationFrames = max(2, Int((plan.animationSeconds * Double(Self.fps)).rounded()))
            let total = plan.frameCount
            for frame in 0..<total {
                if Task.isCancelled {
                    writer.cancelWriting()
                    try? FileManager.default.removeItem(at: url)
                    return
                }
                while !input.isReadyForMoreMediaData {
                    if Task.isCancelled {
                        writer.cancelWriting()
                        try? FileManager.default.removeItem(at: url)
                        return
                    }
                    try? await Task.sleep(nanoseconds: 10_000_000)
                }
                // 结尾停留帧都画最后一刻；动画帧首尾都含
                let time = frame >= animationFrames ? duration
                    : duration * Double(frame) / Double(animationFrames - 1)
                let stamp = CMTime(value: CMTimeValue(frame),
                                   timescale: CMTimeScale(Self.fps))
                try autoreleasepool {
                    guard let image = render(time), let cg = image.cgImage else {
                        throw ExportError(message: "第 \(frame + 1) 帧画不出来")
                    }
                    guard let buffer = Self.pixelBuffer(from: cg, pool: adaptor.pixelBufferPool) else {
                        throw ExportError(message: "视频帧缓冲不够，关掉几个后台应用再试")
                    }
                    guard adaptor.append(buffer, withPresentationTime: stamp) else {
                        throw ExportError(message: writer.error?.localizedDescription ?? "写视频帧失败")
                    }
                }
                if frame % 5 == 0 || frame == total - 1 {
                    progress = Double(frame + 1) / Double(total)
                }
                // 让界面喘口气刷进度、响应取消（渲染在主线程，逐帧不让会卡死）
                await Task.yield()
            }
            input.markAsFinished()
            await writer.finishWriting()
            guard writer.status == .completed else {
                throw ExportError(message: writer.error?.localizedDescription ?? "视频收尾失败")
            }
            finishedURL = url
        } catch {
            try? FileManager.default.removeItem(at: url)
            if !Task.isCancelled {
                errorText = "\(error.localizedDescription)。扫描数据没动，可以再试一次。"
            }
        }
    }

    private static func pixelBuffer(from image: CGImage,
                                    pool: CVPixelBufferPool?) -> CVPixelBuffer? {
        var buffer: CVPixelBuffer?
        if let pool = pool {
            CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer)
        }
        if buffer == nil {
            CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA,
                                [kCVPixelBufferCGImageCompatibilityKey: true,
                                 kCVPixelBufferCGBitmapContextCompatibilityKey: true] as CFDictionary,
                                &buffer)
        }
        guard let buffer = buffer else { return nil }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let context = CGContext(
            data: CVPixelBufferGetBaseAddress(buffer),
            width: width, height: height, bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                | CGBitmapInfo.byteOrder32Little.rawValue) else { return nil }
        context.setFillColor(AutoMapStyle.uiColor(AutoMapStyle.panelRGB).cgColor)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        return buffer
    }
}


// MARK: - 回环校正（2026-12-15 第 2 项）
//
// 实话先说清：ARKit 的位姿本身改不了，扫描时它漂了多少就是多少。
// 这里做的是扫后校正——拿融合关键帧（最多 64 帧，每帧有激光雷达
// 深度图 + 当时位姿）找「走了一大圈又回到同一处、朝向也接近」的
// 帧对，用两帧深度点云做 ICP 对齐验证（贴不上就不是回环，绝不拿
// 轨迹平滑冒充），再把里程计边 + 回环边放进位姿图做线性最小二乘，
// 给每个关键帧算一个校正变换，轨迹和稠密点按时间插值套校正。
// 结果是独立的一份「校正后」，原始轨迹/点云/存档一根汗毛不动，
// 可以对比、可以放弃、可以单独导出 PLY。
//
// 边界（界面里也这么写，不吹）：
// - 只校正偏航 + 三维平移。ARKit 重力对齐，俯仰/横滚漂移小，也
//   测不准，硬校只会把地面弄歪。
// - 关键帧上限 64 且会抽稀最冗余的中间帧：首帧和最新帧永不删，
//   所以「绕一圈回起点」最容易认；中途的回环帧可能已被抽掉。
// - 反方向重访（视线差 180°）深度几乎不重叠，按设计不认。
// - 单条回环只知道总漂移、不知道漂移发生在哪一段：位姿图按路程
//   分摊，终点能合上，中段仍可能残留（合成非线性漂移实测：终点
//   80cm→5cm，中段最大仍有 43cm）。多条回环才压得住中段。
// - 稠密点按出生时间套校正：点在体素里被后来的观测平均过（前 8 次），
//   校正后的点云是近似，不是逐帧重建；粗网格/融合模型/精细模型
//   不跟着变（要接需协调者另行接线，见 LoopClosureResult）。
// - 崩溃恢复档没有融合关键帧，做不了，如实说。
//
// 常数与 hidden_files/loop-closure-2026-12-15/ 的 Python 镜像共用，
// 测试解析本文件核对；改一边必须改另一边。

enum LoopClosureConfig {
    static let minTimeGap: Double = 15.0          // 两帧至少隔 15 秒
    static let minPathGap: Float = 6.0            // 中间至少走了 6 米
    static let minIndexGap: Int = 3
    static let maxCameraDistance: Float = 2.5     // 漂移后相机位置仍须在 2.5 米内
    static let maxViewAngleDegrees: Float = 55.0
    static let maxCandidates: Int = 16
    static let maxLoops: Int = 6
    static let icpGates: [Float] = [0.80, 0.50, 0.30, 0.20, 0.12, 0.08]
    static let icpIterationsPerGate = 8
    static let inlierDistance: Float = 0.10
    static let minInliers: Int = 120
    static let minInlierRatio: Float = 0.30
    static let maxInlierRMSE: Float = 0.065
    static let minHorizontalSpread: Float = 0.25  // XZ 协方差小特征值开方，防单面墙滑动
    static let minVerticalStd: Float = 0.12
    static let maxLoopYawDegrees: Float = 20.0
    static let maxLoopCameraShift: Float = 2.0
    static let loopSigmaTranslation: Double = 0.05
    static let loopSigmaYawDegrees: Double = 0.5
    static let odoSigmaTranslationBase: Double = 0.03
    static let odoSigmaTranslationPerMetre: Double = 0.015
    static let odoSigmaYawDegreesBase: Double = 0.25
    static let odoSigmaYawDegreesPerMetre: Double = 0.15
    static let maxLoopResidual: Float = 0.35
    // 以下只在 Swift 侧（取数/显示上限，镜像的合成云用同量级点数）
    static let maxCloudPointsPerFrame = 2500
    static let cloudVoxel: Float = 0.04
    static let minCloudPoints = 200
    static let displayPointCap = 70000
    static let metricGate: Float = 1.0            // 最近邻统计的搜索上限，找不到按 1 米计
}

/// 一个校正变换：绕原点偏航 + 平移。C(p) = R_y(yaw)(p-origin)+origin+t
struct LoopTransform {
    var yaw: Float = 0
    var translation = SIMD3<Float>(0, 0, 0)

    static func rotateY(_ yaw: Float, _ p: SIMD3<Float>) -> SIMD3<Float> {
        let c = cos(yaw), s = sin(yaw)
        // 右手系 Y 向上：x' = x cos + z sin，z' = -x sin + z cos
        return SIMD3<Float>(p.x * c + p.z * s, p.y, -p.x * s + p.z * c)
    }
    func apply(_ p: SIMD3<Float>, origin: SIMD3<Float>) -> SIMD3<Float> {
        Self.rotateY(yaw, p - origin) + origin + translation
    }
    /// other ∘ self（先 self 后 other）
    func then(_ other: LoopTransform) -> LoopTransform {
        LoopTransform(yaw: yaw + other.yaw,
                      translation: Self.rotateY(other.yaw, translation) + other.translation)
    }
}

struct LoopClosureInfo: Identifiable {
    let id: Int
    let earlySeconds: Double      // 相对首帧
    let lateSeconds: Double
    let inliers: Int
    let inlierRatio: Float
    let rmse: Float
    let medianBefore: Float
    let medianAfter: Float
    let cameraShift: Float
    let yawDegrees: Float
}

/// 独立的校正后结果。协调者若要把校正接到导出/模型页，用
/// correction(at:) 按时间戳取变换、apply(_:timestamp:) 套点，
/// generation 核对数据没被清空重扫；原始数据不要就地改。
struct LoopClosureResult {
    let origin: SIMD3<Float>
    let nodeTimestamps: [TimeInterval]
    let corrections: [LoopTransform]
    let loops: [LoopClosureInfo]
    let keyframeCount: Int
    let candidateCount: Int
    let rejectedSummary: String?
    let originalTrajectory: [SIMD3<Float>]
    let correctedTrajectory: [SIMD3<Float>]
    let displayOriginal: [SIMD3<Float>]
    let displayCorrected: [SIMD3<Float>]
    let displayColors: [SIMD3<UInt8>]
    let denseCount: Int
    let generation: Int
    /// 末节点相机被校正挪了多少（漂移量级的一句实话）
    let endCameraShift: Float
    let endYawDegrees: Float

    func correction(at timestamp: TimeInterval) -> LoopTransform {
        guard let first = nodeTimestamps.first, let last = nodeTimestamps.last,
              corrections.count == nodeTimestamps.count, !corrections.isEmpty
        else { return LoopTransform() }
        if timestamp <= first { return corrections[0] }
        if timestamp >= last { return corrections[corrections.count - 1] }
        var lo = 0, hi = nodeTimestamps.count - 1
        while hi - lo > 1 {
            let mid = (lo + hi) / 2
            if nodeTimestamps[mid] <= timestamp { lo = mid } else { hi = mid }
        }
        let span = nodeTimestamps[hi] - nodeTimestamps[lo]
        let f = span > 0 ? Float((timestamp - nodeTimestamps[lo]) / span) : 0
        let a = corrections[lo], b = corrections[hi]
        return LoopTransform(yaw: a.yaw + (b.yaw - a.yaw) * f,
                             translation: a.translation + (b.translation - a.translation) * f)
    }
    func apply(_ p: SIMD3<Float>, timestamp: TimeInterval) -> SIMD3<Float> {
        correction(at: timestamp).apply(p, origin: origin)
    }
}

enum LoopClosureOutcome {
    case corrected(LoopClosureResult)
    case noLoop(String)
}

enum LoopClosureEngine {
    private struct Node {
        let timestamp: TimeInterval
        let camera: SIMD3<Float>
        let forward: SIMD3<Float>
        let cloud: [SIMD3<Float>]
    }
    private struct Verified {
        let early: Int
        let late: Int
        let transform: LoopTransform   // 把 late 原始点云对到 early 原始点云
        let inliers: Int
        let ratio: Float
        let rmse: Float
        let medianBefore: Float
        let medianAfter: Float
        let cameraShift: Float
    }

    /// 后台跑（ICP 最多 16 对 × 6 级距离门）；取消返回 nil。
    /// progress 在后台线程回调，调用方自己切主线程。
    static func run(samples: [TrajectorySample], meshStore: MeshStore,
                    progress: (Double, String) -> Void) -> LoopClosureOutcome? {
        meshStore.waitForPendingDepthProcessing()
        let frames = meshStore.fusionSnapshot().sorted { $0.timestamp < $1.timestamp }
        guard frames.count >= 4 else {
            return .noLoop("融合关键帧只有 \(frames.count) 帧（至少要 4 帧）。崩溃恢复档不带关键帧、做不了回环；正常扫描多走一段再试。")
        }
        progress(0.05, "在取 \(frames.count) 帧深度点云")
        var nodes: [Node] = []
        for frame in frames {
            if Task.isCancelled { return nil }
            let cloud = depthCloud(frame)
            guard cloud.count >= LoopClosureConfig.minCloudPoints else { continue }
            let m = frame.transform
            let camera = SIMD3<Float>(m.columns.3.x, m.columns.3.y, m.columns.3.z)
            // 相机看 -Z：视线 = -columns.2
            let forward = SIMD3<Float>(-m.columns.2.x, -m.columns.2.y, -m.columns.2.z)
            guard camera.x.isFinite, camera.y.isFinite, camera.z.isFinite,
                  simd_length(forward) > 0.5 else { continue }
            nodes.append(Node(timestamp: frame.timestamp, camera: camera,
                              forward: simd_normalize(forward), cloud: cloud))
        }
        guard nodes.count >= 4 else {
            return .noLoop("深度够用的关键帧只有 \(nodes.count) 帧，认不了回环。")
        }
        let origin = nodes[0].camera
        let pairs = candidates(nodes)
        guard !pairs.isEmpty else {
            return .noLoop("没有检出回环：\(nodes.count) 个关键帧里，没有哪两帧是「隔了 15 秒以上、中间走了 6 米以上、又回到 2.5 米内且朝向接近」的。绕一圈回到起点、手机朝向和出发时差不多，最容易认；反方向路过认不了。")
        }
        var verified: [Verified] = []
        var rejected: [String: Int] = [:]
        for (index, pair) in pairs.enumerated() {
            if Task.isCancelled { return nil }
            progress(0.1 + 0.7 * Double(index) / Double(pairs.count),
                     "在验第 \(index + 1)/\(pairs.count) 对疑似回环（深度对齐）")
            switch verify(early: pair.0, late: pair.1, nodes: nodes, origin: origin) {
            case .success(let v): verified.append(v)
            case .failure(let why): rejected[why, default: 0] += 1
            }
        }
        let rejectedText = rejected.isEmpty ? nil
            : rejected.sorted { $0.value > $1.value }
                .map { "\($0.key) \($0.value) 对" }.joined(separator: "；")
        guard !verified.isEmpty else {
            return .noLoop("没有检出可信回环：\(pairs.count) 对位置接近的帧都过不了深度对齐验证（\(rejectedText ?? "无")）。位置近不等于同一处，贴不上就不校，免得把好数据拧坏。")
        }
        // 去重：内点多的优先，两端都相邻的只留一条
        verified.sort { ($0.inliers, -$0.rmse) > ($1.inliers, -$1.rmse) }
        var loops: [Verified] = []
        for v in verified {
            if loops.contains(where: { abs($0.early - v.early) <= 1 && abs($0.late - v.late) <= 1 }) { continue }
            loops.append(v)
            if loops.count >= LoopClosureConfig.maxLoops { break }
        }
        progress(0.85, "在解位姿图（\(nodes.count) 个节点、\(loops.count) 条回环）")
        // 多回环互相矛盾时逐条剔除残差最大的重解
        var corrections: [LoopTransform] = []
        while true {
            if Task.isCancelled { return nil }
            guard let solved = poseGraph(nodes: nodes, loops: loops) else {
                return .noLoop("位姿图解不出来（矩阵奇异），原始数据没动。")
            }
            corrections = solved
            let residuals = loops.map { v -> Float in
                let want = v.transform.then(corrections[v.early])   // C_early ∘ M
                return simd_distance(want.apply(nodes[v.late].camera, origin: origin),
                                     corrections[v.late].apply(nodes[v.late].camera, origin: origin))
            }
            if loops.count > 1, let worst = residuals.indices.max(by: { residuals[$0] < residuals[$1] }),
               residuals[worst] > LoopClosureConfig.maxLoopResidual {
                loops.remove(at: worst)
                continue
            }
            break
        }
        progress(0.92, "在套校正到轨迹和点云")
        let t0 = nodes[0].timestamp
        var result = LoopClosureResult(
            origin: origin, nodeTimestamps: nodes.map { $0.timestamp },
            corrections: corrections,
            loops: loops.enumerated().map { i, v in
                LoopClosureInfo(id: i,
                                earlySeconds: nodes[v.early].timestamp - t0,
                                lateSeconds: nodes[v.late].timestamp - t0,
                                inliers: v.inliers, inlierRatio: v.ratio, rmse: v.rmse,
                                medianBefore: v.medianBefore, medianAfter: v.medianAfter,
                                cameraShift: v.cameraShift,
                                yawDegrees: v.transform.yaw * 180 / .pi)
            },
            keyframeCount: nodes.count, candidateCount: pairs.count,
            rejectedSummary: rejectedText,
            originalTrajectory: [], correctedTrajectory: [],
            displayOriginal: [], displayCorrected: [], displayColors: [],
            denseCount: 0, generation: -1,
            endCameraShift: simd_distance(
                corrections[corrections.count - 1].apply(nodes[nodes.count - 1].camera, origin: origin),
                nodes[nodes.count - 1].camera),
            endYawDegrees: corrections[corrections.count - 1].yaw * 180 / .pi)
        // 轨迹：优先世界坐标采样（和点云同一坐标系），没有就用关键帧相机
        let world = samples.compactMap { s in s.worldPosition.map { (s.timestamp, $0) } }
        let track: [(TimeInterval, SIMD3<Float>)] = world.count >= 2
            ? world : nodes.map { ($0.timestamp, $0.camera) }
        let strideT = max(1, track.count / 2000)
        var original: [SIMD3<Float>] = [], corrected: [SIMD3<Float>] = []
        for i in Swift.stride(from: 0, to: track.count, by: strideT) {
            original.append(track[i].1)
            corrected.append(result.apply(track[i].1, timestamp: track[i].0))
        }
        // 稠密点按出生时间套校正（近似：体素点被后续观测平均过，见节首）
        let dense = meshStore.fineDenseSnapshot()
        var dOriginal: [SIMD3<Float>] = [], dCorrected: [SIMD3<Float>] = []
        var dColors: [SIMD3<UInt8>] = []
        if !dense.points.isEmpty {
            let strideD = max(1, Int(ceil(Double(dense.points.count)
                                          / Double(LoopClosureConfig.displayPointCap))))
            var i = 0
            while i < dense.points.count {
                if i % 20000 == 0, Task.isCancelled { return nil }
                let p = dense.points[i]
                dOriginal.append(p.position)
                dCorrected.append(result.apply(p.position, timestamp: p.birthTime))
                dColors.append(p.color)
                i += strideD
            }
        }
        result = LoopClosureResult(
            origin: result.origin, nodeTimestamps: result.nodeTimestamps,
            corrections: result.corrections, loops: result.loops,
            keyframeCount: result.keyframeCount, candidateCount: result.candidateCount,
            rejectedSummary: result.rejectedSummary,
            originalTrajectory: original, correctedTrajectory: corrected,
            displayOriginal: dOriginal, displayCorrected: dCorrected,
            displayColors: dColors, denseCount: dense.points.count,
            generation: dense.generation,
            endCameraShift: result.endCameraShift, endYawDegrees: result.endYawDegrees)
        progress(1.0, "完成")
        return .corrected(result)
    }

    private enum Check { case success(Verified); case failure(String) }

    /// 一帧深度图 -> 世界坐标点云：置信度 >=1、深度断裂边缘丢弃、
    /// 4cm 体素去重、上限 2500 点。反投影口径同 ModelViewer。
    private static func depthCloud(_ frame: FusionKeyframe) -> [SIMD3<Float>] {
        let w = frame.depthWidth, h = frame.depthHeight
        guard w > 0, h > 0, frame.depths.count == w * h,
              frame.confidences.count == w * h, frame.fx > 0, frame.fy > 0 else { return [] }
        let maxDepth: Float = frame.mode == .object ? 3 : 5
        var step = 2
        while (w / step) * (h / step) > 6000 { step += 1 }
        var seen = Set<SIMD3<Int32>>()
        var points: [SIMD3<Float>] = []
        for v in Swift.stride(from: 0, to: h, by: step) {
            for u in Swift.stride(from: 0, to: w, by: step) {
                let idx = v * w + u
                let d = frame.depths[idx]
                guard frame.confidences[idx] >= 1, d.isFinite, d >= 0.3, d <= maxDepth else { continue }
                // 深度边缘（前景/背景交界）最不准，ICP 里是毒点
                if u + step < w {
                    let n = frame.depths[idx + step]
                    if n.isFinite, abs(n - d) > 0.12 { continue }
                }
                let cam = SIMD3<Float>((Float(u) + 0.5 - frame.cx) / frame.fx * d,
                                       -(Float(v) + 0.5 - frame.cy) / frame.fy * d, -d)
                let p4 = frame.transform * SIMD4<Float>(cam.x, cam.y, cam.z, 1)
                let p = SIMD3<Float>(p4.x, p4.y, p4.z)
                guard p.x.isFinite, p.y.isFinite, p.z.isFinite,
                      abs(p.x) < 1000, abs(p.y) < 1000, abs(p.z) < 1000 else { continue }
                let cell = SIMD3<Int32>(Int32(floor(p.x / LoopClosureConfig.cloudVoxel)),
                                        Int32(floor(p.y / LoopClosureConfig.cloudVoxel)),
                                        Int32(floor(p.z / LoopClosureConfig.cloudVoxel)))
                if seen.insert(cell).inserted { points.append(p) }
            }
        }
        if points.count > LoopClosureConfig.maxCloudPointsPerFrame {
            let stride = Int(ceil(Double(points.count)
                                  / Double(LoopClosureConfig.maxCloudPointsPerFrame)))
            points = Swift.stride(from: 0, to: points.count, by: stride).map { points[$0] }
        }
        return points
    }

    private static func candidates(_ nodes: [Node]) -> [(Int, Int)] {
        var cumulative: [Float] = [0]
        for i in 1..<nodes.count {
            cumulative.append(cumulative[i - 1]
                              + simd_distance(nodes[i].camera, nodes[i - 1].camera))
        }
        var found: [(Float, Int, Int)] = []
        for i in nodes.indices where i + LoopClosureConfig.minIndexGap < nodes.count {
            for j in (i + LoopClosureConfig.minIndexGap)..<nodes.count {
                guard nodes[j].timestamp - nodes[i].timestamp >= LoopClosureConfig.minTimeGap,
                      cumulative[j] - cumulative[i] >= LoopClosureConfig.minPathGap else { continue }
                let d = simd_distance(nodes[j].camera, nodes[i].camera)
                guard d <= LoopClosureConfig.maxCameraDistance else { continue }
                let dot = min(max(simd_dot(nodes[i].forward, nodes[j].forward), -1), 1)
                guard acos(dot) * 180 / .pi <= LoopClosureConfig.maxViewAngleDegrees else { continue }
                found.append((d, i, j))
            }
        }
        return found.sorted { $0.0 < $1.0 }.prefix(LoopClosureConfig.maxCandidates)
            .map { ($0.1, $0.2) }
    }

    /// 空间哈希最近邻：格子 = 距离门，查 27 格即覆盖门内全部点
    private struct Hash {
        let points: [SIMD3<Float>]
        let cell: Float
        var buckets: [SIMD3<Int32>: [Int]] = [:]
        init(_ points: [SIMD3<Float>], gate: Float) {
            self.points = points
            cell = max(gate, 0.05)
            for (i, p) in points.enumerated() { buckets[key(p), default: []].append(i) }
        }
        func key(_ p: SIMD3<Float>) -> SIMD3<Int32> {
            SIMD3<Int32>(Int32(floor(p.x / cell)), Int32(floor(p.y / cell)),
                         Int32(floor(p.z / cell)))
        }
        func nearest(_ p: SIMD3<Float>, gate: Float) -> (Int, Float)? {
            let k = key(p)
            var best: (Int, Float)?
            for dx in Int32(-1)...1 { for dy in Int32(-1)...1 { for dz in Int32(-1)...1 {
                guard let bucket = buckets[SIMD3<Int32>(k.x + dx, k.y + dy, k.z + dz)] else { continue }
                for i in bucket {
                    let d = simd_distance(p, points[i])
                    if d <= gate, best == nil || d < best!.1 { best = (i, d) }
                }
            } } }
            return best
        }
    }

    /// 偏航+平移的闭式解（重力对齐版 Kabsch，XZ 平面内求偏航）
    private static func solveStep(source: [SIMD3<Float>], target: [SIMD3<Float>],
                                  origin: SIMD3<Float>) -> LoopTransform {
        var cs = SIMD3<Float>(0, 0, 0), cq = SIMD3<Float>(0, 0, 0)
        for i in source.indices { cs += source[i] - origin; cq += target[i] - origin }
        cs /= Float(source.count); cq /= Float(target.count)
        var cross: Float = 0, dot: Float = 0
        for i in source.indices {
            let a = source[i] - origin - cs, b = target[i] - origin - cq
            cross += b.x * a.z - b.z * a.x
            dot += b.x * a.x + b.z * a.z
        }
        let yaw = atan2(cross, dot)
        return LoopTransform(yaw: yaw, translation: cq - LoopTransform.rotateY(yaw, cs))
    }

    /// 点对点 ICP：距离门逐级收紧。实测教训（合成测试）：按距离截尾
    /// （只留最近 85%）有系统偏差、终点残留 40cm，只靠距离门才收得干净。
    private static func icp(source: [SIMD3<Float>], target: [SIMD3<Float>],
                            origin: SIMD3<Float>) -> LoopTransform? {
        var total = LoopTransform()
        var current = source
        for gate in LoopClosureConfig.icpGates {
            let hash = Hash(target, gate: gate)
            for _ in 0..<LoopClosureConfig.icpIterationsPerGate {
                if Task.isCancelled { return nil }
                var s: [SIMD3<Float>] = [], q: [SIMD3<Float>] = []
                for p in current {
                    if let (i, _) = hash.nearest(p, gate: gate) {
                        s.append(p); q.append(target[i])
                    }
                }
                guard s.count >= 30 else { return nil }
                let step = solveStep(source: s, target: q, origin: origin)
                total = total.then(step)
                current = source.map { total.apply($0, origin: origin) }
                if abs(step.yaw) < 1e-5, simd_length(step.translation) < 0.0001 { break }
            }
        }
        return total
    }

    private static func metrics(_ moved: [SIMD3<Float>], target: [SIMD3<Float>])
        -> (inliers: Int, ratio: Float, rmse: Float, median: Float, inlierTargets: [SIMD3<Float>]) {
        let hash = Hash(target, gate: LoopClosureConfig.metricGate)
        var distances: [Float] = []
        var inlierTargets: [SIMD3<Float>] = []
        var sumSquares: Float = 0
        for p in moved {
            if let (i, d) = hash.nearest(p, gate: LoopClosureConfig.metricGate) {
                distances.append(d)
                if d <= LoopClosureConfig.inlierDistance {
                    inlierTargets.append(target[i]); sumSquares += d * d
                }
            } else {
                distances.append(LoopClosureConfig.metricGate)
            }
        }
        let sorted = distances.sorted()
        let median = sorted.isEmpty ? LoopClosureConfig.metricGate : sorted[sorted.count / 2]
        return (inlierTargets.count,
                moved.isEmpty ? 0 : Float(inlierTargets.count) / Float(moved.count),
                inlierTargets.isEmpty ? 9 : sqrt(sumSquares / Float(inlierTargets.count)),
                median, inlierTargets)
    }

    private static func verify(early: Int, late: Int, nodes: [Node],
                               origin: SIMD3<Float>) -> Check {
        let source = nodes[late].cloud, target = nodes[early].cloud
        let before = metrics(source, target: target)
        guard let m = icp(source: source, target: target, origin: origin) else {
            return .failure("深度对不上（对应点太少）")
        }
        let after = metrics(source.map { m.apply($0, origin: origin) }, target: target)
        if after.inliers < LoopClosureConfig.minInliers { return .failure("重叠点太少") }
        if after.ratio < LoopClosureConfig.minInlierRatio { return .failure("重叠率太低") }
        if after.rmse > LoopClosureConfig.maxInlierRMSE { return .failure("贴合误差太大") }
        // 退化检查：一面墙/一条走廊 ICP 能贴上但沿墙滑动，校正不可信
        let pts = after.inlierTargets
        var mean = SIMD3<Float>(0, 0, 0)
        for p in pts { mean += p }
        mean /= Float(pts.count)
        var xx: Float = 0, zz: Float = 0, xz: Float = 0, yy: Float = 0
        for p in pts {
            let d = p - mean
            xx += d.x * d.x; zz += d.z * d.z; xz += d.x * d.z; yy += d.y * d.y
        }
        let n = Float(pts.count)
        xx /= n; zz /= n; xz /= n; yy /= n
        let trace = xx + zz
        let minEigen = trace / 2 - sqrt(max(trace * trace / 4 - (xx * zz - xz * xz), 0))
        if sqrt(max(minEigen, 0)) < LoopClosureConfig.minHorizontalSpread {
            return .failure("几何太单一（近似一面墙，会滑动）")
        }
        if sqrt(yy) < LoopClosureConfig.minVerticalStd { return .failure("竖直分布太薄") }
        if abs(m.yaw * 180 / .pi) > LoopClosureConfig.maxLoopYawDegrees {
            return .failure("偏航校正大得不合理")
        }
        let shift = simd_distance(m.apply(nodes[late].camera, origin: origin), nodes[late].camera)
        if shift > LoopClosureConfig.maxLoopCameraShift { return .failure("位移校正大得不合理") }
        return .success(Verified(early: early, late: late, transform: m,
                                 inliers: after.inliers, ratio: after.ratio, rmse: after.rmse,
                                 medianBefore: before.median, medianAfter: after.median,
                                 cameraShift: shift))
    }

    /// 位姿图线性最小二乘：未知数节点 1... 的 (偏航, tx, ty, tz)，首节点固定。
    /// 里程计边：相邻校正相同（本地相对位姿信 ARKit，σ 随间距涨）；
    /// 回环边：C_late = C_early ∘ M，偏航耦合项线性化。
    private static func poseGraph(nodes: [Node], loops: [Verified]) -> [LoopTransform]? {
        let count = nodes.count
        let unknowns = (count - 1) * 4
        guard unknowns > 0 else { return nil }
        func column(_ node: Int, _ c: Int) -> Int? { node == 0 ? nil : (node - 1) * 4 + c }
        var rows: [([(Int, Double)], Double)] = []
        func add(_ terms: [(Int, Int, Double)], _ value: Double, _ weight: Double) {
            var sparse: [(Int, Double)] = []
            for (node, c, v) in terms {
                if let col = column(node, c) { sparse.append((col, v * weight)) }
            }
            rows.append((sparse, value * weight))
        }
        for i in 0..<(count - 1) {
            let d = Double(simd_distance(nodes[i + 1].camera, nodes[i].camera))
            let sigmaT = LoopClosureConfig.odoSigmaTranslationBase
                + LoopClosureConfig.odoSigmaTranslationPerMetre * d
            let sigmaY = (LoopClosureConfig.odoSigmaYawDegreesBase
                          + LoopClosureConfig.odoSigmaYawDegreesPerMetre * d) * .pi / 180
            add([(i + 1, 0, 1), (i, 0, -1)], 0, 1 / sigmaY)
            for c in 0..<3 { add([(i + 1, 1 + c, 1), (i, 1 + c, -1)], 0, 1 / sigmaT) }
        }
        for v in loops {
            let m = v.transform
            add([(v.late, 0, 1), (v.early, 0, -1)], Double(m.yaw),
                1 / (LoopClosureConfig.loopSigmaYawDegrees * .pi / 180))
            // t_late = t_early + R(yaw_early)·t_M ≈ t_early + t_M + yaw_early·(tM.z,0,-tM.x)
            let deriv: [Double] = [Double(m.translation.z), 0, -Double(m.translation.x)]
            let rhs: [Double] = [Double(m.translation.x), Double(m.translation.y),
                                 Double(m.translation.z)]
            for c in 0..<3 {
                add([(v.late, 1 + c, 1), (v.early, 1 + c, -1), (v.early, 0, -deriv[c])],
                    rhs[c], 1 / LoopClosureConfig.loopSigmaTranslation)
            }
        }
        // 正规方程 + 高斯消元（部分选主元）；未知数至多 31×4=124，后台算得起
        var a = [[Double]](repeating: [Double](repeating: 0, count: unknowns), count: unknowns)
        var b = [Double](repeating: 0, count: unknowns)
        for (sparse, value) in rows {
            for (i, vi) in sparse {
                b[i] += vi * value
                for (j, vj) in sparse { a[i][j] += vi * vj }
            }
        }
        for i in 0..<unknowns { a[i][i] += 1e-9 }
        for col in 0..<unknowns {
            guard let pivot = (col..<unknowns).max(by: { abs(a[$0][col]) < abs(a[$1][col]) }),
                  abs(a[pivot][col]) > 1e-12 else { return nil }
            if pivot != col { a.swapAt(pivot, col); b.swapAt(pivot, col) }
            for row in (col + 1)..<unknowns where a[row][col] != 0 {
                let f = a[row][col] / a[col][col]
                for k in col..<unknowns { a[row][k] -= f * a[col][k] }
                b[row] -= f * b[col]
            }
        }
        var x = [Double](repeating: 0, count: unknowns)
        for row in (0..<unknowns).reversed() {
            var sum = b[row]
            for k in (row + 1)..<unknowns { sum -= a[row][k] * x[k] }
            x[row] = sum / a[row][row]
        }
        guard x.allSatisfy({ $0.isFinite }) else { return nil }
        var out = [LoopTransform()]
        for node in 1..<count {
            let base = (node - 1) * 4
            out.append(LoopTransform(yaw: Float(x[base]),
                                     translation: SIMD3<Float>(Float(x[base + 1]),
                                                               Float(x[base + 2]),
                                                               Float(x[base + 3]))))
        }
        return out
    }

    /// 校正后全量稠密点写二进制 PLY（独立文件，原始导出不受影响）。
    /// 数据代数对不上（已清空重扫）就拒绝，不拿旧校正套新点云。
    static func exportCorrectedPLY(_ result: LoopClosureResult,
                                   meshStore: MeshStore) -> URL? {
        let dense = meshStore.fineDenseSnapshot()
        guard dense.generation == result.generation, !dense.points.isEmpty else { return nil }
        var data = Data()
        let header = """
        ply
        format binary_little_endian 1.0
        comment loop-closure corrected; original data unchanged
        element vertex \(dense.points.count)
        property float x
        property float y
        property float z
        property uchar red
        property uchar green
        property uchar blue
        end_header
        """
        // 二进制 PLY：end_header 后只能跟一个换行，多一个字节整份错位
        data.append(Data((header + "\n").utf8))
        data.reserveCapacity(data.count + dense.points.count * 15)
        for (i, p) in dense.points.enumerated() {
            if i % 50000 == 0, Task.isCancelled { return nil }
            let q = result.apply(p.position, timestamp: p.birthTime)
            for value in [q.x, q.y, q.z] {
                var v = value
                withUnsafeBytes(of: &v) { data.append(contentsOf: $0) }
            }
            data.append(contentsOf: [p.color.x, p.color.y, p.color.z])
        }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("扫一扫Pro-回环校正后点云.ply")
        do { try data.write(to: url, options: .atomic) } catch { return nil }
        return url
    }
}


final class LoopClosureModel: ObservableObject {
    @Published private(set) var isRunning = false
    @Published private(set) var progress: Double = 0
    @Published private(set) var stage = ""
    @Published private(set) var result: LoopClosureResult?
    @Published private(set) var message: String?
    @Published private(set) var exportedURL: URL?
    @Published private(set) var isExporting = false
    private var task: Task<Void, Never>?

    func start(samples: [TrajectorySample], meshStore: MeshStore) {
        guard !isRunning else { return }
        isRunning = true; progress = 0; stage = "准备"; message = nil; exportedURL = nil
        task = Task.detached(priority: .userInitiated) { [weak self] in
            let outcome = LoopClosureEngine.run(samples: samples, meshStore: meshStore) { value, text in
                DispatchQueue.main.async { self?.progress = value; self?.stage = text }
            }
            if Task.isCancelled {
                await MainActor.run { self?.isRunning = false; self?.stage = "" }
                return
            }
            await MainActor.run {
                guard let self = self else { return }
                self.isRunning = false; self.stage = ""; self.task = nil
                switch outcome {
                case .corrected(let r): self.result = r
                case .noLoop(let text): self.result = nil; self.message = text
                case nil: break
                }
            }
        }
    }
    func cancel() { task?.cancel(); task = nil; isRunning = false; stage = "" }
    func discard() { result = nil; message = nil; exportedURL = nil }
    func exportPLY(meshStore: MeshStore) {
        guard let result = result, !isExporting else { return }
        isExporting = true
        Task.detached(priority: .userInitiated) { [weak self] in
            let url = LoopClosureEngine.exportCorrectedPLY(result, meshStore: meshStore)
            await MainActor.run {
                self?.isExporting = false
                self?.exportedURL = url
                if url == nil { self?.message = "导出没成：点云可能已清空重扫，或没有稠密点。原始数据没动。" }
            }
        }
    }
}

private struct LoopClosureView: View {
    @ObservedObject var model: LoopClosureModel
    let samples: [TrajectorySample]
    let meshStore: MeshStore
    private enum Show: String, CaseIterable, Identifiable {
        case corrected = "校正后"
        case original = "原始"
        case overlay = "叠加对比"
        var id: String { rawValue }
    }
    @State private var show: Show = .overlay

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                Text("绕一圈回到原处时，ARKit 的位置常已经漂了几十厘米，同一面墙会出现两层。这里拿关键帧的激光雷达深度找真正重访的同一处、对齐验证过才解位姿图校正。ARKit 位姿本身改不了，这是扫后算的一份独立结果，原始轨迹和点云不动，随时可放弃。")
                    .font(.footnote).foregroundColor(.secondary)
                if model.isRunning {
                    ProgressView(value: model.progress)
                    Text(model.stage).font(.footnote).foregroundColor(.secondary)
                    Button("取消", role: .destructive) { model.cancel() }
                } else if let result = model.result {
                    resultBody(result)
                } else {
                    if let message = model.message {
                        Text(message).font(.callout)
                    }
                    Button {
                        model.start(samples: samples, meshStore: meshStore)
                    } label: {
                        Label(model.message == nil ? "检测回环并校正" : "重新检测",
                              systemImage: "arrow.triangle.2.circlepath")
                    }
                    .buttonStyle(.borderedProminent)
                    Text("怎么走最容易认：绕房间/楼层一圈，最后回到出发点附近（2 米内），手机朝向和出发时差不多，停一两秒把同一面墙角再扫一遍。中间至少走 6 米、隔 15 秒。反方向路过、只扫到一面白墙，都认不了。")
                        .font(.footnote).foregroundColor(.secondary)
                }
            }
            .padding()
        }
    }

    @ViewBuilder
    private func resultBody(_ result: LoopClosureResult) -> some View {
        Text("检出 \(result.loops.count) 条回环（\(result.keyframeCount) 个关键帧、\(result.candidateCount) 对候选）")
            .font(.headline)
        Text(String(format: "终点校正 %.0f 厘米、偏航 %+.1f°。这就是这次扫描漂移的量级；单条回环能把终点合上，漂移发生在哪一段它不知道，中段可能仍有残留。",
                    Double(result.endCameraShift * 100), Double(result.endYawDegrees)))
            .font(.footnote).foregroundColor(.secondary)
        ForEach(result.loops) { loop in
            Text(String(format: "回环：第 %.0f 秒 ↔ 第 %.0f 秒 · 深度重叠 %.0f%%（%d 点）· 贴合误差 %.1f 厘米 · 两层墙间距中位 %.0f → %.1f 厘米",
                        loop.earlySeconds, loop.lateSeconds,
                        Double(loop.inlierRatio * 100), loop.inliers,
                        Double(loop.rmse * 100), Double(loop.medianBefore * 100),
                        Double(loop.medianAfter * 100)))
                .font(.footnote)
        }
        if let rejected = result.rejectedSummary {
            Text("没过验证的候选：\(rejected)").font(.caption).foregroundColor(.secondary)
        }
        Picker("显示", selection: $show) {
            ForEach(Show.allCases) { Text($0.rawValue).tag($0) }
        }
        .pickerStyle(.segmented)
        LoopCompareSceneView(result: result, showCorrected: show != .original,
                             showOriginal: show != .corrected,
                             overlay: show == .overlay)
            .id(show)
            .frame(height: 360)
            .clipShape(RoundedRectangle(cornerRadius: 12))
        Text(show == .overlay
             ? "灰 = 原始点云，青 = 校正后；红线原始轨迹，绿线校正后。看起点附近两层墙合没合上。"
             : "红线原始轨迹，绿线校正后轨迹。点云按出生时间套校正，是近似；粗网格和融合/精细模型不跟着变。")
            .font(.caption).foregroundColor(.secondary)
        if let message = model.message {
            Text(message).font(.footnote).foregroundColor(.secondary)
        }
        HStack(spacing: 12) {
            if let url = model.exportedURL {
                ShareLink(item: url) { Label("分享校正后 PLY", systemImage: "square.and.arrow.up") }
            } else {
                Button {
                    model.exportPLY(meshStore: meshStore)
                } label: {
                    Label(model.isExporting ? "在写 PLY…" : "导出校正后 PLY（\(result.denseCount) 点）",
                          systemImage: "square.and.arrow.up")
                }
                .disabled(model.isExporting || result.denseCount == 0)
            }
            Spacer()
            Button("放弃结果", role: .destructive) { model.discard() }
        }
        Button("重新检测") { model.start(samples: samples, meshStore: meshStore) }
            .font(.footnote)
    }
}

/// 对比场景：点云抽稀到 7 万点显示（导出是全量），轨迹红/绿两条线
private struct LoopCompareSceneView: UIViewRepresentable {
    let result: LoopClosureResult
    let showCorrected: Bool
    let showOriginal: Bool
    let overlay: Bool

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView(frame: .zero)
        view.backgroundColor = .black
        view.allowsCameraControl = true
        view.isPlaying = true
        let scene = SCNScene()
        view.scene = scene
        var all = result.originalTrajectory + result.correctedTrajectory
        if showOriginal { all += result.displayOriginal }
        if showCorrected { all += result.displayCorrected }
        guard let first = all.first else { return view }
        var minP = first, maxP = first
        for p in all { minP = simd_min(minP, p); maxP = simd_max(maxP, p) }
        if showOriginal, !result.displayOriginal.isEmpty {
            scene.rootNode.addChildNode(SCNNode(geometry: Self.points(
                result.displayOriginal,
                colors: overlay ? nil : result.displayColors,
                flat: UIColor(white: 0.55, alpha: 1))))
        }
        if showCorrected, !result.displayCorrected.isEmpty {
            scene.rootNode.addChildNode(SCNNode(geometry: Self.points(
                result.displayCorrected,
                colors: overlay ? nil : result.displayColors,
                flat: .systemCyan)))
        }
        for (track, color) in [(result.originalTrajectory, UIColor.systemRed),
                               (result.correctedTrajectory, UIColor.systemGreen)]
        where track.count >= 2 {
            var indices: [UInt32] = []
            for i in 0..<(track.count - 1) { indices += [UInt32(i), UInt32(i + 1)] }
            scene.rootNode.addChildNode(SCNNode(geometry:
                SCNGeometry.lineStrip(points: track, indices: indices, color: color)))
        }
        let center = (minP + maxP) * 0.5
        let dist = sceneFitDistance(minP: minP, maxP: maxP)
        let cameraNode = SCNNode()
        cameraNode.camera = SCNCamera()
        cameraNode.camera?.zNear = 0.01
        cameraNode.camera?.zFar = Double(max(dist * 4, 100))
        cameraNode.camera?.fieldOfView = 60
        cameraNode.simdPosition = center + simd_normalize(SIMD3<Float>(0.8, 0.55, 1)) * dist
        cameraNode.look(at: SCNVector3(center))
        scene.rootNode.addChildNode(cameraNode)
        view.pointOfView = cameraNode
        return view
    }
    func updateUIView(_ view: SCNView, context: Context) {}

    /// 点几何（本节自带，不依赖别的文件）：显式下标、颜色 float4、
    /// pointSize 是米——口径照 PhotoMatchView 里踩过的坑
    private static func points(_ vertices: [SIMD3<Float>],
                               colors: [SIMD3<UInt8>]?, flat: UIColor) -> SCNGeometry {
        var floats: [Float] = []
        floats.reserveCapacity(vertices.count * 3)
        for v in vertices { floats.append(contentsOf: [v.x, v.y, v.z]) }
        var sources = [SCNGeometrySource(
            data: floats.withUnsafeBytes { Data($0) }, semantic: .vertex,
            vectorCount: vertices.count, usesFloatComponents: true,
            componentsPerVector: 3, bytesPerComponent: MemoryLayout<Float>.size,
            dataOffset: 0, dataStride: MemoryLayout<Float>.size * 3)]
        if let colors = colors, colors.count == vertices.count {
            var colorFloats: [Float] = []
            colorFloats.reserveCapacity(colors.count * 4)
            for c in colors {
                colorFloats.append(contentsOf: [Float(c.x) / 255, Float(c.y) / 255,
                                                Float(c.z) / 255, 1])
            }
            sources.append(SCNGeometrySource(
                data: colorFloats.withUnsafeBytes { Data($0) }, semantic: .color,
                vectorCount: colors.count, usesFloatComponents: true,
                componentsPerVector: 4, bytesPerComponent: MemoryLayout<Float>.size,
                dataOffset: 0, dataStride: MemoryLayout<Float>.size * 4))
        }
        let indices = (0..<vertices.count).map { UInt32($0) }
        let element = SCNGeometryElement(data: indices.withUnsafeBytes { Data($0) },
                                         primitiveType: .point,
                                         primitiveCount: vertices.count, bytesPerIndex: 4)
        element.pointSize = 0.015
        element.minimumPointScreenSpaceRadius = 1.5
        element.maximumPointScreenSpaceRadius = 6
        let geometry = SCNGeometry(sources: sources, elements: [element])
        let material = SCNMaterial()
        material.lightingModel = .constant
        material.diffuse.contents = colors == nil ? flat : UIColor.white
        geometry.materials = [material]
        return geometry
    }
}
