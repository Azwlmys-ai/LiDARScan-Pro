import ARKit
import Combine
import CoreImage
import CoreML
import Darwin
import Foundation
import simd
import UIKit

/// RGB-D 融合关键帧（共享契约，模型生成/保存等其他部分按此编码）。
/// 几何是激光雷达实测深度（sceneDepth），同帧摄像头照片只提供纹理；
/// 照片保持传感器方向和原视场（只等比缩小、不裁剪、不旋转），
/// 所以深度像素的归一化坐标可直接当照片 UV 用。
/// depths/confidences 都是逐行去填充的紧凑值拷贝，下标 = v * depthWidth + u。
struct FusionKeyframe {
    let timestamp: Double
    let imageJPEG: Data
    let imageWidth: Int
    let imageHeight: Int
    let depthWidth: Int
    let depthHeight: Int
    let depths: [Float]
    let confidences: [UInt8]
    let fx: Float; let fy: Float; let cx: Float; let cy: Float // 深度图坐标系内参
    let transform: simd_float4x4
    let mode: ScanMode
}

/// Depth Pro 2 补洞的一个估算点：世界坐标 + 同帧照片真彩 +
/// 原激光置信度（0/1，补的就是 conf<2 区）。估算层专用类型，
/// 与实测 DensePoint 分开，免得哪条真值链顺手把它当实测用了。
struct DepthFillPoint {
    let position: SIMD3<Float>
    let color: SIMD3<UInt8>
    let confidence: UInt8
}

/// 扫描反馈种类（2026-12-13 第一批）：与 MeshStore.scanFeedback 文字同一次
/// 判定、同一次发布，优先级 跟踪 > 太快 > 太近 > 太远 > 深度少 > 正常。
/// 界面靠它做胶囊仲裁、教练期间藏提示，不再猜字符串。
enum ScanFeedbackKind { case tracking, breakpoint, tilt, tooFast, tooNear, tooFar, sparse, normal }


/// 楼层进度 + 补洞引导阈值（2026-12-15 第 4/5 项，照 2026-12-13 规划）。
/// 全部是显示启发式，不改收取/门控/导出；专项测试解析这里核对。
enum ScanGuidanceConfig {
    static let coarseCellRoom: Float = 0.04      // 蓝格粗覆盖格：房间 4cm
    static let coarseCellObject: Float = 0.015   // 物件 1.5cm
    static let mapCellRoom: Float = 0.10         // 小地图 XZ 格：房间 10cm
    static let mapCellObject: Float = 0.02       // 物件 2cm
    static let mapBandHeight: Float = 0.5        // 地图格高度带（米）
    static let mapMinSupport: UInt16 = 2                 // 支持数到 2 才进小地图，防飞点
    static let floorBelow: Float = 2.2           // 本层过滤：相机 -2.2m
    static let floorAbove: Float = 1.2           // 本层过滤：相机 +1.2m
    static let guidanceInterval: TimeInterval = 0.5   // 楼层/小地图 2Hz
    static let trailSpacing: Float = 0.08
    static let trailInterval: TimeInterval = 0.5
    static let trailCap = 4000
    static let mapDrawCap = 8000
    static let demoDrawCap = 32000      // 演示分屏右半真点降采样上限（走动轮: 位姿10Hz重绘, 点数让一点）
    static let demoTrailCap = 2000
    static let blueInterval: TimeInterval = 0.2        // 蓝格 5Hz 单飞
    static let blueLifetime: TimeInterval = 0.35       // 过期不画
    static let blueColumns = 32
    static let blueRows = 24
    static let blueMinValid = 5                        // 每格 9 样点至少 5 可收
    static let blueMaxCoveredRatio: Float = 0.30       // 已覆盖 <30% 才蓝
    static let blueMaxDepthSpread: Float = 0.6         // 格内深度差大=边缘，保守不蓝
    static let coverageSparseCells = 200               // 房间 10cm 格：<200 偏少
    static let coverageSomeCells = 600                 // >=600 已有一定覆盖
    static let currentFloorMaxDistance: Float = 1.2    // 离层中心更远算楼层之间
}

struct ScanFloorStatus: Identifiable {
    let index: Int
    var id: Int { index }
    let centreY: Float
    let coverageCells: Int
    let label: String
}

/// 演示分屏右半的一个真点：稠密点云原位置 + 相机真颜色。
struct DemoPoint {
    let position: SIMD3<Float>
    let color: SIMD3<UInt8>
}

/// 演示分屏平滑位姿（走动轮 2026-12-17 21:04 真存档定版）：
/// 点云仍走 2Hz 引导快照，但相机/朝向单独 10Hz EMA 平滑发布。
/// 旧版位姿跟快照 2Hz 跳：走动转弯实测 48°/s，一跳就是 24°，
/// 右半画面整幅甩；平滑后每步约 5°、滞后约 0.15s。
struct DemoPose: Equatable {
    let camera: SIMD3<Float>
    let forward: SIMD2<Float>
}

/// 一次低频引导快照（后台算好、主线程整份发布；界面不碰点云表）
struct ScanGuidanceState {
    let generation: Int
    let relativeHeight: Float
    let isObject: Bool
    let floorsRecognised: Bool
    let floors: [ScanFloorStatus]
    let currentFloorIndex: Int?
    let mapCells: [SIMD2<Int32>]     // 本层已覆盖 XZ 格（x, z）
    let mapCellSize: Float
    let trail: [SIMD3<Float>]        // 本层独立世界轨迹
    let camera: SIMD3<Float>
    let forward: SIMD2<Float>        // 相机水平朝向（x, z），朝下扫时可能很短
    // 演示分屏（2026-12-17 二轮）：稠密真点（位置+真颜色）降采样 +
    // 全程轨迹 + 起始朝向，右半同向透视视角。只在分屏开时填充，
    // 关着恒为空数组，不给普通扫描添拷贝。旧版用 10cm x 0.5m 高度带
    // 占用格画竖段，画面是彩虹条、认不出空间，已弃。
    let demoPoints: [DemoPoint]
    let demoForward: SIMD2<Float>   // 扫描起始水平朝向（视角锁定，不随转身乱转）
    let demoTrail: [SIMD3<Float>]
    let demoDuration: TimeInterval
    let startY: Float
}

/// 蓝格一帧：传感器归一化格 + 选帧时显示变换（照 YOLO 叠加纪律，
/// 尺寸对不上/过期整帧不画）。瞬态提示，不是查漏清单。
struct ScanBlueGridFrame {
    let generation: Int
    let cells: [CGRect]
    let displayTransform: CGAffineTransform
    let viewportSize: CGSize
    let timestamp: TimeInterval
}

/// 收集 mesh anchor 的快照数据（拷贝出来，不持有 ARKit 的 buffer，
/// 因为 anchor 更新后原 buffer 会失效），导出时用世界坐标。
final class MeshStore: ObservableObject {
    struct MeshChunk {
        let vertices: [SIMD3<Float>]   // 世界坐标
        let normals: [SIMD3<Float>]    // 世界坐标（方向，USDZ 导出要；无就填朝上）
        let faces: [UInt32]            // 每 3 个一组，指向本 chunk 的顶点下标
        let classifications: [UInt8]   // 每个面的分类（ARMeshClassification rawValue），无分类为 255
        let minP: SIMD3<Float>         // 包围盒（保留被 ARKit 移除的旧块时判重叠、定期补色判距离）
        let maxP: SIMD3<Float>
    }

    @Published var pointCount = 0
    @Published var faceCount = 0
    /// 稠密深度点云点数与状态（体素大小/是否已降级），扫描页显示
    @Published var densePointCount = 0
    @Published var denseInfo = "稠密点云待扫描"
    @Published var statusMessage = ""
    /// 清空请求计数：每点一次“清空重扫”就 +1，ScannerView 看到变化才真正清 session；
    /// 只清 chunks 不够——ARSession 还留着 mesh anchor，下一帧回调又会把旧 mesh 加回来，
    /// 画面上线框也不消失，看起来就是按钮“不管用”。
    @Published var resetGeneration = 0
    /// M1 诊断（只观测、不自动删旧块）：活跃/归档块数、归档顶点、重定位事件
    @Published var meshDiagnostics = "网格块：活跃 0 · 归档 0 · 归档顶点 0 · 重定位 0"
    /// 扫描中的一句中文反馈（跟踪/速度/距离/深度量；节流发布，见 ingestDepth）
    @Published var scanFeedback = "等待扫描"
    /// 与 scanFeedback 同一次判定发布的种类；未扫描/刚清空为 .normal，
    /// 界面另按扫描状态决定显不显示，别拿它当「在扫描」的证据
    @Published var scanFeedbackKind: ScanFeedbackKind = .normal
    /// 画面中心可靠深度（米，深度图中心 5x5 同面中位数，约 4Hz）；
    /// 中心不可信/没抽到为 nil，准星变灰、不编数
    @Published var centerDistance: Float?
    /// 太快轻震令牌：状态机判定该震一次就 +1（只增不重置，清空也不回零，
    /// 免得 SwiftUI 按 trigger 变化误震）；HUD 关时永不 +1
    @Published var tooFastHapticToken = 0
    /// 收数据脉冲令牌：稠密合并真新增够数才 +1（只增不重置）；HUD 关时永不 +1
    @Published var dataPulseToken = 0
    /// 楼层/小地图低频快照与蓝格瞬态帧（2026-12-15；HUD 关/清空即清）
    @Published private(set) var guidanceState: ScanGuidanceState?
    @Published private(set) var demoPose: DemoPose?
    @Published private(set) var blueGridFrame: ScanBlueGridFrame?
    /// 关键帧门控诊断：已收与各拒因计数 + 最近状态（节流发布）
    @Published var gateDiagnostics = "关键帧：已收 0 · 跟踪拒 0 · 太快拒 0 · 模糊拒 0 · 忙丢 0 · 最近 等待"
    /// 数据集记录（默认关；只记被接受且实际处理完的关键帧，见 setDatasetRecording）
    @Published var datasetRecording = false
    @Published var datasetFrameCount = 0
    @Published var datasetStatus = "数据集未记录"
    /// RGB-D 融合关键帧（扫描时自动采集，不依赖数据集开关，见融合一节）
    @Published var fusionFrameCount = 0
    @Published var fusionStatus = "融合关键帧：0/64 帧，待扫描"
    /// Depth Pro 2 补洞估算层（2026-12-24）：与稠密实测点云分开存，
    /// 不进 densePoints、不进尺寸/平面清单/默认导出；3D 稠密档紫色叠加，
    /// 导出走单独文件并在文件头标明估算。清空重扫同步清（见 reset）。
    @Published private(set) var depthFillPointCount = 0
    @Published private(set) var depthFillStatus = "补洞估算层：未运行（设置页开启后，停扫时手动补一帧）"
    @Published private(set) var depthFillBusy = false
    private var depthFillPointsStorage: [DepthFillPoint] = []
    private var depthFillGeneration = -1
    private var depthFillRunning = false
    /// 只在 depthFillQueue 上碰（懒加载，一次建好复用）
    private var depthFillModelStorage: MLModel?
    private let depthFillQueue = DispatchQueue(label: "com.lidarscan.depth-fill", qos: .userInitiated)
    /// 崩溃恢复的只读态（2026-12-14 自动保存）：点云是上一次进程的
    /// AR 世界坐标，没有定位地图、新会话原点也对不上，所以只能看 3D /
    /// 导出点云和轨迹，绝不能接着扫（新点会和旧点混在两个坐标系里）。
    /// ingestDepth / upsert 在存储层硬挡，不只靠界面禁用按钮；
    /// reset() 清掉恢复数据时一并解除。@Published 只是给界面看的副本，
    /// 权威状态是锁内的 recoveredReadOnlyStorage。
    @Published private(set) var isRecoveredReadOnly = false
    private var recoveredReadOnlyStorage = false
    /// 锁内只读标志的线程安全读法（后台任务别直接读 @Published 副本）
    var recoveredReadOnly: Bool {
        lock.lock(); defer { lock.unlock() }; return recoveredReadOnlyStorage
    }
    private var scanModeStorage: ScanMode = .room
    /// 本轮稠密扫描开始时锁定的模式（L6：中途切 Picker 不改变本轮体素/步长/深度语义）
    private var denseMode: ScanMode?
    var scanMode: ScanMode {
        get { lock.lock(); defer { lock.unlock() }; return denseMode ?? scanModeStorage }
        set { lock.lock(); scanModeStorage = newValue; lock.unlock() }
    }

    init() {
        // 恢复持久化设置：扫描模式真进 scanModeStorage（不只改 Picker）；
        // 数据集偏好为开就真武装采集（首次安装无键仍关），界面开关、
        // 锁内实际状态和状态行三者一致。
        scanModeStorage = AppPreferences.scanMode
        let datasetPreferred = AppPreferences.datasetRecording
        datasetRecordingPreferredStorage = datasetPreferred
        datasetRecordingStorage = datasetPreferred
        datasetRecording = datasetPreferred
        datasetStatusStorage = datasetPreferred ? "数据集记录中：等待关键帧" : "数据集未记录"
        datasetStatus = datasetStatusStorage
    }
    /// H1：最新帧只有一个槽位，全部读写加锁；后台任务不逐个捕获 ARFrame，
    /// 避免串行队列积压时拖住一串相机缓冲区。
    private var latestFrameStorage: ARFrame?
    func setLatestFrame(_ frame: ARFrame) {
        lock.lock()
        latestFrameStorage = frame
        latestCorrectedTransform = worldCorrection * frame.camera.transform
        lock.unlock()
    }
    func latestFrame() -> ARFrame? { lock.lock(); defer { lock.unlock() }; return latestFrameStorage }
    /// 当前扫描的文字标注（原 AR 世界坐标；界面在 AR 对照里加/改/删，
    /// 保存扫描时随档写 annotations.json）。全部读写加锁；reset() 一并
    /// 清空——清空重扫/打开存档都走 reset()，旧坐标系的标注不会留下来。
    private var annotationsStorage: [ScanAnnotation] = []
    func annotationsSnapshot() -> [ScanAnnotation] {
        lock.lock(); defer { lock.unlock() }; return annotationsStorage
    }
    /// 整组替换当前标注。界面本该先把关，这里再防御一层：不合法的条
    /// （空/超长文字、坏坐标）丢掉、重复 id 只留第一条、超过上限截断，
    /// 保证存进来的永远能过存档层校验；合法数据原样保留、不改文字不挪坐标。
    func replaceAnnotations(_ annotations: [ScanAnnotation]) {
        var seen: Set<UUID> = []
        var kept: [ScanAnnotation] = []
        for annotation in annotations {
            guard annotation.validationProblem == nil,
                  seen.insert(annotation.id).inserted else { continue }
            kept.append(annotation)
            if kept.count == ScanAnnotation.maxCount { break }
        }
        lock.lock(); annotationsStorage = kept; lock.unlock()
    }
    /// YOLO 识别标注写入结果（界面据此中文反馈加入/跳过几条）
    enum RecognizedAnnotationOutcome { case added, duplicate, full, invalid }
    /// 原子加入一条识别标注（用户点按钮确认才调，绝不每帧自动刷）：
    /// 锁内复核数据代数（清空后的旧识别不许写进新扫描）、单条合法、
    /// 总数 <100、AI 识别单独最多 40 条（别把手动标注挤没）、同稳定
    /// 文字 0.45 米内去重。不改存档格式，保存路径本来就带标注入档。
    func appendRecognizedAnnotation(text: String, position: SIMD3<Float>,
                                    generation: Int) -> RecognizedAnnotationOutcome {
        let annotation = ScanAnnotation(text: text, worldPosition: position)
        guard annotation.validationProblem == nil else { return .invalid }
        lock.lock(); defer { lock.unlock() }
        // 航向配准冻结期位置是暂定航向，标注落下去会偏，先不收
        guard dataGeneration == generation, headingRegistration == nil else { return .invalid }
        guard annotationsStorage.count < ScanAnnotation.maxCount else { return .full }
        guard annotationsStorage.filter({ $0.text.hasPrefix("识别：") }).count < 40
        else { return .full }
        if annotationsStorage.contains(where: {
            $0.text == text && simd_length($0.worldPosition - position) <= 0.45
        }) { return .duplicate }
        annotationsStorage.append(annotation)
        return .added
    }
    /// H4：数据代数。任务在入队时捕获，合并时在锁内复核；清空后旧任务一律丢弃。
    private var dataGeneration = 0
    var currentGeneration: Int { lock.lock(); defer { lock.unlock() }; return dataGeneration }
    private var relocalizingEvents = 0
    private var colorPassBusy = false
    func noteRelocalizing() {
        lock.lock(); relocalizingEvents += 1; let text = meshDiagnosticsLocked(); lock.unlock()
        DispatchQueue.main.async { self.meshDiagnostics = text }
    }
    private func meshDiagnosticsLocked() -> String {
        let archivedVertices = archivedIDs.reduce(0) { $0 + (chunks[$1]?.vertices.count ?? 0) }
        var text = "网格块：活跃 \(chunks.count - archivedIDs.count) · 归档 \(archivedIDs.count) · 归档顶点 \(archivedVertices) · 重定位 \(relocalizingEvents) · 跳变校正 \(jumpCorrectionCount)"
        if headingRegisteredCount > 0 || headingUncertainCount > 0 {
            text += " · 航向配准 \(headingRegisteredCount) · 方向未校准 \(headingUncertainCount)"
        }
        return text
    }

    /// A3 修法：按位置缓存的颜色（1cm 量化）。只用最后一帧着色时，
    /// 大部分点不在最后一帧画面内、只能是灰的；现在扫描中每来一帧就把
    /// 当时看得见的顶点颜色攒进缓存，导出时按位置查，颜色是扫的过程中攒的。
    private var colorCache: [SIMD3<Int32>: SIMD3<UInt8>] = [:]
    /// 5cm 粗格颜色兜底（2026-12-12 爬楼大扫描大片灰）：ARKit 细化网格时顶点常挪动
    /// 超过 1cm，精确格查不到就整片灰；查不到精确格时退到同 5cm 格里攒过的颜色。
    /// 比对每个缺色点做 ±2cm 共 125 次字典查找便宜得多，大模型开页不卡。
    private var coarseColorCache: [SIMD3<Int32>: SIMD3<UInt8>] = [:]
    /// 最近一帧的颜色源（BGRA 已渲染好，同一帧内所有顶点共用，不重复渲染）
    private var colorSource: ColorSampler.ColorSource?
    private var colorSourceTimestamp: TimeInterval = -1


    // MARK: - 稠密深度点云（sceneDepth，2026-12-12）
    //
    // ARKit 粗网格的三角是几厘米到十几厘米，20 厘米茶壶只有几个大面，
    // 提手壶嘴根本没有，比对页像马赛克。稠密点云改收激光雷达深度图本身：
    // 扫描中逐帧把深度像素反投影成世界坐标点、同帧照片取色、体素去重累积。
    // 深度图典型 256x192，密度比网格顶点高一两个量级。
    //
    // 坐标公式（务必别改符号）：ARKit 相机坐标系 +X 朝传感器右、+Y 朝上、
    // -Z 朝正前方；图像像素 u 向右、v 向下。深度 d 是沿光轴的距离（不是斜距）。
    // 内参是 capturedImage 分辨率下的，深度图尺寸不同，先按宽高比缩放：
    //   fx_d = fx * 深度宽/图宽，cx_d 同理；fy_d、cy_d 按高比
    //   cam.x =  (u + 0.5 - cx_d) / fx_d * d
    //   cam.y = -(v + 0.5 - cy_d) / fy_d * d   （像素 v 向下、相机 +Y 向上，所以负号）
    //   cam.z = -d
    //   world = camera.transform * (cam, 1)
    // 这与 ColorSampler 的正向投影（px = fx*x/-z + cx，py = cy - fy*y/-z）互为逆运算。
    //
    // 参数：扫物件 5mm 体素、深度图逐像素、0.2-3m；扫房间 1cm 体素、隔像素、0.2-5m。
    // ScannerView 每帧送门控，关键帧按位移/转角/时间兜底收（见门控一节），
    // 只收中/高置信、跟踪正常时才收。
    // 护栏：到 90 万点自动把体素翻倍并重采样已有点（1cm→2cm→4cm…），
    // 爬 5 层楼也不会爆内存；体素到 8cm 还满就停止新增并在状态里说明。
    // 显示抽稀到 40 万点，导出全量。
    struct DensePoint {
        var position: SIMD3<Float>
        var color: SIMD3<UInt8>
        var samples: UInt8   // 位置平均次数（封顶 8，之后位置不再挪动、颜色仍缓慢更新）
        /// 首次收进来的 ARFrame.timestamp（与 ProcessInfo.systemUptime 同域）
        var birthTime: TimeInterval
        /// 被多少个不同关键帧看见过（同帧同体素先聚合，只算一次）
        var supportCount: UInt16
        /// 自由空间矛盾数：后来的关键帧里，这个位置明明是空的（见 contradictedKeys）
        var contradictionCount: UInt16
    }

    /// 实时显示用的点（已按保守规则隐藏高嫌疑飞点；原始数据仍在 densePoints 里）
    struct LiveDensePoint {
        let position: SIMD3<Float>
        let color: SIMD3<UInt8>
        let birthTime: TimeInterval
    }

    private var densePoints: [SIMD3<Int32>: DensePoint] = [:]
    /// densePoints 的键表 + 轮转游标：自由空间检查每帧只查一截，不扫全部。
    /// 只在新增点时追加；coarsen/reset 时整表重建、游标归零（别处不删点）。
    private var denseKeys: [SIMD3<Int32>] = []
    private var contradictionCursor = 0
    /// 稠密数据版本号：每次合并关键帧（含矛盾计数变化）、降级、清空都 +1
    private var denseRevisionStorage = 0
    var denseRevision: Int { lock.lock(); defer { lock.unlock() }; return denseRevisionStorage }
    private var denseVoxel: Float = 0.01
    private var denseLocked = false       // 本轮扫描的体素起点已按模式定下（中途换模式不改）
    private var denseFull = false
    /// 本轮扫描第一帧画面中心对准的点（范围裁剪的圆心）。扫物件时用户
    /// 点开始扫描多半正对着物件，比点云中位数可靠（中位数会被柜子架子拉偏）。
    private var focusPoint: SIMD3<Float>?
    var scanFocusPoint: SIMD3<Float>? { lock.lock(); defer { lock.unlock() }; return focusPoint }
    private var denseBusy = false         // 上一帧还没处理完就丢新帧，不排队积压
    private let denseQueue = DispatchQueue(label: "com.lidarscan.dense-depth", qos: .userInitiated)
    /// 2026-12-18 办公室真数据：90 万 cap + 体素翻倍把大场景降到 8cm，
    /// 高斯源头就粗。cap 提至 160 万、降级步长改 1.5 倍（1→1.5→2.25→
    /// 3.375→5.06cm），同面积扫描终局约 3.4cm 而非 8cm。内存账：
    /// 160 万点字典约 130MB、降级重建瞬时约翻倍，16 Pro 可承受；
    /// 显示/导出仍有各自抽稀 cap，不跟着涨。
    static let denseCap = 1_600_000
    static let denseDisplayCap = 400_000

    // MARK: - 关键帧门控 / 扫描反馈（2026-12-12）
    //
    // ScannerView 扫描中每帧调 ingestDepth，门控在本类内部做便宜判断：
    // 相邻帧位姿算线/角速度（指数平滑）、与上一个已接受关键帧比位移/转角，
    // 只有候选帧才可能碰深度统计（0.25 秒抽样一次）和模糊梯度（32x24 网格）。
    // 绝不每帧渲染整图。已接受关键帧只在后台真正合并成功后才记下——
    // 忙丢/太快/模糊/处理失败都不记，门控不会被一帧没处理的数据卡住；
    // 拒帧后设一个短重试间隔，免得 60fps 反复做同一判断、计数虚高。
    //
    // 阈值（房间/物件）：位移 8cm/4cm 或转角 8°/4° 收一帧，时间兜底
    // 0.9/0.8 秒（原地慢扫也能更新颜色），最小间隔 0.12/0.10 秒防洪。
    // 太快拒绝：线速度 >1.2/0.8 m/s 或角速度 >70/60 °/s（正常走路扫描
    // 约 0.5 m/s、转身约 30-45 °/s，留足余量）。模糊只在运动偏快
    // （>0.55/0.35 m/s 或 >30/25 °/s）且亮度梯度极低时才拒——素墙/暗处
    // 慢扫梯度再低也照收，宁可收一帧糊的，不把正常扫描拒光。
    private struct GatePose {
        let position: SIMD3<Float>
        let rotation: simd_float3x3
        let timestamp: TimeInterval
    }
    private struct GateConfig {
        let displacement: Float
        let angleDegrees: Float
        let fallback: TimeInterval
        let minimumInterval: TimeInterval
        let maxLinear: Float
        let maxAngular: Float
        let blurLinear: Float
        let blurAngular: Float
        let feedbackLinear: Float
        let feedbackAngular: Float
        let maxDepth: Float
    }
    private static func gateConfig(for mode: ScanMode) -> GateConfig {
        mode == .object
            ? GateConfig(displacement: 0.04, angleDegrees: 4, fallback: 0.8, minimumInterval: 0.10,
                         maxLinear: 0.8, maxAngular: 60, blurLinear: 0.35, blurAngular: 25,
                         feedbackLinear: 0.6, feedbackAngular: 45, maxDepth: 3.0)
            : GateConfig(displacement: 0.08, angleDegrees: 8, fallback: 0.9, minimumInterval: 0.12,
                         maxLinear: 1.2, maxAngular: 70, blurLinear: 0.55, blurAngular: 30,
                         feedbackLinear: 0.9, feedbackAngular: 55, maxDepth: 5.0)
    }
    private var previousGatePose: GatePose?
    private var lastAcceptedPose: GatePose?
    private var smoothedLinear: Float = 0
    private var smoothedAngular: Float = 0
    private var motionEstimateValid = false
    private var gateRetryAfter: TimeInterval = 0
    private var gateAccepted = 0
    private var gateRejectedTracking = 0
    private var gateRejectedFast = 0
    private var gateRejectedBlur = 0
    private var gateDroppedBusy = 0
    private var gateLastReason = "等待"
    private var gateDiagnosticsLastPublish: TimeInterval = 0
    private var gateDiagnosticsPublishScheduled = false
    private var scanFeedbackStorage = "等待扫描"
    private var scanFeedbackLastPublish: TimeInterval = 0
    private var lastDepthStatsTime: TimeInterval = 0
    private var latestDepthStats: DepthStats?
    // MARK: - HUD 闸门 / 太快震动 / 数据脉冲（2026-12-13 第一批）
    //
    // 唯一 AR delegate 在扫描页，照片比对扫描时帧照样转发进 ingestDepth，
    // 所以震动和脉冲必须有闸门：只有扫描页自己在扫且可见时界面才开 HUD，
    // 比对页底下不乱震乱闪。反馈文字/种类和中心深度不加闸门（比对页在用
    // 反馈文字，中心深度没人显示时也无害）。
    private var hudEnabledStorage = false
    /// 太快状态机（只在锁下访问）：超反馈阈值的起始时刻、是否武装、上次震动时刻。
    /// 按每帧运动估计走，不跟 0.5 秒反馈节流绑（绑了 0.3 秒持续判定就失效）。
    private var tooFastSince: TimeInterval?
    private var tooFastArmed = true
    private var tooFastLastHaptic: TimeInterval?
    /// 上次数据脉冲时刻（systemUptime，合并完成时记）
    private var lastDataPulseTime: TimeInterval?
    // 引导增量索引（只在锁下访问，见楼层进度一节）
    private var coarseCoverage: Set<SIMD3<Int32>> = []
    private var mapCoverage: Set<SIMD3<Int32>> = []
    private var guidanceTrail: [(timestamp: TimeInterval, position: SIMD3<Float>)] = []
    private var guidanceStartY: Float?
    private var guidanceStartForward: SIMD2<Float>?
    private var guidanceCamera: SIMD3<Float>?
    private var guidanceForward = SIMD2<Float>(0, 0)
    private var guidanceFloorEnabled = true
    private var guidanceMapEnabled = true
    private var guidanceBlueEnabled = true
    private var guidanceDemoEnabled = false
    private var guidanceBusy = false
    private var blueBusy = false
    private var lastGuidanceTime: TimeInterval = 0
    private var lastBlueTime: TimeInterval = 0
    private var demoSmoothCamera: SIMD3<Float>?
    private var demoSmoothForward = SIMD2<Float>(0, 0)
    private var demoSmoothTime: TimeInterval = 0
    // MARK: - 重定位原点跳变校正（2026-12-18 办公室真数据；2026-12-24 改航向配准）
    //
    // 办公室轨迹 0.5s 内跳 17.8/19.1/16.1m 多次：ARKit 重定位改写世界
    // 原点，已累积点云留在旧坐标、新数据进新坐标，整份扫描切成错位子图。
    // 旧修法全刚体对齐失效前位姿 W' = W * prevRaw * inverse(newRaw)：
    // 2026-12-23 七层楼实测翻车——失效 3.5 秒里用户在平台真实转身，
    // 全刚体把真转身一并抹掉，上半栋整体转了约 81°；另一次失效航向
    // 漂移约 60° 又因转角判定只看 dt<=4 秒被漏检，高层再转约 50°。
    //
    // 新修法（2026-12-24）：校正只对齐位置+重力，航向不盲抹。
    // W 的旋转恒为绕 Y（重力轴）的航向旋转；位移跳变时把恢复位置
    // 对齐到失效前校正位置，转角跳变（位置钉住、航向大变）时位置
    // 保持连续，航向先按原始航向暂定（真转身得以保留）。随后冻结
    // 收点几秒，提示对着已扫墙面慢扫，拿恢复后深度样本与断点前
    // 点云做重叠区配准估航向偏移 Δδ（绕断点 Y 轴搜 -180..180°，
    // 体素重合率打分）；配准通过才把 Δδ 并入 W，不过就保留暂定
    // 航向并明示「这段方向可能偏」，绝不静默拧整栋。转角判定放宽
    // 到 dt<=12 秒，并用位置移动区分：走动中转身（位置明显移动）
    // 不触发，原地转身/漂移（位置钉住）触发配准，由重叠区裁决
    // 是真转身（Δδ≈0）还是漂移（Δδ≈-漂移量）。已累积数据一字不动。
    private var worldCorrection = matrix_identity_float4x4
    private var lastRawNormalTransform: simd_float4x4?
    private var lastRawNormalTime: TimeInterval = 0
    private var jumpCorrectionCount = 0
    /// 航向配准进行中状态（只在锁下访问）：冻结收点期间的参考体素、
    /// 恢复后深度样本与断点位置。配准完成/失败即清，解冻收点。
    private struct HeadingRegistration {
        let id: Int
        let pivot: SIMD3<Float>
        let startTime: TimeInterval
        var deadline: TimeInterval
        let reference: Set<SIMD3<Int32>>
        var samples: [SIMD3<Float>] = []
        var lastSampleTime: TimeInterval = 0
        var lastEvalTime: TimeInterval = 0
        var evaluating = false
        var restarts: Int
    }
    private var headingRegistration: HeadingRegistration?
    private var headingRegistrationSeq = 0
    private var headingRegisteredCount = 0
    private var headingUncertainCount = 0
    /// 配准冻结中（轨迹/路线引导据此停记，免得暂定航向的位姿入档）
    var isHeadingRegistrationPending: Bool {
        lock.lock(); defer { lock.unlock() }; return headingRegistration != nil
    }
    /// 断点提示（2026-12-21）：跳变校正/长间隙恢复后置位，胶囊持续提示
    /// 回断点补扫拼接，到期自动消失。frame.timestamp 时钟。
    private var breakpointUntil: TimeInterval = 0
    private var breakpointText = ""
    /// 倾斜监测轨迹采样（2 秒一个，cap 600）：同地高度差/持续下坠判定
    private var tiltTrail: [(t: TimeInterval, p: SIMD3<Float>)] = []
    private var tiltWarnUntil: TimeInterval = 0
    /// 最新帧的校正位姿（setLatestFrame 时快照，取色投影用）
    private var latestCorrectedTransform: simd_float4x4?

    /// 原始相机位姿 -> 校正坐标系位姿（轨迹/路线引导在 ScannerView 用，
    /// 须在 ingestDepth 之后调，跳变帧的校正才已更新）
    func correctedCameraTransform(raw: simd_float4x4) -> simd_float4x4 {
        lock.lock(); defer { lock.unlock() }
        return worldCorrection * raw
    }
    var jumpCorrections: Int {
        lock.lock(); defer { lock.unlock() }; return jumpCorrectionCount
    }
    private var lastDemoPoseTime: TimeInterval = 0
    private let guidanceQueue = DispatchQueue(label: "com.lidarscan.scan-guidance", qos: .userInitiated)
    private let blueQueue = DispatchQueue(label: "com.lidarscan.blue-grid", qos: .userInitiated)

    /// 界面开关 HUD（线程安全，重复设同一个值是空操作——界面每帧同步一次
    /// 也不会把太快持续计时清掉）。状态真变化时清掉太快持续计时：关着的
    /// 时间不算持续太快，刚打开也不会立刻补震一记；关掉时顺手清中心深度，
    /// 停扫后准星不留旧数（还在进帧的话下一次抽样自然再填）。
    func setHUDEnabled(_ on: Bool) {
        lock.lock()
        guard hudEnabledStorage != on else { lock.unlock(); return }
        hudEnabledStorage = on
        tooFastSince = nil
        lock.unlock()
        if !on {
            DispatchQueue.main.async {
                // 排队期间又打开了就不清，免得把新抽样抹掉
                if !self.isHUDEnabled() {
                    self.centerDistance = nil
                    self.guidanceState = nil
                    self.demoPose = nil
                    self.blueGridFrame = nil
                }
            }
        }
    }

    private func isHUDEnabled() -> Bool {
        lock.lock(); defer { lock.unlock() }; return hudEnabledStorage
    }

    /// 太快状态机走一帧（持锁调用，返回这一帧该不该震）。
    /// 阈值用反馈阈值（房间 0.9m/s·55°/s、物件 0.6·45），不是门控拒帧阈值：
    /// 持续超阈值 >=0.3 秒才震，震后解除武装、线角速度都落回 80% 以下才
    /// 重新武装，两次震动间隔 >=2 秒——持续快走只震一次。间隔没到时不
    /// 解除武装，还在快走就等间隔满了再震。跟踪不正常/运动估计无效/HUD
    /// 关时只清持续计时、不震也不重新武装（速度本身不可信）。
    private func tooFastHapticDueLocked(trackingNormal: Bool, linear: Float, angular: Float,
                                        config: GateConfig, now: TimeInterval) -> Bool {
        guard hudEnabledStorage, trackingNormal, motionEstimateValid else {
            tooFastSince = nil
            return false
        }
        if linear > config.feedbackLinear || angular > config.feedbackAngular {
            if tooFastSince == nil { tooFastSince = now }
            guard tooFastArmed, let since = tooFastSince, now - since >= 0.3,
                  tooFastLastHaptic.map({ now - $0 >= 2 }) ?? true else { return false }
            tooFastArmed = false
            tooFastLastHaptic = now
            return true
        }
        tooFastSince = nil
        if linear <= config.feedbackLinear * 0.8, angular <= config.feedbackAngular * 0.8 {
            tooFastArmed = true
        }
        return false
    }

    // MARK: - 楼层进度 / 小地图 / 蓝格（2026-12-15 第 4/5 项）
    //
    // 性能硬线：绝不逐帧扫稠密点。合并关键帧时增量维护两张格表
    // （粗覆盖格供蓝格查、XZ+高度带地图格供小地图和按层覆盖），
    // 独立世界轨迹上限 4000 点；楼层/小地图 2Hz 后台只算格表和轨迹，
    // 蓝格 5Hz 单飞只算最新一帧 32x24 格的 9 样点、锁内只做集合判断。
    // 主画面青色刷漆本轮没做：全量稠密青点快照（75 万点级拷贝+建几何）
    // 与现有线框/距离点云叠加风险太高，蓝格+小地图已覆盖补扫引导，
    // 不拿网格面冒充已收点。原始点、门控、导出一字不动。

    func setGuidanceOptions(floorProgress: Bool, miniMap: Bool, blueGrid: Bool,
                            demoSplit: Bool = false) {
        lock.lock()
        guidanceFloorEnabled = floorProgress
        guidanceMapEnabled = miniMap
        guidanceBlueEnabled = blueGrid
        guidanceDemoEnabled = demoSplit
        lock.unlock()
        if !blueGrid {
            DispatchQueue.main.async { if !self.isBlueGridEnabled() { self.blueGridFrame = nil } }
        }
    }

    private func isBlueGridEnabled() -> Bool {
        lock.lock(); defer { lock.unlock() }; return guidanceBlueEnabled
    }

    private static func coarseCellSize(for mode: ScanMode) -> Float {
        mode == .object ? ScanGuidanceConfig.coarseCellObject : ScanGuidanceConfig.coarseCellRoom
    }
    private static func mapCellSize(for mode: ScanMode) -> Float {
        mode == .object ? ScanGuidanceConfig.mapCellObject : ScanGuidanceConfig.mapCellRoom
    }
    private static func mapCellKey(_ p: SIMD3<Float>, cell: Float) -> SIMD3<Int32> {
        SIMD3<Int32>(Int32((p.x / cell).rounded(.down)),
                     Int32((p.y / ScanGuidanceConfig.mapBandHeight).rounded(.down)),
                     Int32((p.z / cell).rounded(.down)))
    }

    /// 合并时增量入格（持锁调用）：新点进粗格（已收进口径）；
    /// 支持数刚到 2 才进地图格（单帧飞点进不了小地图）。
    private func noteCoverageLocked(position: SIMD3<Float>, isNew: Bool,
                                    reachedMapSupport: Bool, mode: ScanMode) {
        guard position.x.isFinite, position.y.isFinite, position.z.isFinite else { return }
        if isNew {
            coarseCoverage.insert(voxelKey(position, voxel: Self.coarseCellSize(for: mode)))
        }
        if reachedMapSupport {
            mapCoverage.insert(Self.mapCellKey(position, cell: Self.mapCellSize(for: mode)))
        }
    }

    private func rebuildCoverageLocked(mode: ScanMode) {
        coarseCoverage.removeAll()
        mapCoverage.removeAll()
        for point in densePoints.values {
            noteCoverageLocked(position: point.position, isNew: true,
                               reachedMapSupport: point.supportCount >= ScanGuidanceConfig.mapMinSupport,
                               mode: mode)
        }
    }

    private func clearGuidanceLocked() {
        coarseCoverage.removeAll()
        mapCoverage.removeAll()
        guidanceTrail.removeAll()
        guidanceStartY = nil
        guidanceStartForward = nil
        guidanceCamera = nil
        guidanceForward = SIMD2<Float>(0, 0)
        lastGuidanceTime = 0
        lastBlueTime = 0
        demoSmoothCamera = nil
        demoSmoothForward = SIMD2<Float>(0, 0)
        demoSmoothTime = 0
        lastDemoPoseTime = 0
    }

    private struct GuidanceWork {
        let generation: Int
        let mode: ScanMode
        let trail: [(timestamp: TimeInterval, position: SIMD3<Float>)]
        let mapCells: Set<SIMD3<Int32>>
        let camera: SIMD3<Float>
        let forward: SIMD2<Float>
        let startY: Float
        let demo: Bool
        let demoPoints: [DemoPoint]
        let demoForward: SIMD2<Float>
    }

    /// 演示分屏真点采样（持锁调用）：按 denseKeys 插入顺序等距抽，
    /// 覆盖随扫描均匀；三轮起不按支持数过滤——真机 27 万稠密点里
    /// 支持数 1 的占近半，过滤后再经剖切实际只画约 8 千点，像纸屑。
    /// 飞点只靠 isHiddenFlyer（矛盾计数高嫌疑）控。抽 8 万个点查表，
    /// 锁内毫秒级；不整表拷贝 densePoints（COW 会拖慢合并）。
    private func demoPointsLocked() -> [DemoPoint] {
        let cap = ScanGuidanceConfig.demoDrawCap
        guard !denseKeys.isEmpty else { return [] }
        let now = ProcessInfo.processInfo.systemUptime
        var out: [DemoPoint] = []
        out.reserveCapacity(min(cap, denseKeys.count))
        // 等距槽位 + 确定性抖动：纯等距会抽中深度图逐行插入的规则
        // 图案，画面出条纹摩尔纹；抖动打散但同数据同结果、不闪烁
        func sampledIndices() -> [Int] {
            guard denseKeys.count > cap else { return Array(denseKeys.indices) }
            // 按比例分段：旧写法 step=count/cap 取整，cap*step<count 时
            // 尾部（最新扫到的）整段永不采样，画面缺最新区域
            let segment = Double(denseKeys.count) / Double(cap)
            return (0..<cap).map { slot in
                let base = Int(Double(slot) * segment)
                let hash = (UInt64(base) &* 2654435761) >> 16
                let jitter = Int(hash % UInt64(max(1, Int(segment))))
                return min(base + jitter, denseKeys.count - 1)
            }
        }
        for i in sampledIndices() where out.count < cap {
            if let p = densePoints[denseKeys[i]],
               !Self.isHiddenFlyer(p, now: now) {
                out.append(DemoPoint(position: p.position, color: p.color))
            }
        }
        return out
    }

    /// 每帧便宜入口（ingestDepth 调）：记位姿/轨迹，到点才派后台。
    /// 显示闸门是 HUD（扫描页自己在扫且可见）；轨迹和格表照常累积，
    /// 照片比对期间扫到的数据回扫描页也算数，但比对页底下不算不画。
    private func noteScanGuidance(frame: ARFrame, correctedTransform: simd_float4x4,
                                  trackingNormal: Bool,
                                  linear: Float, angular: Float,
                                  config: GateConfig, viewportSize: CGSize) {
        let now = frame.timestamp
        // 引导/分屏全程用校正位姿，与稠密点同一坐标系（跳变帧已校正）
        let t = correctedTransform
        let camera = SIMD3<Float>(t.columns.3.x, t.columns.3.y, t.columns.3.z)
        let forward = SIMD2<Float>(-t.columns.2.x, -t.columns.2.z)
        var work: GuidanceWork?
        var demoPoseToPublish: DemoPose?
        var demoPoseGeneration = 0
        var blueMode: ScanMode?
        var blueGeneration = 0
        var blueTransform = matrix_identity_float4x4
        lock.lock()
        if recoveredReadOnlyStorage { lock.unlock(); return }
        if trackingNormal, camera.x.isFinite, camera.y.isFinite, camera.z.isFinite {
            if guidanceStartY == nil { guidanceStartY = camera.y }
            // 演示视角锁起始朝向：等水平分量够大才定（朝下扫时不定）
            if guidanceStartForward == nil, simd_length(forward) >= 0.35 {
                guidanceStartForward = forward
            }
            guidanceCamera = camera
            guidanceForward = forward
            // 演示分屏平滑跟随（只在分屏开时算，关着零开销）：
            // EMA 时间常数 0.18s，10Hz 发布；朝下扫水平分量太短时
            // 保持旧朝向不乱转。位姿与 2Hz 点云快照解耦。
            if guidanceDemoEnabled, hudEnabledStorage {
                // 跳变瞬切（2026-12-18）：平滑相机离真位姿超 1.5m 说明刚
                // 发生原点跳变/长间隙，EMA 拖着横飞几秒比瞬切难看得多，
                // 直接重置到当前位姿。正常走动滞后约 0.1m，够不着阈值。
                if let prevCam = demoSmoothCamera,
                   simd_distance(prevCam, camera) > 1.5 {
                    demoSmoothCamera = nil
                    demoSmoothTime = 0
                }
                if let prevCam = demoSmoothCamera, demoSmoothTime > 0 {
                    let dt = min(0.5, max(0.001, now - demoSmoothTime))
                    let alpha = Float(1 - exp(-dt / 0.18))
                    demoSmoothCamera = prevCam + (camera - prevCam) * alpha
                    if simd_length(forward) >= 0.1 {
                        let mixed = demoSmoothForward
                            + (forward - demoSmoothForward) * alpha
                        if simd_length(mixed) >= 0.05 {
                            demoSmoothForward = simd_normalize(mixed)
                        }
                    }
                } else {
                    demoSmoothCamera = camera
                    if simd_length(forward) >= 0.1 {
                        demoSmoothForward = simd_normalize(forward)
                    }
                }
                demoSmoothTime = now
                if now - lastDemoPoseTime >= 0.1,
                   let smoothCam = demoSmoothCamera {
                    lastDemoPoseTime = now
                    demoPoseToPublish = DemoPose(
                        camera: smoothCam, forward: demoSmoothForward)
                    demoPoseGeneration = dataGeneration
                }
            }
            // 航向配准冻结期相机位置是暂定航向口径，不进引导轨迹
            let last = guidanceTrail.last
            if headingRegistration == nil,
               last == nil || simd_distance(camera, last!.position) >= ScanGuidanceConfig.trailSpacing
                || now - last!.timestamp >= ScanGuidanceConfig.trailInterval {
                if guidanceTrail.count >= ScanGuidanceConfig.trailCap {
                    guidanceTrail = guidanceTrail.enumerated()
                        .filter { $0.offset % 2 == 0 }.map { $0.element }
                }
                guidanceTrail.append((now, camera))
            }
        }
        let mode = denseMode ?? scanModeStorage
        if hudEnabledStorage, trackingNormal, (guidanceFloorEnabled || guidanceMapEnabled || guidanceDemoEnabled),
           !guidanceBusy, now - lastGuidanceTime >= ScanGuidanceConfig.guidanceInterval,
           let cam = guidanceCamera, let startY = guidanceStartY {
            guidanceBusy = true
            lastGuidanceTime = now
            work = GuidanceWork(generation: dataGeneration, mode: mode,
                                trail: guidanceTrail, mapCells: mapCoverage,
                                camera: cam, forward: guidanceForward, startY: startY,
                                demo: guidanceDemoEnabled,
                                demoPoints: guidanceDemoEnabled ? demoPointsLocked() : [],
                                demoForward: guidanceStartForward ?? guidanceForward)
        }
        // 蓝格门控（规划口径）：跟踪正常/未满/没在合并/不太快/HUD 开/
        // 开关开（YOLO 开时界面把开关有效值压成关，二选一）/5Hz 单飞
        if hudEnabledStorage, guidanceBlueEnabled, trackingNormal, !denseFull, !denseBusy,
           !blueBusy, frame.sceneDepth != nil,
           viewportSize.width > 10, viewportSize.height > 10,
           linear <= config.feedbackLinear, angular <= config.feedbackAngular,
           now - lastBlueTime >= ScanGuidanceConfig.blueInterval {
            blueBusy = true
            lastBlueTime = now
            blueMode = mode
            blueGeneration = dataGeneration
            blueTransform = correctedTransform
        }
        lock.unlock()
        if let demoPoseToPublish {
            let generation = demoPoseGeneration
            DispatchQueue.main.async {
                guard self.currentGeneration == generation,
                      self.isHUDEnabled() else { return }
                self.demoPose = demoPoseToPublish
            }
        }
        if let work {
            guidanceQueue.async { [weak self] in
                guard let self else { return }
                let state = Self.computeGuidance(work)
                self.lock.lock(); self.guidanceBusy = false; self.lock.unlock()
                DispatchQueue.main.async {
                    guard self.currentGeneration == work.generation, self.isHUDEnabled() else { return }
                    self.guidanceState = state
                }
            }
        }
        if let blueMode {
            let displayTransform = frame.displayTransform(for: .portrait, viewportSize: viewportSize)
            let capturedBlueTransform = blueTransform
            blueQueue.async { [weak self] in
                guard let self else { return }
                self.computeBlueGrid(frame: frame, correctedTransform: capturedBlueTransform,
                                     mode: blueMode, generation: blueGeneration,
                                     viewportSize: viewportSize, displayTransform: displayTransform)
                self.lock.lock(); self.blueBusy = false; self.lock.unlock()
            }
        }
    }

    private static func coverageLabel(cells: Int) -> String {
        // 相对启发式（10cm XZ 格数），不知道整层面积，绝不报百分比
        if cells < ScanGuidanceConfig.coverageSparseCells { return "覆盖偏少" }
        if cells < ScanGuidanceConfig.coverageSomeCells { return "继续补扫" }
        return "已有一定覆盖"
    }

    private static func computeGuidance(_ work: GuidanceWork) -> ScanGuidanceState {
        let isObject = work.mode == .object
        let cellSize = mapCellSize(for: work.mode)
        // 扫物件不认楼层（绕桌子走的高度平台不是楼层），只报相对高度
        let detection = isObject ? (centres: [Float](), recognised: false)
            : ScanFloorDetection.detect(poses: work.trail)
        var floors: [ScanFloorStatus] = []
        var current: Int?
        if detection.recognised, !detection.centres.isEmpty {
            var cellsByFloor: [Int: Set<SIMD2<Int32>>] = [:]
            for cell in work.mapCells {
                let y = (Float(cell.y) + 0.5) * ScanGuidanceConfig.mapBandHeight
                var best: Int?
                for (i, centre) in detection.centres.enumerated()
                where y >= centre - ScanGuidanceConfig.floorBelow
                    && y <= centre + ScanGuidanceConfig.floorAbove {
                    if best == nil || abs(y - centre) < abs(y - detection.centres[best!]) { best = i }
                }
                if let best { cellsByFloor[best, default: []].insert(SIMD2<Int32>(cell.x, cell.z)) }
            }
            floors = detection.centres.enumerated().map { i, centre in
                let count = cellsByFloor[i]?.count ?? 0
                return ScanFloorStatus(index: i, centreY: centre,
                                       coverageCells: count, label: coverageLabel(cells: count))
            }
            if detection.centres.count == 1 {
                current = 0
            } else if let nearest = detection.centres.indices.min(by: {
                abs(work.camera.y - detection.centres[$0]) < abs(work.camera.y - detection.centres[$1])
            }), abs(work.camera.y - detection.centres[nearest])
                    <= ScanGuidanceConfig.currentFloorMaxDistance {
                current = nearest
            }
        }
        // 小地图本层：相机 -2.2~+1.2m 内的格和轨迹（空白不等于真洞：
        // 没扫到、弱回波、支持数不够、被挡住都可能是空白）
        let yLo = work.camera.y - ScanGuidanceConfig.floorBelow
        let yHi = work.camera.y + ScanGuidanceConfig.floorAbove
        var distinct: Set<SIMD2<Int32>> = []
        for cell in work.mapCells {
            let y = (Float(cell.y) + 0.5) * ScanGuidanceConfig.mapBandHeight
            if y >= yLo, y <= yHi { distinct.insert(SIMD2<Int32>(cell.x, cell.z)) }
        }
        let sorted = distinct.sorted { $0.x != $1.x ? $0.x < $1.x : $0.y < $1.y }
        let drawn = sorted.count <= ScanGuidanceConfig.mapDrawCap ? sorted
            : (0..<ScanGuidanceConfig.mapDrawCap).map { sorted[$0 * sorted.count / ScanGuidanceConfig.mapDrawCap] }
        let trail = work.trail.map { $0.position }.filter { $0.y >= yLo && $0.y <= yHi }
        // 演示分屏：真点已在锁内采样好（work.demoPoints），这里只算
        // 全程轨迹和时长；关着不算不拷
        var demoTrail: [SIMD3<Float>] = []
        var demoDuration: TimeInterval = 0
        if work.demo {
            let positions = work.trail.map { $0.position }
            demoTrail = positions.count <= ScanGuidanceConfig.demoTrailCap ? positions
                : (0..<ScanGuidanceConfig.demoTrailCap).map {
                    positions[$0 * positions.count / ScanGuidanceConfig.demoTrailCap] }
            if let first = work.trail.first, let last = work.trail.last {
                demoDuration = max(0, last.timestamp - first.timestamp)
            }
        }
        return ScanGuidanceState(
            generation: work.generation,
            relativeHeight: work.camera.y - work.startY,
            isObject: isObject,
            floorsRecognised: detection.recognised,
            floors: floors,
            currentFloorIndex: current,
            mapCells: drawn,
            mapCellSize: cellSize,
            trail: trail,
            camera: work.camera,
            forward: work.forward,
            demoPoints: work.demo ? work.demoPoints : [],
            demoForward: work.demoForward,
            demoTrail: demoTrail,
            demoDuration: demoDuration,
            startY: work.startY)
    }

    /// 蓝格一轮（后台单飞）：32x24 格、每格 3x3 样点，外圈不报；
    /// 可收 = 中高置信且在本模式量程；至少 5/9 可收、格内深度差
    /// <=0.6m（边缘保守）、粗格已覆盖 <30% 才蓝。低置信/玻璃/黑物/
    /// 超距样点根本不算可收，不会满屏假蓝。无置信度图整轮不报。
    private func computeBlueGrid(frame: ARFrame, correctedTransform: simd_float4x4,
                                 mode: ScanMode, generation: Int,
                                 viewportSize: CGSize, displayTransform: CGAffineTransform) {
        guard let depthData = frame.sceneDepth, let depth = Self.copyDepth(depthData),
              let confidences = depth.confidences else { return }
        let dw = depth.width, dh = depth.height
        guard dw > 0, dh > 0 else { return }
        let imageW = Float(CVPixelBufferGetWidth(frame.capturedImage))
        let imageH = Float(CVPixelBufferGetHeight(frame.capturedImage))
        let intr = frame.camera.intrinsics
        let fx = intr.columns.0.x * Float(dw) / imageW
        let fy = intr.columns.1.y * Float(dh) / imageH
        let cx = intr.columns.2.x * Float(dw) / imageW
        let cy = intr.columns.2.y * Float(dh) / imageH
        guard fx > 0, fy > 0 else { return }
        let transform = correctedTransform
        let maxDepth: Float = mode == .object ? 3.0 : 5.0
        let coarse = Self.coarseCellSize(for: mode)
        var candidates: [(rect: CGRect, keys: [SIMD3<Int32>])] = []
        for row in 1..<(ScanGuidanceConfig.blueRows - 1) {
            for col in 1..<(ScanGuidanceConfig.blueColumns - 1) {
                var keys: [SIMD3<Int32>] = []
                var depths: [Float] = []
                for fyFrac in [Float(0.25), 0.5, 0.75] {
                    for fxFrac in [Float(0.25), 0.5, 0.75] {
                        let u = min(dw - 1, max(0, Int((Float(col) + fxFrac) * Float(dw)
                                                       / Float(ScanGuidanceConfig.blueColumns))))
                        let v = min(dh - 1, max(0, Int((Float(row) + fyFrac) * Float(dh)
                                                       / Float(ScanGuidanceConfig.blueRows))))
                        let index = v * dw + u
                        guard confidences[index] >= 1 else { continue }
                        let d = depth.values[index]
                        guard d.isFinite, d >= 0.2, d <= maxDepth else { continue }
                        let cam = SIMD3<Float>((Float(u) + 0.5 - cx) / fx * d,
                                               -(Float(v) + 0.5 - cy) / fy * d, -d)
                        let w4 = transform * SIMD4<Float>(cam, 1.0)
                        keys.append(voxelKey(SIMD3<Float>(w4.x, w4.y, w4.z), voxel: coarse))
                        depths.append(d)
                    }
                }
                guard keys.count >= ScanGuidanceConfig.blueMinValid,
                      let lo = depths.min(), let hi = depths.max(),
                      hi - lo <= ScanGuidanceConfig.blueMaxDepthSpread else { continue }
                candidates.append((CGRect(
                    x: Double(col) / Double(ScanGuidanceConfig.blueColumns),
                    y: Double(row) / Double(ScanGuidanceConfig.blueRows),
                    width: 1.0 / Double(ScanGuidanceConfig.blueColumns),
                    height: 1.0 / Double(ScanGuidanceConfig.blueRows)), keys))
            }
        }
        lock.lock()
        guard generation == dataGeneration else { lock.unlock(); return }
        let blue = candidates.filter { candidate in
            let covered = candidate.keys.filter { coarseCoverage.contains($0) }.count
            return Float(covered) / Float(candidate.keys.count) < ScanGuidanceConfig.blueMaxCoveredRatio
        }.map { $0.rect }
        lock.unlock()
        let result = ScanBlueGridFrame(generation: generation, cells: blue,
                                       displayTransform: displayTransform,
                                       viewportSize: viewportSize, timestamp: frame.timestamp)
        DispatchQueue.main.async {
            guard self.currentGeneration == generation, self.isHUDEnabled(),
                  self.isBlueGridEnabled() else { return }
            self.blueGridFrame = result
        }
    }

    /// 深度图抽样统计（每 0.25 秒一次、约 32x24 个样点，只喂扫描反馈）
    private struct DepthStats {
        let usableRatio: Float   // 中高置信且在本模式量程内的样点占比
        let median: Float?       // 有效样点深度中位数（米）
        let nearRatio: Float     // 有效样点里 <0.35m 的占比
        let farRatio: Float      // 有效样点里超过本模式量程的占比
        let centerDistance: Float?  // 中心 5x5 同面中位数（米）；中心不可信 nil
    }

    private static func gatePose(from frame: ARFrame) -> GatePose {
        gatePose(transform: frame.camera.transform, timestamp: frame.timestamp)
    }

    private static func gatePose(transform t: simd_float4x4, timestamp: TimeInterval) -> GatePose {
        GatePose(
            position: SIMD3<Float>(t.columns.3.x, t.columns.3.y, t.columns.3.z),
            rotation: simd_float3x3(columns: (
                SIMD3<Float>(t.columns.0.x, t.columns.0.y, t.columns.0.z),
                SIMD3<Float>(t.columns.1.x, t.columns.1.y, t.columns.1.z),
                SIMD3<Float>(t.columns.2.x, t.columns.2.y, t.columns.2.z))),
            timestamp: timestamp)
    }

    /// 两个朝向之间的夹角（度）：相对旋转矩阵的迹，0-180
    private static func angleDegrees(_ a: simd_float3x3, _ b: simd_float3x3) -> Float {
        let rel = simd_transpose(a) * b
        let trace = rel.columns.0.x + rel.columns.1.y + rel.columns.2.z
        let cosine = min(1.0, max(-1.0, Double((trace - 1) / 2)))
        return Float(acos(cosine) * 180 / Double.pi)
    }

    // MARK: - 航向配准（2026-12-24，见 worldCorrection 注释）
    //
    // 参考 = 断点前点云在断点周围（水平 7m、上下 4m）的 0.12m 体素集；
    // 样本 = 冻结期恢复后深度反投影点（暂定航向坐标，离断点水平
    // 0.8-7m，太近的点绕 Y 转不动、稀释判别力，不要）。Δδ 粗搜
    // -180..175° 步长 5°、再 ±5° 步长 1° 精修，打分 = 样本旋转后
    // 落入参考体素（或面邻居）的比例。通过门槛（离线合成楼梯间
    // 验证：真转身 Δδ≈0、漂移 60° 估 -61°、无重叠分数 0 被拒）：
    // 最佳分 >=0.35、领先次峰（15° 外）>=0.08、非小偏移时还要比
    // 暂定航向（Δδ=0）高 >=0.10。不通过保留暂定航向并明示。
    private static let headingVoxel: Float = 0.12
    private static let headingMinScore: Float = 0.35
    private static let headingMinMargin: Float = 0.08

    /// 绕重力轴 Y 的航向旋转矩阵（弧度）。列向量口径与 simd 一致：
    /// x' = x·cos + z·sin，z' = -x·sin + z·cos。
    private static func yawRotation(radians: Float) -> simd_float3x3 {
        let c = cos(radians), s = sin(radians)
        return simd_float3x3(columns: (
            SIMD3<Float>(c, 0, -s),
            SIMD3<Float>(0, 1, 0),
            SIMD3<Float>(s, 0, c)))
    }

    private static func makeTransform(rotation: simd_float3x3,
                                      translation: SIMD3<Float>) -> simd_float4x4 {
        simd_float4x4(columns: (
            SIMD4<Float>(rotation.columns.0, 0),
            SIMD4<Float>(rotation.columns.1, 0),
            SIMD4<Float>(rotation.columns.2, 0),
            SIMD4<Float>(translation, 1)))
    }

    /// 跳变校正落位（持锁调用）：只对齐位置+重力，航向暂定原始航向，
    /// 随后冻结收点做重叠区配准。alignPosition=true 把恢复位置对齐
    /// 失效前校正位置（原点重置）；false 位置保持连续（航向漂移）。
    /// 参考体素不足（刚开扫/断点周围没扫过）就不冻结，但明示方向
    /// 可能偏（点云还很少时不吓唬人，只给普通断点提示）。
    private func applyJumpCorrectionLocked(prevRaw: simd_float4x4,
                                           rawTransform: simd_float4x4,
                                           alignPosition: Bool,
                                           interruptedSeconds: TimeInterval?,
                                           now: TimeInterval) {
        let prevCorrected = worldCorrection * prevRaw
        let prevPos = SIMD3<Float>(prevCorrected.columns.3.x,
                                   prevCorrected.columns.3.y,
                                   prevCorrected.columns.3.z)
        let rawPos = SIMD3<Float>(rawTransform.columns.3.x,
                                  rawTransform.columns.3.y,
                                  rawTransform.columns.3.z)
        // 暂定航向偏移 = 旧校正的航向分量（旧 W 本就是航向旋转；
        // 原点重置时等于假设新原始坐标轴与旧轴对齐，真转身保留，
        // 假设错了由配准 Δδ 纠正）
        let provisionalYaw = atan2(worldCorrection.columns.2.x,
                                   worldCorrection.columns.2.z)
        let rotation = Self.yawRotation(radians: provisionalYaw)
        let currentCorrected = worldCorrection * rawTransform
        let desiredPos = alignPosition
            ? prevPos
            : SIMD3<Float>(currentCorrected.columns.3.x,
                           currentCorrected.columns.3.y,
                           currentCorrected.columns.3.z)
        worldCorrection = Self.makeTransform(
            rotation: rotation,
            translation: desiredPos - rotation * rawPos)
        jumpCorrectionCount += 1
        demoSmoothCamera = nil
        demoSmoothTime = 0
        smoothedLinear = 0; smoothedAngular = 0; motionEstimateValid = false

        // 参考体素：断点前点云在断点周围的部分（冻结期不收新点，
        // 参考不会被暂定航向的新数据污染）
        var reference: Set<SIMD3<Int32>> = []
        if densePoints.count >= 2000 {
            for point in densePoints.values {
                let dx = point.position.x - desiredPos.x
                let dz = point.position.z - desiredPos.z
                guard dx * dx + dz * dz <= 49,
                      abs(point.position.y - desiredPos.y) <= 4 else { continue }
                reference.insert(voxelKey(point.position, voxel: Self.headingVoxel))
            }
        }
        let prefix = interruptedSeconds.map { "断点：刚才中断了约 \(Int($0)) 秒，" } ?? "断点："
        if reference.count >= 500 {
            let restarts = (headingRegistration?.restarts ?? -1) + 1
            if restarts > 2 {
                // 连续跳变反复重启配准会把用户冻住：放弃校准、明示
                headingRegistration = nil
                headingUncertainCount += 1
                breakpointUntil = now + 20
                breakpointText = prefix + "位置已对齐但方向没校准上，这段方向可能偏，回到断点处慢扫一遍补拼接"
                return
            }
            headingRegistrationSeq += 1
            headingRegistration = HeadingRegistration(
                id: headingRegistrationSeq, pivot: desiredPos,
                startTime: now, deadline: now + 8,
                reference: reference, restarts: restarts)
            breakpointUntil = now + 20
            breakpointText = prefix + "方向校准中：停在断点处对着已扫过的墙面慢扫几秒，先别走远（这几秒先不收点）"
        } else {
            headingRegistration = nil
            breakpointUntil = now + 20
            breakpointText = densePoints.count >= 2000
                ? prefix + "位置已对齐但周围没扫过、方向没法校准，这段方向可能偏，回到断点处慢扫一遍补拼接"
                : prefix + "位置跳变已校正，回到刚才的地方慢扫一遍补拼接"
            if densePoints.count >= 2000 { headingUncertainCount += 1 }
        }
    }

    /// 冻结期收配准样本（不持锁调用）：0.15 秒一帧深度抽样反投影
    /// 到暂定坐标。走太快/转太快的帧深度易糊，不收。
    private func collectHeadingSample(frame: ARFrame,
                                      correctedTransform: simd_float4x4,
                                      linear: Float, angular: Float,
                                      config: GateConfig) {
        let now = frame.timestamp
        lock.lock()
        guard var pending = headingRegistration,
              now - pending.lastSampleTime >= 0.15,
              pending.samples.count < 9000 else { lock.unlock(); return }
        pending.lastSampleTime = now
        headingRegistration = pending
        let pivot = pending.pivot
        let pendingID = pending.id
        lock.unlock()
        guard linear <= config.maxLinear, angular <= config.maxAngular,
              let depthData = frame.sceneDepth,
              let depth = Self.copyDepth(depthData) else { return }
        let dw = depth.width, dh = depth.height
        let imageW = Float(CVPixelBufferGetWidth(frame.capturedImage))
        let imageH = Float(CVPixelBufferGetHeight(frame.capturedImage))
        let intr = frame.camera.intrinsics
        let fx = intr.columns.0.x * Float(dw) / imageW
        let fy = intr.columns.1.y * Float(dh) / imageH
        let cx = intr.columns.2.x * Float(dw) / imageW
        let cy = intr.columns.2.y * Float(dh) / imageH
        guard fx > 0, fy > 0 else { return }
        let stepX = max(2, dw / 64), stepY = max(2, dh / 48)
        var fresh: [SIMD3<Float>] = []
        var v = stepY / 2
        while v < dh {
            var u = stepX / 2
            while u < dw {
                defer { u += stepX }
                let index = v * dw + u
                if let confidences = depth.confidences, confidences[index] < 1 { continue }
                let d = depth.values[index]
                guard d.isFinite, d >= 0.3, d <= config.maxDepth else { continue }
                let cam = SIMD3<Float>((Float(u) + 0.5 - cx) / fx * d,
                                       -(Float(v) + 0.5 - cy) / fy * d, -d)
                let w4 = correctedTransform * SIMD4<Float>(cam, 1.0)
                let world = SIMD3<Float>(w4.x, w4.y, w4.z)
                let dx = world.x - pivot.x, dz = world.z - pivot.z
                let r2 = dx * dx + dz * dz
                guard r2 >= 0.64, r2 <= 49,
                      abs(world.y - pivot.y) <= 4 else { continue }
                fresh.append(world)
            }
            v += stepY
        }
        guard !fresh.isEmpty else { return }
        lock.lock()
        if var current = headingRegistration, current.id == pendingID {
            current.samples.append(contentsOf: fresh.prefix(9000 - current.samples.count))
            headingRegistration = current
        }
        lock.unlock()
    }

    /// 配准打分（纯函数，后台跑）：样本绕断点 Y 轴转 deg 度后
    /// 落入参考体素或面邻居的比例。
    private static func headingScore(samples: [SIMD3<Float>],
                                     reference: Set<SIMD3<Int32>>,
                                     pivot: SIMD3<Float>, degrees: Float) -> Float {
        let radians = degrees * Float.pi / 180
        let c = cos(radians), s = sin(radians)
        var hit = 0
        for p in samples {
            let dx = p.x - pivot.x, dz = p.z - pivot.z
            let q = SIMD3<Float>(pivot.x + dx * c + dz * s, p.y,
                                 pivot.z - dx * s + dz * c)
            let k = SIMD3<Int32>(Int32((q.x / headingVoxel).rounded(.down)),
                                 Int32((q.y / headingVoxel).rounded(.down)),
                                 Int32((q.z / headingVoxel).rounded(.down)))
            if reference.contains(k)
                || reference.contains(k &+ SIMD3<Int32>(1, 0, 0))
                || reference.contains(k &+ SIMD3<Int32>(-1, 0, 0))
                || reference.contains(k &+ SIMD3<Int32>(0, 1, 0))
                || reference.contains(k &+ SIMD3<Int32>(0, -1, 0))
                || reference.contains(k &+ SIMD3<Int32>(0, 0, 1))
                || reference.contains(k &+ SIMD3<Int32>(0, 0, -1)) {
                hit += 1
            }
        }
        return samples.isEmpty ? 0 : Float(hit) / Float(samples.count)
    }

    /// 估航向偏移（纯函数，后台跑）：返回 (通过, Δδ度, 最佳分)。
    private static func estimateHeadingOffset(samples: [SIMD3<Float>],
                                              reference: Set<SIMD3<Int32>>,
                                              pivot: SIMD3<Float>)
        -> (passed: Bool, degrees: Float, score: Float) {
        guard samples.count >= 800, reference.count >= 500 else {
            return (false, 0, 0)
        }
        // 样本封顶 3000 个参与打分（等距抽稀），后台耗时有界
        let sampleStep = max(1, samples.count / 3000)
        let scored = sampleStep == 1 ? samples
            : stride(from: 0, to: samples.count, by: sampleStep).map { samples[$0] }
        var coarse: [(degrees: Float, score: Float)] = []
        var deg: Float = -180
        while deg < 180 {
            coarse.append((deg, headingScore(samples: scored, reference: reference,
                                             pivot: pivot, degrees: deg)))
            deg += 5
        }
        guard var best = coarse.max(by: { $0.score < $1.score }) else {
            return (false, 0, 0)
        }
        for offset in -5...5 {
            let candidate = best.degrees + Float(offset)
            let score = headingScore(samples: scored, reference: reference,
                                     pivot: pivot, degrees: candidate)
            if score > best.score { best = (candidate, score) }
        }
        let second = coarse.filter {
            abs(($0.degrees - best.degrees + 180).truncatingRemainder(dividingBy: 360) - 180) > 15
        }.map { $0.score }.max() ?? 0
        let score0 = headingScore(samples: scored, reference: reference,
                                  pivot: pivot, degrees: 0)
        let passed = best.score >= headingMinScore
            && best.score - second >= headingMinMargin
            && (abs(best.degrees) <= 6 || best.score >= score0 + 0.10)
        return (passed, best.degrees, best.score)
    }

    /// 配准到期/样本够了就评估（ingestDepth 每帧调，不持锁）：
    /// 满 3 秒且样本 >=2500 可提前评估，通过即解冻；到 8 秒截止
    /// 或用户走远（离断点 >3.5m 且已满 2 秒）强制裁决，不过明示。
    private func evaluateHeadingRegistrationIfDue(now: TimeInterval,
                                                  cameraPosition: SIMD3<Float>,
                                                  trackingNormal: Bool) {
        lock.lock()
        guard var pending = headingRegistration, !pending.evaluating else {
            lock.unlock(); return
        }
        let elapsed = now - pending.startTime
        let walkedAway = trackingNormal
            && simd_distance(cameraPosition, pending.pivot) > 3.5 && elapsed >= 2
        let due = now >= pending.deadline || walkedAway
            || (elapsed >= 3 && pending.samples.count >= 2500
                && now - pending.lastEvalTime >= 1)
        guard due else { lock.unlock(); return }
        pending.evaluating = true
        pending.lastEvalTime = now
        headingRegistration = pending
        let snapshot = pending
        let generation = dataGeneration
        let isFinal = now >= pending.deadline || walkedAway
        lock.unlock()
        denseQueue.async { [weak self] in
            guard let self else { return }
            let result = Self.estimateHeadingOffset(
                samples: snapshot.samples, reference: snapshot.reference,
                pivot: snapshot.pivot)
            self.lock.lock()
            guard generation == self.dataGeneration,
                  var current = self.headingRegistration,
                  current.id == snapshot.id else { self.lock.unlock(); return }
            if result.passed {
                if abs(result.degrees) > 2 {
                    // Δδ 绕断点并入校正：W' = T(pivot)·Ry(Δδ)·T(-pivot)·W
                    let rotation = Self.yawRotation(
                        radians: result.degrees * Float.pi / 180)
                    let pivot = snapshot.pivot
                    let aroundPivot = Self.makeTransform(
                        rotation: rotation,
                        translation: pivot - rotation * pivot)
                    self.worldCorrection = aroundPivot * self.worldCorrection
                }
                self.headingRegistration = nil
                self.headingRegisteredCount += 1
                self.breakpointUntil = now + 20
                self.breakpointText = abs(result.degrees) > 2
                    ? "方向已校准（偏移 \(Int(abs(result.degrees).rounded()))°），回到断点处慢扫一遍补拼接"
                    : "方向校准通过（没偏），继续慢扫补拼接"
                self.demoSmoothCamera = nil
                self.demoSmoothTime = 0
                self.smoothedLinear = 0; self.smoothedAngular = 0
                self.motionEstimateValid = false
                self.previousGatePose = nil
                self.lastAcceptedPose = nil
            } else if isFinal {
                self.headingRegistration = nil
                self.headingUncertainCount += 1
                self.breakpointUntil = now + 20
                self.breakpointText = "方向没校准上：这段方向可能偏，回到断点处对着已扫过的墙面慢扫一遍补拼接"
                self.lastAcceptedPose = nil
            } else {
                current.evaluating = false
                self.headingRegistration = current
            }
            self.lock.unlock()
        }
    }

    private func gateDiagnosticsLocked() -> String {
        "关键帧：已收 \(gateAccepted) · 跟踪拒 \(gateRejectedTracking) · 太快拒 \(gateRejectedFast) · 模糊拒 \(gateRejectedBlur) · 忙丢 \(gateDroppedBusy) · 最近 \(gateLastReason)"
    }

    /// 诊断发布节流：最多约 2 次/秒；被节流掉的最后一次用尾随更新补上，
    /// 停扫后屏幕上也是最终计数。调用时不能持有 lock。
    private func publishGateDiagnostics() {
        let now = ProcessInfo.processInfo.systemUptime
        lock.lock()
        if now - gateDiagnosticsLastPublish < 0.5 {
            if gateDiagnosticsPublishScheduled { lock.unlock(); return }
            gateDiagnosticsPublishScheduled = true
            lock.unlock()
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                guard let self else { return }
                self.lock.lock()
                self.gateDiagnosticsPublishScheduled = false
                self.gateDiagnosticsLastPublish = 0
                self.lock.unlock()
                self.publishGateDiagnostics()
            }
            return
        }
        gateDiagnosticsLastPublish = now
        let text = gateDiagnosticsLocked()
        lock.unlock()
        DispatchQueue.main.async { self.gateDiagnostics = text }
    }

    /// 反馈发布：内容变了且距上次发布 >=0.5 秒才发（下一帧还会再评，
    /// 真变化最多晚半秒；来回抖的候选发不出去，屏幕不闪）。种类和文字
    /// 同一次发布、永远对得上（每种只有一句文字，按文字判变没变就够）。
    /// 不能持锁调用。
    private func publishScanFeedback(kind: ScanFeedbackKind, text candidate: String,
                                     now: TimeInterval) {
        lock.lock()
        guard candidate != scanFeedbackStorage, now - scanFeedbackLastPublish >= 0.5 else {
            lock.unlock(); return
        }
        scanFeedbackStorage = candidate
        scanFeedbackLastPublish = now
        lock.unlock()
        DispatchQueue.main.async {
            self.scanFeedbackKind = kind
            self.scanFeedback = candidate
        }
    }

    /// 一句扫描反馈 + 种类。优先级：跟踪 > 断点 > 倾斜 > 太快 > 太近 > 太远 > 深度少 > 正常。
    /// 深度少只说「可能有漏扫」——抽样统计分不清玻璃/黑物/真漏扫，不下定论。
    private static func feedback(trackingNormal: Bool, linear: Float, angular: Float,
                                 config: GateConfig,
                                 stats: DepthStats?,
                                 breakpoint: String? = nil,
                                 tilt: Bool = false) -> (kind: ScanFeedbackKind, text: String) {
        if !trackingNormal { return (.tracking, "跟踪不稳，请停下对准已扫过的地方") }
        if let breakpoint { return (.breakpoint, breakpoint) }
        if tilt { return (.tilt, "高度在漂移：地图可能倾斜，回到起点绕一圈闭环，或停下对准已扫过的地方") }
        if linear > config.feedbackLinear || angular > config.feedbackAngular {
            return (.tooFast, "走太快了，请慢一点、转身慢一点")
        }
        if let stats {
            if let median = stats.median, median < 0.35 || stats.nearRatio > 0.5 {
                return (.tooNear, "离得太近，往后退一点")
            }
            if let median = stats.median, median > config.maxDepth * 0.9 || stats.farRatio > 0.5 {
                return (.tooFar, "离得太远，走近一点再扫")
            }
            if stats.usableRatio < 0.25 {
                return (.sparse, "当前深度较少，可能有漏扫，换个角度补扫")
            }
        }
        return (.normal, "扫描正常，慢慢移动")
    }

    /// 深度图抽样（约 32x24 样点 + 中心 5x5）：格式对不上返回 nil（反馈沿用
    /// 上一次统计，中心深度清 nil）。有效 = 有限、0.05-10m、置信度 >=1
    /// （整帧统计无置信度图时不查置信度；中心距离没置信度图就不报数）。
    private static func sampleDepthStats(frame: ARFrame, maxDepth: Float) -> DepthStats? {
        guard let depthData = frame.sceneDepth else { return nil }
        let depthMap = depthData.depthMap
        guard !CVPixelBufferIsPlanar(depthMap),
              CVPixelBufferGetPixelFormatType(depthMap) == kCVPixelFormatType_DepthFloat32
        else { return nil }
        let dw = CVPixelBufferGetWidth(depthMap)
        let dh = CVPixelBufferGetHeight(depthMap)
        guard dw > 0, dh > 0, CVPixelBufferGetBytesPerRow(depthMap) >= dw * 4 else { return nil }
        var confidenceMap: CVPixelBuffer?
        if let cm = depthData.confidenceMap, !CVPixelBufferIsPlanar(cm),
           CVPixelBufferGetPixelFormatType(cm) == kCVPixelFormatType_OneComponent8,
           CVPixelBufferGetWidth(cm) == dw, CVPixelBufferGetHeight(cm) == dh,
           CVPixelBufferGetBytesPerRow(cm) >= dw {
            confidenceMap = cm
        }
        guard CVPixelBufferLockBaseAddress(depthMap, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }
        guard let depthBase = CVPixelBufferGetBaseAddress(depthMap) else { return nil }
        let depthRowBytes = CVPixelBufferGetBytesPerRow(depthMap)
        var confidenceBase: UnsafeMutableRawPointer?
        var confidenceRowBytes = 0
        if let cm = confidenceMap {
            if CVPixelBufferLockBaseAddress(cm, .readOnly) == kCVReturnSuccess {
                confidenceBase = CVPixelBufferGetBaseAddress(cm)
                confidenceRowBytes = CVPixelBufferGetBytesPerRow(cm)
            } else {
                confidenceMap = nil
            }
        }
        defer { if let cm = confidenceMap { CVPixelBufferUnlockBaseAddress(cm, .readOnly) } }
        let stepX = max(1, dw / 32)
        let stepY = max(1, dh / 24)
        var sampled = 0
        var usable = 0
        var values: [Float] = []
        var v = stepY / 2
        while v < dh {
            var u = stepX / 2
            while u < dw {
                sampled += 1
                let confident = confidenceBase.map {
                    $0.advanced(by: v * confidenceRowBytes + u)
                        .assumingMemoryBound(to: UInt8.self).pointee >= 1
                } ?? true
                let d = depthBase.advanced(by: v * depthRowBytes + u * 4)
                    .assumingMemoryBound(to: Float.self).pointee
                if confident, d.isFinite, d > 0.05, d < 10 {
                    values.append(d)
                    if d >= 0.2, d <= maxDepth { usable += 1 }
                }
                u += stepX
            }
            v += stepY
        }
        guard sampled > 0 else { return nil }
        values.sort()
        let median = values.isEmpty ? nil : values[values.count / 2]
        let near = values.filter { $0 < 0.35 }.count
        let far = values.filter { $0 > maxDepth }.count
        // 准星距离：同一次锁深度图、同一把像素锁里算中心 5x5，绝不用整帧
        // 中位数（会被背景拉偏）。深度图是传感器方向，但中心和 5x5 方块
        // 旋转不变，竖屏画面中心还是深度图中心，不用转方向。中心像素本身
        // 必须可信（有置信度图、置信度 >=1、有限、0.05-10m；不按本模式
        // 量程截，超量程也要报出数让准星变红），不可信直接 nil——玻璃/黑物
        // 中心低置信时不许拿旁边墙的深度冒充。中心可信才收 5x5 里可信且
        // 同面的像素（与中心差 <= max(0.10m, 中心 6%)，边缘上的背景像素
        // 进不来）取中位数压单像素噪声。
        var centerDistance: Float?
        if let confidenceBase {
            func depthAt(_ u: Int, _ v: Int) -> Float {
                depthBase.advanced(by: v * depthRowBytes + u * 4)
                    .assumingMemoryBound(to: Float.self).pointee
            }
            func confidentAt(_ u: Int, _ v: Int) -> Bool {
                confidenceBase.advanced(by: v * confidenceRowBytes + u)
                    .assumingMemoryBound(to: UInt8.self).pointee >= 1
            }
            let cu = dw / 2
            let cv = dh / 2
            let center = depthAt(cu, cv)
            if confidentAt(cu, cv), center.isFinite, center > 0.05, center < 10 {
                let tolerance = max(0.10, center * 0.06)
                var sameSurface: [Float] = []
                for v in max(0, cv - 2)...min(dh - 1, cv + 2) {
                    for u in max(0, cu - 2)...min(dw - 1, cu + 2) {
                        let d = depthAt(u, v)
                        if confidentAt(u, v), d.isFinite, d > 0.05, d < 10,
                           abs(d - center) <= tolerance {
                            sameSurface.append(d)
                        }
                    }
                }
                // 中心自己必在里面，不会是空的
                sameSurface.sort()
                centerDistance = sameSurface[sameSurface.count / 2]
            }
        }
        return DepthStats(
            usableRatio: Float(usable) / Float(sampled),
            median: median,
            nearRatio: values.isEmpty ? 0 : Float(near) / Float(values.count),
            farRatio: values.isEmpty ? 0 : Float(far) / Float(values.count),
            centerDistance: centerDistance)
    }

    /// 模糊便宜指标：capturedImage 亮度平面 32x24 网格的平均梯度
    /// （左右/上下各隔 4 像素的亮度差之和，0-510）。只在候选帧且运动偏快时算；
    /// 格式不是双平面/读不到返回 nil，调用方按不模糊处理（不误拒）。
    private static func lumaGradient(frame: ARFrame) -> Float? {
        let buffer = frame.capturedImage
        guard CVPixelBufferIsPlanar(buffer), CVPixelBufferGetPlaneCount(buffer) >= 1 else { return nil }
        let w = CVPixelBufferGetWidthOfPlane(buffer, 0)
        let h = CVPixelBufferGetHeightOfPlane(buffer, 0)
        guard w > 16, h > 16 else { return nil }
        guard CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddressOfPlane(buffer, 0) else { return nil }
        let rowBytes = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        guard rowBytes >= w else { return nil }
        func luma(_ x: Int, _ y: Int) -> Int {
            Int(base.advanced(by: y * rowBytes + x).assumingMemoryBound(to: UInt8.self).pointee)
        }
        var total = 0
        var count = 0
        for i in 0..<32 {
            let x = min(w - 5, max(4, (i * 2 + 1) * w / 64))
            for j in 0..<24 {
                let y = min(h - 5, max(4, (j * 2 + 1) * h / 48))
                total += abs(luma(x + 4, y) - luma(x - 4, y)) + abs(luma(x, y + 4) - luma(x, y - 4))
                count += 1
            }
        }
        return count > 0 ? Float(total) / Float(count) : nil
    }

    private func voxelKey(_ p: SIMD3<Float>, voxel: Float) -> SIMD3<Int32> {
        SIMD3<Int32>(Int32((p.x / voxel).rounded(.down)),
                     Int32((p.y / voxel).rounded(.down)),
                     Int32((p.z / voxel).rounded(.down)))
    }

    /// 扫描中每帧调（ScannerView 不再做 0.15 秒单纯节流）：先更新运动估计和
    /// 扫描反馈（跟踪受限时反馈也要能变，所以不能一进门就 guard 掉），
    /// 再走关键帧门控；只有候选帧才可能算深度统计/模糊梯度，重活在 denseQueue。
    func ingestDepth(frame: ARFrame, viewportSize: CGSize = .zero) {
        let now = frame.timestamp
        let rawTransform = frame.camera.transform
        let trackingNormal = frame.camera.trackingState == .normal

        lock.lock()
        // 恢复只读态：新会话的点绝不能混进旧坐标系，整帧不收
        // （界面本就禁用开始扫描/照片比对，这里是存储层硬挡）
        if recoveredReadOnlyStorage { lock.unlock(); return }
        // 重定位原点跳变检测（见 worldCorrection 注释）：只跟上一个
        // 跟踪正常的原始位姿比。校正只对齐位置+重力、航向暂定原始
        // 航向，随后冻结收点配准航向（applyJumpCorrectionLocked）。
        if trackingNormal {
            if let prevRaw = lastRawNormalTransform {
                let dt = now - lastRawNormalTime
                let prevPos = SIMD3<Float>(prevRaw.columns.3.x, prevRaw.columns.3.y, prevRaw.columns.3.z)
                let rawPos = SIMD3<Float>(rawTransform.columns.3.x, rawTransform.columns.3.y, rawTransform.columns.3.z)
                let disp = simd_distance(prevPos, rawPos)
                let angle = Self.angleDegrees(
                    Self.gatePose(transform: prevRaw, timestamp: 0).rotation,
                    Self.gatePose(transform: rawTransform, timestamp: 0).rotation)
                let instantJump = dt <= 0.25
                    && (disp > 0.25 + 4 * Float(dt) || angle > 25 + 200 * Float(dt))
                // 长间隙（跟踪受限/暂停后恢复）：2026-12-18 重扫实测
                // 8.0s 走 4.97m、10.83s 走 7.47m 是真走动，位移阈值
                // 必须留出真走动余量，不能把真路线折回去。故 dt<=12
                // 时位移阈值抬到 2.5+0.8dt（8s 要 >8.9m 才校正）。
                let dispJump = (dt > 0.25 && dt <= 4 && disp > 1.2 + 0.8 * Float(dt))
                    || (dt > 4 && dt <= 12 && disp > 2.5 + 0.8 * Float(dt))
                    || (dt <= 30 && disp > 10)
                // 转角跳变（2026-12-24）：判定窗口放宽到 dt<=12 秒
                // （旧 dt<=4 漏掉 4.5 秒漂移 60°），并用位置移动区分
                // 真转身与漂移——走动中转身位置明显移动（>0.3+0.25dt，
                // 约 0.25m/s 以上）不触发；位置钉住却转角 >50° 的，
                // 可能是原地真转身也可能是航向漂移，触发配准由
                // 重叠区裁决，不在这里盲抹也不盲信。
                let angleJump = dt > 0.25 && dt <= 12 && angle > 50
                    && disp <= 0.3 + 0.25 * Float(dt)
                // 中断提示不设上限：旧逻辑 dt>30 秒静默无提示，长中断
                // 恰恰最该提示补扫（2026-12-22 回放核查发现）
                let interrupted = dt > 4
                if interrupted, headingRegistration == nil {
                    breakpointUntil = now + 20
                    breakpointText = "断点：刚才中断了约 \(Int(dt)) 秒，这段可能没扫上，回到断点处慢扫一遍补拼接"
                }
                if instantJump || dispJump || angleJump {
                    applyJumpCorrectionLocked(
                        prevRaw: prevRaw, rawTransform: rawTransform,
                        alignPosition: instantJump || dispJump,
                        interruptedSeconds: interrupted ? dt : nil,
                        now: now)
                }
            }
            lastRawNormalTransform = rawTransform
            lastRawNormalTime = now
        }
        let correctedTransform = worldCorrection * rawTransform
        let pose = Self.gatePose(transform: correctedTransform, timestamp: now)
        // 线/角速度：相邻帧位姿差，指数平滑（权重 0.35）防单帧抖动。
        // 跟踪不正常时位姿不可信，清掉估计，免得恢复那一下的位姿跳变被判太快。
        if trackingNormal, let prev = previousGatePose {
            let dt = now - prev.timestamp
            if dt >= 0.005, dt <= 0.5 {
                let linear = simd_distance(pose.position, prev.position) / Float(dt)
                let angular = Self.angleDegrees(prev.rotation, pose.rotation) / Float(dt)
                if motionEstimateValid {
                    smoothedLinear += 0.35 * (linear - smoothedLinear)
                    smoothedAngular += 0.35 * (angular - smoothedAngular)
                } else {
                    smoothedLinear = linear
                    smoothedAngular = angular
                    motionEstimateValid = true
                }
            } else {
                smoothedLinear = 0; smoothedAngular = 0; motionEstimateValid = false
            }
        } else if !trackingNormal {
            smoothedLinear = 0; smoothedAngular = 0; motionEstimateValid = false
        }
        previousGatePose = trackingNormal ? pose : nil
        let mode = denseMode ?? scanModeStorage
        let config = Self.gateConfig(for: mode)
        let linear = smoothedLinear
        let angular = smoothedAngular
        // 太快状态机每帧走（运动估计刚更新完、还在锁里），不看反馈节流、
        // 也不看门控拒不拒帧：快走时帧被拒，震动照样要能发
        let hapticDue = tooFastHapticDueLocked(trackingNormal: trackingNormal, linear: linear,
                                               angular: angular, config: config, now: now)
        let feedbackGeneration = dataGeneration
        // 没深度图的帧也到点抽样（抽样返回 nil）：中心深度跟着清 nil，
        // 不让准星拿深度消失前的旧数一直显示
        let statsDue = now - lastDepthStatsTime >= 0.25
        if statsDue { lastDepthStatsTime = now }
        var stats = latestDepthStats
        lock.unlock()

        if hapticDue {
            DispatchQueue.main.async {
                // 排队期间 HUD 关了/清空了就不震（令牌只在真该震时 +1）
                guard self.isHUDEnabled(), self.currentGeneration == feedbackGeneration else { return }
                self.tooFastHapticToken += 1
            }
        }
        if statsDue {
            let fresh = Self.sampleDepthStats(frame: frame, maxDepth: config.maxDepth)
            if let fresh {
                stats = fresh
                lock.lock()
                if feedbackGeneration == dataGeneration { latestDepthStats = fresh }
                lock.unlock()
            }
            // 中心深度只认这次抽样：抽样失败/中心不可信都发 nil，不留旧数
            // （反馈统计沿用上一次是另一回事，准星不能拿旧距离装当前）
            let center = fresh?.centerDistance
            DispatchQueue.main.async {
                guard self.currentGeneration == feedbackGeneration else { return }
                self.centerDistance = center
            }
        }
        // 倾斜监测（2026-12-21 办公室末段 11.6 度下沉教训）：2 秒采样轨迹，
        // 同地（XZ 2.5 米内、隔 30 秒以上）高度差 >0.8 米，或下坠判据，
        // 判漂移报警。房间模式才判（物件模式高度无义）。
        // 楼梯豁免（2026-12-22，7 层档回放旧逻辑 5 次全是爬楼误报）：
        // 近 45 秒呈楼梯形态——持续单调爬升/下降（净高变化 >=0.8 米、
        // 单调比 >=0.55、逆向回撤 <=0.45 米）、水平范围有界（包围盒对角
        // <=10 米，楼梯间折返）、速率 0.025-0.35 米/秒——时，同地高度差
        // 不报（高度差近层高整数倍时速率可放宽）。下坠判据阈值保留，
        // 只加区分门：峰值样本年龄 15-60 秒、峰值点与当前水平距 >6 米、
        // 近 10 秒仍在掉高、且非楼梯形态下降才报——正常下楼不报，
        // 水平走廊下坠（办公室档回放 156.8s）照报。回放脚本
        // hidden_files/tilt-stair-2026-12-22/replay.py。
        var breakpointNow: String?
        var tiltNow = false
        lock.lock()
        // 跟踪不稳时反馈胶囊被「跟踪不稳」占住（优先级 tracking >
        // breakpoint），断点提示的 20 秒只算跟踪正常的时间：不稳期间
        // 顺延到期，免得提示还没露面就过期被吞（2026-12-22 核查）
        if !trackingNormal, now < breakpointUntil { breakpointUntil = now + 20 }
        // 航向配准冻结期「方向校准中」提示必须一直露面，顺延到期
        if headingRegistration != nil { breakpointUntil = max(breakpointUntil, now + 5) }
        if !trackingNormal, now < tiltWarnUntil { tiltWarnUntil = now + 30 }
        if now < breakpointUntil { breakpointNow = breakpointText }
        if trackingNormal, mode == .room {
            if tiltTrail.last.map({ now - $0.t >= 2 }) ?? true {
                tiltTrail.append((t: now, p: pose.position))
                if tiltTrail.count > 600 { tiltTrail.removeFirst(tiltTrail.count - 600) }
            }
            if now >= tiltWarnUntil {
                // 近 45 秒楼梯形态：(形态+速率成立, 仅形态成立)
                func recentStair(sign: Float) -> (ok: Bool, shape: Bool) {
                    let win = tiltTrail.filter { now - $0.t <= 45 }
                    guard win.count >= 10, let first = win.first,
                          now - first.t >= 20 else { return (false, false) }
                    let net = pose.position.y - first.p.y
                    guard sign * net >= 0.8 else { return (false, false) }
                    var totalVariation: Float = 0
                    var extremum = first.p.y
                    var reversal: Float = 0
                    var minX = first.p.x, maxX = first.p.x
                    var minZ = first.p.z, maxZ = first.p.z
                    var prevY = first.p.y
                    for s in win.dropFirst() {
                        totalVariation += abs(s.p.y - prevY); prevY = s.p.y
                        if sign > 0 {
                            extremum = max(extremum, s.p.y)
                            reversal = max(reversal, extremum - s.p.y)
                        } else {
                            extremum = min(extremum, s.p.y)
                            reversal = max(reversal, s.p.y - extremum)
                        }
                        minX = min(minX, s.p.x); maxX = max(maxX, s.p.x)
                        minZ = min(minZ, s.p.z); maxZ = max(maxZ, s.p.z)
                    }
                    totalVariation += abs(pose.position.y - prevY)
                    if sign > 0 {
                        reversal = max(reversal, extremum - pose.position.y)
                    } else {
                        reversal = max(reversal, pose.position.y - extremum)
                    }
                    minX = min(minX, pose.position.x); maxX = max(maxX, pose.position.x)
                    minZ = min(minZ, pose.position.z); maxZ = max(maxZ, pose.position.z)
                    let mono = totalVariation > 0 ? abs(net) / totalVariation : 0
                    let diag = hypot(maxX - minX, maxZ - minZ)
                    let shape = mono >= 0.55 && reversal <= 0.45 && diag <= 10
                    let rate = abs(net) / Float(now - first.t)
                    return (shape && rate >= 0.025 && rate <= 0.35, shape)
                }
                func nearFloorMultiple(_ dy: Float) -> Bool {
                    for h: Float in [2.4, 2.8, 3.0, 3.2] {
                        for k in 1...6 where abs(abs(dy) - Float(k) * h) <= 0.7 {
                            return true
                        }
                    }
                    return false
                }
                let stairUp = recentStair(sign: 1)
                let stairDown = recentStair(sign: -1)
                for s in tiltTrail where now - s.t >= 30 {
                    let dxz = simd_distance(SIMD2<Float>(pose.position.x, pose.position.z),
                                            SIMD2<Float>(s.p.x, s.p.z))
                    if dxz <= 2.5, abs(pose.position.y - s.p.y) > 0.8 {
                        let stair = pose.position.y > s.p.y ? stairUp : stairDown
                        if stair.ok || (stair.shape
                                        && nearFloorMultiple(pose.position.y - s.p.y)) {
                            continue
                        }
                        tiltWarnUntil = now + 30; break
                    }
                }
                // 相对最高水平下坠 >0.6 米（阈值保留；区分门见上：
                // 办公室档回放新旧同在 156.8s 首报、漂移前零误报）
                if now >= tiltWarnUntil, tiltTrail.count >= 8, !stairDown.ok {
                    let recent = tiltTrail.suffix(3).map { $0.p.y }.sorted()[1]
                    let ago10 = tiltTrail.last(where: { now - $0.t >= 10 })
                    let ongoingDrop = ago10.map { pose.position.y < $0.p.y - 0.1 } ?? false
                    if ongoingDrop,
                       let peak = tiltTrail.filter({ now - $0.t >= 15 && now - $0.t <= 60 })
                           .max(by: { $0.p.y < $1.p.y }),
                       peak.p.y - recent > 0.6,
                       simd_distance(SIMD2<Float>(pose.position.x, pose.position.z),
                                     SIMD2<Float>(peak.p.x, peak.p.z)) > 6 {
                        tiltWarnUntil = now + 30
                    }
                }
                if now >= tiltWarnUntil, !stairDown.ok,
                   let old = tiltTrail.last(where: { now - $0.t >= 20 }) {
                    let dxz = simd_distance(SIMD2<Float>(pose.position.x, pose.position.z),
                                            SIMD2<Float>(old.p.x, old.p.z))
                    if dxz > 6, old.p.y - pose.position.y > 1.2 {
                        tiltWarnUntil = now + 30
                    }
                }
            }
            tiltNow = now < tiltWarnUntil
        }
        lock.unlock()
        let result = Self.feedback(trackingNormal: trackingNormal, linear: linear,
                                   angular: angular, config: config, stats: stats,
                                   breakpoint: breakpointNow, tilt: tiltNow)
        publishScanFeedback(kind: result.kind, text: result.text, now: now)
        noteScanGuidance(frame: frame, correctedTransform: correctedTransform,
                         trackingNormal: trackingNormal, linear: linear,
                         angular: angular, config: config, viewportSize: viewportSize)
        // 航向配准冻结期：只收配准样本、不收稠密点/融合/数据集
        // （暂定航向的点一旦合并，Δδ 落定后就拧在云里改不回来）；
        // 网格块在 upsert 处同样挡住。评估到期在后台裁决后解冻。
        if isHeadingRegistrationPending {
            if trackingNormal {
                collectHeadingSample(frame: frame,
                                     correctedTransform: correctedTransform,
                                     linear: linear, angular: angular,
                                     config: config)
            }
            evaluateHeadingRegistrationIfDue(now: now,
                                             cameraPosition: pose.position,
                                             trackingNormal: trackingNormal)
            lock.lock()
            gateLastReason = "方向校准中"
            lock.unlock()
            return
        }
        guard frame.sceneDepth != nil else { return }

        // 候选判断：最小间隔 + 位移/转角/时间兜底。没到候选就不计数、不做重判断。
        lock.lock()
        if now < gateRetryAfter { lock.unlock(); return }
        if let last = lastAcceptedPose {
            let elapsed = now - last.timestamp
            if elapsed < config.minimumInterval { lock.unlock(); return }
            let moved = simd_distance(pose.position, last.position) >= config.displacement
                || Self.angleDegrees(last.rotation, pose.rotation) >= config.angleDegrees
                || elapsed >= config.fallback
            if !moved { lock.unlock(); return }
        }
        // 到这里是候选帧；拒绝只设短重试间隔，绝不记成已接受关键帧。
        if !trackingNormal {
            gateRejectedTracking += 1; gateLastReason = "跟踪不稳"; gateRetryAfter = now + 0.25
            lock.unlock(); publishGateDiagnostics(); return
        }
        if denseFull {
            gateLastReason = "点云已满"; gateRetryAfter = now + 0.5
            lock.unlock(); publishGateDiagnostics(); return
        }
        if denseBusy {
            gateDroppedBusy += 1; gateLastReason = "处理忙"; gateRetryAfter = now + 0.08
            lock.unlock(); publishGateDiagnostics(); return
        }
        if linear > config.maxLinear || angular > config.maxAngular {
            gateRejectedFast += 1; gateLastReason = "走太快"; gateRetryAfter = now + 0.10
            lock.unlock(); publishGateDiagnostics(); return
        }
        lock.unlock()

        // 模糊：只在运动偏快且梯度极低（平均梯度 <6，正常场景多在 15 以上）时拒。
        // 素墙/暗处慢扫走不到这里；偏快时被拒也只是等 0.1 秒，慢下来就收。
        if linear > config.blurLinear || angular > config.blurAngular,
           let gradient = Self.lumaGradient(frame: frame), gradient < 6 {
            lock.lock()
            gateRejectedBlur += 1; gateLastReason = "画面模糊"; gateRetryAfter = now + 0.10
            lock.unlock(); publishGateDiagnostics(); return
        }

        lock.lock()
        if denseBusy || denseFull { lock.unlock(); return }  // 算梯度期间状态可能变了，再核一次
        denseBusy = true
        let generation = dataGeneration // H4：入队时捕获，不是执行时
        lock.unlock()
        let epoch = SharedARSession.shared.currentEpoch
        denseQueue.async { [weak self] in
            guard let self else { return }
            self.processDepth(frame: frame, correctedTransform: correctedTransform,
                              generation: generation, sessionEpoch: epoch)
            self.lock.lock(); self.denseBusy = false; self.lock.unlock()
        }
    }

    /// sceneDepth 的紧凑值拷贝（逐行去填充）。深度格式对不上返回 nil；
    /// 置信度缺失/格式不对只让 confidences 为 nil（稠密照收，数据集和
    /// 自由空间检查不用这帧——不伪造置信度）。
    private struct DepthCopy {
        let values: [Float]
        let confidences: [UInt8]?
        let width: Int
        let height: Int
    }

    private static func copyDepth(_ depthData: ARDepthData) -> DepthCopy? {
        let depthMap = depthData.depthMap
        guard !CVPixelBufferIsPlanar(depthMap),
              CVPixelBufferGetPixelFormatType(depthMap) == kCVPixelFormatType_DepthFloat32
        else { return nil }
        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)
        let (count, countOverflow) = width.multipliedReportingOverflow(by: height)
        guard width > 0, height > 0, !countOverflow,
              CVPixelBufferGetBytesPerRow(depthMap) >= width * 4 else { return nil }
        guard CVPixelBufferLockBaseAddress(depthMap, .readOnly) == kCVReturnSuccess else { return nil }
        var values = [Float](repeating: 0, count: count)
        if let base = CVPixelBufferGetBaseAddress(depthMap) {
            let rowBytes = CVPixelBufferGetBytesPerRow(depthMap)
            values.withUnsafeMutableBytes { dst in
                guard let dstBase = dst.baseAddress else { return }
                for row in 0..<height {
                    dstBase.advanced(by: row * width * 4)
                        .copyMemory(from: base.advanced(by: row * rowBytes), byteCount: width * 4)
                }
            }
        } else {
            CVPixelBufferUnlockBaseAddress(depthMap, .readOnly)
            return nil
        }
        CVPixelBufferUnlockBaseAddress(depthMap, .readOnly)

        var confidences: [UInt8]?
        if let cm = depthData.confidenceMap, !CVPixelBufferIsPlanar(cm),
           CVPixelBufferGetPixelFormatType(cm) == kCVPixelFormatType_OneComponent8,
           CVPixelBufferGetWidth(cm) == width, CVPixelBufferGetHeight(cm) == height,
           CVPixelBufferGetBytesPerRow(cm) >= width,
           CVPixelBufferLockBaseAddress(cm, .readOnly) == kCVReturnSuccess {
            if let base = CVPixelBufferGetBaseAddress(cm) {
                let rowBytes = CVPixelBufferGetBytesPerRow(cm)
                var copy = [UInt8](repeating: 0, count: count)
                copy.withUnsafeMutableBytes { dst in
                    guard let dstBase = dst.baseAddress else { return }
                    for row in 0..<height {
                        dstBase.advanced(by: row * width)
                            .copyMemory(from: base.advanced(by: row * rowBytes), byteCount: width)
                    }
                }
                confidences = copy
            }
            CVPixelBufferUnlockBaseAddress(cm, .readOnly)
        }
        return DepthCopy(values: values, confidences: confidences, width: width, height: height)
    }

    /// 自由空间矛盾检查（保守，只计数、永不删点）：把已有的一截点投影到本帧
    /// 深度图，若点明显在实测表面前方，说明这条视线当时是空的、点多半是飞点。
    /// 投影与反投影严格互逆（深度图内参 fx/fy/cx/cy，连续坐标 floor 成像素）。
    /// 保守条件全满足才算一次矛盾：中心像素高置信（2）、实测深度在本模式量程内、
    /// 前方余量 > max(0.12m, 实测深度 6%)、且上下左右邻像素里没有与该点深度
    /// 接近的表面（护住边缘上的真点，免得投影落到背景像素就被冤枉）。
    /// 本帧刚看见的体素不查。一帧最多查约 3 万点，游标轮转（见 processDepth）。
    private static func contradictedKeys(candidates: [(SIMD3<Int32>, SIMD3<Float>)],
                                         freshKeys: Set<SIMD3<Int32>>,
                                         depth: DepthCopy, transform: simd_float4x4,
                                         fx: Float, fy: Float, cx: Float, cy: Float,
                                         maxDepth: Float) -> [SIMD3<Int32>] {
        guard let confidences = depth.confidences else { return [] }
        let dw = depth.width
        let dh = depth.height
        let viewMatrix = simd_inverse(transform)
        var result: [SIMD3<Int32>] = []
        for (key, world) in candidates {
            if freshKeys.contains(key) { continue }
            let cam = viewMatrix * SIMD4<Float>(world, 1.0)
            let pointDepth = -cam.z
            guard pointDepth.isFinite, pointDepth >= 0.15, pointDepth <= maxDepth else { continue }
            guard let u = ColorSampler.pixelIndex(fx * cam.x / pointDepth + cx, count: dw),
                  let v = ColorSampler.pixelIndex(cy - fy * cam.y / pointDepth, count: dh)
            else { continue }
            let index = v * dw + u
            guard confidences[index] >= 2 else { continue }
            let measured = depth.values[index]
            guard measured.isFinite, measured >= 0.2, measured <= maxDepth else { continue }
            let margin = max(0.12, measured * 0.06)
            guard measured - pointDepth > margin else { continue }
            // 邻像素有接近该点深度的表面：多半是边缘真点，不算矛盾
            var nearSurface = false
            for (du, dv) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let nu = u + du
                let nv = v + dv
                guard nu >= 0, nu < dw, nv >= 0, nv < dh else { continue }
                let nIndex = nv * dw + nu
                let d = depth.values[nIndex]
                if confidences[nIndex] >= 1, d.isFinite, abs(d - pointDepth) <= margin {
                    nearSurface = true
                    break
                }
            }
            if !nearSurface { result.append(key) }
        }
        return result
    }

    private func processDepth(frame: ARFrame, correctedTransform: simd_float4x4,
                              generation: Int, sessionEpoch: Int) {
        guard let depthData = frame.sceneDepth else { return }
        lock.lock()
        guard generation == dataGeneration, sessionEpoch == SharedARSession.shared.currentEpoch else { lock.unlock(); return }
        if !denseLocked {
            denseLocked = true
            denseMode = scanModeStorage
            denseVoxel = denseMode == .object ? 0.005 : 0.01
        }
        let voxel = denseVoxel
        let mode = denseMode ?? scanModeStorage
        let isObject = mode == .object
        lock.unlock()
        let step = isObject ? 1 : 2
        let maxDepth: Float = isObject ? 3.0 : 5.0
        // 处理失败（没颜色源/深度格式不对/整帧没点）不记已接受，只短暂退避，
        // 免得每帧都重做一遍重活；退避过后门控照常再试，不会卡死。
        func failWithBackoff() {
            self.lock.lock()
            if generation == self.dataGeneration { self.gateRetryAfter = frame.timestamp + 0.25 }
            self.lock.unlock()
        }
        guard let source = ColorSampler.makeSource(from: frame),
              let depth = Self.copyDepth(depthData) else { failWithBackoff(); return }

        let dw = depth.width
        let dh = depth.height
        let imageW = Float(CVPixelBufferGetWidth(frame.capturedImage))
        let imageH = Float(CVPixelBufferGetHeight(frame.capturedImage))
        let intr = frame.camera.intrinsics
        let fx = intr.columns.0.x * Float(dw) / imageW
        let fy = intr.columns.1.y * Float(dh) / imageH
        let cx = intr.columns.2.x * Float(dw) / imageW
        let cy = intr.columns.2.y * Float(dh) / imageH
        guard fx > 0, fy > 0 else { failWithBackoff(); return }
        // 校正位姿：稠密点/融合/数据集全进校正坐标系（跳变修正）
        let transform = correctedTransform

        // 本帧同体素先聚合平均：一帧对一个体素只算一次支持，
        // 不然近处一个体素落几十个像素，支持数一帧就虚高、飞点也洗白了。
        struct FreshObservation {
            var positionSum = SIMD3<Float>(repeating: 0)
            var red = 0
            var green = 0
            var blue = 0
            var count = 0
        }
        var aggregated: [SIMD3<Int32>: FreshObservation] = [:]
        aggregated.reserveCapacity(dw * dh / (step * step))
        var v = 0
        while v < dh {
            var u = 0
            while u < dw {
                defer { u += step }
                let index = v * dw + u
                // 置信度 0 低 / 1 中 / 2 高：低置信多是边缘飞点和玻璃，不要
                if let confidences = depth.confidences, confidences[index] < 1 { continue }
                let d = depth.values[index]
                guard d.isFinite, d >= 0.2, d <= maxDepth else { continue }
                let cam = SIMD3<Float>((Float(u) + 0.5 - cx) / fx * d,
                                       -(Float(v) + 0.5 - cy) / fy * d,
                                       -d)
                let w4 = transform * SIMD4<Float>(cam, 1.0)
                let world = SIMD3<Float>(w4.x, w4.y, w4.z)
                let color = source.color(u: (Float(u) + 0.5) / Float(dw),
                                         v: (Float(v) + 0.5) / Float(dh))
                let key = voxelKey(world, voxel: voxel)
                var observation = aggregated[key] ?? FreshObservation()
                observation.positionSum += world
                observation.red += Int(color.x)
                observation.green += Int(color.y)
                observation.blue += Int(color.z)
                observation.count += 1
                aggregated[key] = observation
            }
            v += step
        }
        let fresh: [(SIMD3<Int32>, SIMD3<Float>, SIMD3<UInt8>)] = aggregated.map { (key, o) in
            (key,
             o.positionSum / Float(o.count),
             SIMD3<UInt8>(UInt8((o.red + o.count / 2) / o.count),
                          UInt8((o.green + o.count / 2) / o.count),
                          UInt8((o.blue + o.count / 2) / o.count)))
        }
        guard !fresh.isEmpty else { failWithBackoff(); return }

        // 自由空间检查的一截候选：锁内按游标取至多约 3 万个已有键并推进游标
        // （取 min(3万, 总数) 个，同一帧不会重复查同一个点），投影计算在锁外。
        lock.lock()
        guard generation == dataGeneration, sessionEpoch == SharedARSession.shared.currentEpoch,
              denseVoxel == voxel, denseLocked else { lock.unlock(); return }
        var candidates: [(SIMD3<Int32>, SIMD3<Float>)] = []
        if !denseKeys.isEmpty {
            let batch = min(30_000, denseKeys.count)
            candidates.reserveCapacity(batch)
            for offset in 0..<batch {
                let key = denseKeys[(contradictionCursor + offset) % denseKeys.count]
                if let point = densePoints[key] { candidates.append((key, point.position)) }
            }
            contradictionCursor = (contradictionCursor + batch) % denseKeys.count
        }
        lock.unlock()
        let contradicted = Self.contradictedKeys(
            candidates: candidates, freshKeys: Set(fresh.map { $0.0 }),
            depth: depth, transform: transform,
            fx: fx, fy: fy, cx: cx, cy: cy, maxDepth: maxDepth)

        lock.lock()
        guard generation == dataGeneration, sessionEpoch == SharedARSession.shared.currentEpoch else { lock.unlock(); return }
        if focusPoint == nil {
            // 第一帧：记下画面中心对准的点作裁剪圆心（与相机前向夹角最小的点）
            let camPos = SIMD3<Float>(transform.columns.3.x, transform.columns.3.y, transform.columns.3.z)
            let forward = -SIMD3<Float>(transform.columns.2.x, transform.columns.2.y, transform.columns.2.z)
            var best: SIMD3<Float>?
            var bestDot: Float = 0.9
            for (_, world, _) in fresh {
                let d = world - camPos
                let len = simd_length(d)
                guard len > 0.15 else { continue }
                let dot = simd_dot(d / len, forward)
                if dot > bestDot { bestDot = dot; best = world }
            }
            focusPoint = best
        }
        // 处理期间可能已清空/降级换了体素：代数或体素对不上就整帧丢掉
        guard denseVoxel == voxel, denseLocked else { lock.unlock(); return }
        for key in contradicted {
            if var point = densePoints[key], point.contradictionCount < 1000 {
                point.contradictionCount += 1
                densePoints[key] = point
            }
        }
        // 真新增计数：只有表里没有的体素才算（回望旧区域全是已有体素，
        // 支持数/颜色更新再多也不脉冲）。同帧同体素前面已聚合，不会重复数。
        var newPointCount = 0
        for (key, world, color) in fresh {
            if var existing = densePoints[key] {
                let wasSupport = existing.supportCount
                if existing.supportCount < 1000 { existing.supportCount += 1 }
                if wasSupport < ScanGuidanceConfig.mapMinSupport,
                   existing.supportCount >= ScanGuidanceConfig.mapMinSupport {
                    noteCoverageLocked(position: existing.position, isNew: false,
                                       reachedMapSupport: true, mode: mode)
                }
                if existing.samples < 8 {
                    let n = Float(existing.samples)
                    existing.position = (existing.position * n + world) / (n + 1)
                    existing.color = SIMD3<UInt8>(
                        UInt8((Float(existing.color.x) * n + Float(color.x)) / (n + 1)),
                        UInt8((Float(existing.color.y) * n + Float(color.y)) / (n + 1)),
                        UInt8((Float(existing.color.z) * n + Float(color.z)) / (n + 1)))
                    existing.samples += 1
                } else {
                    // 位置定型不再挪；颜色按 1/8 缓慢更新，原地慢扫/换光线还能修正颜色
                    existing.color = SIMD3<UInt8>(
                        UInt8((Float(existing.color.x) * 7 + Float(color.x)) / 8),
                        UInt8((Float(existing.color.y) * 7 + Float(color.y)) / 8),
                        UInt8((Float(existing.color.z) * 7 + Float(color.z)) / 8))
                }
                densePoints[key] = existing
            } else {
                densePoints[key] = DensePoint(position: world, color: color, samples: 1,
                                              birthTime: frame.timestamp,
                                              supportCount: 1, contradictionCount: 0)
                denseKeys.append(key)
                noteCoverageLocked(position: world, isNew: true,
                                   reachedMapSupport: false, mode: mode)
                newPointCount += 1
            }
        }
        if densePoints.count >= Self.denseCap { coarsenDenseLocked() }
        // 真正合并成功才记已接受关键帧（门控的位移/转角/兜底都跟它比）
        lastAcceptedPose = Self.gatePose(transform: correctedTransform, timestamp: frame.timestamp)
        gateAccepted += 1
        gateLastReason = "已收"
        denseRevisionStorage += 1
        // 数据脉冲：合并真成功且真新增 >=20、距上次脉冲 >=0.4 秒、HUD 开
        // 才发。拒帧/忙丢/处理失败根本走不到这里；不够数或 HUD 关时不记
        // 时刻，免得把下一次真脉冲压掉。时刻用合并完成的 systemUptime，
        // 不用帧时间戳（后台处理可能滞后，节奏按用户实际看到的算）。
        let pulseNow = ProcessInfo.processInfo.systemUptime
        let pulseDue = hudEnabledStorage && newPointCount >= 20
            && (lastDataPulseTime.map { pulseNow - $0 >= 0.4 } ?? true)
        if pulseDue { lastDataPulseTime = pulseNow }
        let count = densePoints.count
        let info = denseInfoLocked()
        let shouldRecord = datasetRecordingStorage
        let datasetEpochAtMerge = datasetEpoch
        lock.unlock()
        DispatchQueue.main.async {
            guard self.currentGeneration == generation else { return }
            self.densePointCount = count
            self.denseInfo = info
            // 排队期间 HUD 关了就不闪（令牌只在真该脉冲时 +1）
            if pulseDue, self.isHUDEnabled() { self.dataPulseToken += 1 }
        }
        publishGateDiagnostics()
        // 融合关键帧：只从已过门控且刚实际合并成功的这一帧里再抽稀，
        // 跟踪不稳/模糊/太快帧根本走不到这里；同步编码仍在本后台队列内
        // （忙标志未清，ARFrame 不排队积压），失败只跳过融合、不影响点云。
        collectFusionKeyframe(frame: frame, correctedTransform: correctedTransform,
                              depth: depth, mode: mode,
                              fx: fx, fy: fy, cx: cx, cy: cy,
                              generation: generation, sessionEpoch: sessionEpoch)
        // 数据集只记被接受且实际处理完的这一帧；写盘在串行队列同步完成
        // （仍在本后台队列内，忙标志未清，不积压帧、不拖住一串相机缓冲区）
        if shouldRecord {
            recordDatasetFrame(frame: frame, correctedTransform: correctedTransform,
                               depth: depth, mode: mode,
                               datasetEpoch: datasetEpochAtMerge, generation: generation)
        }
    }

    /// 到上限：体素放大 1.5 倍、已有点按新格子重采样（持锁调用）。
    /// 表面点放大 1.5 倍约剩 4/9，160 万降到约 71 万，还能继续扫；
    /// 步长比翻倍细，大场景终局体素约 3.4cm 而非 8cm（2026-12-18）。
    /// 同格冲突保留支持数高的那个（同支持留矛盾少的），出生时间取最早、
    /// 支持取最大（不相加，免得同几帧的支持被重复算）；键表整表重建、游标归零。
    private func coarsenDenseLocked() {
        guard denseVoxel < 0.05 else { denseFull = true; return }
        denseVoxel *= 1.5
        var rebuilt: [SIMD3<Int32>: DensePoint] = [:]
        rebuilt.reserveCapacity(densePoints.count / 3)
        for point in densePoints.values {
            let key = voxelKey(point.position, voxel: denseVoxel)
            if let existing = rebuilt[key] {
                var winner = (point.supportCount > existing.supportCount
                    || (point.supportCount == existing.supportCount
                        && point.contradictionCount < existing.contradictionCount))
                    ? point : existing
                winner.birthTime = min(point.birthTime, existing.birthTime)
                winner.supportCount = max(point.supportCount, existing.supportCount)
                rebuilt[key] = winner
            } else {
                rebuilt[key] = point
            }
        }
        densePoints = rebuilt
        denseKeys = Array(rebuilt.keys)
        contradictionCursor = 0
        // 降级删了点：引导格表按剩下的点重建，不留已删点的假覆盖（罕见事件）
        rebuildCoverageLocked(mode: denseMode ?? scanModeStorage)
    }

    private func denseInfoLocked() -> String {
        let mm = Int((denseVoxel * 1000).rounded())
        return denseFull ? "稠密点云已满（体素 \(mm)mm，已停止新增）" : "体素 \(mm)mm"
    }

    /// 稠密点云原始快照：不做任何飞点清理。maxPoints 有值时等距抽稀，nil 全量。
    /// 清理后口径走 cleanedDenseSnapshot / liveDenseSnapshot。
    func denseSnapshot(maxPoints: Int? = nil) -> (vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>]) {
        lock.lock()
        let all = Array(densePoints.values)
        lock.unlock()
        let stride: Int
        if let cap = maxPoints, all.count > cap, cap > 0 {
            stride = Int(ceil(Double(all.count) / Double(cap)))
        } else {
            stride = 1
        }
        var vertices: [SIMD3<Float>] = []
        var colors: [SIMD3<UInt8>] = []
        vertices.reserveCapacity(all.count / stride + 1)
        colors.reserveCapacity(all.count / stride + 1)
        var i = 0
        while i < all.count {
            vertices.append(all[i].position)
            colors.append(all[i].color)
            i += stride
        }
        return (vertices, colors)
    }

    var hasDensePoints: Bool { lock.lock(); defer { lock.unlock() }; return !densePoints.isEmpty }

    /// 高嫌疑飞点（只隐藏、永不删原始数据）：自由空间矛盾 >=3 次、且只被
    /// <=2 个关键帧看见、且出生超过 2 秒。1 次观测不一律删——黑茶壶那种
    /// 弱回波点只要没被反复证明「那里是空的」就一直可见；新点 2 秒宽限；
    /// 旧楼层不在当前画面里，根本不会被投影检查到、不会攒矛盾。
    private static func isHiddenFlyer(_ point: DensePoint, now: TimeInterval) -> Bool {
        point.contradictionCount >= 3 && point.supportCount <= 2 && now - point.birthTime > 2
    }

    /// 实时显示快照：隐藏高嫌疑飞点、带出生时间、等距抽稀到 maxPoints。
    /// revision 与点在同一次加锁里取，调用方拿它判「数据变没变」不会错位。
    func liveDenseSnapshot(maxPoints: Int) -> (revision: Int, points: [LiveDensePoint]) {
        lock.lock()
        let revision = denseRevisionStorage
        let all = Array(densePoints.values)
        lock.unlock()
        guard maxPoints > 0 else { return (revision, []) }
        let now = ProcessInfo.processInfo.systemUptime
        let visible = all.filter { !Self.isHiddenFlyer($0, now: now) }
        let stride = visible.count > maxPoints
            ? Int(ceil(Double(visible.count) / Double(maxPoints))) : 1
        var points: [LiveDensePoint] = []
        points.reserveCapacity(visible.count / stride + 1)
        var i = 0
        while i < visible.count {
            points.append(LiveDensePoint(position: visible[i].position,
                                         color: visible[i].color,
                                         birthTime: visible[i].birthTime))
            i += stride
        }
        return (revision, points)
    }

    /// 清理后快照：同 live 的隐藏规则，不带出生时间。maxPoints nil 全量。
    /// 原始全量/抽稀仍走 denseSnapshot()，那个不做任何清理。
    func cleanedDenseSnapshot(maxPoints: Int? = nil) -> (vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>]) {
        lock.lock()
        let all = Array(densePoints.values)
        lock.unlock()
        if let cap = maxPoints, cap <= 0 { return ([], []) }
        let now = ProcessInfo.processInfo.systemUptime
        let visible = all.filter { !Self.isHiddenFlyer($0, now: now) }
        let stride: Int
        if let cap = maxPoints, visible.count > cap {
            stride = Int(ceil(Double(visible.count) / Double(cap)))
        } else {
            stride = 1
        }
        var vertices: [SIMD3<Float>] = []
        var colors: [SIMD3<UInt8>] = []
        vertices.reserveCapacity(visible.count / stride + 1)
        colors.reserveCapacity(visible.count / stride + 1)
        var i = 0
        while i < visible.count {
            vertices.append(visible[i].position)
            colors.append(visible[i].color)
            i += stride
        }
        return (vertices, colors)
    }

    // MARK: - 可信度着色（2026-12-22 借 blender-anything 标注思路）
    //
    // 稠密点全是激光实测进来的，没有凭空生成的点；三档分的是证据强弱：
    // 实测（绿）= 被 >=3 个关键帧看见且从没被自由空间判矛盾；
    // 估算（黄）= 只被 1-2 帧看见、或有少量矛盾，位置靠平均/推断；
    // 猜测（红）= 矛盾 >=3 或矛盾多于支持（高嫌疑飞点/遮挡冲突），
    // 或出生在跟踪失效/长间断时段（漂移区，位姿本身不可信）。
    // 融合面片/高斯是推断生成，不在本快照内，界面另行明示。
    struct ConfidenceSnapshot {
        let vertices: [SIMD3<Float>]
        let colors: [SIMD3<UInt8>]          // 真彩
        let tierColors: [SIMD3<UInt8>]      // 三档色，与 vertices 一一对应
        let measured: Int
        let estimated: Int
        let guessed: Int
    }

    static let tierMeasuredColor = SIMD3<UInt8>(46, 204, 113)
    static let tierEstimatedColor = SIMD3<UInt8>(241, 196, 15)
    static let tierGuessedColor = SIMD3<UInt8>(231, 76, 60)

    /// unreliable: 跟踪失效/长间断时段（与 birthTime 同为 ARFrame 时间域）
    func confidenceSnapshot(maxPoints: Int,
                            unreliable: [(TimeInterval, TimeInterval)]) -> ConfidenceSnapshot {
        lock.lock()
        let all = Array(densePoints.values)
        lock.unlock()
        let stride = maxPoints > 0 && all.count > maxPoints
            ? Int(ceil(Double(all.count) / Double(maxPoints))) : 1
        var vertices: [SIMD3<Float>] = []
        var colors: [SIMD3<UInt8>] = []
        var tiers: [SIMD3<UInt8>] = []
        var measured = 0, estimated = 0, guessed = 0
        vertices.reserveCapacity(all.count / stride + 1)
        colors.reserveCapacity(all.count / stride + 1)
        tiers.reserveCapacity(all.count / stride + 1)
        var i = 0
        while i < all.count {
            let p = all[i]
            let bornUnreliable = unreliable.contains { p.birthTime >= $0.0 && p.birthTime <= $0.1 }
            let tier: SIMD3<UInt8>
            if bornUnreliable || p.contradictionCount >= 3
                || p.contradictionCount > p.supportCount {
                tier = Self.tierGuessedColor; guessed += 1
            } else if p.supportCount >= 3 && p.contradictionCount == 0 {
                tier = Self.tierMeasuredColor; measured += 1
            } else {
                tier = Self.tierEstimatedColor; estimated += 1
            }
            vertices.append(p.position); colors.append(p.color); tiers.append(tier)
            i += stride
        }
        return ConfidenceSnapshot(vertices: vertices, colors: colors, tierColors: tiers,
                                  measured: measured, estimated: estimated, guessed: guessed)
    }

    // MARK: - 精细模型输入/缓存（2026-12-15 第 6 项，见 ModelViewer FineModelBuilder）

    /// 精细模型用的稠密点：清理口径（高嫌疑飞点不进 TSDF，原始数据不动），
    /// 带出生时间（按时间找当时相机位置定射线方向）和支持数（聚合权重）
    struct FineDensePoint {
        let position: SIMD3<Float>
        let color: SIMD3<UInt8>
        let birthTime: TimeInterval
        let supportCount: UInt16
    }

    func fineDenseSnapshot() -> (points: [FineDensePoint], voxel: Float, generation: Int) {
        lock.lock()
        let all = Array(densePoints.values)
        let voxel = denseVoxel
        let generation = dataGeneration
        lock.unlock()
        let now = ProcessInfo.processInfo.systemUptime
        let points = all.filter { !Self.isHiddenFlyer($0, now: now) }.map {
            FineDensePoint(position: $0.position, color: $0.color,
                           birthTime: $0.birthTime, supportCount: $0.supportCount)
        }
        return (points, voxel, generation)
    }

    /// 精细模型只缓存内存（不进存档/自动档：第一版先验收效果，存档格式不动）。
    /// 绑定数据代数：清空重扫 reset() 清掉，旧代数生成结果也存不进来。
    private var fineModelStorage: FineModel?

    func fineModelSnapshot() -> FineModel? {
        lock.lock(); defer { lock.unlock() }
        guard let model = fineModelStorage, model.generation == dataGeneration else { return nil }
        return model
    }

    @discardableResult
    func storeFineModel(_ model: FineModel) -> Bool {
        lock.lock(); defer { lock.unlock() }
        guard model.generation == dataGeneration else { return false }
        fineModelStorage = model
        return true
    }

    func clearFineModel() {
        lock.lock(); fineModelStorage = nil; lock.unlock()
    }

    // MARK: - 自动保存快照 / 崩溃恢复注入（2026-12-14）
    //
    // 自动档只存稠密点云（+轨迹/标注/模式，见 Exporters 的 AutoSaveStore）：
    // 不存粗网格（2026-12-14 那轮 571,128 顶点 + 1,041,835 面，光顶点/
    // 法线/索引/分类就约 27 MB，还要连颜色缓存一起存才不发灰）、不存
    // 融合关键帧（上限 64 MB）、不取 ARWorldMap（captureWorldMapForSave
    // 会关采集闸门，每 20 秒取一次等于每 20 秒打断扫描）。进程多半是
    // 内存压力下被系统杀的，自动保存本身再大口吃内存只会死得更早；
    // 稠密点是实测主体，257,859 点自动档约 7.9 MiB。代价如实说：恢复
    // 后没有网格/融合/定位地图，OBJ/USDZ/融合/AR 原位都用不了。

    /// 一份一致的自动保存快照：点字典、代数、稠密版本、模式、体素、
    /// 焦点、标注在同一次加锁里取，写出去的档内部不会错位
    /// （比如点是降级前的、体素是降级后的）。
    struct DenseAutosaveSnapshot {
        let generation: Int
        let revision: Int
        let mode: ScanMode
        let voxel: Float
        let focus: SIMD3<Float>?
        let points: [SIMD3<Int32>: DensePoint]
        let annotations: [ScanAnnotation]
    }

    /// 便宜的变化探针（定时器每几秒问一次，不碰点字典本身）：
    /// 代数 + 稠密版本 + 标注。标注最多 100 条，整组带上比对，
    /// 只改文字不改条数也认得出变了。
    func autosaveProbe() -> (generation: Int, revision: Int, pointCount: Int,
                             recovered: Bool, annotations: [ScanAnnotation]) {
        lock.lock(); defer { lock.unlock() }
        return (dataGeneration, denseRevisionStorage, densePoints.count,
                recoveredReadOnlyStorage, annotationsStorage)
    }

    /// 自动保存快照。没点、或正处在恢复只读态（自动档就是它的来源，
    /// 再写一遍只会拿只读数据盖掉原档）返回 nil。
    /// 锁内只做字典的 COW 赋值（O(1)，不逐点拷贝），所以持锁时间
    /// 与点数无关、主线程的 ingestDepth 不会被堵住。要说清的代价：
    /// COW 的真拷贝被推迟到下一次合并改 densePoints 时，那次合并在
    /// denseQueue 后台、但仍持着 lock，所以每轮自动保存后会有一帧
    /// 合并持锁时间变长（几十万点字典拷贝的量级）；这是不重构存储
    /// 就拿一致快照的最低价，编码和写盘全在锁外、后台串行队列。
    func denseAutosaveSnapshot() -> DenseAutosaveSnapshot? {
        lock.lock(); defer { lock.unlock() }
        guard !recoveredReadOnlyStorage, !densePoints.isEmpty else { return nil }
        return DenseAutosaveSnapshot(
            generation: dataGeneration,
            revision: denseRevisionStorage,
            mode: denseMode ?? scanModeStorage,
            voxel: denseVoxel,
            focus: focusPoint,
            points: densePoints,
            annotations: annotationsStorage)
    }

    /// 把恢复出的稠密点注回本 store，进现有的 3D 稠密档和点云导出
    /// 路径（denseSnapshot / cleanedDenseSnapshot / liveDenseSnapshot
    /// 全部照常工作：键、支持数、矛盾数都存了，清理规则不降级）。
    /// 只在启动恢复时调（当前数据必空，界面在用户拍板前锁住扫描）；
    /// 代数 +1 挡住任何在途旧任务，只读标志挡住之后的新采集。
    /// 粗网格/融合/数据集保持空，不编造；denseLocked 置真、denseMode
    /// 锁成存档模式，界面 Picker 再怎么切也不改这份数据的口径。
    func restoreRecoveredDense(points: [SIMD3<Int32>: DensePoint], mode: ScanMode,
                               voxel: Float, focus: SIMD3<Float>?,
                               annotations: [ScanAnnotation]) {
        lock.lock()
        dataGeneration += 1
        recoveredReadOnlyStorage = true
        // 恢复只读不扫描：引导索引不建（75 万点白扫一遍），旧状态清掉
        clearGuidanceLocked()
        densePoints = points
        denseKeys = Array(points.keys)
        contradictionCursor = 0
        denseRevisionStorage += 1
        denseVoxel = voxel
        denseLocked = true
        denseFull = false
        denseMode = mode
        scanModeStorage = mode
        focusPoint = focus
        let count = densePoints.count
        let info = denseInfoLocked()
        lock.unlock()
        // 标注走现有防御性过滤（坏条/重复 id/超限丢掉，合法原样）
        replaceAnnotations(annotations)
        DispatchQueue.main.async {
            self.isRecoveredReadOnly = true
            self.densePointCount = count
            self.denseInfo = info
            self.scanFeedback = "已恢复自动档（只读）"
            self.scanFeedbackKind = .normal
        }
    }

    // MARK: - RGB-D 融合关键帧（2026-12-12，扫描时自动采集）
    //
    // 融合模型的几何是激光雷达实测深度，摄像头照片只提供纹理；
    // 这里只负责攒同帧关键帧（照片 JPEG + sceneDepth + 置信度 + 位姿 +
    // 深度内参），面片生成/多视角选片在模型生成时做，不在本类。
    // 不依赖数据集开关；只从已被门控接受且实际合并成功的关键帧里再抽稀
    // （调用点在 processDepth 合并成功之后），跟踪不稳/模糊/太快帧进不来。
    // 无置信度图不收、不伪造。首帧必收；之后距上一融合帧物件 >=0.15m 或
    // >=12°、房间 >=0.35m 或 >=18° 才收（比门控疏得多，照片面片不需要
    // 门控那种密度）。硬上限 64 帧且 JPEG+深度+置信度估算 <=128MB；
    // 长扫描到上限后不停在前半段：新帧符合间距照收，再删最冗余的中间帧
    // （保留首帧和最新帧），覆盖摊到全程。原始点云不在这里动一根汗毛，
    // 旧楼层绝不删。单帧异常大（>8MB，正常一帧约几百 KB）直接拒收。
    /// 2026-12-18 办公室漏记：32 帧抽稀后大场景覆盖过疏、300 帧数据集
    /// 先到限后段整段没记。融合提至 64 帧/128MB（内存约 35MB、存档
    /// 同步放大，Exporters 上限同改）；数据集提至 1200 帧/2GB。
    static let fusionFrameLimit = 64
    static let fusionByteLimit = 128 * 1024 * 1024
    /// 存档时整个 fusion/ 目录（含 fusion.json）也必须 <= 64 MiB，所以采集
    /// 的照片+深度+置信度载荷要先给索引留位：32 帧元数据（每帧 16 个位姿
    /// 数+内参+尺寸，紧凑 JSON）实测上界远小于 256 KiB，留满它，载荷贴着
    /// 上限时保存也不会因多一个 fusion.json 被整份拒绝。
    static let fusionIndexReserve = 256 * 1024
    private static let fusionPayloadByteLimit = fusionByteLimit - fusionIndexReserve
    static let fusionImageLongEdgeLimit = 1280
    private static let fusionSingleFrameByteLimit = 8 * 1024 * 1024
    private var fusionFrames: [FusionKeyframe] = []
    private var fusionBytes = 0
    private var fusionThinnedCount = 0
    private var fusionStatusStorage = "融合关键帧：0/64 帧，待扫描"
    /// 跳过原因每轮扫描只在状态里说一次，不刷屏（清空重扫时复位）
    private var fusionConfidenceSkipNoted = false
    private var fusionFailureNoted = false

    /// 等在途的那帧深度处理（合并+融合采集+数据集）真正跑完。保存和开
    /// 3D 页取快照前在后台调：不然稠密点和融合帧可能差一帧（点已合并、
    /// 照片还在编码），或首帧融合还没入列就把默认档定成稠密。串行队列
    /// sync 一个空任务即排空已入队的工作；绝不能在 denseQueue 或主线程调。
    func waitForPendingDepthProcessing() {
        denseQueue.sync {}
    }

    /// 融合关键帧加锁快照（数组与帧内数据都是值类型/COW，调用方随便用）
    func fusionSnapshot() -> [FusionKeyframe] {
        lock.lock(); defer { lock.unlock() }; return fusionFrames
    }

    private static func fusionPayloadBytes(_ frame: FusionKeyframe) -> Int {
        frame.imageJPEG.count + frame.depths.count * 4 + frame.confidences.count
    }

    private static func fusionSpacing(for mode: ScanMode) -> (distance: Float, angleDegrees: Float) {
        mode == .object ? (0.15, 12) : (0.35, 18)
    }

    /// 归一化间隔：位移/转角各自除以本模式阈值取大者，>=1 即够间距
    /// （等价于「位移够 或 转角够」）；抽稀判冗余也用同一把尺。
    private static func fusionSeparation(_ a: GatePose, _ b: GatePose, mode: ScanMode) -> Float {
        let spacing = fusionSpacing(for: mode)
        return max(simd_distance(a.position, b.position) / spacing.distance,
                   angleDegrees(a.rotation, b.rotation) / spacing.angleDegrees)
    }

    /// 首帧必收；之后只跟上一融合帧比间距（持锁调用）
    private func fusionQualifiesLocked(pose: GatePose, mode: ScanMode) -> Bool {
        guard let last = fusionFrames.last else { return true }
        let lastPose = Self.gatePose(transform: last.transform, timestamp: last.timestamp)
        return Self.fusionSeparation(lastPose, pose, mode: mode) >= 1
    }

    private func fusionStatusLocked() -> String {
        let megabytes = Double(fusionBytes) / (1024 * 1024)
        let size = String(format: "约 %.1f/128MB", megabytes)
        if fusionThinnedCount > 0 {
            return "融合关键帧：已抽稀 \(fusionFrames.count)/\(Self.fusionFrameLimit) 帧 · \(size)（删最冗余中间帧 \(fusionThinnedCount) 帧，保留首帧与全程覆盖）"
        }
        return "融合关键帧：\(fusionFrames.count)/\(Self.fusionFrameLimit) 帧 · \(size)"
    }

    /// 把融合状态镜像到 @Published（只在主线程改）。状态在真正落到主线程
    /// 那一刻再读存储：后台排队的旧发布读到的也是当前代数的数据，
    /// 旧代数盖不掉新扫描。调用时不能持有 lock。
    private func publishFusionState() {
        let apply = {
            self.lock.lock()
            let count = self.fusionFrames.count
            let status = self.fusionStatusStorage
            self.lock.unlock()
            self.fusionFrameCount = count
            self.fusionStatus = status
        }
        if Thread.isMainThread { apply() } else { DispatchQueue.main.async(execute: apply) }
    }

    /// 同帧照片编码：传感器原方向、原视场，只等比缩小到长边 <=1280
    /// （不裁剪、不旋转、不放大），JPEG 0.82。归一化坐标与原图一致，
    /// 深度像素的归一化坐标可直接当 UV。只在 denseQueue 上同步调，
    /// 编完即释放相机缓冲区，不排队积压 ARFrame；失败返回 nil。
    private static func fusionJPEG(from frame: ARFrame) -> (data: Data, width: Int, height: Int)? {
        let width = CVPixelBufferGetWidth(frame.capturedImage)
        let height = CVPixelBufferGetHeight(frame.capturedImage)
        guard width > 0, height > 0 else { return nil }
        let scale = min(1.0, Double(fusionImageLongEdgeLimit) / Double(max(width, height)))
        let targetWidth = min(fusionImageLongEdgeLimit,
                              max(1, Int((Double(width) * scale).rounded())))
        let targetHeight = min(fusionImageLongEdgeLimit,
                               max(1, Int((Double(height) * scale).rounded())))
        let ciImage = CIImage(cvPixelBuffer: frame.capturedImage)
        let scaled = ciImage.transformed(by: CGAffineTransform(
            scaleX: CGFloat(targetWidth) / CGFloat(width),
            y: CGFloat(targetHeight) / CGFloat(height)))
        let rect = CGRect(x: scaled.extent.origin.x, y: scaled.extent.origin.y,
                          width: CGFloat(targetWidth), height: CGFloat(targetHeight))
        // 与数据集共用一个 CIContext（同一条串行后台队列，不另起渲染上下文）
        guard let cgImage = datasetCIContext.createCGImage(scaled, from: rect),
              cgImage.width > 0, cgImage.height > 0,
              max(cgImage.width, cgImage.height) <= fusionImageLongEdgeLimit,
              let jpeg = UIImage(cgImage: cgImage).jpegData(compressionQuality: 0.82)
        else { return nil }
        return (jpeg, cgImage.width, cgImage.height)
    }

    /// 采集一帧融合关键帧（processDepth 合并成功后、在 denseQueue 上同步调）。
    /// 先锁内核代数/epoch/间距，够格才编码（不够格的帧不白付 JPEG 的钱）；
    /// 编码在锁外；入列时再锁内复核代数/epoch/间距，清空重扫或换 session
    /// 之后旧帧一律丢弃。任何失败都只跳过这一帧融合，点云已经合并完、不受影响。
    private func collectFusionKeyframe(frame: ARFrame, correctedTransform: simd_float4x4,
                                       depth: DepthCopy, mode: ScanMode,
                                       fx: Float, fy: Float, cx: Float, cy: Float,
                                       generation: Int, sessionEpoch: Int) {
        guard let confidences = depth.confidences else {
            lock.lock()
            let shouldPublish = generation == dataGeneration
                && sessionEpoch == SharedARSession.shared.currentEpoch
                && !fusionConfidenceSkipNoted
            if shouldPublish {
                fusionConfidenceSkipNoted = true
                fusionStatusStorage = "融合关键帧：\(fusionFrames.count)/\(Self.fusionFrameLimit) 帧（有帧无置信度图，已跳过不伪造）"
            }
            lock.unlock()
            if shouldPublish { publishFusionState() }
            return
        }
        guard depth.values.count == depth.width * depth.height,
              confidences.count == depth.values.count else { return }
        let pose = Self.gatePose(transform: correctedTransform, timestamp: frame.timestamp)
        lock.lock()
        guard generation == dataGeneration,
              sessionEpoch == SharedARSession.shared.currentEpoch,
              fusionQualifiesLocked(pose: pose, mode: mode) else { lock.unlock(); return }
        lock.unlock()

        let depthBytes = depth.values.count * 4 + confidences.count
        let encoded = depthBytes < Self.fusionSingleFrameByteLimit
            ? Self.fusionJPEG(from: frame) : nil
        guard let encoded,
              encoded.data.count + depthBytes <= Self.fusionSingleFrameByteLimit else {
            lock.lock()
            let shouldPublish = generation == dataGeneration
                && sessionEpoch == SharedARSession.shared.currentEpoch
                && !fusionFailureNoted
            if shouldPublish {
                fusionFailureNoted = true
                fusionStatusStorage = "融合关键帧：\(fusionFrames.count)/\(Self.fusionFrameLimit) 帧（有帧照片编码失败或单帧过大，已跳过）"
            }
            lock.unlock()
            if shouldPublish { publishFusionState() }
            return
        }

        let keyframe = FusionKeyframe(
            timestamp: frame.timestamp,
            imageJPEG: encoded.data,
            imageWidth: encoded.width,
            imageHeight: encoded.height,
            depthWidth: depth.width,
            depthHeight: depth.height,
            depths: depth.values,
            confidences: confidences,
            fx: fx, fy: fy, cx: cx, cy: cy,
            transform: correctedTransform,
            mode: mode)
        lock.lock()
        guard generation == dataGeneration,
              sessionEpoch == SharedARSession.shared.currentEpoch,
              fusionQualifiesLocked(pose: pose, mode: mode) else { lock.unlock(); return }
        fusionFrames.append(keyframe)
        fusionBytes += Self.fusionPayloadBytes(keyframe)
        // 到上限抽稀：删最冗余的中间帧直到帧数和字节都回限内。首帧与
        // 最新帧永不删；单帧 <=8MB，只剩这两帧时字节必在限内，循环不会空转。
        while fusionFrames.count > Self.fusionFrameLimit || fusionBytes > Self.fusionPayloadByteLimit {
            guard fusionFrames.count > 2 else { break }
            let removed = fusionFrames.remove(at: mostRedundantFusionIndexLocked(mode: mode))
            fusionBytes -= Self.fusionPayloadBytes(removed)
            fusionThinnedCount += 1
        }
        fusionStatusStorage = fusionStatusLocked()
        lock.unlock()
        publishFusionState()
    }

    /// 最冗余的中间帧下标（持锁调用，至少 3 帧）：看每帧离其余帧里最近
    /// 那帧的归一化间隔，间隔最小的就是覆盖重叠最重的，删它损失最小。
    /// 不只看时间相邻帧——绕一圈回到原地时，新旧帧互相冗余也认得出来。
    /// 首帧（0）和最新帧（末尾）不进候选。至多 33 帧，全对全比较很便宜。
    private func mostRedundantFusionIndexLocked(mode: ScanMode) -> Int {
        let poses = fusionFrames.map { Self.gatePose(transform: $0.transform, timestamp: $0.timestamp) }
        var bestIndex = 1
        var bestNearest = Float.greatestFiniteMagnitude
        for i in 1..<(poses.count - 1) {
            var nearest = Float.greatestFiniteMagnitude
            for j in poses.indices where j != i {
                nearest = min(nearest, Self.fusionSeparation(poses[i], poses[j], mode: mode))
            }
            if nearest < bestNearest {
                bestNearest = nearest
                bestIndex = i
            }
        }
        return bestIndex
    }

    // MARK: - 数据集记录（2026-12-12，默认关）
    //
    // 只记被门控接受且实际合并完的关键帧：RGB JPEG（传感器原图方向、
    // 原尺寸，内参就是这个尺寸下的）、深度 Float32 小端紧凑行数据、
    // 置信度 UInt8、manifest.json。无置信度图的帧跳过并在状态里明说，
    // 不伪造全 1。限额 1200 帧或 2GB（JPEG+深度+置信度），到限自动停。
    // 所有文件操作都在 datasetQueue 串行做：写帧、清空删除按入队顺序，
    // 导出前 sync 一下就到了安全点。目录固定为 Documents/LiDARScanDataset-current，
    // reset() 删除它；记录开关还开着时，后续新扫描重新从第 1 帧记。
    private let datasetQueue = DispatchQueue(label: "com.lidarscan.dataset", qos: .utility)
    private var datasetRecordingStorage = false
    /// 用户偏好（持久化）：限额/写失败只停实际采集，不改偏好；
    /// 清空重扫清完数据后按偏好重新武装。手动关才把偏好关掉。
    private var datasetRecordingPreferredStorage = false
    private var datasetFrames: [DatasetFrameRecord] = []
    private var datasetBytes = 0
    private var datasetCreatedAt: String?
    private var datasetMode: ScanMode?
    private var datasetStatusStorage = "数据集未记录"
    /// 数据集代数：reset 时 +1，在途的旧帧凭旧代数写不进来
    private var datasetEpoch = 0
    private static let datasetFrameLimit = 1200
    private static let datasetByteLimit = 2048 * 1024 * 1024
    private static let datasetCIContext = CIContext()

    private struct DatasetFrameRecord: Encodable {
        let index: Int
        let timestamp: Double
        let image: String
        let depth: String
        let confidence: String
        let imageWidth: Int
        let imageHeight: Int
        let depthWidth: Int
        let depthHeight: Int
        let intrinsics: [[Double]]
        let cameraTransform: [[Double]]
        let depthFormat: String
        let confidenceFormat: String
    }

    private struct DatasetManifest: Encodable {
        let format: String
        let version: Int
        let createdAt: String
        let scanMode: String
        let frames: [DatasetFrameRecord]
    }

    private static func datasetDirectory() -> URL {
        let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return documents.appendingPathComponent("LiDARScanDataset-current", isDirectory: true)
    }

    /// 把数据集状态镜像到 @Published（只在主线程改；已在主线程就直接改，
    /// 开关点下去不闪）。调用时不能持有 lock。
    private func publishDatasetState() {
        // 状态在真正落到主线程那一刻再读：后台排队的旧发布不会盖掉更新的计数
        let apply = {
            self.lock.lock()
            let recording = self.datasetRecordingStorage
            let count = self.datasetFrames.count
            let status = self.datasetStatusStorage
            self.lock.unlock()
            self.datasetRecording = recording
            self.datasetFrameCount = count
            self.datasetStatus = status
        }
        if Thread.isMainThread { apply() } else { DispatchQueue.main.async(execute: apply) }
    }

    /// 开 = 开始/继续记当前数据集（已有帧接着编号）；关 = 停，已记的保留可导出。
    /// 已到限额时开不起来，状态里明说（先导出再清空重扫）。
    func setDatasetRecording(_ enabled: Bool) {
        AppPreferences.datasetRecording = enabled
        lock.lock()
        datasetRecordingPreferredStorage = enabled
        if enabled {
            if datasetFrames.count >= Self.datasetFrameLimit || datasetBytes >= Self.datasetByteLimit {
                datasetRecordingStorage = false
                datasetStatusStorage = "数据集已到限额（1200 帧或 2GB），请先导出，清空重扫后才能再记"
            } else {
                datasetRecordingStorage = true
                datasetStatusStorage = datasetFrames.isEmpty
                    ? "数据集记录中：等待关键帧"
                    : "数据集记录中：\(datasetFrames.count) 帧"
            }
        } else {
            datasetRecordingStorage = false
            datasetStatusStorage = datasetFrames.isEmpty
                ? "数据集未记录"
                : "数据集已停止：\(datasetFrames.count) 帧，可导出"
        }
        lock.unlock()
        publishDatasetState()
    }

    /// 导出目录：先把串行写队列排空（manifest 一定已落盘），无帧 throw 中文错误。
    /// 不能在 datasetQueue 上调（本类内部不会这么调）；在主线程调最多等当前一帧写完。
    func datasetExportURL() throws -> URL {
        datasetQueue.sync {}
        lock.lock()
        let count = datasetFrames.count
        lock.unlock()
        guard count > 0 else {
            throw NSError(domain: "LiDARScan", code: 10,
                          userInfo: [NSLocalizedDescriptionKey: "数据集还没有帧：先打开数据集记录再扫描"])
        }
        let directory = Self.datasetDirectory()
        guard FileManager.default.fileExists(
            atPath: directory.appendingPathComponent("manifest.json").path) else {
            throw NSError(domain: "LiDARScan", code: 11,
                          userInfo: [NSLocalizedDescriptionKey: "数据集文件不完整（缺 manifest.json），请清空重扫后重新记录"])
        }
        return directory
    }

    /// 写一帧数据集（在 denseQueue 上调：先编码 JPEG，再到 datasetQueue 串行落盘）。
    /// 失败不静默：状态里写明原因并停记，免得每帧都失败一遍还以为在记。
    private func recordDatasetFrame(frame: ARFrame, correctedTransform: simd_float4x4,
                                    depth: DepthCopy, mode: ScanMode,
                                    datasetEpoch epoch: Int, generation: Int) {
        guard let confidences = depth.confidences else {
            lock.lock()
            if epoch == datasetEpoch {
                datasetStatusStorage = "数据集：本帧无置信度图，已跳过（不伪造置信度），共 \(datasetFrames.count) 帧"
            }
            lock.unlock()
            publishDatasetState()
            return
        }
        let imageWidth = CVPixelBufferGetWidth(frame.capturedImage)
        let imageHeight = CVPixelBufferGetHeight(frame.capturedImage)
        let ciImage = CIImage(cvPixelBuffer: frame.capturedImage)
        guard imageWidth > 0, imageHeight > 0,
              let cgImage = Self.datasetCIContext.createCGImage(ciImage, from: ciImage.extent),
              cgImage.width == imageWidth, cgImage.height == imageHeight,
              let jpeg = UIImage(cgImage: cgImage).jpegData(compressionQuality: 0.9) else {
            lock.lock()
            if epoch == datasetEpoch {
                datasetStatusStorage = "数据集：本帧图像编码失败，已跳过，共 \(datasetFrames.count) 帧"
            }
            lock.unlock()
            publishDatasetState()
            return
        }
        // iOS 是小端：[Float] 的原始字节就是 float32-le；深度/置信度都已逐行去填充
        let depthData = depth.values.withUnsafeBytes { Data($0) }
        let confidenceData = Data(confidences)
        let intrinsics = frame.camera.intrinsics
        let transform = correctedTransform
        let timestamp = frame.timestamp
        datasetQueue.sync { [weak self] in
            guard let self else { return }
            self.writeDatasetFrame(jpeg: jpeg, depthData: depthData, confidenceData: confidenceData,
                                   timestamp: timestamp, imageWidth: imageWidth, imageHeight: imageHeight,
                                   depthWidth: depth.width, depthHeight: depth.height,
                                   intrinsics: intrinsics, transform: transform, mode: mode,
                                   datasetEpoch: epoch, generation: generation)
        }
    }

    /// 只在 datasetQueue 上跑。锁只护状态、绝不持锁做文件 IO；
    /// 写盘期间若被 reset，代数对不上就不登记，reset 排在后面的删除会清掉文件。
    private func writeDatasetFrame(jpeg: Data, depthData: Data, confidenceData: Data,
                                   timestamp: TimeInterval, imageWidth: Int, imageHeight: Int,
                                   depthWidth: Int, depthHeight: Int,
                                   intrinsics: simd_float3x3, transform: simd_float4x4,
                                   mode: ScanMode, datasetEpoch epoch: Int, generation: Int) {
        let payloadBytes = jpeg.count + depthData.count + confidenceData.count
        lock.lock()
        guard epoch == datasetEpoch, generation == dataGeneration, datasetRecordingStorage else {
            lock.unlock(); return
        }
        if datasetFrames.count >= Self.datasetFrameLimit
            || datasetBytes + payloadBytes > Self.datasetByteLimit {
            datasetRecordingStorage = false
            datasetStatusStorage = "数据集已到限额（1200 帧或 2GB），已自动停止：\(datasetFrames.count) 帧，可导出"
            lock.unlock()
            publishDatasetState()
            return
        }
        let index = datasetFrames.count + 1
        if datasetCreatedAt == nil {
            datasetCreatedAt = ISO8601DateFormatter().string(from: Date())
        }
        if datasetMode == nil { datasetMode = mode }
        let createdAt = datasetCreatedAt ?? ""
        let manifestMode = datasetMode ?? mode
        let existingFrames = datasetFrames
        lock.unlock()

        let stem = String(format: "%06d", index)
        let record = DatasetFrameRecord(
            index: index,
            timestamp: timestamp,
            image: "frames/\(stem).jpg",
            depth: "frames/\(stem).depth.f32",
            confidence: "frames/\(stem).confidence.u8",
            imageWidth: imageWidth,
            imageHeight: imageHeight,
            depthWidth: depthWidth,
            depthHeight: depthHeight,
            // row-major：内参是 capturedImage 原尺寸下的原内参
            intrinsics: (0..<3).map { r in (0..<3).map { c in Double(intrinsics[c][r]) } },
            cameraTransform: (0..<4).map { r in (0..<4).map { c in Double(transform[c][r]) } },
            depthFormat: "float32-le",
            confidenceFormat: "uint8")
        let directory = Self.datasetDirectory()
        let framesDirectory = directory.appendingPathComponent("frames", isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: framesDirectory,
                                                    withIntermediateDirectories: true)
            try jpeg.write(to: framesDirectory.appendingPathComponent("\(stem).jpg"), options: .atomic)
            try depthData.write(to: framesDirectory.appendingPathComponent("\(stem).depth.f32"),
                                options: .atomic)
            try confidenceData.write(to: framesDirectory.appendingPathComponent("\(stem).confidence.u8"),
                                     options: .atomic)
            let manifest = DatasetManifest(
                format: "lidarscan-dataset", version: 1, createdAt: createdAt,
                scanMode: manifestMode == .object ? "object" : "room",
                frames: existingFrames + [record])
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(manifest)
                .write(to: directory.appendingPathComponent("manifest.json"), options: .atomic)
        } catch {
            lock.lock()
            if epoch == datasetEpoch {
                datasetRecordingStorage = false
                datasetStatusStorage = "数据集写入失败，已停止：\(error.localizedDescription)"
            }
            lock.unlock()
            publishDatasetState()
            return
        }
        lock.lock()
        guard epoch == datasetEpoch, generation == dataGeneration else { lock.unlock(); return }
        datasetFrames.append(record)
        datasetBytes += payloadBytes
        if datasetFrames.count >= Self.datasetFrameLimit || datasetBytes >= Self.datasetByteLimit {
            datasetRecordingStorage = false
            datasetStatusStorage = "数据集已到限额（1200 帧或 2GB），已自动停止：\(datasetFrames.count) 帧，可导出"
        } else if datasetRecordingStorage {
            datasetStatusStorage = "数据集记录中：\(datasetFrames.count) 帧"
        }
        lock.unlock()
        publishDatasetState()
    }

    private var chunks: [UUID: MeshChunk] = [:]
    /// ARKit 已 didRemove、但我们保留的旧块。长距离大扫描（爬 5 层楼）时 ARKit
    /// 会移除/合并远处 mesh anchor，跟着删就会把先扫的楼层掏空；保留旧块、
    /// 只在清空重扫时清。若同区域后来以新 ID 重新发来，upsert 时按包围盒
    /// 重叠把旧块丢掉，避免双层表面叠在一起。
    private var archivedIDs: Set<UUID> = []
    private let lock = NSLock()

    /// 位置量化成 1cm 格子做缓存键（mesh 细化时顶点挪动 <1cm 仍命中同一格）
    private static func colorKey(for position: SIMD3<Float>) -> SIMD3<Int32> {
        SIMD3<Int32>(
            Int32((position.x * 100).rounded()),
            Int32((position.y * 100).rounded()),
            Int32((position.z * 100).rounded()))
    }

    private static func coarseColorKey(for position: SIMD3<Float>) -> SIMD3<Int32> {
        SIMD3<Int32>(
            Int32((position.x * 20).rounded()),
            Int32((position.y * 20).rounded()),
            Int32((position.z * 20).rounded()))
    }

    /// 给一批顶点取色：先查缓存，缺的用最近一帧现场采样（采样到的写进缓存）。
    /// 导出 / 3D 模型 / 点云预览都走这里，不再只拿最后一帧现算。
    func colors(for vertices: [SIMD3<Float>]) -> [SIMD3<UInt8>] {
        // M2：锁内只快照缓存（字典 COW）/最新帧/颜色源；逐点查色和整图渲染都在锁外
        lock.lock()
        let generation = dataGeneration
        let cache = colorCache
        let coarse = coarseColorCache
        let frame = latestFrameStorage
        let corrected = latestCorrectedTransform
        var source = colorSource
        let sourceTimestamp = colorSourceTimestamp
        lock.unlock()
        var result: [SIMD3<UInt8>] = []
        result.reserveCapacity(vertices.count)
        var missing: [Int] = []
        for (i, v) in vertices.enumerated() {
            if let c = cache[Self.colorKey(for: v)] ?? coarse[Self.coarseColorKey(for: v)] {
                result.append(c)
            } else {
                result.append(SIMD3<UInt8>(128, 128, 128))
                missing.append(i)
            }
        }
        if !missing.isEmpty, let frame {
            if source == nil || sourceTimestamp != frame.timestamp {
                source = ColorSampler.makeSource(from: frame, cameraTransform: corrected)
                if let source {
                    lock.lock()
                    if generation == dataGeneration {
                        colorSource = source
                        colorSourceTimestamp = frame.timestamp
                    }
                    lock.unlock()
                }
            }
            if let source {
                var found: [(Int, SIMD3<UInt8>)] = []
                for i in missing {
                    if let c = source.color(for: vertices[i]) {
                        result[i] = c
                        found.append((i, c))
                    }
                }
                lock.lock()
                if generation == dataGeneration {
                    for (i, c) in found {
                        colorCache[Self.colorKey(for: vertices[i])] = c
                        let k = Self.coarseColorKey(for: vertices[i])
                        if coarseColorCache[k] == nil { coarseColorCache[k] = c }
                    }
                }
                lock.unlock()
            }
        }
        return result
    }

    /// 扫描中攒颜色：anchor 更新时，用最近一帧把当时看得见的顶点颜色写进缓存。
    /// P6：节流只针对“新建颜色源”——离上次建源不到 0.5 秒时复用现有的 colorSource，
    /// 继续给当前 anchor 着色，不要 return（之前 0.5 秒内只放行第一次调用，
    /// ARKit 一批更新里只有第一个 anchor 能着色，其余全被跳过、导出大片灰色）。
    /// 在 upsert 里调（已持有 lock 的调用方注意：本方法自己加锁，别在持锁时调）。
    private func accumulateColors(for vertices: [SIMD3<Float>], frame: ARFrame?, generation: Int) {
        guard let frame else { return }
        lock.lock()
        guard generation == dataGeneration else { lock.unlock(); return }
        var source = colorSource
        let sourceTimestamp = colorSourceTimestamp
        let cache = colorCache
        lock.unlock()
        if source == nil || frame.timestamp - sourceTimestamp >= 0.5 {
            lock.lock(); let correctedForColor = latestCorrectedTransform; lock.unlock()
            if let fresh = ColorSampler.makeSource(from: frame,
                                                   cameraTransform: correctedForColor) {
                source = fresh
                lock.lock()
                if generation == dataGeneration {
                    colorSource = fresh
                    colorSourceTimestamp = frame.timestamp
                }
                lock.unlock()
            }
        }
        guard let source else { return }
        var found: [(SIMD3<Float>, SIMD3<UInt8>)] = []
        for v in vertices where cache[Self.colorKey(for: v)] == nil {
            if let c = source.color(for: v) { found.append((v, c)) }
        }
        lock.lock()
        if generation == dataGeneration {
            for (v, c) in found {
                let key = Self.colorKey(for: v)
                if colorCache[key] == nil {
                    colorCache[key] = c
                    let k = Self.coarseColorKey(for: v)
                    if coarseColorCache[k] == nil { coarseColorCache[k] = c }
                }
            }
        }
        lock.unlock()
    }

    /// 定期给相机附近已有的块补色（ScannerView 扫描中约 1 秒调一次，后台队列）。
    /// 只靠 anchor 更新时攒色有个洞：块更新那一刻顶点在画面外/被挡，之后块不再
    /// 更新就永远没颜色。按包围盒挑 6 米内的块、近的优先，每轮预算 4 万顶点，
    /// 大扫描也不会一轮扫全部几十万点把后台队列堵死。
    /// H1：补色最多一轮在跑，队列里不积压多帧；执行时读最新帧单槽位。
    func scheduleVisibleColorPass() {
        lock.lock()
        if colorPassBusy { lock.unlock(); return }
        colorPassBusy = true
        let generation = dataGeneration
        lock.unlock()
        let epoch = SharedARSession.shared.currentEpoch
        SharedARSession.shared.workQueue.async { [weak self] in
            guard let self else { return }
            defer { self.lock.lock(); self.colorPassBusy = false; self.lock.unlock() }
            guard generation == self.currentGeneration, epoch == SharedARSession.shared.currentEpoch,
                  let frame = self.latestFrame() else { return }
            self.accumulateVisibleColors(frame: frame, generation: generation)
        }
    }

    private func accumulateVisibleColors(frame: ARFrame, generation: Int) {
        let correctedCam = correctedCameraTransform(raw: frame.camera.transform)
        let cam = SIMD3<Float>(correctedCam.columns.3.x,
                               correctedCam.columns.3.y,
                               correctedCam.columns.3.z)
        lock.lock()
        let snapshot = Array(chunks.values)
        lock.unlock()
        let nearby = snapshot
            .map { chunk -> (Float, MeshChunk) in
                let c = (chunk.minP + chunk.maxP) * 0.5
                return (simd_distance(c, cam), chunk)
            }
            .filter { $0.0 < 6 }
            .sorted { $0.0 < $1.0 }
        var budget = 40_000
        for (_, chunk) in nearby {
            if budget <= 0 { break }
            budget -= chunk.vertices.count
            accumulateColors(for: chunk.vertices, frame: frame, generation: generation)
        }
    }

    func upsert(anchor: ARMeshAnchor, generation: Int, sessionEpoch: Int) {
        // 恢复只读态不收新网格（锁内落位前还会再核一次，见下）
        guard !recoveredReadOnly,
              generation == currentGeneration, sessionEpoch == SharedARSession.shared.currentEpoch else { return }
        // 网格顶点进校正坐标系：anchor 原始位姿先乘当前校正变换。
        // 跳变前已归档的旧块不被 ARKit 更新、留在原坐标，正好对齐；
        // 跳变后 ARKit 更新的块原始位姿在新坐标，乘校正映射回来。
        // 航向配准冻结期不收网格（暂定航向的块 Δδ 落定后改不回来），
        // 解冻后 ARKit 后续更新会再送来。
        lock.lock()
        if headingRegistration != nil { lock.unlock(); return }
        let anchorTransform = worldCorrection * anchor.transform
        lock.unlock()
        let geometry = anchor.geometry
        let vertexSource = geometry.vertices
        let base = vertexSource.buffer.contents()
        var vertices: [SIMD3<Float>] = []
        vertices.reserveCapacity(vertexSource.count)
        for i in 0..<vertexSource.count {
            let p = base.advanced(by: vertexSource.offset + vertexSource.stride * i)
            // B4：ARKit 的顶点 buffer 是 .float3（12 字节、紧密排列），不能按
            // SIMD3<Float>（16 字节、要求 16 字节对齐）读，按 (Float, Float, Float) 元组读
            let t = p.assumingMemoryBound(to: (Float, Float, Float).self).pointee
            let local = SIMD3<Float>(t.0, t.1, t.2)
            let world = anchorTransform * SIMD4<Float>(local, 1.0)
            vertices.append(SIMD3<Float>(world.x, world.y, world.z))
        }
        // 法线：局部空间的方向，w=0 只转不移（平移不影响方向）
        var normals: [SIMD3<Float>] = []
        normals.reserveCapacity(vertexSource.count)
        let normalSource = geometry.normals
        if normalSource.count == vertexSource.count {
            let nBase = normalSource.buffer.contents()
            for i in 0..<normalSource.count {
                let p = nBase.advanced(by: normalSource.offset + normalSource.stride * i)
                // B4：法线 buffer 同样是 .float3（12 字节），按元组读（见顶点）
                let t = p.assumingMemoryBound(to: (Float, Float, Float).self).pointee
                let local = SIMD3<Float>(t.0, t.1, t.2)
                let world = anchorTransform * SIMD4<Float>(local, 0.0)
                normals.append(SIMD3<Float>(world.x, world.y, world.z))
            }
        } else {
            normals = Array(repeating: SIMD3<Float>(0, 1, 0), count: vertexSource.count)
        }
        let faces = geometry.faces
        var indices: [UInt32] = []
        indices.reserveCapacity(faces.count * faces.indexCountPerPrimitive)
        let faceBase = faces.buffer.contents()
        for i in 0..<(faces.count * faces.indexCountPerPrimitive) {
            if faces.bytesPerIndex == 4 {
                let v = faceBase.advanced(by: i * 4).assumingMemoryBound(to: UInt32.self).pointee
                indices.append(v)
            } else {
                let v = faceBase.advanced(by: i * 2).assumingMemoryBound(to: UInt16.self).pointee
                indices.append(UInt32(v))
            }
        }
        // 每面分类：classification buffer 与面一一对应（无分类时为空）
        var classifications: [UInt8] = Array(repeating: 255, count: faces.count)
        if let classification = geometry.classification {
            let cBase = classification.buffer.contents()
            for i in 0..<faces.count {
                let v = cBase.advanced(by: classification.offset + classification.stride * i)
                    .assumingMemoryBound(to: UInt8.self).pointee
                classifications[i] = v
            }
        }
        var minP = vertices.first ?? SIMD3<Float>(0, 0, 0)
        var maxP = minP
        for v in vertices {
            minP = simd_min(minP, v)
            maxP = simd_max(maxP, v)
        }
        lock.lock()
        guard !recoveredReadOnlyStorage, headingRegistration == nil,
              generation == dataGeneration, sessionEpoch == SharedARSession.shared.currentEpoch else { lock.unlock(); return }
        chunks[anchor.identifier] = MeshChunk(vertices: vertices, normals: normals, faces: indices, classifications: classifications, minP: minP, maxP: maxP)
        archivedIDs.remove(anchor.identifier)
        // 同区域以新 ID 重新发来时，丢掉被新块大面积盖住的保留旧块，防双层表面。
        // 只查 archived（通常很少）；平板状块体积近 0，各边先垫 0.1 米再算重叠比例。
        if !archivedIDs.isEmpty {
            var superseded: [UUID] = []
            for id in archivedIDs {
                guard let old = chunks[id] else { continue }
                let lo = simd_max(old.minP, minP)
                let hi = simd_min(old.maxP, maxP)
                let inter = simd_max(hi - lo + SIMD3<Float>(repeating: 0.1), SIMD3<Float>(repeating: 0))
                let oldSize = old.maxP - old.minP + SIMD3<Float>(repeating: 0.1)
                let ratio = (inter.x * inter.y * inter.z) / max(oldSize.x * oldSize.y * oldSize.z, 1e-6)
                if ratio > 0.6 { superseded.append(id) }
            }
            for id in superseded {
                chunks.removeValue(forKey: id)
                archivedIDs.remove(id)
            }
        }
        lock.unlock()
        // 攒颜色：用最近一帧把当时看得见的顶点染上色（节流 0.5 秒一次，见 accumulateColors）
        accumulateColors(for: vertices, frame: latestFrame(), generation: generation)
        refreshCounts()
    }

    /// ARKit 移除 anchor 时不再删数据，只标记为保留旧块（见 archivedIDs）；
    /// 真正清空只走 reset()。同 ID 再 upsert 会覆盖并取消标记。
    func remove(anchor: ARAnchor) {
        lock.lock()
        if chunks[anchor.identifier] != nil { archivedIDs.insert(anchor.identifier) }
        let text = meshDiagnosticsLocked()
        lock.unlock()
        DispatchQueue.main.async { self.meshDiagnostics = text }
    }

    func reset() {
        lock.lock()
        dataGeneration += 1
        // 清空即解除恢复只读（恢复数据随本次清空一起没，之后是全新扫描）
        recoveredReadOnlyStorage = false
        latestFrameStorage = nil
        // 标注是旧坐标系的点，原点一重置就无意义，同步清
        annotationsStorage.removeAll()
        fineModelStorage = nil   // 精细模型是旧坐标系的，同步清
        denseMode = nil
        chunks.removeAll()
        archivedIDs.removeAll()
        // 原点重置后旧颜色失效（同一位置在新坐标系里是另一个地方），缓存一起清
        colorCache.removeAll()
        coarseColorCache.removeAll()
        colorSource = nil
        colorSourceTimestamp = -1
        densePoints.removeAll()
        denseKeys.removeAll()
        contradictionCursor = 0
        denseRevisionStorage += 1
        denseLocked = false
        denseFull = false
        denseVoxel = 0.01
        focusPoint = nil
        // 门控/反馈全部复位：旧坐标系的位姿、速度、计数对新扫描都没有意义
        previousGatePose = nil
        lastAcceptedPose = nil
        worldCorrection = matrix_identity_float4x4
        lastRawNormalTransform = nil
        lastRawNormalTime = 0
        jumpCorrectionCount = 0
        headingRegistration = nil
        headingRegisteredCount = 0
        headingUncertainCount = 0
        breakpointUntil = 0; breakpointText = ""
        tiltTrail = []; tiltWarnUntil = 0
        latestCorrectedTransform = nil
        smoothedLinear = 0
        smoothedAngular = 0
        motionEstimateValid = false
        gateRetryAfter = 0
        gateAccepted = 0
        gateRejectedTracking = 0
        gateRejectedFast = 0
        gateRejectedBlur = 0
        gateDroppedBusy = 0
        gateLastReason = "等待"
        gateDiagnosticsLastPublish = 0
        scanFeedbackStorage = "等待扫描"
        scanFeedbackLastPublish = 0
        lastDepthStatsTime = 0
        latestDepthStats = nil
        // HUD 新状态同步清：太快重新武装、持续计时和两个间隔时刻清掉。
        // hudEnabled 不动（归界面可见性管，清空时界面未必再设一次）；
        // 两个令牌不回零（只增，回零也是一次 trigger 变化、会误震误闪），
        // 中心深度和反馈种类在下面主线程发布里清
        tooFastSince = nil
        tooFastArmed = true
        tooFastLastHaptic = nil
        lastDataPulseTime = nil
        clearGuidanceLocked()
        // 数据集：代数 +1 挡住在途旧帧，计数清零，目录在串行写队列里删
        // （排在已入队的写后面、排在新扫描的写前面）；开关还开着就重新记
        datasetEpoch += 1
        datasetFrames.removeAll()
        datasetBytes = 0
        datasetCreatedAt = nil
        datasetMode = nil
        // 数据已清：按用户偏好重新武装（限额/写失败自动停过的也恢复，
        // 手动关的仍关），开关偏好不被清空带走
        datasetRecordingStorage = datasetRecordingPreferredStorage
        datasetStatusStorage = datasetRecordingStorage ? "数据集记录中：等待关键帧" : "数据集未记录"
        // 融合关键帧同步清：代数已 +1，在途旧帧入列复核时进不来
        fusionFrames.removeAll()
        // 补洞估算层是旧坐标系的点，同步清；在途补洞凭代数存不进来
        depthFillPointsStorage.removeAll()
        depthFillGeneration = -1
        fusionBytes = 0
        fusionThinnedCount = 0
        fusionConfidenceSkipNoted = false
        fusionFailureNoted = false
        fusionStatusStorage = "融合关键帧：0/64 帧，待扫描"
        let text = meshDiagnosticsLocked()
        let gateText = gateDiagnosticsLocked()
        let resetGenerationValue = dataGeneration
        let resetRevision = denseRevisionStorage
        let resetDatasetEpoch = datasetEpoch
        lock.unlock()
        datasetQueue.async { [weak self] in
            // 删之前再核代数与帧数：新扫描已经写进帧（或又清空过）就不删，
            // 在途旧帧/旧删除绝不能抹掉新数据集。写帧与删除同在这一条
            // 串行队列上，核完到删完之间不会有新帧插进来。
            guard let self else { return }
            self.lock.lock()
            let shouldDelete = self.datasetEpoch == resetDatasetEpoch && self.datasetFrames.isEmpty
            self.lock.unlock()
            if shouldDelete {
                try? FileManager.default.removeItem(at: Self.datasetDirectory())
            }
        }
        DispatchQueue.main.async {
            // 新扫描已经合并出数据（revision 变了）就别把计数/反馈刷回零
            guard self.currentGeneration == resetGenerationValue,
                  self.denseRevision == resetRevision else { return }
            self.densePointCount = 0
            self.denseInfo = "稠密点云待扫描"
            self.meshDiagnostics = text
            self.scanFeedback = "等待扫描"
            self.scanFeedbackKind = .normal
            self.centerDistance = nil
            self.gateDiagnostics = gateText
        }
        // 只读副本无条件落下（不进上面带 revision 守卫的块：新扫描
        // 已经合并出数据时那块会跳过，只读标志却绝不能粘在界面上）。
        // 落位时再读锁内权威值，排队期间又恢复了（理论上不会）也不误清。
        DispatchQueue.main.async {
            self.isRecoveredReadOnly = self.recoveredReadOnly
            if self.guidanceState?.generation != resetGenerationValue { self.guidanceState = nil; self.demoPose = nil }
            if self.blueGridFrame?.generation != resetGenerationValue { self.blueGridFrame = nil }
        }
        publishDatasetState()
        publishFusionState()
        DispatchQueue.main.async {
            self.depthFillPointCount = 0
            self.depthFillStatus = "补洞估算层：未运行（设置页开启后，停扫时手动补一帧）"
        }
        resetGeneration += 1
        refreshCounts()
    }

    private func refreshCounts() {
        lock.lock()
        let generation = dataGeneration
        let points = chunks.values.reduce(0) { $0 + $1.vertices.count }
        let faces = chunks.values.reduce(0) { $0 + $1.faces.count / 3 }
        let text = meshDiagnosticsLocked()
        lock.unlock()
        DispatchQueue.main.async {
            guard self.currentGeneration == generation else { return }
            self.pointCount = points
            self.faceCount = faces
            self.meshDiagnostics = text
        }
    }

    /// 导出用：合并所有 chunk；扫物件模式去掉地面/墙面/天花板，只留目标。
    /// includeEnvironment 为真时不按模式过滤（照片比对页专用：照片里有桌面墙面，
    /// 左边只剩物件碎片就对不上，2026-12-12 真机反馈）；默认假，主导出/3D 页不变。
    func mergedVerticesAndFaces(includeEnvironment: Bool = false) -> (vertices: [SIMD3<Float>], normals: [SIMD3<Float>], faces: [UInt32]) {
        lock.lock()
        let chunkSnapshot = Array(chunks.values)
        let mode = denseMode ?? scanModeStorage
        lock.unlock() // M2：合并数组不持锁
        var vertices: [SIMD3<Float>] = []
        var normals: [SIMD3<Float>] = []
        var faces: [UInt32] = []
        // 地面/墙/天花板的分类 rawValue（ARMeshClassification）：wall=1, floor=2, ceiling=3
        let environmentClasses: Set<UInt8> = [1, 2, 3]
        for chunk in chunkSnapshot {
            let base = UInt32(vertices.count)
            if mode == .object, !includeEnvironment {
                // 逐面过滤：含环境面的三角不要
                var keptVertex: [Int: UInt32] = [:]
                for f in 0..<(chunk.faces.count / 3) {
                    if environmentClasses.contains(chunk.classifications[f]) { continue }
                    for k in 0..<3 {
                        let old = Int(chunk.faces[f * 3 + k])
                        if keptVertex[old] == nil {
                            keptVertex[old] = UInt32(vertices.count)
                            vertices.append(chunk.vertices[old])
                            normals.append(chunk.normals[old])
                        }
                        faces.append(keptVertex[old]!)
                    }
                }
            } else {
                vertices.append(contentsOf: chunk.vertices)
                normals.append(contentsOf: chunk.normals)
                faces.append(contentsOf: chunk.faces.map { $0 + base })
            }
        }
        return (vertices, normals, faces)
    }

    /// v2：给照片比对页用的快照（合并后全部内容，不滤环境，带法线和面供实心渲染；
    /// 比对页显示与导出叠加包都走这里，两边范围一致。主导出流程不走这里、不受影响）。
    /// withColor 为真时用扫描中攒的颜色缓存（不是只拿最后一帧现算）。
    func snapshotForMatching(withColor: Bool) -> (vertices: [SIMD3<Float>], normals: [SIMD3<Float>], faces: [UInt32], colors: [SIMD3<UInt8>]?) {
        let (vertices, normals, faces) = mergedVerticesAndFaces(includeEnvironment: true)
        let colors = withColor ? colors(for: vertices) : nil
        return (vertices, normals, faces, colors)
    }
}

// MARK: - Depth Pro 2 补洞估算层（2026-12-24，用户定先做再补 bug）
//
// 依据 hidden_files/depthpro2-2026-12-24/REPORT.md：原始米制深度
// 不过关（逐帧尺度 0.78-1.43 不可预测），只许激光锚定后补低置信区。
// 口径写死：扫后/暂停时手动单帧（取最新融合关键帧），竖版全帧
// 768x1024 输入；conf==2 像素深度比中位数做单参数尺度锚定；
// 锚定残差中位 AbsRel >10% 整帧拦截（stairs-far 型失败靠这个拦）；
// 锚定尺度偏离 1 超过 ±50% 拦截；只补 conf<2、限深 0.2-5m。
// 补出点进独立估算层（depthFillPointsStorage）：3D 稠密档紫色叠加、
// 计数/状态明说估算、默认导出不混入、单独导出文件头标明。
// 绝不进 densePoints/尺寸/平面清单/融合/存档真值链。
//
// 模型接口假设（包还没导出，集中在 DepthPro2Config，拿到真包只改这里
// 和下面输入组装的启发式）：
//  1. 工程根 DepthPro2S.mlpackage，编译后 DepthPro2S.mlmodelc，
//     查找方式同 YOLO（先 mlmodelc 后 mlpackage 现场编译）。
//  2. 输入：竖版 768x1024 图像（BGRA pixel buffer，归一化已烘焙进
//     图内，Swift 侧不做 /255）+ 水平焦距 f_px（768 宽口径）。
//     输入名未知：运行时按 modelDescription 的类型/名字启发式组装
//     （image 类型给图；名字含 f_px/focal/fx 的给焦距，multiArray
//     或 double 都认；模型若无焦距输入就只喂图，状态里明说）。
//  3. 输出：单通道深度 multiArray（米，float16/32/double 都认），
//     形状 [1,1,1024,768] / [1,1024,768] / [1024,768] / NHWC
//     [1,1024,768,1] 都认，取元素最多的那个输出。不是逆深度、
//     不是视差；若真包口径不同，锚定尺度护栏大概率先拦截报错，
//     不会静默补出一层错点。
//  4. f_px 口径：竖版图水平轴对应传感器竖直轴，所以用深度内参 fy
//     换算：f_px = fy_depth * 768 / depthHeight（fx/fy 近等，
//     与报告传 ARKit fx 的口径差 <1%，锚定尺度会吸收）。
enum DepthPro2Config {
    static let modelName = "DepthPro2S"
    static let inputWidth = 768
    static let inputHeight = 1024
    /// 锚定残差中位 AbsRel 上限：超了整帧不补
    static let maxResidualMedianAbsRel: Float = 0.10
    /// 锚定尺度（预测/激光）允许区间：偏离 1 超过 ±50% 拦截
    static let scaleRange: ClosedRange<Float> = 0.5...1.5
    /// 补洞限深（米）：>5m 模型远端压缩严重，报告明说不补
    static let minDepth: Float = 0.2
    static let maxDepth: Float = 5.0
    /// conf==2 锚点下限：太少尺度估不稳，宁可不补
    static let minAnchorPixels = 2000
    /// 估算层显示色（紫）：与可信度三档绿/黄/红、真彩都分得开
    static let displayColor = SIMD3<UInt8>(190, 90, 255)
}

extension MeshStore {
    /// 估算层快照（3D 显示/单独导出用；代数对不上返回空，不跨扫描拼）
    func depthFillSnapshot() -> [DepthFillPoint] {
        lock.lock(); defer { lock.unlock() }
        guard depthFillGeneration == dataGeneration else { return [] }
        return depthFillPointsStorage
    }

    func clearDepthFill() {
        lock.lock()
        depthFillPointsStorage.removeAll()
        depthFillGeneration = -1
        lock.unlock()
        DispatchQueue.main.async {
            self.depthFillPointCount = 0
            self.depthFillStatus = "补洞估算层：已清除"
        }
    }

    /// 手动补一帧（设置页按钮调）：单飞；扫描中不跑（和实时扫描抢
    /// ANE/GPU 还会让位姿/关键帧对不上，补洞定位就是扫后单帧）。
    func runDepthFill() {
        guard !SharedARSession.shared.isScanningNow else {
            setDepthFillStatus("补洞：先停止扫描再补（扫后单帧，不和实时扫描抢算力）")
            return
        }
        lock.lock()
        guard !depthFillRunning else { lock.unlock(); return }
        depthFillRunning = true
        let generation = dataGeneration
        lock.unlock()
        DispatchQueue.main.async {
            self.depthFillBusy = true
            self.depthFillStatus = "补洞：正在用最新关键帧推理（单帧，期间别开始扫描）…"
        }
        depthFillQueue.async { [weak self] in
            self?.performDepthFill(generation: generation)
        }
    }

    private func setDepthFillStatus(_ text: String) {
        DispatchQueue.main.async { self.depthFillStatus = text }
    }

    /// 收尾：清 busy、发状态；points 非 nil 时整层替换（成功才替换，
    /// 拦截/失败保留旧层并在状态里明说，不假装补了）。
    private func finishDepthFill(generation: Int, points: [DepthFillPoint]?,
                                 status: String) {
        lock.lock()
        depthFillRunning = false
        var stored = false
        if let points, generation == dataGeneration {
            depthFillPointsStorage = points
            depthFillGeneration = generation
            stored = true
        }
        let count = depthFillGeneration == dataGeneration
            ? depthFillPointsStorage.count : 0
        lock.unlock()
        DispatchQueue.main.async {
            self.depthFillBusy = false
            self.depthFillPointCount = count
            self.depthFillStatus = (points != nil && !stored)
                ? "补洞：扫描数据已变，本次结果已丢弃" : status
        }
    }

    private static func residentMemoryMB() -> Double {
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(
            MemoryLayout<mach_task_basic_info>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO),
                          $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return -1 }
        return Double(info.resident_size) / (1024 * 1024)
    }

    /// 懒加载模型（同 YOLO 双查找）。只在 depthFillQueue 上调。
    private func loadDepthFillModel() -> MLModel? {
        if let depthFillModelStorage { return depthFillModelStorage }
        let config = MLModelConfiguration()
        // 补洞时已停扫，GPU 空着；全开换单帧速度（真机验发热/内存）
        config.computeUnits = .cpuAndGPU // 官方导出包建议，ANE 大尺寸可能建不起来
        var url = Bundle.main.url(forResource: DepthPro2Config.modelName,
                                  withExtension: "mlmodelc")
        if url == nil, let package = Bundle.main.url(
            forResource: DepthPro2Config.modelName, withExtension: "mlpackage") {
            url = try? MLModel.compileModel(at: package)
        }
        guard let url,
              let model = try? MLModel(contentsOf: url, configuration: config)
        else { return nil }
        depthFillModelStorage = model
        return model
    }
    private static func median(_ values: [Float]) -> Float {
        guard !values.isEmpty else { return .nan }
        let sorted = values.sorted()
        let mid = sorted.count / 2
        return sorted.count % 2 == 1
            ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
    }

    /// 融合关键帧照片（传感器横版 JPEG）顺时针转正、缩放成模型输入
    /// 竖版 768x1024 BGRA。转正口径同 YOLO/报告（传感器横图顺时针
    /// 90 度正立）；融合图长边 <=1280 且不裁剪，宽高比与 3:4 一致，
    /// 缩放不拉伸。返回的 buffer 同时当补出点的取色源。
    private static func portraitInputBuffer(from frame: FusionKeyframe)
        -> CVPixelBuffer? {
        guard let image = UIImage(data: frame.imageJPEG),
              let cgImage = image.cgImage else { return nil }
        var ciImage = CIImage(cgImage: cgImage)
        if cgImage.width > cgImage.height {
            ciImage = ciImage.oriented(.right)
        }
        let extent = ciImage.extent
        guard extent.width > 0, extent.height > 0,
              extent.width.isFinite, extent.height.isFinite else { return nil }
        let scaled = ciImage
            .transformed(by: CGAffineTransform(translationX: -extent.origin.x,
                                               y: -extent.origin.y))
            .transformed(by: CGAffineTransform(
                scaleX: CGFloat(DepthPro2Config.inputWidth) / extent.width,
                y: CGFloat(DepthPro2Config.inputHeight) / extent.height))
        let canvas = CGRect(x: 0, y: 0, width: DepthPro2Config.inputWidth,
                            height: DepthPro2Config.inputHeight)
        var buffer: CVPixelBuffer?
        let attributes: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any],
        ]
        guard CVPixelBufferCreate(kCFAllocatorDefault,
                                  DepthPro2Config.inputWidth,
                                  DepthPro2Config.inputHeight,
                                  kCVPixelFormatType_32BGRA,
                                  attributes as CFDictionary, &buffer)
                == kCVReturnSuccess, let buffer else { return nil }
        CIContext(options: [.cacheIntermediates: false])
            .render(scaled.cropped(to: canvas), to: buffer)
        return buffer
    }

    /// 组装模型输入：官方导出包输入 frame 为 FLOAT16 NCHW
    /// (1,3,1024,768) RGB [0,1]，归一化在图内；fx 不进包，
    /// 包外公式 depth = f_px / (768 * inverse_depth) 用。
    private static func makeInputs(model: MLModel, buffer: CVPixelBuffer,
                                   focalPixels: Float)
        -> (provider: MLFeatureProvider, focalProvided: Bool)? {
        let w = DepthPro2Config.inputWidth, h = DepthPro2Config.inputHeight
        guard let array = try? MLMultiArray(
            shape: [1, 3, NSNumber(value: h), NSNumber(value: w)],
            dataType: .float16) else { return nil }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        let plane = w * h
        let ptr = array.dataPointer.bindMemory(to: Float16.self, capacity: 3 * plane)
        for y in 0..<h {
            let row = base.advanced(by: y * rowBytes)
                .bindMemory(to: UInt8.self, capacity: w * 4)
            for x in 0..<w {
                let i = y * w + x
                ptr[i] = Float16(Float(row[x * 4 + 2]) / 255)           // R
                ptr[plane + i] = Float16(Float(row[x * 4 + 1]) / 255)   // G
                ptr[2 * plane + i] = Float16(Float(row[x * 4]) / 255)   // B
            }
        }
        let name = model.modelDescription.inputDescriptionsByName.keys.first ?? "frame"
        guard let provider = try? MLDictionaryFeatureProvider(
            dictionary: [name: MLFeatureValue(multiArray: array)])
        else { return nil }
        return (provider, true)
    }

    /// 从输出里挑深度图：元素最多的 multiArray，末两维（或 NHWC 的
    /// 中间两维）是 HxW。读成紧凑 [Float]（行优先，左上原点）。
    private static func readDepthOutput(_ output: MLFeatureProvider, focalPixels: Float)
        -> (values: [Float], width: Int, height: Int)? {
        var best: MLMultiArray?
        var bestCount = 0
        for name in output.featureNames {
            guard let array = output.featureValue(for: name)?.multiArrayValue
            else { continue }
            let count = array.shape.reduce(1) { $0 * $1.intValue }
            if count > bestCount { bestCount = count; best = array }
        }
        guard let array = best else { return nil }
        let dims = array.shape.map { $0.intValue }
        let strides = array.strides.map { $0.intValue }
        guard dims.count >= 2, strides.count == dims.count else { return nil }
        // NHWC 单通道 [1,H,W,1] 与 NCHW [1,1,H,W] / [H,W] 分开认
        let hDim: Int, wDim: Int
        if dims.count >= 3, dims[dims.count - 1] == 1, dims[dims.count - 3] > 1 {
            hDim = dims.count - 3; wDim = dims.count - 2
        } else {
            hDim = dims.count - 2; wDim = dims.count - 1
        }
        let height = dims[hDim], width = dims[wDim]
        guard width >= 64, height >= 64 else { return nil }
        var values = [Float](repeating: .nan, count: width * height)
        let hStride = strides[hDim], wStride = strides[wDim]
        switch array.dataType {
        case .float32:
            let pointer = array.dataPointer.bindMemory(
                to: Float.self, capacity: bestCount)
            for y in 0..<height {
                for x in 0..<width {
                    values[y * width + x] = pointer[y * hStride + x * wStride]
                }
            }
        case .float16:
            let pointer = array.dataPointer.bindMemory(
                to: Float16.self, capacity: bestCount)
            for y in 0..<height {
                for x in 0..<width {
                    values[y * width + x] = Float(pointer[y * hStride + x * wStride])
                }
            }
        case .double:
            let pointer = array.dataPointer.bindMemory(
                to: Double.self, capacity: bestCount)
            for y in 0..<height {
                for x in 0..<width {
                    values[y * width + x] = Float(pointer[y * hStride + x * wStride])
                }
            }
        default:
            return nil
        }
        // 输出是焦距归一化逆深度：depth = f_px / (768 * inverse_depth)
        for i in values.indices {
            let inv = values[i]
            values[i] = (inv.isFinite && inv > 0)
                ? focalPixels / (Float(DepthPro2Config.inputWidth) * inv) : .nan
        }
        return (values, width, height)
    }

    /// 预测深度双线性采样（竖版归一化坐标，左上原点）
    private static func sampleDepth(_ depth: (values: [Float], width: Int, height: Int),
                                    portraitX: Float, portraitY: Float) -> Float {
        let fx = min(max(portraitX * Float(depth.width) - 0.5, 0),
                     Float(depth.width - 1))
        let fy = min(max(portraitY * Float(depth.height) - 0.5, 0),
                     Float(depth.height - 1))
        let x0 = Int(fx), y0 = Int(fy)
        let x1 = min(x0 + 1, depth.width - 1), y1 = min(y0 + 1, depth.height - 1)
        let tx = fx - Float(x0), ty = fy - Float(y0)
        let v00 = depth.values[y0 * depth.width + x0]
        let v10 = depth.values[y0 * depth.width + x1]
        let v01 = depth.values[y1 * depth.width + x0]
        let v11 = depth.values[y1 * depth.width + x1]
        return (v00 * (1 - tx) + v10 * tx) * (1 - ty)
            + (v01 * (1 - tx) + v11 * tx) * ty
    }

    private func performDepthFill(generation: Int) {
        let started = CFAbsoluteTimeGetCurrent()
        let memoryBefore = Self.residentMemoryMB()
        func elapsedText(inference: Double?) -> String {
            let total = CFAbsoluteTimeGetCurrent() - started
            let memoryAfter = Self.residentMemoryMB()
            var text = String(format: "总耗时 %.1f 秒", total)
            if let inference {
                text += String(format: "（推理 %.1f 秒）", inference)
            }
            if memoryBefore >= 0, memoryAfter >= 0 {
                text += String(format: " · 内存 %.0f→%.0fMB（+%.0fMB）",
                               memoryBefore, memoryAfter,
                               max(0, memoryAfter - memoryBefore))
            }
            return text
        }
        func fail(_ message: String, inference: Double? = nil) {
            let kept = depthFillSnapshot().count
            finishDepthFill(generation: generation, points: nil,
                            status: message + " · " + elapsedText(inference: inference)
                                + (kept > 0 ? " · 旧估算层保留 \(kept) 点" : ""))
        }

        // 等在途深度处理跑完，最新关键帧才完整（同保存/开 3D 页口径）
        waitForPendingDepthProcessing()
        guard currentGeneration == generation else {
            fail("补洞：扫描数据已变，本次已取消"); return
        }
        guard let frame = fusionSnapshot().last else {
            fail("补洞：还没有融合关键帧，先扫一圈再补"); return
        }
        guard frame.depthWidth > 0, frame.depthHeight > 0,
              frame.depths.count == frame.depthWidth * frame.depthHeight,
              frame.confidences.count == frame.depths.count,
              frame.fx > 0, frame.fy > 0 else {
            fail("补洞：最新关键帧深度数据不完整，已取消"); return
        }
        guard let model = loadDepthFillModel() else {
            fail("补洞：模型 \(DepthPro2Config.modelName) 未找到或加载失败"
                 + "（确认 .mlpackage 已放工程根并登记进工程）")
            return
        }
        guard let buffer = Self.portraitInputBuffer(from: frame) else {
            fail("补洞：关键帧照片解码失败，已取消"); return
        }
        // 竖版水平焦距：传感器竖直焦距 fy 换算到 768 宽（见假设 4）
        let focalPixels = frame.fy * Float(DepthPro2Config.inputWidth)
            / Float(frame.depthHeight)
        guard let inputs = Self.makeInputs(model: model, buffer: buffer,
                                           focalPixels: focalPixels) else {
            fail("补洞：模型输入组装失败（找不到图像输入，核对导出接口）")
            return
        }
        let inferenceStarted = CFAbsoluteTimeGetCurrent()
        let output: MLFeatureProvider
        do {
            output = try model.prediction(from: inputs.provider)
        } catch {
            fail("补洞：推理失败：\(error.localizedDescription)",
                 inference: CFAbsoluteTimeGetCurrent() - inferenceStarted)
            return
        }
        let inferenceSeconds = CFAbsoluteTimeGetCurrent() - inferenceStarted
        guard let predicted = Self.readDepthOutput(output, focalPixels: focalPixels) else {
            fail("补洞：模型输出认不出深度图（核对输出形状/类型）",
                 inference: inferenceSeconds)
            return
        }

        // 预测采样到激光深度网格：传感器归一化 (xs,ys) -> 竖版
        // (1-ys, xs)，与 YOLO 坐标链/报告转正口径一致
        let dw = frame.depthWidth, dh = frame.depthHeight
        var predGrid = [Float](repeating: .nan, count: dw * dh)
        for v in 0..<dh {
            let portraitX = 1 - (Float(v) + 0.5) / Float(dh)
            for u in 0..<dw {
                let portraitY = (Float(u) + 0.5) / Float(dw)
                predGrid[v * dw + u] = Self.sampleDepth(
                    predicted, portraitX: portraitX, portraitY: portraitY)
            }
        }

        // 激光锚定：conf==2 且激光在限深内的像素，深度比中位数定尺度
        var ratios: [Float] = []
        var anchorPairs: [(pred: Float, laser: Float)] = []
        ratios.reserveCapacity(dw * dh / 2)
        for index in 0..<(dw * dh) where frame.confidences[index] >= 2 {
            let laser = frame.depths[index]
            let pred = predGrid[index]
            guard laser.isFinite, pred.isFinite, pred > 0,
                  laser >= DepthPro2Config.minDepth,
                  laser <= DepthPro2Config.maxDepth else { continue }
            ratios.append(pred / laser)
            anchorPairs.append((pred, laser))
        }
        guard anchorPairs.count >= DepthPro2Config.minAnchorPixels else {
            fail("补洞拦截：高置信锚点只有 \(anchorPairs.count) 个"
                 + "（需 ≥\(DepthPro2Config.minAnchorPixels)），尺度估不稳，未补",
                 inference: inferenceSeconds)
            return
        }
        let scale = Self.median(ratios)
        guard scale.isFinite, DepthPro2Config.scaleRange.contains(scale) else {
            fail(String(format: "补洞拦截：锚定尺度 %.2f 偏离 1 超过 ±50%%，"
                                + "这帧模型尺度异常，未补", scale),
                 inference: inferenceSeconds)
            return
        }
        let residuals = anchorPairs.map { abs($0.pred / scale - $0.laser) / $0.laser }
        let residualMedian = Self.median(residuals)
        guard residualMedian.isFinite,
              residualMedian <= DepthPro2Config.maxResidualMedianAbsRel else {
            fail(String(format: "补洞拦截：锚定残差中位 %.1f%% 超过 10%%，"
                                + "这帧形状对不上激光，未补",
                        residualMedian * 100),
                 inference: inferenceSeconds)
            return
        }

        // 补 conf<2 区：锚定深度限深内才出点，反投影用关键帧内参/位姿
        // （与稠密点云同一公式）；颜色取模型输入图同位置真彩
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        let colorBase = CVPixelBufferGetBaseAddress(buffer)
        let colorRowBytes = CVPixelBufferGetBytesPerRow(buffer)
        var points: [DepthFillPoint] = []
        var filledConf0 = 0, filledConf1 = 0
        for v in 0..<dh {
            for u in 0..<dw {
                let index = v * dw + u
                let confidence = frame.confidences[index]
                guard confidence < 2 else { continue }
                let depth = predGrid[index] / scale
                guard depth.isFinite,
                      depth >= DepthPro2Config.minDepth,
                      depth <= DepthPro2Config.maxDepth else { continue }
                let cam = SIMD3<Float>(
                    (Float(u) + 0.5 - frame.cx) / frame.fx * depth,
                    -(Float(v) + 0.5 - frame.cy) / frame.fy * depth,
                    -depth)
                let world4 = frame.transform * SIMD4<Float>(cam, 1)
                var color = SIMD3<UInt8>(190, 90, 255)
                if let colorBase {
                    let px = min(DepthPro2Config.inputWidth - 1,
                                 Int((1 - (Float(v) + 0.5) / Float(dh))
                                     * Float(DepthPro2Config.inputWidth)))
                    let py = min(DepthPro2Config.inputHeight - 1,
                                 Int((Float(u) + 0.5) / Float(dw)
                                     * Float(DepthPro2Config.inputHeight)))
                    let offset = py * colorRowBytes + px * 4
                    let bytes = colorBase.advanced(by: offset)
                        .assumingMemoryBound(to: UInt8.self)
                    color = SIMD3<UInt8>(bytes[2], bytes[1], bytes[0])
                }
                points.append(DepthFillPoint(
                    position: SIMD3<Float>(world4.x, world4.y, world4.z),
                    color: color, confidence: confidence))
                if confidence == 0 { filledConf0 += 1 } else { filledConf1 += 1 }
            }
        }
        CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
        guard !points.isEmpty else {
            fail("补洞：这帧低置信区没有可补的点（限深 5m 内），未补",
                 inference: inferenceSeconds)
            return
        }
        var status = "补洞估算层：\(points.count) 点"
            + "（conf0 \(filledConf0) · conf1 \(filledConf1)）"
            + String(format: " · 锚定尺度 %.2f · 残差中位 %.1f%%",
                     scale, residualMedian * 100)
            + " · 锚点 \(anchorPairs.count) 个"
        if !inputs.focalProvided {
            status += " · 模型无焦距输入（按无 f_px 包跑）"
        }
        status += " · " + elapsedText(inference: inferenceSeconds)
        status += " · 估算层不进尺寸/默认导出，3D 稠密档紫色显示"
        finishDepthFill(generation: generation, points: points, status: status)
    }
}

/// 顶层别名：调用方写 LiveDensePoint 或 MeshStore.LiveDensePoint 都行
typealias LiveDensePoint = MeshStore.LiveDensePoint
