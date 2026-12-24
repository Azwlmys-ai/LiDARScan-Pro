import Combine
import CoreImage
import Foundation
import SceneKit
import simd
import SwiftUI
import UIKit

/// 扫完自动成像：有 RGB-D 融合关键帧时默认「融合」（激光雷达深度面片
/// 贴同帧照片，见 FusionModelBuilder），没有就默认稠密深度点云
///（2026-12-12 实看：默认实心粗网格只剩一小团碎片，用户以为稠密没做），
/// 可切稠密/实心/线框；扫物件可按半径裁剪，免得茶壶被柜子架子淹没。
/// 每档按自己数据重新取景。融合生成失败一律回退稠密点云并在状态行说明，
/// 不黑屏；AR 侧复用同一生成器（见 ARFusionModel），不另写一份几何。
struct ModelViewerView: View {
    @ObservedObject var meshStore: MeshStore
    let trajectoryStore: TrajectoryStore
    var withColor: Bool
    /// 可信度着色（设置页开关）：稠密档三档色，见 MeshStore.confidenceSnapshot
    var confidenceColoring: Bool = false
    @Environment(\.dismiss) private var dismiss
    /// 0 实心 / 1 线框 / 2 稠密 / 3 融合 / 4 精细（TSDF，手动生成，不写偏好）
    @State private var displayMode: Int
    /// 用户亲手切过档就没有默认档什么事了（见 onAppear 的在途帧复核）
    @State private var displayModePicked = false
    @State private var insideView = false
    /// 范围裁剪半径（米，0=全部）。扫物件默认 1 米，扫房间默认全部。
    @State private var cropRadius: Float
    @State private var drawnText = ""

    init(meshStore: MeshStore, trajectoryStore: TrajectoryStore, withColor: Bool,
         confidenceColoring: Bool = false) {
        _meshStore = ObservedObject(wrappedValue: meshStore)
        self.trajectoryStore = trajectoryStore
        self.withColor = withColor
        self.confidenceColoring = confidenceColoring
        // 恢复显示偏好，但按本轮真有的数据兜底：偏好融合却无融合帧、
        // 偏好稠密却无稠密点、偏好实心/线框却无网格，一律回退有数据的
        // 一档，不打开空白。回退不写偏好，下轮数据齐了仍按用户偏好开。
        let storedMode = AppPreferences.currentModelDisplayMode
        let hasFusion = meshStore.fusionFrameCount > 0
        let hasDense = meshStore.densePointCount > 0
        let fallbackMode = hasFusion ? 3 : (hasDense ? 2 : 0)
        let restoredMode: Int
        switch storedMode {
        case .some(3): restoredMode = hasFusion ? 3 : fallbackMode
        case .some(2): restoredMode = hasDense ? 2 : fallbackMode
        case .some(0), .some(1):
            restoredMode = meshStore.pointCount > 0 ? (storedMode ?? fallbackMode) : fallbackMode
        default: restoredMode = fallbackMode
        }
        _displayMode = State(initialValue: restoredMode)
        // 偏好非融合 = 用户亲手定过，在途融合帧到了也不抢档；偏好融合
        // 或无偏好才允许 onAppear 等到在途首帧后切融合
        _displayModePicked = State(initialValue: storedMode != nil && storedMode != 3)
        _insideView = State(initialValue: AppPreferences.currentModelInsideView)
        _cropRadius = State(initialValue: AppPreferences.currentModelCropRadius
                            ?? (meshStore.scanMode == .object ? 1.0 : 0))
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                if meshStore.pointCount == 0 && meshStore.densePointCount == 0 && meshStore.fusionFrameCount == 0 {
                    ContentUnavailableView("还没有扫描数据", systemImage: "cube",
                                           description: Text("先扫一圈再来看 3D 模型"))
                } else {
                    if displayMode == 4 {
                        FineModelView(meshStore: meshStore, trajectoryStore: trajectoryStore)
                    } else {
                        Model3DView(meshStore: meshStore, trajectoryStore: trajectoryStore,
                                    withColor: withColor, displayMode: displayMode,
                                    insideView: insideView, cropRadius: cropRadius,
                                    confidenceColoring: confidenceColoring,
                                    onDrawn: { drawnText = $0 })
                    }
                }
                VStack(spacing: 8) {
                    // 四档占满一行（再和视角/状态挤一行会在小屏上溢出）；
                    // 状态行单独一行，融合的帧数/面片数/回退原因才看得全
                    Picker("显示", selection: Binding(
                        get: { displayMode },
                        set: { displayMode = $0; displayModePicked = true
                               // 精细档不写偏好：生成是重活，重开页面不该自动落到这档
                               if $0 != 4 { AppPreferences.currentModelDisplayMode = $0 } })) {
                        Text("精细").tag(4)
                        Text("融合").tag(3)
                        Text("稠密").tag(2)
                        Text("实心").tag(0)
                        Text("线框").tag(1)
                    }
                    .pickerStyle(.segmented)
                    if displayMode != 4 {
                    HStack(spacing: 8) {
                        Text("范围").font(.footnote).foregroundColor(.secondary)
                        Picker("范围", selection: $cropRadius) {
                            Text("全部").tag(Float(0))
                            Text("2米").tag(Float(2))
                            Text("1米").tag(Float(1))
                            Text("0.5米").tag(Float(0.5))
                        }
                        .pickerStyle(.segmented)
                    }
                    HStack(spacing: 8) {
                        Text(drawnText).font(.footnote).foregroundColor(.secondary)
                        Spacer()
                        if meshStore.scanMode == .room {
                            Picker("视角", selection: $insideView) {
                                Text("屋外").tag(false)
                                Text("屋内").tag(true)
                            }
                            .pickerStyle(.segmented)
                            .frame(width: 120)
                        }
                    }
                    }
                    if confidenceColoring && displayMode == 2 {
                        Text("可信度：绿=实测（多帧看见无矛盾）· 黄=估算（少帧/少量矛盾）· 红=猜测（矛盾多或跟踪失效时段出生）")
                            .font(.caption2).foregroundColor(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    if meshStore.depthFillPointCount > 0 && displayMode == 2 {
                        Text("紫点 = Depth Pro 2 补洞估算层（\(meshStore.depthFillPointCount) 点，激光锚定尺度）；不是实测，不进尺寸与默认导出")
                            .font(.caption2).foregroundColor(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    if displayMode == 3 {
                        Text("融合：激光雷达几何＋照片贴图（推断生成）；稠密点云为原始实测")
                            .font(.caption2).foregroundColor(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
                .padding()
            }
            .navigationTitle("3D 模型")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") { dismiss() }
                }
            }
            .onAppear {
                // 点停止那一刻首帧融合可能还在后台编码照片，init 读到的
                // 帧数是 0、默认档会定成稠密。等在途处理跑完再复核一次：
                // 用户没亲手切过档且真有融合帧，就切到融合（3D 视图的
                // 初始加载同样先排空在途帧，快照里必有这一帧）。
                guard displayMode != 3 else { return }
                let store = meshStore
                DispatchQueue.global(qos: .userInitiated).async {
                    store.waitForPendingDepthProcessing()
                    let hasFusion = !store.fusionSnapshot().isEmpty
                    DispatchQueue.main.async {
                        if hasFusion && !displayModePicked { displayMode = 3 }
                    }
                }
            }
            .onChange(of: cropRadius) { _, value in AppPreferences.currentModelCropRadius = value }
            .onChange(of: insideView) { _, value in AppPreferences.currentModelInsideView = value }
        }
    }
}

/// SCNView 封装：档位/范围/视角一变就按当前数据整场重建并重新取景
///（旧版切稠密只换节点，相机还按过滤后粗网格算，偏心又太小）。
///
/// M2 线程边界：初始快照（dense/mesh/colors）、裁剪圆心、裁剪、稳健
/// 包围盒等数组准备全在 Coordinator 的串行后台队列；主线程只建
/// SCNGeometry/SCNScene/相机并挂接、回写 SwiftUI 状态。每次选择发一个
/// 请求代数（挂接前再复核 key），旧异步结果一律丢弃，不覆盖新选择；
/// 数据还没加载完时切档/范围/视角只记录最新选择，加载完按最新选择建。
struct Model3DView: UIViewRepresentable {
    let meshStore: MeshStore
    var trajectoryStore: TrajectoryStore? = nil
    let withColor: Bool
    let displayMode: Int
    let insideView: Bool
    let cropRadius: Float
    var confidenceColoring: Bool = false
    let onDrawn: (String) -> Void

    /// 一次显示选择（档位/视角/范围）。后台准备只认捕获的这一份，
    /// 不回读 representable 当前值，免得准备到一半选择又变了、拼出一场混搭。
    struct Selection: Equatable {
        let displayMode: Int
        let insideView: Bool
        let cropRadius: Float
        var confidenceColoring: Bool = false
        var key: String { "\(displayMode)-\(insideView)-\(cropRadius)-\(confidenceColoring)" }
    }

    /// 打开时取一次的源数据快照（后台取，之后只读；数组是值类型，
    /// 传给后台任务是 COW 共享，不整份拷贝）。
    struct SourceData {
        let generation: Int
        let denseVertices: [SIMD3<Float>]
        let denseColors: [SIMD3<UInt8>]
        /// 可信度三档色（与 denseVertices 一一对应）+ 三档计数文字
        let denseTierColors: [SIMD3<UInt8>]
        let tierText: String
        let meshVertices: [SIMD3<Float>]
        let meshNormals: [SIMD3<Float>]
        let meshFaces: [UInt32]
        let meshColors: [SIMD3<UInt8>]?
        /// 同一代数取的 RGB-D 融合关键帧（采集侧上限 64 帧；
        /// 融合模型生成器再等距抽到 32 帧封顶，见 FusionModelBuilder）
        let fusionFrames: [FusionKeyframe]
        /// Depth Pro 2 补洞估算层顶点（同代数取；稠密档紫色叠加，
        /// 不进包围盒取景以外的任何真值口径，计数单独明说）
        var estimateVertices: [SIMD3<Float>] = []
    }

    enum PreparedGeometry {
        case dense(vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>])
        case mesh(vertices: [SIMD3<Float>], faces: [UInt32],
                  colors: [SIMD3<UInt8>]?, normals: [SIMD3<Float>])
        /// 融合：后台已按帧分组并摊平的顶点/UV/索引，主线程只建 SceneKit
        case fusion(groups: [FusionModelBuilder.TextureGroup])
        /// 精细纹理图集（2026-12-15 第 1 项）：复用本页取景/网格/相机
        case fineTextured(FineTextureAtlas)
    }

    /// 后台准备完的一场：裁好的数组 + 包围盒 + 取景要用的标量。
    /// 主线程拿到不再做裁剪/包围盒，只剩建几何/场景/相机
    ///（points/modelMesh 里把数组摊平成 Data 那步是几何构造本身，仍在主线程）。
    struct Prepared {
        let geometry: PreparedGeometry
        let drawnText: String
        let minP: SIMD3<Float>
        let maxP: SIMD3<Float>
        let selection: Selection
        let scanMode: ScanMode
        let cameraPosition: SIMD3<Float>?
    }

    private var selection: Selection {
        Selection(displayMode: displayMode, insideView: insideView, cropRadius: cropRadius,
                  confidenceColoring: confidenceColoring)
    }

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView(frame: .zero)
        view.backgroundColor = UIColor(white: 0.12, alpha: 1)
        view.allowsCameraControl = true
        view.isPlaying = true
        let scene = SCNScene()
        scene.background.contents = UIColor(white: 0.12, alpha: 1)
        view.scene = scene
        let c = context.coordinator
        c.latestSelection = selection
        c.latestKey = selection.key
        c.onDrawn = onDrawn
        // 不在 makeUIView 里同步改 SwiftUI 状态；先排这条再开加载，
        // 保证“正在加载…”不会排到加载结果后面去
        let callback = onDrawn
        DispatchQueue.main.async { callback("正在加载…") }
        startInitialLoad(view, c)
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        let c = context.coordinator
        c.onDrawn = onDrawn
        let newSelection = selection
        guard c.latestKey != newSelection.key else { return }
        c.latestSelection = newSelection
        c.latestKey = newSelection.key
        // 数据未加载完：只记最新选择/key，加载完成时按它建；
        // 这里不取数、也不同步碰 SwiftUI 状态（onDrawn 一律走 main async）
        guard c.source != nil else { return }
        requestRebuild(view, c)
    }

    /// 初始 dense/mesh/colors 快照在后台取（大扫描合并+取色是秒级重活，
    /// 同步做会把打开页面这一帧冻住）。
    private func startInitialLoad(_ view: SCNView, _ c: Coordinator) {
        guard !c.loadStarted else { return }
        c.loadStarted = true
        let store = meshStore
        let withColor = self.withColor
        c.workQueue.async { [weak view] in
            // 先等在途深度处理跑完：停止扫描立刻开页时，最后一帧的融合
            // 照片可能还在编码，不等就会快照缺帧（甚至一帧都没有）
            store.waitForPendingDepthProcessing()
            // 数据只取一次缓存：网格不过滤环境（按分类砍会成悬空碎片；
            // 物件隔离靠范围裁剪，不再另设“只看物件”开关）。
            // 三次取数之间若被清空重扫（代数变了）就整份重取，
            // 免得稠密/网格/颜色跨两轮扫描拼在一起。
            // 跟踪失效/长间断时段（可信度红档）：全无效多半是关了记录朝向，
            // 那时不拿它判点，免得整团误红
            let samples = self.trajectoryStore?.snapshot().samples ?? []
            var unreliable: [(TimeInterval, TimeInterval)] = []
            if samples.contains(where: { $0.orientationValid }) {
                var start: TimeInterval?
                for (a, b) in zip(samples, samples.dropFirst()) {
                    if !a.orientationValid, start == nil { start = a.timestamp }
                    if a.orientationValid, let s = start {
                        unreliable.append((s - 1, a.timestamp + 1)); start = nil
                    }
                    if b.timestamp - a.timestamp > 2 {
                        unreliable.append((a.timestamp, b.timestamp))
                    }
                }
                if let s = start, let last = samples.last {
                    unreliable.append((s - 1, last.timestamp + 1))
                }
            }
            var source: SourceData?
            while view != nil, source == nil {
                let generation = store.currentGeneration
                let dense = store.confidenceSnapshot(maxPoints: MeshStore.denseDisplayCap,
                                                     unreliable: unreliable)
                let mesh = store.mergedVerticesAndFaces(includeEnvironment: true)
                let colors: [SIMD3<UInt8>]? = withColor && !mesh.vertices.isEmpty
                    ? store.colors(for: mesh.vertices) : nil
                // 融合帧和 dense/mesh 同一代数取：代数变了整份重取，
                // 不让融合模型和点云跨两轮扫描拼在一起
                let fusion = store.fusionSnapshot()
                let estimate = store.depthFillSnapshot().map { $0.position }
                if store.currentGeneration == generation {
                    source = SourceData(generation: generation,
                                        denseVertices: dense.vertices, denseColors: dense.colors,
                                        denseTierColors: dense.tierColors,
                                        tierText: "实测 \(dense.measured) · 估算 \(dense.estimated) · 猜测 \(dense.guessed)",
                                        meshVertices: mesh.vertices, meshNormals: mesh.normals,
                                        meshFaces: mesh.faces, meshColors: colors,
                                        fusionFrames: fusion,
                                        estimateVertices: estimate)
                }
            }
            guard let source else { return }
            DispatchQueue.main.async { [weak view] in
                guard let view else { return }
                c.source = source
                // 加载期间可能已切过档/范围/视角：requestRebuild 只认
                // coordinator 里记录的最新选择，不是打开时那份
                self.requestRebuild(view, c)
            }
        }
    }

    /// 按 coordinator 记录的最新选择发一次后台准备。只认 latestSelection，
    /// 不认 self 当前档位——加载完成回调里的 self 是打开时那份 representable。
    /// 旧场景先留着看，新一场准备好才整场换上。
    private func requestRebuild(_ view: SCNView, _ c: Coordinator) {
        guard let source = c.source, let selection = c.latestSelection else { return }
        let request = c.nextRequest()
        let key = selection.key
        // 标量在主线程先读好（都是加锁的短读）：后台不碰 ARFrame / MeshStore
        let scanMode = meshStore.scanMode
        let focusPoint = meshStore.scanFocusPoint
        var cameraPosition: SIMD3<Float>?
        if let raw = meshStore.latestFrame()?.camera.transform {
            let t = meshStore.correctedCameraTransform(raw: raw)
            cameraPosition = SIMD3<Float>(t.columns.3.x, t.columns.3.y, t.columns.3.z)
        }
        let statusCallback = c.onDrawn
        c.workQueue.async { [weak view] in
            // 排队期间已被新选择取代：整份不算；算到一半被取代则在挂接前丢弃
            guard view != nil, c.isCurrent(request) else { return }
            // 融合模型整页只生成一次并缓存（串行队列内访问，见 FusionModelCache）：
            // 切范围/视角只重裁面片，不重跑多视角选片
            var fusion: FusionModelBuilder.Outcome?
            if selection.displayMode == 3 {
                if c.fusionCache.outcome == nil {
                    if !source.fusionFrames.isEmpty {
                        let frameCount = source.fusionFrames.count
                        // 先排状态再生成：主队列 FIFO，「正在生成」不会排到结果后面
                        DispatchQueue.main.async {
                            if c.isCurrent(request) {
                                statusCallback?("正在生成融合模型（\(frameCount) 帧）…")
                            }
                        }
                    }
                    c.fusionCache.outcome = FusionModelBuilder.build(
                        frames: source.fusionFrames, mode: scanMode)
                }
                fusion = c.fusionCache.outcome
            }
            let prepared = Self.prepare(source: source, selection: selection,
                                        focusPoint: focusPoint, scanMode: scanMode,
                                        cameraPosition: cameraPosition, fusion: fusion)
            DispatchQueue.main.async { [weak view] in
                guard let view, c.isCurrent(request), c.latestKey == key else { return }
                let text: String
                if let prepared {
                    Self.apply(prepared, to: view)
                    text = prepared.drawnText
                } else {
                    // 有计数但拼不出可画的场（比如网格不足 3 点又没稠密点）：
                    // 清空场景并明说，别让“正在加载…”一直挂着
                    let scene = SCNScene()
                    scene.background.contents = UIColor(white: 0.12, alpha: 1)
                    view.scene = scene
                    text = "没有可显示数据"
                }
                let callback = c.onDrawn
                DispatchQueue.main.async {
                    if c.isCurrent(request) { callback?(text) }
                }
            }
        }
    }

    /// 裁剪圆心：扫描第一帧对准点；没有或裁出来太少时退回点云中位数
    private static func cropCenter(source: SourceData, cropRadius: Float,
                                   focusPoint: SIMD3<Float>?) -> SIMD3<Float>? {
        let pts = source.denseVertices.isEmpty ? source.meshVertices : source.denseVertices
        return cropCenter(points: pts, cropRadius: cropRadius, focusPoint: focusPoint)
    }

    /// 同上，点集版（已保存融合页复用：focus 来自 manifest）
    static func cropCenter(points pts: [SIMD3<Float>], cropRadius: Float,
                           focusPoint: SIMD3<Float>?) -> SIMD3<Float>? {
        guard !pts.isEmpty else { return nil }
        if let f = focusPoint {
            let near = pts.filter { simd_distance($0, f) <= max(cropRadius, 0.5) }.count
            if near >= 50 { return f }
        }
        return median(pts)
    }

    /// 融合一场：按面片中心裁剪（裁空退全部，和稠密/网格同口径）、
    /// 稳健包围盒按面片中心算。当前页和已保存页共用；纯后台调用。
    static func fusionPrepared(model: FusionModelBuilder.Model, selection: Selection,
                               center: SIMD3<Float>?, scanMode: ScanMode,
                               cameraPosition: SIMD3<Float>?) -> Prepared? {
        var quads = model.quads
        var cropEmptied = false
        if let center, selection.cropRadius > 0 {
            let kept = quads.filter { simd_distance($0.center, center) <= selection.cropRadius }
            if kept.isEmpty { cropEmptied = true } else { quads = kept }
        }
        guard !quads.isEmpty else { return nil }
        let groups = FusionModelBuilder.textureGroups(model: model, quads: quads)
        guard !groups.isEmpty else { return nil }
        let (minP, maxP) = robustBounds(quads.map(\.center))
        var text = "融合 \(groups.count) 帧 · \(quads.count) 面片"
        if model.wasThinned { text += " · 已抽稀" }
        if cropEmptied { text += "（范围内无面片，显示全部）" }
        return Prepared(geometry: .fusion(groups: groups), drawnText: text,
                        minP: minP, maxP: maxP, selection: selection,
                        scanMode: scanMode, cameraPosition: cameraPosition)
    }

    static func median(_ pts: [SIMD3<Float>]) -> SIMD3<Float> {
        func med(_ values: [Float]) -> Float {
            let s = values.sorted()
            return s.isEmpty ? 0 : s[s.count / 2]
        }
        // 抽样算中位数，大点云不全排序三次
        let step = max(1, pts.count / 20000)
        let sample = stride(from: 0, to: pts.count, by: step).map { pts[$0] }
        return SIMD3<Float>(med(sample.map(\.x)), med(sample.map(\.y)), med(sample.map(\.z)))
    }

    /// 稳健包围盒：每轴 1%–99% 百分位，飞点不把取景撑爆
    static func robustBounds(_ pts: [SIMD3<Float>]) -> (SIMD3<Float>, SIMD3<Float>) {
        let step = max(1, pts.count / 30000)
        let sample = stride(from: 0, to: pts.count, by: step).map { pts[$0] }
        func range(_ values: [Float]) -> (Float, Float) {
            let s = values.sorted()
            guard s.count > 20 else { return (s.first ?? 0, s.last ?? 1) }
            let lo = s[Int(Float(s.count) * 0.01)]
            let hi = s[min(s.count - 1, Int(Float(s.count) * 0.99))]
            return hi > lo ? (lo, hi) : (s.first!, s.last!)
        }
        let x = range(sample.map(\.x)), y = range(sample.map(\.y)), z = range(sample.map(\.z))
        return (SIMD3<Float>(x.0, y.0, z.0), SIMD3<Float>(x.1, y.1, z.1))
    }

    /// 后台数组准备：圆心、裁剪、包围盒。纯值类型进出，不碰 SceneKit/SwiftUI。
    /// 原三档语义一字不改（网格不足时退稠密全量、裁空退全量）；融合档
    /// 生成成功走面片，无帧/数据无效/无有效面片回退稠密（再不行退网格），
    /// 状态文字带上原因，绝不黑屏装作成功。
    private static func prepare(source: SourceData, selection: Selection,
                                focusPoint: SIMD3<Float>?, scanMode: ScanMode,
                                cameraPosition: SIMD3<Float>?,
                                fusion: FusionModelBuilder.Outcome?) -> Prepared? {
        let cropRadius = selection.cropRadius
        // 稠密/网格都空、只有融合面片时，圆心退到面片中心（同已保存页）
        let center0: SIMD3<Float>?
        if cropRadius > 0 {
            center0 = cropCenter(source: source, cropRadius: cropRadius, focusPoint: focusPoint)
                ?? cropCenter(points: fusion?.model?.quads.map(\.center) ?? [],
                              cropRadius: cropRadius, focusPoint: focusPoint)
        } else {
            center0 = nil
        }
        if selection.displayMode == 3, let model = fusion?.model,
           let prepared = fusionPrepared(model: model, selection: selection, center: center0,
                                         scanMode: scanMode, cameraPosition: cameraPosition) {
            return prepared
        }
        let fallbackPrefix = selection.displayMode == 3
            ? (fusion?.failureText ?? "融合未生成") + "，已回退 · " : ""
        let geometry: PreparedGeometry
        let boundsPts: [SIMD3<Float>]
        let drawn: String
        let wantDense = (selection.displayMode == 2 || selection.displayMode == 3)
            && !source.denseVertices.isEmpty
        if wantDense {
            let palette = selection.confidenceColoring
                ? source.denseTierColors : source.denseColors
            var vs: [SIMD3<Float>] = []
            var cs: [SIMD3<UInt8>] = []
            for (i, v) in source.denseVertices.enumerated() {
                if let center0, simd_distance(v, center0) > cropRadius { continue }
                vs.append(v); cs.append(palette[i])
            }
            if vs.isEmpty { vs = source.denseVertices; cs = palette }
            // 补洞估算层紫色叠加（同裁剪口径；计数单独明说，
            // 不混进稠密实测点数）。包围盒只按实测点算，估算点
            // 若有飞点不许把取景撑爆。
            var estimateShown = 0
            for v in source.estimateVertices {
                if let center0, simd_distance(v, center0) > cropRadius { continue }
                vs.append(v); cs.append(DepthPro2Config.displayColor)
                estimateShown += 1
            }
            boundsPts = Array(vs.prefix(vs.count - estimateShown))
            drawn = fallbackPrefix + "稠密 \(vs.count - estimateShown) 点"
                + (estimateShown > 0 ? " · 估算层 \(estimateShown) 点（紫）" : "")
                + (selection.confidenceColoring ? " · " + source.tierText : "")
            geometry = .dense(vertices: vs, colors: cs)
        } else if source.meshVertices.count >= 3, source.meshFaces.count >= 3 {
            // 网格裁剪：只留面心在半径内的三角，顶点重编号
            var vs = source.meshVertices, ns = source.meshNormals, fs = source.meshFaces
            var cs = source.meshColors
            if let center0 {
                var remap: [Int: UInt32] = [:]
                var nv: [SIMD3<Float>] = [], nn: [SIMD3<Float>] = [], nf: [UInt32] = []
                var nc: [SIMD3<UInt8>] = []
                for f in 0..<(fs.count / 3) {
                    let idx = (0..<3).map { Int(fs[f * 3 + $0]) }
                    guard idx.allSatisfy({ $0 < vs.count }) else { continue }
                    let centroid = (vs[idx[0]] + vs[idx[1]] + vs[idx[2]]) / 3
                    guard simd_distance(centroid, center0) <= cropRadius else { continue }
                    for i in idx {
                        if remap[i] == nil {
                            remap[i] = UInt32(nv.count)
                            nv.append(vs[i])
                            if i < ns.count { nn.append(ns[i]) }
                            if let cs, i < cs.count { nc.append(cs[i]) }
                        }
                        nf.append(remap[i]!)
                    }
                }
                if nf.count >= 3 { vs = nv; ns = nn; fs = nf; cs = source.meshColors == nil ? nil : nc }
            }
            boundsPts = vs
            drawn = fallbackPrefix + "\(vs.count) 点 · \(fs.count / 3) 面"
            geometry = .mesh(vertices: vs, faces: fs, colors: cs, normals: ns)
        } else if !source.denseVertices.isEmpty {
            boundsPts = source.denseVertices
            var vs = source.denseVertices
            var cs = selection.confidenceColoring
                ? source.denseTierColors : source.denseColors
            for v in source.estimateVertices {
                vs.append(v); cs.append(DepthPro2Config.displayColor)
            }
            drawn = fallbackPrefix + "稠密 \(source.denseVertices.count) 点"
                + (source.estimateVertices.isEmpty ? ""
                   : " · 估算层 \(source.estimateVertices.count) 点（紫）")
                + (selection.confidenceColoring ? " · " + source.tierText : "")
            geometry = .dense(vertices: vs, colors: cs)
        } else {
            return nil
        }
        guard !boundsPts.isEmpty else { return nil }
        let (minP, maxP) = robustBounds(boundsPts)
        return Prepared(geometry: geometry, drawnText: drawn, minP: minP, maxP: maxP,
                        selection: selection, scanMode: scanMode, cameraPosition: cameraPosition)
    }

    /// 主线程挂接：建 SCNGeometry/场景/地面网格/相机，整场一次换上。
    /// 已保存融合页复用同一套取景（稳健包围盒/屋内屋外/扫描方向）。
    static func apply(_ p: Prepared, to view: SCNView) {
        let scene = SCNScene()
        scene.background.contents = UIColor(white: 0.12, alpha: 1)
        switch p.geometry {
        case .dense(let vertices, let colors):
            scene.rootNode.addChildNode(SCNNode(geometry: SCNGeometry.points(
                vertices: vertices, colors: colors, dense: true)))
        case .mesh(let vertices, let faces, let colors, let normals):
            let geometry = SCNGeometry.modelMesh(vertices: vertices, faces: faces,
                                                 colors: colors, normals: normals)
            // 恒定色降曝：lambert+双灯曾把白柜面洗成一片、黑壶打成灰
            geometry.firstMaterial?.lightingModel = .constant
            if p.selection.displayMode == 1 {
                geometry.firstMaterial?.fillMode = .lines
                geometry.firstMaterial?.emission.contents =
                    UIColor(displayP3Red: 0.2, green: 0.8, blue: 1.0, alpha: 1.0)
            }
            scene.rootNode.addChildNode(SCNNode(geometry: geometry))
        case .fusion(let groups):
            // 每帧一个几何+一张照片纹理（生成器封顶 32 帧，节点数有界）；
            // 数组后台已摊平，这里只包 Data、建源和材质
            for group in groups {
                scene.rootNode.addChildNode(SCNNode(
                    geometry: FusionModelBuilder.geometry(for: group)))
            }
        case .fineTextured(let atlas):
            scene.rootNode.addChildNode(SCNNode(
                geometry: FineTextureAtlasBuilder.geometry(for: atlas)))
        }
        let center = (p.minP + p.maxP) * 0.5
        let size = max(p.maxP.x - p.minP.x, max(p.maxP.y - p.minP.y, p.maxP.z - p.minP.z), 0.3)
        scene.rootNode.addChildNode(sceneGridNode(minP: p.minP, maxP: p.maxP, y: p.minP.y,
                                                  color: UIColor(white: 0.35, alpha: 1)))
        let cameraNode = SCNNode()
        cameraNode.camera = SCNCamera()
        cameraNode.camera?.zNear = 0.01
        cameraNode.camera?.zFar = Double(max(sceneFitDistance(minP: p.minP, maxP: p.maxP) * 4, 100))
        if p.scanMode == .room && p.selection.insideView {
            cameraNode.simdPosition = center + SIMD3<Float>(size * 0.1, size * 0.08, size * 0.1)
            cameraNode.look(at: SCNVector3(center + SIMD3<Float>(size * 0.4, -size * 0.05, -size * 0.4)))
            cameraNode.camera?.fieldOfView = 70
        } else {
            // 从扫描结束时手机所在的方向看（用户认得的正面），抬高一点；
            // 拿不到就用固定斜上方。距离按当前数据稳健包围盒算。
            var dir = simd_normalize(SIMD3<Float>(1, 0.6, 1))
            if let cam = p.cameraPosition {
                var d = cam - center
                d.y = max(d.y, simd_length(SIMD3<Float>(d.x, 0, d.z)) * 0.45)
                if simd_length(d) > 0.2 { dir = simd_normalize(d) }
            }
            cameraNode.simdPosition = center + dir * sceneFitDistance(minP: p.minP, maxP: p.maxP)
            cameraNode.look(at: SCNVector3(center))
            cameraNode.camera?.fieldOfView = 60
        }
        scene.rootNode.addChildNode(cameraNode)
        view.scene = scene
        view.pointOfView = cameraNode
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    final class Coordinator {
        /// 串行后台队列：初始快照与历次准备不并发，免大数组同时占几份内存
        let workQueue = DispatchQueue(label: "com.lidarscan.model-viewer", qos: .userInitiated)
        // 以下只在主线程读写
        var source: SourceData?
        var latestSelection: Selection?
        var latestKey = ""
        var onDrawn: ((String) -> Void)?
        var loadStarted = false
        /// 融合模型缓存：只在 workQueue（串行）里读写
        let fusionCache = FusionModelCache()
        // 请求代数后台也要读（排队中的旧任务开跑前自查），单独加锁
        private let requestLock = NSLock()
        private var requestGeneration = 0

        func nextRequest() -> Int {
            requestLock.lock(); defer { requestLock.unlock() }
            requestGeneration += 1
            return requestGeneration
        }

        func isCurrent(_ request: Int) -> Bool {
            requestLock.lock(); defer { requestLock.unlock() }
            return request == requestGeneration
        }
    }
}

extension SCNGeometry {
    /// 用合并后的顶点 + 三角面 + 可选顶点颜色建实心几何；
    /// 没颜色时用青色单色（和扫描线框同色），有颜色时用顶点色（材质 diffuse 设白）。
    /// solidColor 非空时走单色材质、不带顶点色（USDZ 专用：AR Quick Look 不读顶点色，
    /// diffuse 设白会变成白模型贴系统预览的白背景，2026-12-11 真机反馈看不见）；
    /// normals 有值时一并带法线，lambert 光照才有立体感。3D 页传法线不传单色。
    static func modelMesh(vertices: [SIMD3<Float>], faces: [UInt32], colors: [SIMD3<UInt8>]?,
                          normals: [SIMD3<Float>]? = nil, solidColor: UIColor? = nil) -> SCNGeometry {
        // 顶点必须摊平成 [Float]：[SIMD3<Float>] 数组步长 16 字节（对齐填充），
        // 直接声明 dataStride 12 会从第二个顶点起全错位，模型与实际环境对不上
        //（3D 模型页和 USDZ 共用本函数，2026-12-11 真机反馈后修；写法同 PhotoMatchView）。
        var vertexFloats: [Float] = []
        vertexFloats.reserveCapacity(vertices.count * 3)
        for v in vertices { vertexFloats.append(contentsOf: [v.x, v.y, v.z]) }
        let vertexData = vertexFloats.withUnsafeBytes { Data($0) }
        let vertexSource = SCNGeometrySource(data: vertexData, semantic: .vertex,
                                             vectorCount: vertices.count, usesFloatComponents: true,
                                             componentsPerVector: 3, bytesPerComponent: 4,
                                             dataOffset: 0, dataStride: 12)
        var sources = [vertexSource]
        if let normals = normals, normals.count == vertices.count {
            // 法线同样摊平成 [Float]（SIMD3 步长 16 的坑同顶点）
            var normalFloats: [Float] = []
            normalFloats.reserveCapacity(normals.count * 3)
            for n in normals { normalFloats.append(contentsOf: [n.x, n.y, n.z]) }
            let normalData = normalFloats.withUnsafeBytes { Data($0) }
            sources.append(SCNGeometrySource(data: normalData, semantic: .normal,
                                             vectorCount: normals.count, usesFloatComponents: true,
                                             componentsPerVector: 3, bytesPerComponent: 4,
                                             dataOffset: 0, dataStride: 12))
        }
        if solidColor == nil, let colors = colors, colors.count == vertices.count {
            // 颜色源必须是 float4（每分量 4 字节、步长 16）：
            // 之前用 UInt8 三分量（步长 3）会让 Metal 顶点描述符断言崩溃——
            // "None of the attributes set bufferIndex to 19, but MTLVertexDescriptor
            // set buffer layout[19].stride(3)"，3D 页打开即闪退/冻住。
            var floats: [Float] = []
            floats.reserveCapacity(colors.count * 4)
            for c in colors {
                floats.append(Float(c.x) / 255)
                floats.append(Float(c.y) / 255)
                floats.append(Float(c.z) / 255)
                floats.append(1.0)
            }
            let colorData = floats.withUnsafeBytes { Data($0) }
            let colorSource = SCNGeometrySource(data: colorData, semantic: .color,
                                                vectorCount: colors.count, usesFloatComponents: true,
                                                componentsPerVector: 4, bytesPerComponent: 4,
                                                dataOffset: 0, dataStride: 16)
            sources.append(colorSource)
        }
        let indexData = faces.withUnsafeBytes { Data($0) }
        let element = SCNGeometryElement(data: indexData, primitiveType: .triangles,
                                         primitiveCount: faces.count / 3, bytesPerIndex: 4)
        let geometry = SCNGeometry(sources: sources, elements: [element])
        let material = SCNMaterial()
        if let solidColor = solidColor {
            material.diffuse.contents = solidColor
        } else if colors == nil {
            material.diffuse.contents = UIColor(displayP3Red: 0.2, green: 0.8, blue: 1.0, alpha: 1.0)
        } else {
            material.diffuse.contents = UIColor.white
        }
        material.lightingModel = .lambert
        // 双面：ARKit 的面朝向屋内（从外往里看背面会被剔除，模型看着像碎掉的壳）；
        // 双面后从外看是完整的房子盒子，从里看是房间内景，旋转缩放都不会穿帮
        material.isDoubleSided = true
        geometry.materials = [material]
        return geometry
    }
}

// MARK: - RGB-D 融合模型（激光雷达几何 + 同帧照片贴图）

/// 融合模型缓存盒：只许在所属串行后台队列里读写（当前页和已保存页
/// 各有一条串行队列、各一份缓存），所以不用加锁；主线程不碰它。
final class FusionModelCache {
    var outcome: FusionModelBuilder.Outcome?
}

/// 手机端 RGB-D 融合：不是给点上色，也不是高斯训练。每张关键帧的
/// sceneDepth 按步长 2 切成四边面片，几何只来自实测深度（黑茶壶
/// 没回波的地方就是没面片，绝不拿照片细节编造几何），同帧照片只当
/// 纹理贴上去；多视角重叠按世界表面格只留最佳面片，几十张深度图
/// 不全叠，避免 z-fighting 和重影。
///
/// 阈值（改之前先想清代价）：
/// - 采样：深度步长 2（256×192 深度图每帧约 1.2 万候选面片），
///   只收置信度 >= 1、有限深度，物件 0.2–3 米 / 房间 0.2–5 米。
/// - 深度断裂：四角深度差 物件 > 2.5cm+3.5%·最近深度、房间 >
///   4cm+5%·最近深度 就整片丢。橡皮膜式拉伸（茶壶边缘连到柜子）和
///   孤立飞点（碰到飞点的面片深度差必然超限）都靠这一条断开；
///   代价是真台阶/陡坡边缘会留一条缝，那是诚实的缝。
/// - 过长边：任一边 > min(物件 14cm / 房间 28cm, max(5cm, 6×该距离
///   步长足迹)) 丢；掠射角：法线与视线 cos < 0.14（约 82°）丢，
///   贴着视线拉长的面片纹理和几何都不可信。
/// - 评分：置信度 × 入射角（(0.2+0.8cos)^1.5）× 距离（1/(1+0.5d)）
///   × 画面中心程度（边缘最多扣 40%，镜头边缘畸变和深度都差）。
/// - 表面格：世界体素格 + 法线主轴/符号（薄物正反面法线相反，不会
///   互相吃掉），物件 8mm / 房间 1.6cm。比最初建议的 1cm/2.5cm 细，
///   因为步长 2 的面片在 0.5 米处只有约 6mm、1 米处约 1.1cm，格子
///   比面片粗太多会留一地窟窿；超上限时再自动加粗格子抽稀（见下）。
///   换片要比旧片高 12% 以上才换：分数相近时保先到的帧，免得相邻
///   格子逐格跳帧、贴图碎成马赛克。
/// - 硬上限 18 万面片（36 万三角）：超限先把格子 ×1.35 重新选片
///   （保覆盖均匀，不是按分数砍掉一整片区域），最多 8 轮；还超才
///   按分数确定性截断。输入帧防御性封顶 32（超了等距抽）。
/// - 扩边：面片绕中心放大 1.10–1.45 倍防缝（格子比面片粗时多扩，
///   UV 同倍放大，贴的还是照片上对应那块）。这是显示层补缝，中心和
///   朝向仍是实测，扩出的几毫米不是实测几何，所以封顶 1.45 不再多；
///   原始实测看稠密点云档。
///
/// UV 方向（上下颠倒的高发区，已核对）：SceneKit 的 texcoord 原点在
/// 图片左上、V 向下（和 OpenGL 的左下原点相反；PanoramaViewer 的
/// P7 注释同口径：v=0 是顶部、不用再翻）。深度图第 0 行是传感器
/// 画面顶部，照片保持传感器方向、行序同为自上而下，所以
/// uv = ((u+0.5)/depthWidth, (v+0.5)/depthHeight) 直接用，不做
/// 1-v（+0.5 和几何公式取像素中心一致）。纹理取 UIImage 的 cgImage
/// 原始像素，故意不理 EXIF 方向标记——UV 是按传感器坐标定的，
/// 谁把图转正谁就把贴图转歪。
///
/// 线程：build/textureGroups 纯后台（数组 + JPEG 解码探活，帧数上限
/// 32）；geometry(for:) 只在主线程建 SceneKit 对象。确定性：帧按
/// 时间戳排序、面片带流水号，字典结果一律按流水号排序后才用，
/// 同一份输入每次生成一模一样。
enum FusionModelBuilder {
    static let maxQuads = 180_000
    static let maxFrames = 32
    static let depthStep = 2

    /// 一块四边面片：角点序 a 左上 / b 右上 / c 左下 / d 右下（深度图序）
    struct Quad {
        let serial: Int
        let frameIndex: Int
        var corners: [SIMD3<Float>]
        var uvs: [SIMD2<Float>]
        let center: SIMD3<Float>
        let normal: SIMD3<Float>
        let score: Float
        let averageEdge: Float
    }

    struct Model {
        let quads: [Quad]
        /// 下标 = Quad.frameIndex；没贡献面片的帧为 nil（解码图及时释放，
        /// 32 张 1280 长边纹理全留着是上百 MB 级别）
        let textures: [CGImage?]
        /// 全模型真正贡献了面片的帧数（诊断；状态行报裁剪后实际帧数）
        let usedFrameCount: Int
        let cellSize: Float
        let wasThinned: Bool
        let candidateQuadCount: Int
    }

    struct Outcome {
        let model: Model?
        /// model 为 nil 时的中文原因（界面回退稠密时带上）
        let failureText: String?
    }

    /// 一帧的渲染数组（后台摊平：SIMD 数组直接当 Data 会踩步长坑，
    /// 见 modelMesh 的 16 字节对齐注释）
    struct TextureGroup {
        let texture: CGImage
        let vertexFloats: [Float]
        let uvFloats: [Float]
        let indices: [UInt32]
        let vertexCount: Int
    }

    static func build(frames input: [FusionKeyframe], mode: ScanMode) -> Outcome {
        guard !input.isEmpty else {
            return Outcome(model: nil, failureText: "无融合关键帧")
        }
        // 先滤无效帧再排序：NaN 时间戳进 sorted 会破坏严格弱序
        let valid = input.filter(isValid)
        guard !valid.isEmpty else {
            return Outcome(model: nil, failureText: "融合帧数据无效")
        }
        // 时间戳排序（同戳按原序）：选片的「保先到帧」才有确定含义
        var sorted = valid.enumerated().sorted { a, b in
            a.element.timestamp != b.element.timestamp
                ? a.element.timestamp < b.element.timestamp : a.offset < b.offset
        }.map(\.element)
        if sorted.count > maxFrames {
            // 采集侧已封顶 32，这里防御：等距抽满全程，不只取前 32 张
            let n = sorted.count
            sorted = (0..<maxFrames).map { sorted[$0 * (n - 1) / (maxFrames - 1)] }
        }
        var frames: [FusionKeyframe] = []
        var textures: [CGImage] = []
        for frame in sorted {
            // JPEG 解不出图、或实际像素和记录尺寸对不上的帧整帧不要：
            // 留着会在挂接时缺一块纹理或贴错位，不如生成期就当无效帧
            guard let cg = UIImage(data: frame.imageJPEG)?.cgImage,
                  cg.width == frame.imageWidth, cg.height == frame.imageHeight else { continue }
            frames.append(frame)
            textures.append(cg)
        }
        guard !frames.isEmpty else {
            return Outcome(model: nil, failureText: "融合帧数据无效")
        }
        var candidates: [Quad] = []
        var serial = 0
        for (index, frame) in frames.enumerated() {
            appendCandidates(frame: frame, frameIndex: index, mode: mode,
                             serial: &serial, into: &candidates)
        }
        guard !candidates.isEmpty else {
            return Outcome(model: nil, failureText: "融合无有效面片")
        }
        var cellSize: Float = mode == .object ? 0.008 : 0.016
        var kept = selectBest(candidates, cellSize: cellSize)
        var wasThinned = false
        var rounds = 0
        while kept.count > maxQuads && rounds < 8 {
            cellSize *= 1.35
            kept = selectBest(kept, cellSize: cellSize)
            wasThinned = true
            rounds += 1
        }
        if kept.count > maxQuads {
            // 格子加粗还压不下（表面摊得极开）：按分数截断，同分按流水号
            kept = Array(kept.sorted {
                $0.score != $1.score ? $0.score > $1.score : $0.serial < $1.serial
            }.prefix(maxQuads)).sorted { $0.serial < $1.serial }
            wasThinned = true
        }
        kept = kept.map { expanded($0, cellSize: cellSize) }
        let usedFrames = Set(kept.map(\.frameIndex))
        let model = Model(quads: kept,
                          textures: textures.enumerated().map {
                              usedFrames.contains($0.offset) ? $0.element : nil
                          },
                          usedFrameCount: usedFrames.count,
                          cellSize: cellSize, wasThinned: wasThinned,
                          candidateQuadCount: candidates.count)
        return Outcome(model: model, failureText: nil)
    }

    static func isValid(_ f: FusionKeyframe) -> Bool {   // 精细模型共用同一把帧校验
        guard f.timestamp.isFinite,
              (8...4096).contains(f.depthWidth), (8...4096).contains(f.depthHeight),
              f.depths.count == f.depthWidth * f.depthHeight,
              f.confidences.count == f.depthWidth * f.depthHeight,
              f.fx.isFinite, f.fy.isFinite, f.fx > 0, f.fy > 0,
              f.cx.isFinite, f.cy.isFinite,
              (1...1280).contains(f.imageWidth), (1...1280).contains(f.imageHeight),
              !f.imageJPEG.isEmpty else { return false }
        let t = f.transform
        return [t.columns.0, t.columns.1, t.columns.2, t.columns.3].allSatisfy {
            $0.x.isFinite && $0.y.isFinite && $0.z.isFinite && $0.w.isFinite
        }
    }

    /// 一帧的候选面片：先把步长网格的采样点一次算成世界坐标（相邻面片
    /// 共用，不重复变换），再逐格判断裂/边长/掠射并评分。
    private static func appendCandidates(frame: FusionKeyframe, frameIndex: Int,
                                         mode: ScanMode, serial: inout Int,
                                         into candidates: inout [Quad]) {
        let width = frame.depthWidth, height = frame.depthHeight
        let maxDepth: Float = mode == .object ? 3 : 5
        // 步长 2 是 256x192 深度图的口径；深度图若大得多（未来机型/坏档
        // 贴着上限），步长翻倍到采样点回 16384 以内，候选面片才有界
        // （32 帧至多约 50 万候选），不让一帧大深度图把内存吃穿
        var step = depthStep
        while (width / step) * (height / step) > 16_384 { step *= 2 }
        // 末列/末行不足一个步长就舍（256 宽采到 254，丢约 0.4% 视场边，
        // 好过一条 1 像素宽的畸形面片）
        let xs = Array(stride(from: 0, to: width, by: step))
        let ys = Array(stride(from: 0, to: height, by: step))
        guard xs.count >= 2, ys.count >= 2 else { return }
        let gridW = xs.count
        var points = [SIMD3<Float>?](repeating: nil, count: gridW * ys.count)
        var gridDepths = [Float](repeating: 0, count: gridW * ys.count)
        var gridConfs = [UInt8](repeating: 0, count: gridW * ys.count)
        for (j, v) in ys.enumerated() {
            for (i, u) in xs.enumerated() {
                let idx = v * width + u
                let d = frame.depths[idx]
                let conf = frame.confidences[idx]
                guard conf >= 1, d.isFinite, d >= 0.2, d <= maxDepth else { continue }
                // 深度内参反投影（像素中心 +0.5；相机 x 右、y 上、z 朝后，
                // 所以 y 取负、z = -d），再乘位姿到 AR 世界坐标
                let cam = SIMD3<Float>((Float(u) + 0.5 - frame.cx) / frame.fx * d,
                                       -(Float(v) + 0.5 - frame.cy) / frame.fy * d, -d)
                let w = frame.transform * SIMD4<Float>(cam.x, cam.y, cam.z, 1)
                let p = SIMD3<Float>(w.x, w.y, w.z)
                guard p.x.isFinite, p.y.isFinite, p.z.isFinite else { continue }
                points[j * gridW + i] = p
                gridDepths[j * gridW + i] = d
                gridConfs[j * gridW + i] = conf
            }
        }
        let camera = SIMD3<Float>(frame.transform.columns.3.x,
                                  frame.transform.columns.3.y,
                                  frame.transform.columns.3.z)
        for j in 0..<(ys.count - 1) {
            for i in 0..<(gridW - 1) {
                let a = j * gridW + i, b = a + 1, c = a + gridW, d = c + 1
                guard let pa = points[a], let pb = points[b],
                      let pc = points[c], let pd = points[d] else { continue }
                let ds = [gridDepths[a], gridDepths[b], gridDepths[c], gridDepths[d]]
                let dMin = ds.min()!, dMax = ds.max()!
                // 深度断裂断开：阈值随距离放宽（远处深度噪声和足迹都大）
                let breakLimit: Float = mode == .object
                    ? 0.025 + 0.035 * dMin : 0.04 + 0.05 * dMin
                guard dMax - dMin <= breakLimit else { continue }
                let edges = [simd_distance(pa, pb), simd_distance(pc, pd),
                             simd_distance(pa, pc), simd_distance(pb, pd)]
                let footprint = Float(step) * dMin / min(frame.fx, frame.fy)
                let maxEdge = min(mode == .object ? Float(0.14) : Float(0.28),
                                  max(Float(0.05), 6 * footprint))
                guard edges.allSatisfy({ $0 > 0.0005 && $0 <= maxEdge }) else { continue }
                let center = (pa + pb + pc + pd) * 0.25
                // 对角线叉积求法线，再显式翻到朝相机（不靠绕序猜）
                let raw = simd_cross(pc - pb, pd - pa)
                let rawLength = simd_length(raw)
                let toCamera = camera - center
                let cameraDistance = simd_length(toCamera)
                guard rawLength > 1e-9, cameraDistance > 0.05 else { continue }
                var normal = raw / rawLength
                let view = toCamera / cameraDistance
                if simd_dot(normal, view) < 0 { normal = -normal }
                let cosIncidence = simd_dot(normal, view)
                guard cosIncidence >= 0.14 else { continue }   // 掠射面片不要
                // 评分：置信度（钳到 2，防坏档里的怪值）× 入射角 × 距离 × 中心程度
                let avgConf = min(Float(2), (Float(gridConfs[a]) + Float(gridConfs[b])
                    + Float(gridConfs[c]) + Float(gridConfs[d])) / 4)
                let avgDepth = ds.reduce(0, +) / 4
                let imageX = (Float(xs[i] + xs[i + 1]) / 2 + 0.5) / Float(width) * 2 - 1
                let imageY = (Float(ys[j] + ys[j + 1]) / 2 + 0.5) / Float(height) * 2 - 1
                let radial = min(Float(1), (imageX * imageX + imageY * imageY) / 2)
                let score = (0.65 + 0.35 * (avgConf - 1))
                    * powf(0.2 + 0.8 * cosIncidence, 1.5)
                    / (1 + 0.5 * avgDepth)
                    * (1 - 0.4 * radial)
                // UV 不翻 V：SceneKit 原点左上、深度第 0 行在顶部（见类型注释）
                let uvs = [(xs[i], ys[j]), (xs[i + 1], ys[j]),
                           (xs[i], ys[j + 1]), (xs[i + 1], ys[j + 1])].map {
                    SIMD2<Float>((Float($0.0) + 0.5) / Float(width),
                                 (Float($0.1) + 0.5) / Float(height))
                }
                candidates.append(Quad(serial: serial, frameIndex: frameIndex,
                                       corners: [pa, pb, pc, pd], uvs: uvs,
                                       center: center, normal: normal, score: score,
                                       averageEdge: edges.reduce(0, +) / 4))
                serial += 1
            }
        }
    }

    private struct CellKey: Hashable {
        let x: Int
        let y: Int
        let z: Int
        let normalBin: Int
    }

    /// 按表面格只留最佳面片。输入必须按流水号序（build 保证；重抽稀时
    /// 输入是上一轮已排序的结果），换片须高 12% 保贴图成片、不碎格。
    private static func selectBest(_ quads: [Quad], cellSize: Float) -> [Quad] {
        var best: [CellKey: Quad] = [:]
        best.reserveCapacity(min(quads.count, maxQuads * 2))
        for quad in quads {
            let key = cellKey(quad, cellSize: cellSize)
            if let old = best[key] {
                if quad.score > old.score * 1.12 { best[key] = quad }
            } else {
                best[key] = quad
            }
        }
        // 字典序不确定，一律按流水号排序（确定性）
        return best.values.sorted { $0.serial < $1.serial }
    }

    private static func cellKey(_ quad: Quad, cellSize: Float) -> CellKey {
        func bin(_ v: Float) -> Int {
            Int(max(Float(-1_000_000), min(Float(1_000_000), (v / cellSize).rounded(.down))))
        }
        let n = quad.normal
        let ax = abs(n.x), ay = abs(n.y), az = abs(n.z)
        let axis = ax >= ay && ax >= az ? 0 : (ay >= az ? 1 : 2)
        let component = axis == 0 ? n.x : (axis == 1 ? n.y : n.z)
        return CellKey(x: bin(quad.center.x), y: bin(quad.center.y), z: bin(quad.center.z),
                       normalBin: axis * 2 + (component >= 0 ? 1 : 0))
    }

    /// 克制扩边防缝：格子比面片粗时按比例多扩，封顶 1.45；UV 同倍放大
    /// 并钳回 0–1。扩出的边是显示补缝，不是实测（见类型注释）。
    private static func expanded(_ quad: Quad, cellSize: Float) -> Quad {
        let factor = min(Float(1.45),
                         max(Float(1.10), 1.05 * cellSize / max(quad.averageEdge, 0.001)))
        var q = quad
        q.corners = quad.corners.map { quad.center + ($0 - quad.center) * factor }
        let uvCenter = quad.uvs.reduce(SIMD2<Float>.zero, +) * 0.25
        q.uvs = quad.uvs.map {
            let uv = uvCenter + ($0 - uvCenter) * factor
            return SIMD2<Float>(min(1, max(0, uv.x)), min(1, max(0, uv.y)))
        }
        return q
    }

    /// 裁好的面片按帧分组、摊平成渲染数组（后台调用）。
    /// 三角绕序 a-c-b / b-c-d：从拍摄相机看是逆时针正面（双面材质下
    /// 绕序不决定可见性，但正面朝向对了才不别扭）。
    static func textureGroups(model: Model, quads: [Quad]) -> [TextureGroup] {
        var byFrame: [Int: [Quad]] = [:]
        for quad in quads { byFrame[quad.frameIndex, default: []].append(quad) }
        return byFrame.keys.sorted().compactMap { frameIndex in
            guard frameIndex >= 0, frameIndex < model.textures.count,
                  let texture = model.textures[frameIndex],
                  let frameQuads = byFrame[frameIndex], !frameQuads.isEmpty else { return nil }
            var vertexFloats: [Float] = []
            var uvFloats: [Float] = []
            var indices: [UInt32] = []
            vertexFloats.reserveCapacity(frameQuads.count * 12)
            uvFloats.reserveCapacity(frameQuads.count * 8)
            indices.reserveCapacity(frameQuads.count * 6)
            for (n, quad) in frameQuads.enumerated() {
                for corner in quad.corners {
                    vertexFloats.append(contentsOf: [corner.x, corner.y, corner.z])
                }
                for uv in quad.uvs { uvFloats.append(contentsOf: [uv.x, uv.y]) }
                let base = UInt32(n * 4)
                indices.append(contentsOf: [base, base + 2, base + 1,
                                            base + 1, base + 2, base + 3])
            }
            return TextureGroup(texture: texture,
                                vertexFloats: vertexFloats, uvFloats: uvFloats,
                                indices: indices, vertexCount: frameQuads.count * 4)
        }
    }

    /// 主线程：一帧的几何 + 照片纹理。constant 光照（照片本身带光影，
    /// 再打灯只会洗白/压黑，同 3D 页恒定色降曝的教训）；双面（从屋外
    /// 看房间、绕到面片背后都不穿帮，背面纹理是镜像，代价认了）；
    /// 线性过滤 + mipmap，UV 钳边不重复。无法线源：constant 用不上，
    /// PanoramaViewer 的球面片同写法。
    static func geometry(for group: TextureGroup) -> SCNGeometry {
        let vertexData = group.vertexFloats.withUnsafeBytes { Data($0) }
        let vertexSource = SCNGeometrySource(data: vertexData, semantic: .vertex,
                                             vectorCount: group.vertexCount,
                                             usesFloatComponents: true,
                                             componentsPerVector: 3, bytesPerComponent: 4,
                                             dataOffset: 0, dataStride: 12)
        let uvData = group.uvFloats.withUnsafeBytes { Data($0) }
        let uvSource = SCNGeometrySource(data: uvData, semantic: .texcoord,
                                         vectorCount: group.vertexCount,
                                         usesFloatComponents: true,
                                         componentsPerVector: 2, bytesPerComponent: 4,
                                         dataOffset: 0, dataStride: 8)
        let indexData = group.indices.withUnsafeBytes { Data($0) }
        let element = SCNGeometryElement(data: indexData, primitiveType: .triangles,
                                         primitiveCount: group.indices.count / 3,
                                         bytesPerIndex: 4)
        let geometry = SCNGeometry(sources: [vertexSource, uvSource], elements: [element])
        let material = SCNMaterial()
        material.diffuse.contents = group.texture
        material.diffuse.magnificationFilter = .linear
        material.diffuse.minificationFilter = .linear
        material.diffuse.mipFilter = .linear
        material.diffuse.wrapS = .clamp
        material.diffuse.wrapT = .clamp
        material.lightingModel = .constant
        material.isDoubleSided = true
        geometry.materials = [material]
        return geometry
    }
}

// MARK: - AR 复用融合模型

/// 给 AR 原位/已保存 AR 的薄封装：几何算法一字不复制，生成仍走
/// FusionModelBuilder.build（生成器 32 帧封顶、18 万面片硬上限、抽稀口径
/// 与 3D 页完全相同），分组走 textureGroups，建几何走 geometry(for:)。
/// 这里只补 AR 需要的三件事：后台备好可缓存的结果、主线程拼成一个
/// 节点、整组调不透明度。坐标不做任何变换——面片本来就是扫描时的
/// AR 世界坐标，当前会话直接挂、已保存的等重定位成功再挂，是调用方
/// 的事；本封装不碰 AR 会话、重定位和场景挂接。
enum ARFusionModel {
    /// 后台备好的一份融合模型（不可变，可由调用方整份缓存；切显示档、
    /// 调不透明度都不用重跑生成）。纹理是已解码 CGImage，生成器封顶 32 帧，
    /// 缓存方要自己管生命周期，页面拆了就放掉，别全局常驻。
    struct Prepared {
        /// 每帧一组的渲染数组（主线程只包 Data 建 SceneKit 对象）
        let textureGroups: [FusionModelBuilder.TextureGroup]
        /// 实际会画的面片数（<= FusionModelBuilder.maxQuads）
        let quadCount: Int
        /// 实际贡献了面片的帧数（= textureGroups.count，<= 32）
        let frameCount: Int
        /// 调用方传入的帧数（封顶/滤无效之前，状态行或诊断用）
        let inputFrameCount: Int
        /// 是否因超 18 万面片抽过稀（状态行可带「已抽稀」）
        let wasThinned: Bool
        /// 生成时用的模式（缓存复核用：模式变了别拿旧结果凑）
        let mode: ScanMode
    }

    enum Preparation {
        case success(Prepared)
        /// 中文失败原因（无融合关键帧/融合帧数据无效/融合无有效面片），
        /// 调用方回退点云并把原因带进状态行，别黑屏装作成功
        case failure(String)
    }

    private static let textureGroupNodeNamePrefix = "arFusionTextureGroup-"

    /// 同步重活（解 JPEG + 多视角选片 + 摊平数组），调用方必须放后台
    /// 队列跑，别在主线程调。不裁剪范围：AR 是原位对照，模型要和实景
    /// 一一对上，3D 页那种按半径裁剪在这里会把身边的面片裁没。
    static func prepare(frames: [FusionKeyframe], mode: ScanMode) -> Preparation {
        let outcome = FusionModelBuilder.build(frames: frames, mode: mode)
        guard let model = outcome.model else {
            return .failure(outcome.failureText ?? "融合未生成")
        }
        let groups = FusionModelBuilder.textureGroups(model: model, quads: model.quads)
        guard !groups.isEmpty else { return .failure("融合无有效面片") }
        // 面片数按实际分组数（每面片 4 顶点），和真正会画的一致
        let quadCount = groups.reduce(0) { $0 + $1.vertexCount / 4 }
        guard quadCount > 0 else { return .failure("融合无有效面片") }
        return .success(Prepared(textureGroups: groups,
                                 quadCount: quadCount,
                                 frameCount: groups.count,
                                 inputFrameCount: frames.count,
                                 wasThinned: model.wasThinned,
                                 mode: mode))
    }

    /// 主线程：一个根节点 + 每纹理组一个子节点（子节点数 <= 32）。
    /// geometry(for:) 每组新建几何和材质，所以之后调不透明度只动
    /// 这个 AR 节点自己的材质，3D 页的融合几何/默认行为不受影响
    /// （也别把本节点 clone 出去共用几何、再指望两边不透明度独立）。
    static func makeNode(from prepared: Prepared, opacity: Double) -> SCNNode {
        assert(Thread.isMainThread, "ARFusionModel.makeNode 必须在主线程")
        let root = SCNNode()
        root.name = "arFusionModel"
        for (index, group) in prepared.textureGroups.enumerated() {
            let node = SCNNode(geometry: FusionModelBuilder.geometry(for: group))
            node.name = textureGroupNodeNamePrefix + String(index)
            root.addChildNode(node)
        }
        setOpacity(opacity, on: root)
        return root
    }

    /// 主线程：整组设不透明度（材质 transparency，1 = 不透明，和现有
    /// AR 点云滑杆同口径）。只认 makeNode 建的纹理组子节点，调用方往
    /// 根节点下另挂的节点（差异提示等）不会被顺手改掉；也因此别改
    /// 子节点的名字。越界钳到 0...1，非有限值回 AR 默认 0.9。
    ///
    /// 透明渲染取舍：半透明用 .singleLayer（同一几何按单层透明面
    /// 处理，少一点面片自重叠反复混合），深度照读照写——AR 对照要
    /// 近处面片挡住远处，关了深度写入整个房间会透视叠影，比透明
    /// 排序不完美难看得多。32 个纹理组是不同几何，跨组靠深度读写
    /// 保遮挡，个别角度下半透明混合仍不可能像不透明那样绝对干净。
    /// 不透明度 1 回默认 .aOne 走正常不透明路径；0 时不写深度，
    /// 免得看不见的模型还挡住后面的透明节点。差异提示若要透过
    /// 模型也看得见，由调用方给它自己的节点设深度/渲染顺序。
    static func setOpacity(_ opacity: Double, on node: SCNNode) {
        assert(Thread.isMainThread, "ARFusionModel.setOpacity 必须在主线程")
        let value = opacity.isFinite ? min(1.0, max(0.0, opacity)) : 0.9
        for child in node.childNodes
        where child.name?.hasPrefix(textureGroupNodeNamePrefix) == true {
            for material in child.geometry?.materials ?? [] {
                material.transparency = CGFloat(value)
                material.transparencyMode = value >= 1.0 ? .aOne : .singleLayer
                material.readsFromDepthBuffer = true
                material.writesToDepthBuffer = value > 0.0
            }
        }
    }
}

// MARK: - 已保存扫描的融合模型页

/// 退出重开后看已保存的融合模型，可切稠密点云对比。纯 SCNView，
/// 不碰 AR 会话/重定位（那是 SavedScanARView 的事）。无融合数据
/// （旧档/0 帧/损坏）默认稠密点云 + 存档层给的中文说明；有帧但
/// 生成失败同样回退点云并说明，不黑屏。取景沿用当前页：manifest
/// 的 mode/focus 定裁剪圆心（物件默认 1 米、可切全部），稳健包围盒
/// 定距离，有融合帧时从最后一帧的拍摄方向看。
struct SavedFusionModelView: View {
    let scan: LoadedSavedScan
    @Environment(\.dismiss) private var dismiss
    /// 3 融合 / 2 稠密（和当前页同编号，复用 Selection/apply）
    @State private var displayMode: Int
    @State private var insideView = false
    @State private var cropRadius: Float
    @State private var statusText = ""

    init(scan: LoadedSavedScan) {
        self.scan = scan
        // 恢复已保存页偏好并按存档数据兜底：无融合帧绝不按融合开，
        // 无点云但有融合帧也不开稠密空白页；回退不改用户偏好
        let storedMode = AppPreferences.savedModelDisplayMode
        let hasFusion = !scan.fusionFrames.isEmpty
        let hasDense = !scan.vertices.isEmpty
        let fallbackMode = hasFusion ? 3 : 2
        let restoredMode: Int
        switch storedMode {
        case .some(3): restoredMode = hasFusion ? 3 : 2
        case .some(2): restoredMode = hasDense ? 2 : fallbackMode
        default: restoredMode = fallbackMode
        }
        _displayMode = State(initialValue: restoredMode)
        _insideView = State(initialValue: AppPreferences.savedModelInsideView)
        _cropRadius = State(initialValue: AppPreferences.savedModelCropRadius
                            ?? (scan.summary.manifest?.mode == "object" ? 1.0 : 0))
    }

    private var scanMode: ScanMode {
        scan.summary.manifest?.mode == "object" ? .object : .room
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                if scan.vertices.isEmpty && scan.fusionFrames.isEmpty {
                    ContentUnavailableView("这份存档没有可显示数据", systemImage: "cube",
                                           description: Text(scan.fusionWarning
                                               ?? "点云和融合数据都是空的"))
                } else {
                    SavedFusion3DView(scan: scan, displayMode: displayMode,
                                      insideView: insideView, cropRadius: cropRadius,
                                      onStatus: { statusText = $0 })
                    VStack(spacing: 8) {
                        Picker("显示", selection: Binding(
                            get: { displayMode },
                            set: { displayMode = $0
                                   AppPreferences.savedModelDisplayMode = $0 })) {
                            Text("融合").tag(3)
                            Text("稠密点云").tag(2)
                        }
                        .pickerStyle(.segmented)
                        HStack(spacing: 8) {
                            Text("范围").font(.footnote).foregroundColor(.secondary)
                            Picker("范围", selection: $cropRadius) {
                                Text("全部").tag(Float(0))
                                Text("2米").tag(Float(2))
                                Text("1米").tag(Float(1))
                                Text("0.5米").tag(Float(0.5))
                            }
                            .pickerStyle(.segmented)
                        }
                        HStack(spacing: 8) {
                            Text(statusText).font(.footnote).foregroundColor(.secondary)
                            Spacer()
                            if scanMode == .room {
                                Picker("视角", selection: $insideView) {
                                    Text("屋外").tag(false)
                                    Text("屋内").tag(true)
                                }
                                .pickerStyle(.segmented)
                                .frame(width: 120)
                            }
                        }
                        // 无融合帧时常显存档层的中文说明（旧档/0 帧/损坏），
                        // 有帧时只在融合档提示几何口径
                        if scan.fusionFrames.isEmpty {
                            Text(scan.fusionWarning ?? "这份存档没有融合数据，显示原始点云")
                                .font(.caption2).foregroundColor(.secondary)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        } else if displayMode == 3 {
                            Text("融合：激光雷达几何＋照片贴图（推断生成）；稠密点云为原始实测")
                                .font(.caption2).foregroundColor(.secondary)
                                .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    if AppPreferences.confidenceColoring && displayMode == 2 {
                        Text("可信度：存档没存支持数/矛盾数，整团按估算（黄）显示，不冒充实测")
                            .font(.caption2).foregroundColor(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    }
                    .padding()
                }
            }
            .navigationTitle("已保存 3D 模型")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") { dismiss() }
                }
            }
            .onChange(of: cropRadius) { _, value in AppPreferences.savedModelCropRadius = value }
            .onChange(of: insideView) { _, value in AppPreferences.savedModelInsideView = value }
        }
    }
}

/// 已保存页的 SCNView 封装：和当前页同一套纪律——串行后台队列准备
/// 数组（融合只生成一次并缓存、稠密显示抽稀只算一次），请求代数
/// 丢弃旧结果，主线程只建 SceneKit 并回写状态。
private struct SavedFusion3DView: UIViewRepresentable {
    let scan: LoadedSavedScan
    let displayMode: Int
    let insideView: Bool
    let cropRadius: Float
    let onStatus: (String) -> Void

    private var selection: Model3DView.Selection {
        Model3DView.Selection(displayMode: displayMode, insideView: insideView,
                              cropRadius: cropRadius,
                              confidenceColoring: AppPreferences.confidenceColoring)
    }

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView(frame: .zero)
        view.backgroundColor = UIColor(white: 0.12, alpha: 1)
        view.allowsCameraControl = true
        view.isPlaying = true
        let scene = SCNScene()
        scene.background.contents = UIColor(white: 0.12, alpha: 1)
        view.scene = scene
        let c = context.coordinator
        c.latestSelection = selection
        c.latestKey = selection.key
        c.onStatus = onStatus
        let callback = onStatus
        DispatchQueue.main.async { callback("正在加载…") }
        requestRebuild(view, c)
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        let c = context.coordinator
        c.onStatus = onStatus
        let newSelection = selection
        guard c.latestKey != newSelection.key else { return }
        c.latestSelection = newSelection
        c.latestKey = newSelection.key
        requestRebuild(view, c)
    }

    private func requestRebuild(_ view: SCNView, _ c: Coordinator) {
        guard let selection = c.latestSelection else { return }
        let request = c.nextRequest()
        let key = selection.key
        let scan = self.scan
        let mode: ScanMode = scan.summary.manifest?.mode == "object" ? .object : .room
        let statusCallback = c.onStatus
        c.workQueue.async { [weak view] in
            guard view != nil, c.isCurrent(request) else { return }
            if c.denseDisplay == nil { c.denseDisplay = Self.denseDisplay(scan) }
            var fusion: FusionModelBuilder.Outcome?
            if selection.displayMode == 3 {
                if c.fusionCache.outcome == nil {
                    if !scan.fusionFrames.isEmpty {
                        let frameCount = scan.fusionFrames.count
                        DispatchQueue.main.async {
                            if c.isCurrent(request) {
                                statusCallback?("正在生成融合模型（\(frameCount) 帧）…")
                            }
                        }
                    }
                    c.fusionCache.outcome = FusionModelBuilder.build(
                        frames: scan.fusionFrames, mode: mode)
                }
                fusion = c.fusionCache.outcome
            }
            let result = Self.prepare(scan: scan, dense: c.denseDisplay!,
                                      selection: selection, mode: mode, fusion: fusion)
            DispatchQueue.main.async { [weak view] in
                guard let view, c.isCurrent(request), c.latestKey == key else { return }
                let text: String
                if let prepared = result.prepared {
                    Model3DView.apply(prepared, to: view)
                    text = prepared.drawnText
                } else {
                    let scene = SCNScene()
                    scene.background.contents = UIColor(white: 0.12, alpha: 1)
                    view.scene = scene
                    text = result.emptyText
                }
                let callback = c.onStatus
                DispatchQueue.main.async {
                    if c.isCurrent(request) { callback?(text) }
                }
            }
        }
    }

    /// 存档点云是全量，显示按当前页同一上限等距抽稀（确定性，不随机）；
    /// 颜色数对不上就按短的截，绝不越界。
    private static func denseDisplay(_ scan: LoadedSavedScan)
        -> (vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>]) {
        let count = min(scan.vertices.count, scan.colors.count)
        guard count > 0 else { return ([], []) }
        let cap = MeshStore.denseDisplayCap
        guard count > cap else {
            return (Array(scan.vertices.prefix(count)), Array(scan.colors.prefix(count)))
        }
        var vertices: [SIMD3<Float>] = []
        var colors: [SIMD3<UInt8>] = []
        vertices.reserveCapacity(cap)
        colors.reserveCapacity(cap)
        for n in 0..<cap {
            let idx = n * count / cap
            vertices.append(scan.vertices[idx])
            colors.append(scan.colors[idx])
        }
        return (vertices, colors)
    }

    /// 后台准备一场：融合成功走面片，否则稠密点云（裁空退全部）；
    /// 两样都没有才回空 + 中文原因。
    private static func prepare(scan: LoadedSavedScan,
                                dense: (vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>]),
                                selection: Model3DView.Selection, mode: ScanMode,
                                fusion: FusionModelBuilder.Outcome?)
        -> (prepared: Model3DView.Prepared?, emptyText: String) {
        var focusPoint: SIMD3<Float>?
        if let focus = scan.summary.manifest?.focus, focus.count == 3,
           focus.allSatisfy({ $0.isFinite }) {
            focusPoint = SIMD3<Float>(focus[0], focus[1], focus[2])
        }
        // 最后一帧的拍摄位置当取景方向（用户认得的正面，同当前页口径）
        var cameraPosition: SIMD3<Float>?
        if let last = scan.fusionFrames.max(by: { $0.timestamp < $1.timestamp }) {
            let t = last.transform.columns.3
            if t.x.isFinite, t.y.isFinite, t.z.isFinite {
                cameraPosition = SIMD3<Float>(t.x, t.y, t.z)
            }
        }
        let centerPoints = !dense.vertices.isEmpty ? dense.vertices
            : (fusion?.model?.quads.map(\.center) ?? [])
        let center0 = selection.cropRadius > 0
            ? Model3DView.cropCenter(points: centerPoints,
                                     cropRadius: selection.cropRadius,
                                     focusPoint: focusPoint) : nil
        if selection.displayMode == 3, let model = fusion?.model,
           let prepared = Model3DView.fusionPrepared(model: model, selection: selection,
                                                     center: center0, scanMode: mode,
                                                     cameraPosition: cameraPosition) {
            return (prepared, "")
        }
        let fallbackPrefix = selection.displayMode == 3
            ? (fusion?.failureText ?? "融合未生成") + "，已回退 · " : ""
        guard !dense.vertices.isEmpty else {
            return (nil, fallbackPrefix + "没有可显示的点云")
        }
        var vs: [SIMD3<Float>] = []
        var cs: [SIMD3<UInt8>] = []
        for (i, v) in dense.vertices.enumerated() {
            if let center0, simd_distance(v, center0) > selection.cropRadius { continue }
            vs.append(v)
            cs.append(selection.confidenceColoring
                      ? MeshStore.tierEstimatedColor : dense.colors[i])
        }
        if vs.isEmpty {
            vs = dense.vertices
            cs = selection.confidenceColoring
                ? [SIMD3<UInt8>](repeating: MeshStore.tierEstimatedColor, count: vs.count)
                : dense.colors
        }
        let (minP, maxP) = Model3DView.robustBounds(vs)
        let prepared = Model3DView.Prepared(
            geometry: .dense(vertices: vs, colors: cs),
            drawnText: fallbackPrefix + "稠密 \(vs.count) 点",
            minP: minP, maxP: maxP, selection: selection,
            scanMode: mode, cameraPosition: cameraPosition)
        return (prepared, "")
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    final class Coordinator {
        let workQueue = DispatchQueue(label: "com.lidarscan.saved-fusion-viewer",
                                      qos: .userInitiated)
        // 以下只在主线程读写
        var latestSelection: Model3DView.Selection?
        var latestKey = ""
        var onStatus: ((String) -> Void)?
        // 以下只在 workQueue（串行）里读写
        let fusionCache = FusionModelCache()
        var denseDisplay: (vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>])?
        private let requestLock = NSLock()
        private var requestGeneration = 0

        func nextRequest() -> Int {
            requestLock.lock(); defer { requestLock.unlock() }
            requestGeneration += 1
            return requestGeneration
        }

        func isCurrent(_ request: Int) -> Bool {
            requestLock.lock(); defer { requestLock.unlock() }
            return request == requestGeneration
        }
    }
}

// MARK: - 精细模型（2026-12-15 第 6 项第一版：TSDF + 表面网 + 照片顶点色混合）
//
// 算法实话（不冒充）：
// · 真 TSDF，但稀疏哈希版：融合关键帧确实含完整深度图/置信度/内参/位姿，
//   逐帧深度像素按射线积分进截断符号距离场（截断 ±3 体素，正=相机侧
//   自由空间、负=表面之后，加权平均、权重封顶）；稠密点云先按体素聚合，
//   每格一条射线（方向取出生时间最近的轨迹相机位置，无轨迹退融合帧相机）
//   先积分保证全程覆盖，关键帧再细化。只积截断带、不做整条射线自由空间
//   雕刻，所以飞点靠输入清理口径挡，不靠 TSDF 雕掉。
// · 连续网格是 naive surface nets（表面网），不是 marching cubes：每格
//   一个顶点（12 条边零交点平均）、符号边四邻格成四边形。比 MC 简单、
//   顶点少，代价是锐边会被抹圆一点、薄于约 2 体素的结构可能粘连/消失。
// · 照片纹理是顶点色多帧加权混合，不是纹理图集：顶点逐帧投影，深度一致性
//   判可见（容差同 T9 照片着色 max(0.08, d*0.04)），权重=入射角×距离×
//   画面中心×清晰度启发式，平方压弱帧、软权重即接缝羽化。清晰度是全图
//   亮度梯度（素墙天生低，只是弱启发式）。分辨率上限是体素尺寸，照片细节
//   细于体素的看不到；没照片命中的顶点退稠密点颜色。
// · 不修漂移、没有回环校正：ARKit 位姿漂了，TSDF 只会把错位平均成厚墙/
//   双影。7 层长扫描顶部漂移照样在。原始点云/融合档不动，本档独立生成、
//   只缓存内存（不进存档），可删可重生成，失败/取消不碰原数据。
//
// 内存/耗时硬线：体素自适应（房间起步 2cm、物件 8mm；按稠密点数估表面
// 体素×6.5 层截断带，超 90 万就 ×1.25 加粗，房间封顶 8cm/物件 4cm），
// TSDF 哈希硬顶 110 万体素（满了只更新已有、新体素计数丢弃并在状态里
// 明说，不 OOM）。758,728 点 1cm 稠密约落到 2.5cm 体素；稠密已降级
// 2cm 的同点数约 4.9cm。全程扫后后台跑，进度+取消，不边扫边重算。

struct FineModel {
    let id = UUID()
    let generation: Int
    let vertices: [SIMD3<Float>]
    let normals: [SIMD3<Float>]
    let colors: [SIMD3<UInt8>]
    let faces: [UInt32]
    let voxel: Float
    let statsText: String
    let scanMode: ScanMode
}

enum FineModelBuilder {
    static let voxelCap = 900_000
    static let voxelHardCap = 1_100_000
    static let truncationVoxels: Float = 3
    static let weightCap: Float = 24
    static let minWeight: Float = 0.30

    struct CameraSample {
        let time: TimeInterval
        let position: SIMD3<Float>
    }

    static func adaptiveVoxel(mode: ScanMode, denseCount: Int, denseVoxel: Float,
                              frameCount: Int) -> Float {
        var voxel: Float = mode == .object ? 0.008 : 0.02
        let voxelMax: Float = mode == .object ? 0.04 : 0.08
        let base = denseCount > 0 ? Double(denseCount) : Double(frameCount * 12_000)
        let dv = Double(denseCount > 0 && denseVoxel > 0 ? denseVoxel : 0.01)
        while voxel < voxelMax,
              base * pow(dv / Double(voxel), 2) * 6.5 > Double(voxelCap) {
            voxel = min(voxelMax, voxel * 1.25)
        }
        return voxel
    }

    private static func key(of p: SIMD3<Float>, voxel: Float) -> SIMD3<Int32> {
        func bin(_ c: Float) -> Int32 {
            Int32(max(Float(-1_000_000), min(Float(1_000_000), (c / voxel).rounded(.down))))
        }
        return SIMD3<Int32>(bin(p.x), bin(p.y), bin(p.z))
    }

    private static func center(_ k: SIMD3<Int32>, voxel: Float) -> SIMD3<Float> {
        SIMD3<Float>((Float(k.x) + 0.5) * voxel, (Float(k.y) + 0.5) * voxel,
                     (Float(k.z) + 0.5) * voxel)
    }

    /// 后台调用。progress 返回 false = 用户取消，立刻收手返回 (nil, "已取消")。
    static func build(dense: [MeshStore.FineDensePoint], denseVoxel: Float,
                      frames input: [FusionKeyframe], trajectory: [CameraSample],
                      mode: ScanMode, generation: Int,
                      progress: (Double, String) -> Bool) -> (model: FineModel?, error: String?) {
        let frames = Array(input.filter(FusionModelBuilder.isValid)
            .sorted { $0.timestamp < $1.timestamp }.prefix(32))
        let points = dense.filter {
            $0.position.x.isFinite && $0.position.y.isFinite && $0.position.z.isFinite
        }
        guard !points.isEmpty || !frames.isEmpty else {
            return (nil, "没有稠密点云也没有融合关键帧，先扫一圈")
        }
        // 相机时间线：轨迹优先（0.5 秒一采，方向准）；没记轨迹退融合帧相机
        // （最多 32 个，出生时间最近的那台，方向粗糙但符号大体对）
        let timeline = (trajectory.count >= 2 ? trajectory : frames.map {
            CameraSample(time: $0.timestamp,
                         position: SIMD3<Float>($0.transform.columns.3.x,
                                                $0.transform.columns.3.y,
                                                $0.transform.columns.3.z))
        }).filter { $0.time.isFinite }.sorted { $0.time < $1.time }
        guard points.isEmpty || !timeline.isEmpty else {
            return (nil, "没有轨迹也没有融合关键帧，定不了拍摄方向，做不了 TSDF")
        }
        let voxel = adaptiveVoxel(mode: mode, denseCount: points.count,
                                  denseVoxel: denseVoxel, frameCount: frames.count)
        guard progress(0.03, "体素 \(String(format: "%.1f", voxel * 100))cm，聚合稠密点…")
        else { return (nil, "已取消") }

        func nearestCamera(_ time: TimeInterval) -> SIMD3<Float>? {
            guard !timeline.isEmpty else { return nil }
            var lo = 0, hi = timeline.count - 1
            while lo < hi {
                let mid = (lo + hi) / 2
                if timeline[mid].time < time { lo = mid + 1 } else { hi = mid }
            }
            if lo > 0, abs(timeline[lo - 1].time - time) < abs(timeline[lo].time - time) {
                return timeline[lo - 1].position
            }
            return timeline[lo].position
        }

        // TSDF 哈希：值 = (符号距离, 累计权重)
        var tsdf: [SIMD3<Int32>: SIMD2<Float>] = [:]
        tsdf.reserveCapacity(min(voxelHardCap, 300_000))
        var droppedVoxels = 0
        let truncation = truncationVoxels * voxel

        @discardableResult
        func integrate(camera: SIMD3<Float>, point: SIMD3<Float>, weight: Float) -> Bool {
            let delta = point - camera
            let length = simd_length(delta)
            guard length >= 0.1, length <= 8, weight > 0 else { return false }
            let dir = delta / length
            let steps = 12   // -截断..+截断，步长半体素，不跳格
            var last: SIMD3<Int32>?
            for i in 0...steps {
                let s = -truncation + 2 * truncation * Float(i) / Float(steps)
                let k = key(of: point + dir * s, voxel: voxel)
                if k == last { continue }
                last = k
                // 体素中心到表面点的沿射线投影距离：相机侧为正
                let sdf = simd_dot(point - center(k, voxel: voxel), dir)
                guard abs(sdf) <= truncation else { continue }
                if var entry = tsdf[k] {
                    let w = min(weight, max(0, weightCap - entry.y))
                    guard w > 0 else { continue }
                    entry.x = (entry.x * entry.y + sdf * w) / (entry.y + w)
                    entry.y += w
                    tsdf[k] = entry
                } else if tsdf.count < voxelHardCap {
                    tsdf[k] = SIMD2<Float>(sdf, weight)
                } else {
                    droppedVoxels += 1
                }
            }
            return true
        }

        // ① 稠密点按体素聚合（支持数加权质心/颜色），每格一条射线先铺覆盖
        struct Aggregate {
            var positionSum = SIMD3<Float>.zero
            var colorSum = SIMD3<Float>.zero
            var weight: Float = 0
            var bestSupport: UInt16 = 0
            var time: TimeInterval = 0
        }
        var cells: [SIMD3<Int32>: Aggregate] = [:]
        for point in points {
            let k = key(of: point.position, voxel: voxel)
            var agg = cells[k] ?? Aggregate()
            let w = Float(min(max(point.supportCount, 1), 8))
            agg.positionSum += point.position * w
            agg.colorSum += SIMD3<Float>(Float(point.color.x), Float(point.color.y),
                                         Float(point.color.z)) * w
            agg.weight += w
            if point.supportCount >= agg.bestSupport {
                agg.bestSupport = point.supportCount
                agg.time = point.birthTime
            }
            cells[k] = agg
        }
        var denseRays = 0
        for (index, agg) in cells.values.enumerated() {
            if index % 16_384 == 0,
               !progress(0.05 + 0.18 * Double(index) / Double(max(cells.count, 1)),
                         "稠密点云积分 TSDF…") { return (nil, "已取消") }
            guard agg.weight > 0, let camera = nearestCamera(agg.time) else { continue }
            if integrate(camera: camera, point: agg.positionSum / agg.weight, weight: 0.8) {
                denseRays += 1
            }
        }

        // ② 融合关键帧深度逐像素射线细化（步长 2，深度断裂边缘不积）
        let maxDepth: Float = mode == .object ? 3 : 5
        for (frameIndex, frame) in frames.enumerated() {
            guard progress(0.25 + 0.30 * Double(frameIndex) / Double(max(frames.count, 1)),
                           "关键帧深度积分 \(frameIndex + 1)/\(frames.count)…")
            else { return (nil, "已取消") }
            var step = 2
            while (frame.depthWidth / step) * (frame.depthHeight / step) > 16_384 { step *= 2 }
            let camera = SIMD3<Float>(frame.transform.columns.3.x,
                                      frame.transform.columns.3.y,
                                      frame.transform.columns.3.z)
            for v in stride(from: 0, to: frame.depthHeight, by: step) {
                for u in stride(from: 0, to: frame.depthWidth, by: step) {
                    let idx = v * frame.depthWidth + u
                    let d = frame.depths[idx]
                    let conf = frame.confidences[idx]
                    guard conf >= 1, d.isFinite, d >= 0.2, d <= maxDepth else { continue }
                    let breakLimit: Float = mode == .object
                        ? 0.025 + 0.035 * d : 0.04 + 0.05 * d
                    // 与右/下采样邻居深度断裂 = 边缘混合像素，不积（防拉丝墙）
                    if u + step < frame.depthWidth {
                        let other = frame.depths[idx + step]
                        if other.isFinite, other > 0, abs(other - d) > breakLimit { continue }
                    }
                    if v + step < frame.depthHeight {
                        let other = frame.depths[idx + step * frame.depthWidth]
                        if other.isFinite, other > 0, abs(other - d) > breakLimit { continue }
                    }
                    let cam = SIMD3<Float>((Float(u) + 0.5 - frame.cx) / frame.fx * d,
                                           -(Float(v) + 0.5 - frame.cy) / frame.fy * d, -d)
                    let w = frame.transform * SIMD4<Float>(cam.x, cam.y, cam.z, 1)
                    let p = SIMD3<Float>(w.x, w.y, w.z)
                    guard p.x.isFinite, p.y.isFinite, p.z.isFinite else { continue }
                    integrate(camera: camera, point: p,
                              weight: (conf >= 2 ? 1 : 0.6) / (1 + 0.25 * d))
                }
            }
        }
        guard !tsdf.isEmpty else { return (nil, "TSDF 没有有效体素，数据太少或方向对不上") }

        // ③ 表面网抽连续网格
        guard progress(0.58, "抽连续网格（\(tsdf.count) 体素）…") else { return (nil, "已取消") }
        var field: [SIMD3<Int32>: Float] = [:]
        field.reserveCapacity(tsdf.count)
        for (k, entry) in tsdf where entry.y >= minWeight { field[k] = entry.x }
        tsdf.removeAll()   // 抽面期只留标量场，省一份内存
        let sortedKeys = field.keys.sorted {
            $0.x != $1.x ? $0.x < $1.x : ($0.y != $1.y ? $0.y < $1.y : $0.z < $1.z)
        }
        let corners = (0..<8).map {
            SIMD3<Int32>(Int32($0 & 1), Int32(($0 >> 1) & 1), Int32(($0 >> 2) & 1))
        }
        var edges: [(Int, Int)] = []
        for a in 0..<8 {
            for b in (a + 1)..<8 where abs(corners[a].x - corners[b].x)
                + abs(corners[a].y - corners[b].y) + abs(corners[a].z - corners[b].z) == 1 {
                edges.append((a, b))
            }
        }
        var cellVertex: [SIMD3<Int32>: Int] = [:]
        var vertices: [SIMD3<Float>] = []
        for (index, origin) in sortedKeys.enumerated() {
            if index % 65_536 == 0,
               !progress(0.58 + 0.10 * Double(index) / Double(max(sortedKeys.count, 1)),
                         "抽连续网格…") { return (nil, "已取消") }
            let keys = corners.map { origin &+ $0 }
            var values: [Float] = []
            values.reserveCapacity(8)
            for k in keys {
                guard let value = field[k] else { break }
                values.append(value)
            }
            guard values.count == 8,
                  values.contains(where: { $0 >= 0 }), values.contains(where: { $0 < 0 })
            else { continue }
            var sum = SIMD3<Float>.zero
            var count = 0
            for (a, b) in edges where (values[a] >= 0) != (values[b] >= 0) {
                let t = values[a] / (values[a] - values[b])
                let pa = center(keys[a], voxel: voxel)
                sum += pa + (center(keys[b], voxel: voxel) - pa) * t
                count += 1
            }
            guard count > 0 else { continue }
            cellVertex[origin] = vertices.count
            vertices.append(sum / Float(count))
        }
        func shifted(_ k: SIMD3<Int32>, _ axis: Int, _ delta: Int32) -> SIMD3<Int32> {
            var r = k
            if axis == 0 { r.x += delta } else if axis == 1 { r.y += delta } else { r.z += delta }
            return r
        }
        var faces: [UInt32] = []
        for node in sortedKeys {
            guard let here = field[node] else { continue }
            for axis in 0..<3 {
                let next = shifted(node, axis, 1)
                guard let there = field[next], (here >= 0) != (there >= 0) else { continue }
                let b = (axis + 1) % 3, c = (axis + 2) % 3
                var quad: [Int] = []
                for (db, dc) in [(Int32(0), Int32(0)), (-1, 0), (-1, -1), (0, -1)] {
                    let origin = shifted(shifted(node, b, db), c, dc)
                    guard let vertex = cellVertex[origin] else { quad = []; break }
                    quad.append(vertex)
                }
                guard quad.count == 4 else { continue }
                // 合成球实测过绕向：这样法线朝相机侧（外）
                if here >= 0 { quad.reverse() }
                faces += [UInt32(quad[0]), UInt32(quad[1]), UInt32(quad[2]),
                          UInt32(quad[0]), UInt32(quad[2]), UInt32(quad[3])]
            }
        }
        field.removeAll()
        guard vertices.count >= 10, faces.count >= 12 else {
            return (nil, "抽不出连续网格（数据太稀），原始点云不受影响")
        }

        // 顶点法线：面法线按面积累加
        var normalSums = [SIMD3<Float>](repeating: .zero, count: vertices.count)
        for f in stride(from: 0, to: faces.count, by: 3) {
            let a = Int(faces[f]), b = Int(faces[f + 1]), c = Int(faces[f + 2])
            let n = simd_cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
            normalSums[a] += n; normalSums[b] += n; normalSums[c] += n
        }
        let normals = normalSums.map {
            simd_length($0) > 1e-12 ? simd_normalize($0) : SIMD3<Float>(0, 1, 0)
        }

        // ④ 照片顶点色多帧加权混合（逐帧解码、用完即放，不囤 32 张图）
        var colorSums = [SIMD3<Float>](repeating: .zero, count: vertices.count)
        var colorWeights = [Float](repeating: 0, count: vertices.count)
        for (frameIndex, frame) in frames.enumerated() {
            guard progress(0.74 + 0.22 * Double(frameIndex) / Double(max(frames.count, 1)),
                           "照片上色 \(frameIndex + 1)/\(frames.count)…")
            else { return (nil, "已取消") }
            guard let bgra = decodeBGRA(frame) else { continue }
            let sharpness = sharpnessFactor(bgra, width: frame.imageWidth,
                                            height: frame.imageHeight)
            let view = simd_inverse(frame.transform)
            let camera = SIMD3<Float>(frame.transform.columns.3.x,
                                      frame.transform.columns.3.y,
                                      frame.transform.columns.3.z)
            for (i, vertex) in vertices.enumerated() {
                let cam = view * SIMD4<Float>(vertex.x, vertex.y, vertex.z, 1)
                let d = -cam.z
                guard d >= 0.15, d <= maxDepth + 0.5 else { continue }
                let u = frame.fx * cam.x / d + frame.cx
                let v = frame.cy - frame.fy * cam.y / d
                guard let du = ColorSampler.pixelIndex(u, count: frame.depthWidth),
                      let dv = ColorSampler.pixelIndex(v, count: frame.depthHeight)
                else { continue }
                let idx = dv * frame.depthWidth + du
                let measured = frame.depths[idx]
                // 可见性：同像素实测深度须与顶点深度一致（容差同 T9），
                // 被墙挡住/照片里是后面的东西都不贴
                guard frame.confidences[idx] >= 1, measured.isFinite, measured > 0,
                      abs(measured - d) <= max(0.08, measured * 0.04) else { continue }
                let toCamera = camera - vertex
                let distance = simd_length(toCamera)
                guard distance > 0.05 else { continue }
                let cosIncidence = simd_dot(normals[i], toCamera / distance)
                guard cosIncidence > 0.05 else { continue }
                let nx = u / Float(frame.depthWidth) * 2 - 1
                let ny = v / Float(frame.depthHeight) * 2 - 1
                let radial2 = min(1, (nx * nx + ny * ny) / 2)
                var weight = powf(cosIncidence, 1.5) / (1 + 0.6 * d)
                    * max(0.05, 1 - 0.7 * radial2) * sharpness
                weight *= weight   // 平方压弱帧，软权重即接缝羽化
                guard let px = ColorSampler.pixelIndex(
                        u / Float(frame.depthWidth) * Float(frame.imageWidth),
                        count: frame.imageWidth),
                      let py = ColorSampler.pixelIndex(
                        v / Float(frame.depthHeight) * Float(frame.imageHeight),
                        count: frame.imageHeight) else { continue }
                let offset = (py * frame.imageWidth + px) * 4
                colorSums[i] += SIMD3<Float>(Float(bgra[offset + 2]), Float(bgra[offset + 1]),
                                             Float(bgra[offset])) * weight
                colorWeights[i] += weight
            }
        }

        // 没照片命中的顶点退稠密聚合格颜色（本格+26 邻格），再没有才灰
        var photoVertices = 0
        var colors: [SIMD3<UInt8>] = []
        colors.reserveCapacity(vertices.count)
        for (i, vertex) in vertices.enumerated() {
            if colorWeights[i] > 0 {
                photoVertices += 1
                let c = colorSums[i] / colorWeights[i]
                colors.append(SIMD3<UInt8>(UInt8(min(255, max(0, c.x))),
                                           UInt8(min(255, max(0, c.y))),
                                           UInt8(min(255, max(0, c.z)))))
                continue
            }
            let base = key(of: vertex, voxel: voxel)
            var fallback: SIMD3<UInt8>?
            outer: for dx in [Int32(0), -1, 1] {
                for dy in [Int32(0), -1, 1] {
                    for dz in [Int32(0), -1, 1] {
                        if let agg = cells[base &+ SIMD3<Int32>(dx, dy, dz)], agg.weight > 0 {
                            let c = agg.colorSum / agg.weight
                            fallback = SIMD3<UInt8>(UInt8(min(255, max(0, c.x))),
                                                    UInt8(min(255, max(0, c.y))),
                                                    UInt8(min(255, max(0, c.z))))
                            break outer
                        }
                    }
                }
            }
            colors.append(fallback ?? SIMD3<UInt8>(160, 160, 160))
        }

        var stats = "精细 \(vertices.count) 点 · \(faces.count / 3) 面 · 体素 "
            + String(format: "%.1f", voxel * 100)
            + "cm · 稠密射线 \(denseRays) · 关键帧 \(frames.count) · 照片上色 "
            + "\(vertices.isEmpty ? 0 : photoVertices * 100 / vertices.count)% 顶点"
        if droppedVoxels > 0 { stats += " · 体素到顶丢弃 \(droppedVoxels)（范围太大已降级）" }
        guard progress(1, "完成") else { return (nil, "已取消") }
        return (FineModel(generation: generation, vertices: vertices, normals: normals,
                          colors: colors, faces: faces, voxel: voxel,
                          statsText: stats, scanMode: mode), nil)
    }

    /// JPEG 解成 BGRA（CoreImage render 第 0 行是顶行，同 ColorSampler 口径）；
    /// 尺寸与记录对不上整帧不用，免贴错位
    static func decodeBGRA(_ frame: FusionKeyframe) -> [UInt8]? {   // 纹理图集共用
        guard let image = CIImage(data: frame.imageJPEG),
              Int(image.extent.width.rounded()) == frame.imageWidth,
              Int(image.extent.height.rounded()) == frame.imageHeight else { return nil }
        var bytes = [UInt8](repeating: 0, count: frame.imageWidth * frame.imageHeight * 4)
        CIContext().render(image, toBitmap: &bytes, rowBytes: frame.imageWidth * 4,
                           bounds: CGRect(x: 0, y: 0, width: frame.imageWidth,
                                          height: frame.imageHeight),
                           format: .BGRA8, colorSpace: CGColorSpaceCreateDeviceRGB())
        return bytes
    }

    /// 清晰度弱启发式：抽样亮度梯度均值折成 0.5–1.5（素墙天生低，只当弱权重）
    static func sharpnessFactor(_ bgra: [UInt8], width: Int, height: Int) -> Float {   // 纹理图集共用
        guard width > 16, height > 16 else { return 1 }
        var sum: Float = 0
        var count = 0
        for y in stride(from: 8, to: height - 8, by: 16) {
            for x in stride(from: 8, to: width - 16, by: 16) {
                let a = (y * width + x) * 4, b = (y * width + x + 8) * 4
                let lumaA = (Float(bgra[a]) + Float(bgra[a + 1]) + Float(bgra[a + 2])) / 3
                let lumaB = (Float(bgra[b]) + Float(bgra[b + 1]) + Float(bgra[b + 2])) / 3
                sum += abs(lumaB - lumaA)
                count += 1
            }
        }
        guard count > 0 else { return 1 }
        return min(1.5, max(0.5, sum / Float(count) / 12))
    }
}

// MARK: - 高清纹理图集（2026-12-15 第 1 项第一版：图表式 UV + 关键帧投影）
//
// 算法实话（不冒充专业贴图管线）：
// · 输入上限先说清：融合关键帧采集侧硬上限 64 帧（MeshStore
//   fusionFrameLimit）、照片长边 <=1280、JPEG 0.82（fusionJPEG 只缩小
//   不放大）。图集再大也变不出细于这些照片的细节；7 层长扫描摊到
//   64 帧，很多表面根本没被关键帧拍到或只在远处拍到，那些地方如实
//   退回精细模型已有的多帧混合顶点色，不编纹理。
// · 选帧：逐面算最佳关键帧。面心投影进每帧，须在画面内、同像素实测
//   深度与面心深度一致（容差同顶点色 max(0.08, d*0.04)、置信度>=1，
//   这就是遮挡判断：被墙挡住的面在那帧深度图上量到的是墙的深度，
//   对不上就不用那帧）、入射 cos>=0.20（太斜的照片拉伸严重）；评分
//   = 入射角^1.5 × 距离 × 画面中心 × 清晰度弱启发式，与顶点色同一
//   把尺（顶点色最后平方压弱帧，平方不改名次，这里只取第一名）。
// · UV 展开是图表式（chart），不是全局参数化：共边邻接上区域生长，
//   同一最佳帧、面法线与种子法线夹角 <=40°、面心距种子 <=1.5m、
//   每图表 <=8000 面才同图表；图表按种子法线的切平面正交投影定
//   UV。代价如实：40° 内的弯曲会被压平（边缘最多约 23% 压缩），
//   图表包围盒里的空洞浪费图集面积，噪声大的表面图表碎、接缝多。
//   好处是同一图表只来自一张照片、内部无接缝，且实现可验证。
// · 装箱是货架式（shelf，按像素高降序、不旋转），图表间隔 8 像素。
//   目标密度房间 512 / 物件 1024 像素每米，先试 1024/2048/4096
//   图集，4096 还装不下就逐步降密度（下限 32 像素每米）并在状态里
//   报实际密度——长扫描降级的是纹理密度，不删面、不动几何。
// · 光栅化逐纹素做：三角形重心插值出三维点，投影回该图表的照片
//   双线性取色，且逐纹素再查一次深度一致性（面心可见不等于整面
//   可见，深度断裂边的纹素对不上就退顶点色，不把前景颜色抹到
//   后景上）。没帧的面整面退顶点色。极小三角形保证至少落一个
//   纹素，不出透明窟窿。
// · 接缝处理只有边缘扩张（dilation 3 轮填图表外 3 像素，防 mipmap
//   远看时接缝露底色；间隔 8 像素保证相邻图表扩张不串色），没有
//   跨图表曝光均衡、没有多帧羽化混合：不同帧曝光/白平衡不同，
//   图表交界可能看得见色差线，这是第一版明说的没做到。位姿漂移
//   也照样在：照片和几何错位几厘米，纹理就错位几厘米，深度容差
//   只能挡明显遮挡、修不了漂移。
// · 独立开关、只存内存：默认仍是顶点色，图集要用户亲手点生成；
//   失败/取消/删除都不碰原始点云、融合帧和精细网格本身。面数
//   硬顶 50 万（超了明说拒绝、顶点色照用），图集硬顶 4096
//   （RGBA 64MB + 标记 16MB 量级），照片逐帧解码用完即放。
// · UV 约定：内部存 SceneKit 口径（原点左上、V 向下，同融合档
//   注释）；OBJ 的 vt 是原点左下，导出时写 1-V，只翻这一次。

struct FineTextureAtlas {
    let id = UUID()
    let modelID: UUID
    /// 按图表拆分后的顶点（图表交界顶点复制，UV 才不打架）；位置/法线
    /// 与精细网格原值一致，不平滑不抽稀
    let vertices: [SIMD3<Float>]
    let normals: [SIMD3<Float>]
    /// SceneKit 口径：原点左上、V 向下（OBJ 导出时翻成 1-V）
    let uvs: [SIMD2<Float>]
    let faces: [UInt32]
    let image: CGImage
    let size: Int
    let statsText: String
}

/// 图集内存缓存（只留最新一份）：切显示档会拆掉精细页的 StateObject，
/// 不缓存的话切回来图集就没了。绑模型 id，重新生成/删除模型时清掉；
/// 不进存档，杀 App 就没（和精细模型本身同口径）。
enum FineTextureAtlasCache {
    private static let lock = NSLock()
    private static var stored: FineTextureAtlas?

    static func atlas(for modelID: UUID) -> FineTextureAtlas? {
        lock.lock(); defer { lock.unlock() }
        guard let stored, stored.modelID == modelID else { return nil }
        return stored
    }

    static func store(_ atlas: FineTextureAtlas) {
        lock.lock(); stored = atlas; lock.unlock()
    }

    static func clear() {
        lock.lock(); stored = nil; lock.unlock()
    }
}

enum FineTextureAtlasBuilder {
    static let maxFaces = 500_000
    static let atlasSizes = [1024, 2048, 4096]
    static let roomTargetTexelsPerMeter: Float = 512
    static let objectTargetTexelsPerMeter: Float = 1024
    static let minTexelsPerMeter: Float = 32
    static let chartNormalCosine: Float = 0.766   // 约 40°
    static let chartMaxFaces = 8000
    static let chartMaxRadius: Float = 1.5
    static let gutterPixels = 8
    static let dilationRounds = 3
    static let minCosIncidence: Float = 0.20

    struct PixelRect {
        var x = 0
        var y = 0
        var width = 0
        var height = 0
    }

    struct Chart {
        let frameIndex: Int   // -1 = 无可用关键帧，整图表退顶点色
        let faceIndices: [Int]
        let origin: SIMD3<Float>
        let tangent: SIMD3<Float>
        let bitangent: SIMD3<Float>
        let minLocal: SIMD2<Float>
        let maxLocal: SIMD2<Float>
    }

    /// 一帧光栅化要用的东西（逐帧解码、用完即放，不囤 32 张图）
    struct FrameContext {
        let frame: FusionKeyframe
        let bgra: [UInt8]
        let view: simd_float4x4
    }

    private static func local(_ p: SIMD3<Float>, of chart: Chart) -> SIMD2<Float> {
        let d = p - chart.origin
        return SIMD2<Float>(simd_dot(d, chart.tangent), simd_dot(d, chart.bitangent))
    }

    /// 深度一致性 + 投影（选帧和逐纹素复核同一把尺）：点投影进该帧，
    /// 须在画面内、同像素实测深度与点深度差 <= max(0.08, d*0.04) 且
    /// 置信度>=1。返回深度图坐标和点深度；被遮挡/出画面/无深度返回 nil。
    private static func visibleProjection(of p: SIMD3<Float>, frame: FusionKeyframe,
                                          view: simd_float4x4,
                                          maxDepth: Float) -> (u: Float, v: Float, d: Float)? {
        let cam = view * SIMD4<Float>(p.x, p.y, p.z, 1)
        let d = -cam.z
        guard d >= 0.15, d <= maxDepth + 0.5 else { return nil }
        let u = frame.fx * cam.x / d + frame.cx
        let v = frame.cy - frame.fy * cam.y / d
        guard let du = ColorSampler.pixelIndex(u, count: frame.depthWidth),
              let dv = ColorSampler.pixelIndex(v, count: frame.depthHeight) else { return nil }
        let idx = dv * frame.depthWidth + du
        let measured = frame.depths[idx]
        guard frame.confidences[idx] >= 1, measured.isFinite, measured > 0,
              abs(measured - d) <= max(0.08, measured * 0.04) else { return nil }
        return (u, v, d)
    }

    /// 照片双线性取色（连续坐标以像素中心为整数+0.5，同投影口径）
    private static func bilinear(_ bgra: [UInt8], width: Int, height: Int,
                                 x: Float, y: Float) -> SIMD3<Float> {
        let fx = min(max(x - 0.5, 0), Float(width - 1))
        let fy = min(max(y - 0.5, 0), Float(height - 1))
        let x0 = Int(fx.rounded(.down)), y0 = Int(fy.rounded(.down))
        let x1 = min(x0 + 1, width - 1), y1 = min(y0 + 1, height - 1)
        let tx = fx - Float(x0), ty = fy - Float(y0)
        func px(_ i: Int, _ j: Int) -> SIMD3<Float> {
            let o = (j * width + i) * 4
            return SIMD3<Float>(Float(bgra[o + 2]), Float(bgra[o + 1]), Float(bgra[o]))
        }
        let top = px(x0, y0) * (1 - tx) + px(x1, y0) * tx
        let bottom = px(x0, y1) * (1 - tx) + px(x1, y1) * tx
        return top * (1 - ty) + bottom * ty
    }

    /// 货架式装箱：按像素高降序逐行摆、不旋转；装不下返回 nil 让调用方
    /// 换大图集或降密度。确定性：同高按宽、再按图表序号。
    private static func pack(charts: [Chart], density: Float, size: Int) -> [PixelRect]? {
        let dims: [(w: Int, h: Int)] = charts.map { chart in
            let w = Int(((chart.maxLocal.x - chart.minLocal.x) * density).rounded(.up)) + 1
            let h = Int(((chart.maxLocal.y - chart.minLocal.y) * density).rounded(.up)) + 1
            return (max(2, w), max(2, h))
        }
        let order = charts.indices.sorted { a, b in
            dims[a].h != dims[b].h ? dims[a].h > dims[b].h
                : (dims[a].w != dims[b].w ? dims[a].w > dims[b].w : a < b)
        }
        var rects = [PixelRect](repeating: PixelRect(), count: charts.count)
        var x = 0, y = 0, shelfHeight = 0
        for i in order {
            let w = dims[i].w, h = dims[i].h
            guard w <= size, h <= size else { return nil }
            if x + w > size {
                y += shelfHeight + gutterPixels
                x = 0
                shelfHeight = 0
            }
            guard y + h <= size else { return nil }
            rects[i] = PixelRect(x: x, y: y, width: w, height: h)
            x += w + gutterPixels
            shelfHeight = max(shelfHeight, h)
        }
        return rects
    }

    /// 后台调用。progress 返回 false = 用户取消，立刻收手，原数据不动。
    static func build(model: FineModel, frames input: [FusionKeyframe],
                      progress: (Double, String) -> Bool)
        -> (atlas: FineTextureAtlas?, error: String?) {
        let faceCount = model.faces.count / 3
        guard model.faces.count % 3 == 0, faceCount > 0,
              model.normals.count == model.vertices.count,
              model.colors.count == model.vertices.count,
              model.faces.allSatisfy({ Int($0) < model.vertices.count }) else {
            return (nil, "精细模型数据不完整，请重新生成精细模型")
        }
        guard faceCount <= maxFaces else {
            return (nil, "精细网格 \(faceCount) 面超过纹理图集上限 \(maxFaces) 面，"
                    + "为防内存溢出不生成图集；顶点色和原始数据照常可用")
        }
        let frames = Array(input.filter(FusionModelBuilder.isValid)
            .sorted { $0.timestamp < $1.timestamp }.prefix(32))
        guard !frames.isEmpty else {
            return (nil, "没有融合关键帧，做不了纹理图集；顶点色照常可用")
        }
        let maxDepth: Float = model.scanMode == .object ? 3 : 5
        guard progress(0.03, "纹理图集：逐面选最佳关键帧…") else { return (nil, "已取消") }

        // 面心 / 面法线（顶点法线平均，比几何法线平滑，图表不容易碎；
        // 退化面单独计数跳过，不进图集网格）
        var centroids = [SIMD3<Float>](repeating: .zero, count: faceCount)
        var faceNormals = [SIMD3<Float>](repeating: SIMD3<Float>(0, 1, 0), count: faceCount)
        var validFace = [Bool](repeating: false, count: faceCount)
        var degenerate = 0
        for f in 0..<faceCount {
            let a = Int(model.faces[f * 3]), b = Int(model.faces[f * 3 + 1])
            let c = Int(model.faces[f * 3 + 2])
            let pa = model.vertices[a], pb = model.vertices[b], pc = model.vertices[c]
            guard pa.x.isFinite, pa.y.isFinite, pa.z.isFinite,
                  pb.x.isFinite, pb.y.isFinite, pb.z.isFinite,
                  pc.x.isFinite, pc.y.isFinite, pc.z.isFinite,
                  simd_length(simd_cross(pb - pa, pc - pa)) > 1e-12 else {
                degenerate += 1
                continue
            }
            validFace[f] = true
            centroids[f] = (pa + pb + pc) / 3
            let n = model.normals[a] + model.normals[b] + model.normals[c]
            faceNormals[f] = simd_length(n) > 1e-9 ? simd_normalize(n)
                : simd_normalize(simd_cross(pb - pa, pc - pa))
        }
        guard validFace.contains(true) else { return (nil, "精细网格没有有效面") }

        // ① 逐面选帧（帧在外层：每帧只解码一次算清晰度，用完即放）
        var bestFrame = [Int](repeating: -1, count: faceCount)
        var bestScore = [Float](repeating: 0, count: faceCount)
        for (frameIndex, frame) in frames.enumerated() {
            guard progress(0.05 + 0.25 * Double(frameIndex) / Double(frames.count),
                           "纹理图集：选帧 \(frameIndex + 1)/\(frames.count)…")
            else { return (nil, "已取消") }
            guard let bgra = FineModelBuilder.decodeBGRA(frame) else { continue }
            let sharpness = FineModelBuilder.sharpnessFactor(
                bgra, width: frame.imageWidth, height: frame.imageHeight)
            let view = simd_inverse(frame.transform)
            let camera = SIMD3<Float>(frame.transform.columns.3.x,
                                      frame.transform.columns.3.y,
                                      frame.transform.columns.3.z)
            for f in 0..<faceCount where validFace[f] {
                let toCamera = camera - centroids[f]
                let distance = simd_length(toCamera)
                guard distance > 0.05 else { continue }
                let cosIncidence = simd_dot(faceNormals[f], toCamera / distance)
                guard cosIncidence >= minCosIncidence,
                      let p = visibleProjection(of: centroids[f], frame: frame,
                                                view: view, maxDepth: maxDepth)
                else { continue }
                let nx = p.u / Float(frame.depthWidth) * 2 - 1
                let ny = p.v / Float(frame.depthHeight) * 2 - 1
                let radial2 = min(1, (nx * nx + ny * ny) / 2)
                let score = powf(cosIncidence, 1.5) / (1 + 0.6 * p.d)
                    * max(0.05, 1 - 0.7 * radial2) * sharpness
                if score > bestScore[f] {
                    bestScore[f] = score
                    bestFrame[f] = frameIndex
                }
            }
        }
        let framedFaces = (0..<faceCount).filter { validFace[$0] && bestFrame[$0] >= 0 }.count
        guard framedFaces > 0 else {
            return (nil, "关键帧和精细网格对不上（没有面通过可见性检查），不硬贴；顶点色照常可用")
        }

        // ② 共边邻接（每面 3 个邻居槽；非流形边只连先到的一对，不猜）
        guard progress(0.32, "纹理图集：分图表…") else { return (nil, "已取消") }
        var neighbors = [Int32](repeating: -1, count: faceCount * 3)
        var edgeOwner: [UInt64: Int] = [:]
        edgeOwner.reserveCapacity(faceCount * 2)
        for f in 0..<faceCount where validFace[f] {
            for slot in 0..<3 {
                let a = model.faces[f * 3 + slot]
                let b = model.faces[f * 3 + (slot + 1) % 3]
                let key = (UInt64(min(a, b)) << 32) | UInt64(max(a, b))
                if let other = edgeOwner[key] {
                    if neighbors[other] == -1, other / 3 != f {
                        neighbors[other] = Int32(f)
                        neighbors[f * 3 + slot] = Int32(other / 3)
                    }
                } else {
                    edgeOwner[key] = f * 3 + slot
                }
            }
        }
        edgeOwner.removeAll()

        // 区域生长分图表：同帧 + 法线 40° 内 + 距种子 1.5m 内 + 面数封顶
        var assigned = [Bool](repeating: false, count: faceCount)
        var charts: [Chart] = []
        for seed in 0..<faceCount where validFace[seed] && !assigned[seed] {
            var queue = [seed]
            assigned[seed] = true
            var head = 0
            while head < queue.count {
                let f = queue[head]
                head += 1
                for slot in 0..<3 {
                    let n = neighbors[f * 3 + slot]
                    guard n >= 0, queue.count < chartMaxFaces else { continue }
                    let g = Int(n)
                    guard validFace[g], !assigned[g], bestFrame[g] == bestFrame[seed],
                          simd_dot(faceNormals[g], faceNormals[seed]) >= chartNormalCosine,
                          simd_distance(centroids[g], centroids[seed]) <= chartMaxRadius
                    else { continue }
                    assigned[g] = true
                    queue.append(g)
                }
            }
            let normal = faceNormals[seed]
            let helper: SIMD3<Float> = abs(normal.y) < 0.9
                ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
            let tangent = simd_normalize(simd_cross(helper, normal))
            let bitangent = simd_cross(normal, tangent)
            var lo = SIMD2<Float>(.greatestFiniteMagnitude, .greatestFiniteMagnitude)
            var hi = SIMD2<Float>(-.greatestFiniteMagnitude, -.greatestFiniteMagnitude)
            for f in queue {
                for k in 0..<3 {
                    let d = model.vertices[Int(model.faces[f * 3 + k])] - centroids[seed]
                    let l = SIMD2<Float>(simd_dot(d, tangent), simd_dot(d, bitangent))
                    lo = SIMD2<Float>(min(lo.x, l.x), min(lo.y, l.y))
                    hi = SIMD2<Float>(max(hi.x, l.x), max(hi.y, l.y))
                }
            }
            charts.append(Chart(frameIndex: bestFrame[seed], faceIndices: queue,
                                origin: centroids[seed], tangent: tangent,
                                bitangent: bitangent, minLocal: lo, maxLocal: hi))
        }
        neighbors.removeAll()
        guard !charts.isEmpty else { return (nil, "纹理图集分不出图表") }

        // ③ 定图集尺寸/密度：先按目标密度试小到大，4096 装不下才降密度
        let target: Float = model.scanMode == .object
            ? objectTargetTexelsPerMeter : roomTargetTexelsPerMeter
        var density = target
        var size = atlasSizes[atlasSizes.count - 1]
        var rects: [PixelRect]?
        for candidate in atlasSizes {
            if let packed = pack(charts: charts, density: density, size: candidate) {
                size = candidate
                rects = packed
                break
            }
        }
        while rects == nil, density > minTexelsPerMeter {
            density = max(minTexelsPerMeter, density * 0.85)
            rects = pack(charts: charts, density: density, size: size)
        }
        guard let rects else {
            return (nil, "表面太大，4096 图集降到 \(Int(minTexelsPerMeter)) 像素/米仍装不下；"
                    + "顶点色和原始数据照常可用")
        }
        guard progress(0.40, "纹理图集 \(size)×\(size) · \(charts.count) 图表 · "
                       + "\(Int(density.rounded())) 像素/米，投影照片…")
        else { return (nil, "已取消") }

        // ④ 按图表拆顶点 + UV
        var vertices: [SIMD3<Float>] = []
        var normals: [SIMD3<Float>] = []
        var uvs: [SIMD2<Float>] = []
        var faces: [UInt32] = []
        for (ci, chart) in charts.enumerated() {
            var remap: [UInt32: UInt32] = [:]
            for f in chart.faceIndices {
                for k in 0..<3 {
                    let old = model.faces[f * 3 + k]
                    if let mapped = remap[old] {
                        faces.append(mapped)
                    } else {
                        let p = model.vertices[Int(old)]
                        let l = local(p, of: chart)
                        remap[old] = UInt32(vertices.count)
                        faces.append(UInt32(vertices.count))
                        vertices.append(p)
                        normals.append(model.normals[Int(old)])
                        uvs.append(SIMD2<Float>(
                            (Float(rects[ci].x) + (l.x - chart.minLocal.x) * density) / Float(size),
                            (Float(rects[ci].y) + (l.y - chart.minLocal.y) * density) / Float(size)))
                    }
                }
            }
        }

        // ⑤ 光栅化：按帧分组（每帧只解码一次），逐纹素复核遮挡
        var rgba = [UInt8](repeating: 0, count: size * size * 4)
        var filled = [UInt8](repeating: 0, count: size * size)   // 1 照片 2 顶点色 3 扩张
        var chartsByFrame: [Int: [Int]] = [:]
        for (ci, chart) in charts.enumerated() {
            chartsByFrame[chart.frameIndex, default: []].append(ci)
        }
        var doneCharts = 0
        let progressStep = max(1, charts.count / 50)
        for frameIndex in chartsByFrame.keys.sorted() {
            var context: FrameContext?
            if frameIndex >= 0, let bgra = FineModelBuilder.decodeBGRA(frames[frameIndex]) {
                context = FrameContext(frame: frames[frameIndex], bgra: bgra,
                                       view: simd_inverse(frames[frameIndex].transform))
            }
            for ci in chartsByFrame[frameIndex] ?? [] {
                doneCharts += 1
                if doneCharts % progressStep == 0,
                   !progress(0.42 + 0.46 * Double(doneCharts) / Double(charts.count),
                             "纹理图集：投影照片 \(doneCharts)/\(charts.count) 图表…") {
                    return (nil, "已取消")
                }
                let chart = charts[ci]
                let rect = rects[ci]
                for f in chart.faceIndices {
                    let ids = (0..<3).map { Int(model.faces[f * 3 + $0]) }
                    let ps = ids.map { model.vertices[$0] }
                    let cs = ids.map {
                        SIMD3<Float>(Float(model.colors[$0].x), Float(model.colors[$0].y),
                                     Float(model.colors[$0].z))
                    }
                    let pxs: [SIMD2<Float>] = ps.map {
                        let l = local($0, of: chart)
                        return SIMD2<Float>(Float(rect.x) + (l.x - chart.minLocal.x) * density,
                                            Float(rect.y) + (l.y - chart.minLocal.y) * density)
                    }
                    func plot(_ x: Int, _ y: Int, _ w: SIMD3<Float>) {
                        let position = ps[0] * w.x + ps[1] * w.y + ps[2] * w.z
                        var color = cs[0] * w.x + cs[1] * w.y + cs[2] * w.z
                        var mark: UInt8 = 2
                        if let context,
                           let p = visibleProjection(of: position, frame: context.frame,
                                                     view: context.view, maxDepth: maxDepth) {
                            color = bilinear(
                                context.bgra, width: context.frame.imageWidth,
                                height: context.frame.imageHeight,
                                x: p.u / Float(context.frame.depthWidth)
                                    * Float(context.frame.imageWidth),
                                y: p.v / Float(context.frame.depthHeight)
                                    * Float(context.frame.imageHeight))
                            mark = 1
                        }
                        let o = (y * size + x) * 4
                        rgba[o] = UInt8(min(255, max(0, color.x.rounded())))
                        rgba[o + 1] = UInt8(min(255, max(0, color.y.rounded())))
                        rgba[o + 2] = UInt8(min(255, max(0, color.z.rounded())))
                        rgba[o + 3] = 255
                        filled[y * size + x] = mark
                    }
                    let denom = (pxs[1].y - pxs[2].y) * (pxs[0].x - pxs[2].x)
                        + (pxs[2].x - pxs[1].x) * (pxs[0].y - pxs[2].y)
                    var plotted = 0
                    if abs(denom) > 1e-9 {
                        let xLo = max(rect.x, Int(min(pxs[0].x, pxs[1].x, pxs[2].x).rounded(.down)))
                        let xHi = min(rect.x + rect.width - 1,
                                      Int(max(pxs[0].x, pxs[1].x, pxs[2].x).rounded(.up)))
                        let yLo = max(rect.y, Int(min(pxs[0].y, pxs[1].y, pxs[2].y).rounded(.down)))
                        let yHi = min(rect.y + rect.height - 1,
                                      Int(max(pxs[0].y, pxs[1].y, pxs[2].y).rounded(.up)))
                        if xLo <= xHi, yLo <= yHi {
                            for y in yLo...yHi {
                                for x in xLo...xHi {
                                    let q = SIMD2<Float>(Float(x) + 0.5, Float(y) + 0.5)
                                    let w0 = ((pxs[1].y - pxs[2].y) * (q.x - pxs[2].x)
                                        + (pxs[2].x - pxs[1].x) * (q.y - pxs[2].y)) / denom
                                    let w1 = ((pxs[2].y - pxs[0].y) * (q.x - pxs[2].x)
                                        + (pxs[0].x - pxs[2].x) * (q.y - pxs[2].y)) / denom
                                    let w2 = 1 - w0 - w1
                                    // 小容差盖住图表内三角共边，不留针孔
                                    guard w0 >= -0.01, w1 >= -0.01, w2 >= -0.01 else { continue }
                                    plot(x, y, SIMD3<Float>(w0, w1, w2))
                                    plotted += 1
                                }
                            }
                        }
                    }
                    if plotted == 0 {
                        // 极小/压扁三角形：面心至少落一个纹素，不出窟窿
                        let c = (pxs[0] + pxs[1] + pxs[2]) / 3
                        let x = min(rect.x + rect.width - 1, max(rect.x, Int(c.x.rounded(.down))))
                        let y = min(rect.y + rect.height - 1, max(rect.y, Int(c.y.rounded(.down))))
                        plot(x, y, SIMD3<Float>(1.0 / 3, 1.0 / 3, 1.0 / 3))
                    }
                }
            }
        }
        let photoTexels = filled.filter { $0 == 1 }.count
        let fallbackTexels = filled.filter { $0 == 2 }.count

        // ⑥ 边缘扩张 3 轮（间隔 8 像素，相邻图表各扩 3 不串色），
        // 剩下没填的底色给中灰，mipmap 远看不露黑边
        for round in 0..<dilationRounds {
            guard progress(0.90 + 0.06 * Double(round) / Double(dilationRounds),
                           "纹理图集：接缝边缘扩张…") else { return (nil, "已取消") }
            let previous = filled
            for y in 0..<size {
                for x in 0..<size where previous[y * size + x] == 0 {
                    var source = -1
                    if x > 0, previous[y * size + x - 1] != 0 { source = y * size + x - 1 }
                    else if x + 1 < size, previous[y * size + x + 1] != 0 { source = y * size + x + 1 }
                    else if y > 0, previous[(y - 1) * size + x] != 0 { source = (y - 1) * size + x }
                    else if y + 1 < size, previous[(y + 1) * size + x] != 0 { source = (y + 1) * size + x }
                    guard source >= 0 else { continue }
                    for k in 0..<4 { rgba[(y * size + x) * 4 + k] = rgba[source * 4 + k] }
                    filled[y * size + x] = 3
                }
            }
        }
        for i in 0..<(size * size) where filled[i] == 0 {
            rgba[i * 4] = 96; rgba[i * 4 + 1] = 96; rgba[i * 4 + 2] = 96; rgba[i * 4 + 3] = 255
        }
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let image = CGImage(
                width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: size * 4, space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: true,
                intent: .defaultIntent) else {
            return (nil, "纹理图集图片生成失败；顶点色照常可用")
        }
        let covered = photoTexels + fallbackTexels
        var stats = "纹理图集 \(size)×\(size) · \(Int(density.rounded())) 像素/米 · "
            + "\(charts.count) 图表 · 关键帧 \(frames.count) · 有照片的面 "
            + "\(framedFaces * 100 / max(1, faceCount - degenerate))% · 照片纹素 "
            + "\(covered > 0 ? photoTexels * 100 / covered : 0)%（其余退顶点色）"
        if density < target { stats += " · 表面大已降密度（目标 \(Int(target))）" }
        if degenerate > 0 { stats += " · 跳过退化面 \(degenerate)" }
        guard progress(1, "完成") else { return (nil, "已取消") }
        return (FineTextureAtlas(modelID: model.id, vertices: vertices, normals: normals,
                                 uvs: uvs, faces: faces, image: image, size: size,
                                 statsText: stats), nil)
    }

    /// SceneKit 几何（主线程调）：数组摊平防 SIMD 步长坑（同 modelMesh），
    /// 恒定光照同融合档（照片本身带明暗，再打灯会洗白）
    static func geometry(for atlas: FineTextureAtlas) -> SCNGeometry {
        var vertexFloats: [Float] = []
        vertexFloats.reserveCapacity(atlas.vertices.count * 3)
        for v in atlas.vertices { vertexFloats.append(contentsOf: [v.x, v.y, v.z]) }
        var normalFloats: [Float] = []
        normalFloats.reserveCapacity(atlas.normals.count * 3)
        for n in atlas.normals { normalFloats.append(contentsOf: [n.x, n.y, n.z]) }
        var uvFloats: [Float] = []
        uvFloats.reserveCapacity(atlas.uvs.count * 2)
        for uv in atlas.uvs { uvFloats.append(contentsOf: [uv.x, uv.y]) }
        let sources = [
            SCNGeometrySource(data: vertexFloats.withUnsafeBytes { Data($0) },
                              semantic: .vertex, vectorCount: atlas.vertices.count,
                              usesFloatComponents: true, componentsPerVector: 3,
                              bytesPerComponent: 4, dataOffset: 0, dataStride: 12),
            SCNGeometrySource(data: normalFloats.withUnsafeBytes { Data($0) },
                              semantic: .normal, vectorCount: atlas.normals.count,
                              usesFloatComponents: true, componentsPerVector: 3,
                              bytesPerComponent: 4, dataOffset: 0, dataStride: 12),
            SCNGeometrySource(data: uvFloats.withUnsafeBytes { Data($0) },
                              semantic: .texcoord, vectorCount: atlas.uvs.count,
                              usesFloatComponents: true, componentsPerVector: 2,
                              bytesPerComponent: 4, dataOffset: 0, dataStride: 8),
        ]
        let element = SCNGeometryElement(
            data: atlas.faces.withUnsafeBytes { Data($0) }, primitiveType: .triangles,
            primitiveCount: atlas.faces.count / 3, bytesPerIndex: 4)
        let geometry = SCNGeometry(sources: sources, elements: [element])
        let material = SCNMaterial()
        material.diffuse.contents = atlas.image
        material.diffuse.magnificationFilter = .linear
        material.diffuse.minificationFilter = .linear
        material.diffuse.mipFilter = .linear
        material.diffuse.wrapS = .clamp
        material.diffuse.wrapT = .clamp
        material.lightingModel = .constant
        material.isDoubleSided = true
        geometry.materials = [material]
        return geometry
    }

    /// OBJ + MTL + PNG 图集三件套（同目录同前缀，mtllib/map_Kd 只写
    /// 文件名，三个文件一起存/发才有纹理）。坐标保持 AR 世界 Y-up 米、
    /// 不居中（同顶点色 OBJ，可对照）；vt 按 OBJ 约定翻成 1-V。
    /// v 行不带顶点色：有的软件会把顶点色乘到纹理上、整模型发暗。
    static func exportOBJ(model: FineModel, atlas: FineTextureAtlas) throws -> [URL] {
        guard atlas.modelID == model.id, !atlas.vertices.isEmpty, atlas.faces.count >= 3,
              atlas.uvs.count == atlas.vertices.count,
              atlas.normals.count == atlas.vertices.count,
              let png = UIImage(cgImage: atlas.image).pngData() else {
            throw NSError(domain: "LiDARScan", code: 10,
                          userInfo: [NSLocalizedDescriptionKey: "纹理图集数据不完整，请重新生成图集"])
        }
        let stamp = ISO8601DateFormatter().string(from: Date())
            .replacingOccurrences(of: ":", with: "")
        let base = "scan-fine-textured-\(stamp)"
        let directory = FileManager.default.temporaryDirectory
        let objURL = directory.appendingPathComponent("\(base).obj")
        let mtlURL = directory.appendingPathComponent("\(base).mtl")
        let pngURL = directory.appendingPathComponent("\(base)-atlas.png")
        var data = Data()
        data.reserveCapacity(atlas.vertices.count * 100 + atlas.faces.count * 12)
        data.append(contentsOf: ("# 扫一扫 Pro 精细模型纹理版: 稀疏 TSDF + surface nets, "
            + "图表式 UV + 关键帧照片投影图集(无照片处退顶点色, 无曝光均衡), "
            + "AR 世界 Y-up 米, 未修漂移\n# \(model.statsText)\n# \(atlas.statsText)\n"
            + "mtllib \(base).mtl\n").utf8)
        for v in atlas.vertices {
            data.append(contentsOf: "v \(v.x) \(v.y) \(v.z)\n".utf8)
        }
        for uv in atlas.uvs {
            data.append(contentsOf: "vt \(uv.x) \(1 - uv.y)\n".utf8)
        }
        for n in atlas.normals {
            data.append(contentsOf: "vn \(n.x) \(n.y) \(n.z)\n".utf8)
        }
        data.append(contentsOf: "usemtl fine_texture\n".utf8)
        for f in stride(from: 0, to: atlas.faces.count, by: 3) {
            let a = atlas.faces[f] + 1, b = atlas.faces[f + 1] + 1, c = atlas.faces[f + 2] + 1
            data.append(contentsOf: "f \(a)/\(a)/\(a) \(b)/\(b)/\(b) \(c)/\(c)/\(c)\n".utf8)
        }
        let mtl = "newmtl fine_texture\nKa 1.000 1.000 1.000\nKd 1.000 1.000 1.000\n"
            + "Ks 0.000 0.000 0.000\nd 1.0\nillum 1\nmap_Kd \(base)-atlas.png\n"
        try png.write(to: pngURL)
        try Data(mtl.utf8).write(to: mtlURL)
        try data.write(to: objURL)
        return [objURL, mtlURL, pngURL]
    }
}

/// 精细模型页状态：生成在后台串行跑，取消标志加锁（进度回调里查）
final class FineModelController: ObservableObject {
    @Published var model: FineModel?
    @Published var atlas: FineTextureAtlas?
    @Published var busy = false
    @Published var fraction: Double = 0
    @Published var status = ""
    private let lock = NSLock()
    private var cancelled = false
    private let queue = DispatchQueue(label: "com.lidarscan.fine-model", qos: .userInitiated)

    func cancel() {
        lock.lock(); cancelled = true; lock.unlock()
    }

    func generate(meshStore: MeshStore, trajectoryStore: TrajectoryStore) {
        guard !busy else { return }
        lock.lock(); cancelled = false; lock.unlock()
        busy = true
        fraction = 0
        status = "准备数据…"
        queue.async { [weak self] in
            guard let self else { return }
            meshStore.waitForPendingDepthProcessing()
            let dense = meshStore.fineDenseSnapshot()
            let frames = meshStore.fusionSnapshot()
            let mode = meshStore.scanMode
            let trajectory = trajectoryStore.snapshot().samples.compactMap { sample in
                sample.worldPosition.map {
                    FineModelBuilder.CameraSample(time: sample.timestamp, position: $0)
                }
            }
            let outcome = FineModelBuilder.build(
                dense: dense.points, denseVoxel: dense.voxel, frames: frames,
                trajectory: trajectory, mode: mode, generation: dense.generation
            ) { [weak self] fraction, text in
                guard let self else { return false }
                self.lock.lock(); let stop = self.cancelled; self.lock.unlock()
                DispatchQueue.main.async {
                    self.fraction = fraction
                    self.status = text
                }
                return !stop
            }
            DispatchQueue.main.async {
                self.busy = false
                if let model = outcome.model {
                    if meshStore.storeFineModel(model) {
                        self.model = model
                        self.atlas = nil   // 旧图集是旧网格的，不留
                        FineTextureAtlasCache.clear()
                        self.status = model.statsText
                    } else {
                        self.status = "扫描数据已清空，本次精细模型丢弃"
                    }
                } else {
                    self.status = (outcome.error ?? "生成失败") + "；原始点云和融合档不受影响"
                }
            }
        }
    }

    /// 纹理图集独立生成（默认不跑）：与精细模型共用后台串行队列和
    /// 进度/取消，失败只报原因，精细网格和原始数据一根汗毛不动。
    func generateAtlas(meshStore: MeshStore, model: FineModel) {
        guard !busy else { return }
        lock.lock(); cancelled = false; lock.unlock()
        busy = true
        fraction = 0
        status = "纹理图集：准备关键帧…"
        queue.async { [weak self] in
            guard let self else { return }
            meshStore.waitForPendingDepthProcessing()
            let frames = meshStore.fusionSnapshot()
            let outcome = FineTextureAtlasBuilder.build(model: model, frames: frames) {
                [weak self] fraction, text in
                guard let self else { return false }
                self.lock.lock(); let stop = self.cancelled; self.lock.unlock()
                DispatchQueue.main.async {
                    self.fraction = fraction
                    self.status = text
                }
                return !stop
            }
            DispatchQueue.main.async {
                self.busy = false
                if let atlas = outcome.atlas {
                    // 生成期间扫描被清空/模型被删或换掉：旧坐标图集丢弃
                    if meshStore.fineModelSnapshot()?.id == model.id, self.model?.id == model.id {
                        FineTextureAtlasCache.store(atlas)
                        self.atlas = atlas
                        self.status = atlas.statsText
                    } else {
                        self.status = "扫描数据已变化，本次纹理图集丢弃"
                    }
                } else {
                    self.status = (outcome.error ?? "纹理图集生成失败")
                        + "；精细网格和原始数据不受影响"
                }
            }
        }
    }
}

struct FineModelView: View {
    let meshStore: MeshStore
    let trajectoryStore: TrajectoryStore
    @StateObject private var controller = FineModelController()
    @State private var shareURLs: [URL] = []
    @State private var showShare = false
    @State private var exporting = false
    /// 纹理图集独立开关：默认顶点色，旧路径一字不改；生成完用户亲手切
    @State private var showTexture = false

    var body: some View {
        VStack(spacing: 10) {
            if let model = controller.model {
                if showTexture, let atlas = controller.atlas, atlas.modelID == model.id {
                    FineSceneView(model: model, atlas: atlas).id("纹理-\(atlas.id)")
                } else {
                    FineSceneView(model: model).id("顶点色-\(model.id)")
                }
            } else {
                Spacer()
                Image(systemName: "cube.transparent").font(.largeTitle)
                    .foregroundColor(.secondary)
                Text("精细模型：扫后把稠密点云和关键帧深度融合成连续网格，照片多帧混合上色（顶点色），之后可再生成纹理图集。大扫描自动加粗体素；不修位姿漂移，原始数据不动，只存内存。")
                    .font(.footnote).foregroundColor(.secondary)
                    .multilineTextAlignment(.center).padding(.horizontal)
                Spacer()
            }
            if controller.busy {
                ProgressView(value: controller.fraction)
                Text(controller.status).font(.footnote).foregroundColor(.secondary)
                Button("取消生成", role: .destructive) { controller.cancel() }
            } else {
                if !controller.status.isEmpty {
                    Text(controller.status).font(.footnote).foregroundColor(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                HStack(spacing: 12) {
                    Button(controller.model == nil ? "生成精细模型" : "重新生成") {
                        controller.generate(meshStore: meshStore,
                                            trajectoryStore: trajectoryStore)
                    }
                    .buttonStyle(.borderedProminent)
                    if let model = controller.model {
                        Button(exporting ? "导出中…" : "导出 OBJ") { export(model) }
                            .buttonStyle(.bordered).disabled(exporting)
                        Button("删除", role: .destructive) {
                            meshStore.clearFineModel()
                            FineTextureAtlasCache.clear()
                            controller.model = nil
                            controller.atlas = nil
                            showTexture = false
                            controller.status = "精细模型已删，原始数据还在"
                        }
                        .buttonStyle(.bordered)
                    }
                }
                if let model = controller.model {
                    if let atlas = controller.atlas, atlas.modelID == model.id {
                        Picker("颜色", selection: $showTexture) {
                            Text("顶点色").tag(false)
                            Text("纹理图集").tag(true)
                        }
                        .pickerStyle(.segmented)
                        HStack(spacing: 12) {
                            Button("重新生成图集") {
                                controller.generateAtlas(meshStore: meshStore, model: model)
                            }
                            .buttonStyle(.bordered)
                            Button(exporting ? "导出中…" : "导出纹理 OBJ+MTL+图") {
                                exportTextured(model, atlas)
                            }
                            .buttonStyle(.bordered).disabled(exporting)
                        }
                    } else {
                        Button("生成纹理图集") {
                            controller.generateAtlas(meshStore: meshStore, model: model)
                        }
                        .buttonStyle(.bordered)
                    }
                    Text("纹理来自最多 64 帧长边 1280 的关键帧照片，细于照片的细节没有；没拍到或被挡住处退顶点色，图表交界可能有曝光色差。")
                        .font(.caption2).foregroundColor(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
        .padding(.horizontal)
        .padding(.bottom, 8)
        .onAppear {
            if controller.model == nil, let cached = meshStore.fineModelSnapshot() {
                controller.model = cached
                controller.status = cached.statsText
            }
            if controller.atlas == nil, let model = controller.model {
                controller.atlas = FineTextureAtlasCache.atlas(for: model.id)
            }
        }
        .sheet(isPresented: $showShare) {
            if !shareURLs.isEmpty { ShareSheetMulti(items: shareURLs) }
        }
    }

    private func export(_ model: FineModel) {
        exporting = true
        DispatchQueue.global(qos: .userInitiated).async {
            let result = Result { try Exporters.exportFineModelOBJ(model) }
            DispatchQueue.main.async {
                exporting = false
                switch result {
                case .success(let url): shareURLs = [url]; showShare = true
                case .failure(let error):
                    controller.status = "导出失败：\(error.localizedDescription)"
                }
            }
        }
    }

    private func exportTextured(_ model: FineModel, _ atlas: FineTextureAtlas) {
        exporting = true
        DispatchQueue.global(qos: .userInitiated).async {
            let result = Result { try FineTextureAtlasBuilder.exportOBJ(model: model, atlas: atlas) }
            DispatchQueue.main.async {
                exporting = false
                switch result {
                case .success(let urls): shareURLs = urls; showShare = true
                case .failure(let error):
                    controller.status = "导出失败：\(error.localizedDescription)"
                }
            }
        }
    }
}

/// 精细网格场景：复用 3D 页取景/网格/相机（Model3DView.apply），不另写一份
private struct FineSceneView: UIViewRepresentable {
    let model: FineModel
    var atlas: FineTextureAtlas? = nil

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView(frame: .zero)
        view.backgroundColor = UIColor(white: 0.12, alpha: 1)
        view.allowsCameraControl = true
        view.isPlaying = true
        let (minP, maxP) = Model3DView.robustBounds(model.vertices)
        Model3DView.apply(
            Model3DView.Prepared(
                geometry: atlas.map { Model3DView.PreparedGeometry.fineTextured($0) }
                    ?? .mesh(vertices: model.vertices, faces: model.faces,
                             colors: model.colors, normals: model.normals),
                drawnText: model.statsText, minP: minP, maxP: maxP,
                selection: Model3DView.Selection(displayMode: 4, insideView: false,
                                                 cropRadius: 0),
                scanMode: model.scanMode, cameraPosition: nil),
            to: view)
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {}
}
