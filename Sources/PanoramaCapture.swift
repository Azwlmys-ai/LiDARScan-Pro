import ARKit
import RealityKit
import simd
import SwiftUI

/// 全景拍摄 v1：站一个点转着拍。
/// 画面中央一个圆圈（准星，圆环随对准进度填充，满了自动拍），黄色靶心圆圈标出下一个要拍的方向；
/// 拍满 10 个方向后进 3D 球面浏览（照片按拍摄位姿排在球面上，拖动看四周），照片 + 位姿可导出。
/// 像素级无缝拼接不在 v1：先做引导拍摄 + 按位姿排布的球面浏览。
struct PanoramaCaptureView: View {
    @StateObject private var session = PanoramaSession()
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            ZStack {
                if session.isDone {
                    PanoramaViewerView(shots: session.shots)
                } else {
                    PanoramaARView(session: session)
                    GeometryReader { geo in
                        ZStack {
                            // 靶心：下一个要拍的方向（投影到屏幕上，超界时夹在边缘）
                            if let targetPoint = session.targetScreenPoint {
                                Circle()
                                    .stroke(Color.yellow, lineWidth: 3)
                                    .frame(width: 72, height: 72)
                                    .position(targetPoint)
                                Circle()
                                    .fill(Color.yellow)
                                    .frame(width: 10, height: 10)
                                    .position(targetPoint)
                            }
                            // 中央圆圈准星 + 对准进度环（满了自动拍）
                            ZStack {
                                Circle()
                                    .stroke(Color.white.opacity(0.7), lineWidth: 2)
                                    .frame(width: 72, height: 72)
                                Circle()
                                    .trim(from: 0, to: session.alignmentProgress)
                                    .stroke(session.aligned ? Color.green : Color.cyan, lineWidth: 5)
                                    .frame(width: 72, height: 72)
                                    .rotationEffect(.degrees(-90))
                                Text("\(Int(session.alignmentProgress * 100))%")
                                    .font(.caption2)
                                    .foregroundColor(.white)
                            }
                            .position(x: geo.size.width / 2, y: geo.size.height / 2)
                            // 顶部提示 + 进度
                            VStack(spacing: 8) {
                                Text(session.hintText)
                                    .font(.headline)
                                    .foregroundColor(.white)
                                    .padding(8)
                                    .background(Color.black.opacity(0.5))
                                    .cornerRadius(8)
                                Text("已拍 \(session.shots.count)/\(session.targets.count)")
                                    .font(.subheadline)
                                    .foregroundColor(.white)
                                    .padding(6)
                                    .background(Color.black.opacity(0.5))
                                    .cornerRadius(8)
                                Spacer()
                            }
                            .padding(.top, 16)
                            // 底部按钮
                            VStack {
                                Spacer()
                                HStack(spacing: 16) {
                                    Button("跳过这个方向") { session.skipCurrent() }
                                        .buttonStyle(.bordered)
                                    Button("完成拍摄") { session.finish() }
                                        .buttonStyle(.borderedProminent)
                                }
                                .padding(.bottom, 24)
                            }
                        }
                    }
                }
            }
            .navigationTitle(session.isDone ? "全景浏览" : "全景拍摄")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("关闭") { dismiss() }
                }
            }
        }
    }
}

/// 全景拍摄的状态机：目标方向、已拍照片、对准进度、提示文字、靶心屏上位置。
/// 每帧由 AR 回调驱动 update；对准够久（0.5 秒）自动拍。
final class PanoramaSession: ObservableObject {
    struct Target { let yaw: Float; let pitch: Float }  // 相对起始朝向（弧度）
    struct Shot: Identifiable {
        let id = UUID()
        let image: UIImage
        let jpegData: Data
        let yaw: Float
        let pitch: Float
        let transform: simd_float4x4
        /// B3：拍摄时的相机内参 + 传感器图尺寸，全景浏览按内参贴图用
        let intrinsics: simd_float3x3
        let sensorSize: CGSize
    }

    /// 10 个方向：先往右转一圈（每 45°），再抬头、低头各一张
    let targets: [Target] = [
        Target(yaw: 0, pitch: 0),
        Target(yaw: .pi / 4, pitch: 0),
        Target(yaw: .pi / 2, pitch: 0),
        Target(yaw: 3 * .pi / 4, pitch: 0),
        Target(yaw: .pi, pitch: 0),
        Target(yaw: 5 * .pi / 4, pitch: 0),
        Target(yaw: 3 * .pi / 2, pitch: 0),
        Target(yaw: 7 * .pi / 4, pitch: 0),
        Target(yaw: 0, pitch: .pi / 3),
        Target(yaw: 0, pitch: -.pi / 3),
    ]

    @Published var shots: [Shot] = []
    @Published var currentTargetIndex = 0
    @Published var alignmentProgress: CGFloat = 0
    @Published var aligned = false
    @Published var hintText = "对准黄色靶心，圆圈满了自动拍"
    @Published var targetScreenPoint: CGPoint?
    @Published var isDone = false

    /// 起始朝向（第一帧相机旋转）；目标方向都相对它算
    private var referenceRotation: simd_float3x3?
    private var dwell: TimeInterval = 0
    private var lastTimestamp: TimeInterval?
    private var capturing = false
    /// 对准阈值 4°（误差小于它算对准），30° 外进度环为空
    private let alignThreshold: Float = 4 * .pi / 180
    private let maxError: Float = 30 * .pi / 180

    var currentTarget: Target? {
        currentTargetIndex < targets.count ? targets[currentTargetIndex] : nil
    }

    /// 每帧调用：算对准误差、靶心屏上位置、提示文字；对准够久就自动拍
    func update(frame: ARFrame, viewSize: CGSize) {
        let camera = frame.camera
        if referenceRotation == nil {
            // P3：参考系要水平——第一帧如果低头 20°，8 个“水平”靶心会连成一个倾斜的圆。
            // 先看第一帧前向的水平长度，手机几乎竖直朝上/朝下（<0.3）时先不定参考系，
            // 提示端平，等之后的帧再取。
            let fwd = SIMD3<Float>(-camera.transform.columns.2.x,
                                   -camera.transform.columns.2.y,
                                   -camera.transform.columns.2.z)
            if length(SIMD2<Float>(fwd.x, fwd.z)) < 0.3 {
                hintText = "把手机端平再开始"
                return
            }
            // simd_float3x3 没有直接从 float4x4 转的构造器，手动取旋转部分的 3 列
            let t = camera.transform
            referenceRotation = simd_float3x3(columns: (
                SIMD3<Float>(t.columns.0.x, t.columns.0.y, t.columns.0.z),
                SIMD3<Float>(t.columns.1.x, t.columns.1.y, t.columns.1.z),
                SIMD3<Float>(t.columns.2.x, t.columns.2.y, t.columns.2.z)))
        }
        guard let target = currentTarget, let ref = referenceRotation else { return }
        let targetDir = direction(for: target, reference: ref)
        let forward = SIMD3<Float>(-camera.transform.columns.2.x,
                                   -camera.transform.columns.2.y,
                                   -camera.transform.columns.2.z)
        let dot = Swift.max(-1, Swift.min(1, simd_dot(forward, targetDir)))
        let error = acos(dot)
        alignmentProgress = CGFloat(Swift.max(0, Swift.min(1, (maxError - error) / (maxError - alignThreshold))))
        aligned = error <= alignThreshold

        // 提示：用水平角误差（左右）与俯仰角误差（上下）给方向，不用相机空间分量——
        // 竖屏时相机空间 X 轴指向屏幕下方，拿它当“右”提示全是反的。
        let right = screenRightVector(forward: forward)
        let targetH = simd_normalize(SIMD3<Float>(targetDir.x, 0, targetDir.z))
        let forwardH = simd_normalize(SIMD3<Float>(forward.x, 0, forward.z))
        let yawError = atan2(simd_dot(targetH, right), simd_dot(targetH, forwardH))
        let pitchError = asin(Swift.max(-1, Swift.min(1, targetDir.y)))
            - asin(Swift.max(-1, Swift.min(1, forward.y)))
        if aligned {
            hintText = "对准了，保持住，正在拍…"
        } else {
            var parts: [String] = []
            if yawError > 0.12 { parts.append("往右转") }
            else if yawError < -0.12 { parts.append("往左转") }
            if pitchError > 0.12 { parts.append("往上抬") }
            else if pitchError < -0.12 { parts.append("往下压") }
            hintText = parts.isEmpty ? "对准黄色靶心" : parts.joined(separator: "、")
        }

        // 靶心屏上位置：目标方向 2 米处投影，超界夹到边缘
        targetScreenPoint = project(direction: targetDir, camera: camera, viewSize: viewSize)

        // 对准停留 0.5 秒自动拍
        let now = frame.timestamp
        let dt = lastTimestamp.map { now - $0 } ?? (1.0 / 60)
        lastTimestamp = now
        if aligned {
            dwell += dt
            if dwell >= 0.5 { capture(frame: frame) }
        } else {
            dwell = 0
        }
    }

    /// 目标方向（世界坐标）：先绕世界重力上向转 yaw，再抬 pitch。
    /// A2 修法：右向与上向不用相机 X/Y 列——竖屏时 X 列指向屏幕下方，
    /// 拿它当右会把一圈靶心转成竖的；右向 = 前向与重力上向叉乘，上向直接用重力上向。
    /// P3：refForward 先把 y 分量置 0 再归一化（投影到水平面），
    /// 第一帧低头时 8 个“水平”靶心才不会连成斜圆。
    private func direction(for target: Target, reference ref: simd_float3x3) -> SIMD3<Float> {
        let refForwardRaw = SIMD3<Float>(-ref.columns.2.x, -ref.columns.2.y, -ref.columns.2.z)
        let refForward = simd_normalize(SIMD3<Float>(refForwardRaw.x, 0, refForwardRaw.z))
        let worldUp = SIMD3<Float>(0, 1, 0)
        let refRight = screenRightVector(forward: refForward)
        let f1 = refForward * cos(target.yaw) + refRight * sin(target.yaw)
        return simd_normalize(f1 * cos(target.pitch) + worldUp * sin(target.pitch))
    }

    /// 目标方向 2 米处投影到屏幕；背后或超界时夹到边缘（背后时投影取反）
    private func project(direction: SIMD3<Float>, camera: ARCamera, viewSize: CGSize) -> CGPoint? {
        guard viewSize.width > 0, viewSize.height > 0 else { return nil }
        let position = camera.transform.columns.3
        let point = SIMD3<Float>(position.x, position.y, position.z) + direction * 2.0
        let viewMatrix = camera.viewMatrix(for: .portrait)
        let projectionMatrix = camera.projectionMatrix(for: .portrait, viewportSize: viewSize,
                                                       zNear: 0.01, zFar: 100)
        let clip = projectionMatrix * viewMatrix * SIMD4<Float>(point, 1)
        guard clip.w != 0 else { return nil }
        var ndcX = clip.x / clip.w
        var ndcY = clip.y / clip.w
        if clip.w < 0 { ndcX = -ndcX; ndcY = -ndcY }  // 在背后：投影是反的
        var px = (ndcX * 0.5 + 0.5) * Float(viewSize.width)
        var py = (1.0 - (ndcY * 0.5 + 0.5)) * Float(viewSize.height)
        let margin: Float = 60
        px = Swift.max(margin, Swift.min(Float(viewSize.width) - margin, px))
        py = Swift.max(margin, Swift.min(Float(viewSize.height) - margin, py))
        return CGPoint(x: CGFloat(px), y: CGFloat(py))
    }

    /// 拍一张：capturedImage 转 JPEG（竖屏手持朝向转正），记位姿，进下一目标。
    /// JPEG 失败不进下一目标（原地重试），不然“拍完了却没有照片”。
    private func capture(frame: ARFrame) {
        guard !capturing, let target = currentTarget else { return }
        capturing = true
        let transform = frame.camera.transform
        // B3：拍摄时的内参 + 传感器图尺寸，浏览页按内参贴图
        let intrinsics = frame.camera.intrinsics
        let pixelBuffer = frame.capturedImage
        let sensorSize = CGSize(width: CVPixelBufferGetWidth(pixelBuffer),
                                height: CVPixelBufferGetHeight(pixelBuffer))
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self = self else { return }
            let jpeg = Self.jpegData(from: pixelBuffer)
            DispatchQueue.main.async {
                if let jpeg = jpeg, let image = UIImage(data: jpeg) {
                    self.shots.append(Shot(image: image, jpegData: jpeg,
                                           yaw: target.yaw, pitch: target.pitch, transform: transform,
                                           intrinsics: intrinsics, sensorSize: sensorSize))
                    self.currentTargetIndex += 1
                    self.dwell = 0
                    if self.currentTargetIndex >= self.targets.count { self.isDone = true }
                } else {
                    // B7：JPEG 生成失败，提示保持对准再拍一次（不进下一目标）
                    self.hintText = "这张没拍成，保持对准再拍一次"
                }
                // jpeg 为空时不进下一目标：dwell 已满，下一帧对准了会再拍一次
                self.capturing = false
            }
        }
    }

    /// capturedImage 是传感器朝向（横的），竖屏手持要转 90° 才正。
    /// A4 修法：UIImage(ciImage:).jpegData 很可能返回空（CIImage 没 CGImage 兜底），
    /// 先经 CIContext 转成 CGImage 再压 JPEG（照片比对页就是这么做的，是通的）。
    /// B7：CIContext 只建一次（private static let），每张都新建很贵。
    private static let jpegContext = CIContext()

    private static func jpegData(from pixelBuffer: CVPixelBuffer) -> Data? {
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
        guard let cgImage = jpegContext.createCGImage(ciImage, from: ciImage.extent) else { return nil }
        return UIImage(cgImage: cgImage).jpegData(compressionQuality: 0.85)
    }

    func skipCurrent() {
        guard currentTargetIndex < targets.count else { return }
        currentTargetIndex += 1
        dwell = 0
        if currentTargetIndex >= targets.count { isDone = true }
    }

    /// B7：一张都没拍就点“完成拍摄”，不进浏览页，提示至少拍一张
    func finish() {
        guard !shots.isEmpty else {
            hintText = "至少拍一张"
            return
        }
        isDone = true
    }
}

/// 全景拍摄的 AR 画面：只跑世界追踪拿相机位姿，不开场景重建
struct PanoramaARView: UIViewRepresentable {
    @ObservedObject var session: PanoramaSession

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.session.delegate = context.coordinator
        view.automaticallyUpdatesLighting = true
        context.coordinator.view = view
        return view
    }

    func updateUIView(_ view: ARSCNView, context: Context) {
        if session.isDone {
            if context.coordinator.sessionRunning {
                view.session.pause()
                context.coordinator.sessionRunning = false
            }
        } else if !context.coordinator.sessionRunning {
            view.session.run(ARWorldTrackingConfiguration())
            context.coordinator.sessionRunning = true
        }
    }

    /// B7：页面拆掉时停掉自己的会话，不然会话还在后台跑、再打开扫描页会抢相机
    static func dismantleUIView(_ view: ARSCNView, coordinator: Coordinator) {
        view.session.pause()
        coordinator.sessionRunning = false
    }

    func makeCoordinator() -> Coordinator { Coordinator(session: session) }

    final class Coordinator: NSObject, ARSessionDelegate {
        let session: PanoramaSession
        weak var view: ARSCNView?
        var sessionRunning = false

        init(session: PanoramaSession) { self.session = session }

        func session(_ session: ARSession, didUpdate frame: ARFrame) {
            let size = view?.bounds.size ?? CGSize(width: 390, height: 844)
            self.session.update(frame: frame, viewSize: size)
        }
    }
}


// MARK: - 照片建模（Apple 官方 Object Capture，2026-12-15）
//
// 官方核查（Apple Developer，详见协调者回报）：
// - 采集 ObjectCaptureSession + ObjectCaptureView：iOS 17+，需带激光雷达的
//   iPhone 12 Pro / iPad Pro 2021 或更新机型；运行时以 isSupported 为准。
// - 重建 PhotogrammetrySession：iOS 17+ / macOS 12+ 都能跑；iOS 上只支持
//   .reduced 一档细节（更高档位只有 Mac 有），故本机直接出 USDZ，不必去 Mac。
// - 这是给「单个物件」绕圈拍照建模的，不是扫整间房/整栋楼的；房间仍走激光雷达扫描。
// 不是自研 SfM：采集引导、位姿估计、网格与纹理全是 RealityKit 官方管线。

/// 照片建模的限额与纯逻辑（云端测试按同一口径复算）
enum PhotoModelingLimits {
    /// 少于这么多张不让重建（官方示例同口径的最低张数）
    static let minShots = 10
    /// 开始前要求至少这么多可用空间（字节）：一圈 HEIC + checkpoint + USDZ
    static let minFreeBytes: Int64 = 1_000_000_000
    /// 照片数上限不自定数字：isOverCaptureEnabled=false 时官方会话到
    /// maximumNumberOfInputImages（本机重建能吃的上限）自动停拍。

    static func canStart(freeBytes: Int64?) -> Bool {
        // 查不到可用空间时不拦（别因为一个查询失败把功能锁死）
        guard let freeBytes else { return true }
        return freeBytes >= minFreeBytes
    }

    static func canReconstruct(shots: Int) -> Bool { shots >= minShots }
}

/// 照片建模状态机：未开始 → 官方引导采集 → 本机重建 → 完成/失败。
/// 数据落 Documents/PhotoModeling/<时间戳>/（Images、Snapshots、model.usdz、说明.txt）。
/// 存储只靠「开始前查空间 + 官方张数上限」限，绝不自动删以前的建模——
/// 旧目录原样留着，要清由用户自己在文件 App 里清。
@MainActor
final class PhotoModelingModel: ObservableObject {
    enum Phase: Equatable {
        case idle
        case capturing
        case reconstructing
        case done
        case failed(String)
    }

    @Published var phase: Phase = .idle
    @Published var captureSession: ObjectCaptureSession?
    @Published var progress: Double = 0
    @Published var statusText = ""
    @Published var modelURL: URL?
    @Published var sessionDir: URL?
    @Published var shotsTaken = 0

    private var imagesDir: URL?
    private var checkpointDir: URL?
    private var reconstructionTask: Task<Void, Never>?

    /// 两个官方开关都过才算能用（采集与重建分开查，官方就是这么分的）
    var isSupported: Bool {
        ObjectCaptureSession.isSupported && PhotogrammetrySession.isSupported
    }

    func startCapture() {
        guard phase == .idle || isFailed else { return }
        guard isSupported else {
            phase = .failed("这台设备不支持官方照片建模（需带激光雷达的 iPhone 12 Pro 或更新机型，iOS 17 以上）")
            return
        }
        let fm = FileManager.default
        guard let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first else {
            phase = .failed("找不到文稿目录")
            return
        }
        let free = (try? docs.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
            .volumeAvailableCapacityForImportantUsage
        guard PhotoModelingLimits.canStart(freeBytes: free) else {
            phase = .failed("可用空间不足 1 GB，先清理手机空间再建模（旧的建模数据不会被自动删除）")
            return
        }
        let stamp = Self.stampFormatter.string(from: Date())
        let dir = docs.appendingPathComponent("PhotoModeling/\(stamp)", isDirectory: true)
        let images = dir.appendingPathComponent("Images", isDirectory: true)
        let snapshots = dir.appendingPathComponent("Snapshots", isDirectory: true)
        do {
            try fm.createDirectory(at: images, withIntermediateDirectories: true)
            try fm.createDirectory(at: snapshots, withIntermediateDirectories: true)
        } catch {
            phase = .failed("建目录失败：\(error.localizedDescription)")
            return
        }
        sessionDir = dir
        imagesDir = images
        checkpointDir = snapshots
        modelURL = nil
        shotsTaken = 0
        progress = 0
        let session = ObjectCaptureSession()
        var configuration = ObjectCaptureSession.Configuration()
        configuration.checkpointDirectory = snapshots
        // 不超拍：到本机重建上限官方自动停，这就是照片数/存储的硬限
        configuration.isOverCaptureEnabled = false
        session.start(imagesDirectory: images, configuration: configuration)
        captureSession = session
        phase = .capturing
        statusText = "把圆点对准物件，点「选这个物件」"
    }

    private var isFailed: Bool {
        if case .failed = phase { return true }
        return false
    }

    /// 采集完成（官方状态 .completed）后由界面按钮触发：先放掉采集会话
    /// （官方示例同做法，腾 GPU/内存），再本机重建 .reduced 的 USDZ。
    func startReconstruction() {
        guard let images = imagesDir, let dir = sessionDir else { return }
        shotsTaken = captureSession?.numberOfShotsTaken ?? shotsTaken
        captureSession = nil
        guard PhotoModelingLimits.canReconstruct(shots: shotsTaken) else {
            phase = .failed("只拍了 \(shotsTaken) 张，至少要 \(PhotoModelingLimits.minShots) 张。照片还在 \(dir.lastPathComponent) 里，重新拍一次吧")
            return
        }
        phase = .reconstructing
        progress = 0
        statusText = "正在本机重建，别锁屏、别切走 App…"
        let output = dir.appendingPathComponent("model.usdz")
        let checkpoint = checkpointDir
        reconstructionTask = Task { [weak self] in
            do {
                var configuration = PhotogrammetrySession.Configuration()
                configuration.checkpointDirectory = checkpoint
                let session = try PhotogrammetrySession(input: images, configuration: configuration)
                // iOS 只有 .reduced 一档；要更高细节把 Images 拿去 Mac 重建（见说明.txt）
                let request = PhotogrammetrySession.Request.modelFile(url: output, detail: .reduced)
                try session.process(requests: [request])
                for try await update in session.outputs {
                    guard let self else { return }
                    switch update {
                    case .requestProgress(_, let fraction):
                        self.progress = fraction
                    case .requestComplete(_, let result):
                        if case .modelFile(let url) = result { self.modelURL = url }
                    case .requestError(_, let error):
                        self.phase = .failed("重建失败：\(error.localizedDescription)。常见原因：物件太反光/透明/没纹理、光线太暗、绕圈太快。照片还在，可换光线重拍")
                        return
                    case .processingCancelled:
                        self.phase = .failed("重建被取消，照片还在，可重新开始")
                        return
                    case .processingComplete:
                        if self.modelURL == nil,
                           FileManager.default.fileExists(atPath: output.path) {
                            self.modelURL = output
                        }
                        if self.modelURL != nil {
                            self.writeReadme()
                            self.progress = 1
                            self.phase = .done
                        } else {
                            self.phase = .failed("重建结束但没出模型文件，照片还在，可重拍或拿去 Mac 重建")
                        }
                        return
                    default:
                        break
                    }
                }
            } catch {
                self?.phase = .failed("重建没跑起来：\(error.localizedDescription)")
            }
        }
    }

    func cancelCapture() {
        captureSession?.cancel()
        captureSession = nil
        phase = .idle
        statusText = ""
    }

    func reset() {
        reconstructionTask?.cancel()
        reconstructionTask = nil
        captureSession = nil
        phase = .idle
        progress = 0
        statusText = ""
        modelURL = nil
    }

    /// 本次目录里可分享的全部文件（照片 + 模型 + 说明），不碰以前的目录
    var shareItems: [URL] {
        guard let dir = sessionDir else { return [] }
        var items: [URL] = []
        if let modelURL { items.append(modelURL) }
        let readme = dir.appendingPathComponent("说明.txt")
        if FileManager.default.fileExists(atPath: readme.path) { items.append(readme) }
        if let images = imagesDir,
           let files = try? FileManager.default.contentsOfDirectory(
               at: images, includingPropertiesForKeys: nil) {
            items.append(contentsOf: files.sorted { $0.lastPathComponent < $1.lastPathComponent })
        }
        return items
    }

    private func writeReadme() {
        guard let dir = sessionDir else { return }
        let text = """
        扫一扫 Pro 照片建模（Apple 官方 Object Capture）
        照片张数：\(shotsTaken)
        model.usdz：手机本机重建，iOS 只有 reduced 一档细节（约 5 万面以内）。
        Images/：官方引导采集的原始照片（含激光雷达深度等元数据，别改名别压缩）。
        想要更高细节：在 Mac 上用官方路线重建同一批照片——
        Reality Composer Pro 导入 Images 文件夹，或 Apple 官方示例
        Creating a photogrammetry command-line app（HelloPhotogrammetry），
        macOS 12 以上、满足官方 GPU 要求的 Mac 可出 medium/full/raw 档。
        适合单个不透明、有纹理的物件；透明、镜面、纯色无纹理、会动的物件效果差或失败。
        """
        try? text.write(to: dir.appendingPathComponent("说明.txt"),
                        atomically: true, encoding: .utf8)
    }

    private static let stampFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss"
        f.locale = Locale(identifier: "en_US_POSIX")
        return f
    }()
}

/// 照片建模独立页。协调者接线：PhotoModelingView()，无参数，
/// 自带 NavigationStack 与「关闭」，按 sheet 弹即可（同 PanoramaCaptureView 用法）。
/// 注意：打开本页前须停掉激光雷达扫描的 AR 会话，别两个相机管线抢相机。
@MainActor
struct PhotoModelingView: View {
    @StateObject private var model = PhotoModelingModel()
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            content
                .navigationTitle("照片建模")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .confirmationAction) {
                        Button("关闭") {
                            model.reset()
                            dismiss()
                        }
                    }
                }
        }
    }

    @ViewBuilder
    private var content: some View {
        switch model.phase {
        case .idle:
            intro
        case .capturing:
            if let session = model.captureSession {
                capture(session: session)
            } else {
                intro
            }
        case .reconstructing:
            VStack(spacing: 16) {
                ProgressView(value: model.progress)
                Text("本机重建中 \(Int(model.progress * 100))%")
                    .font(.headline)
                Text(model.statusText)
                    .font(.subheadline)
                    .foregroundColor(.secondary)
                Text("张数 \(model.shotsTaken)，通常要几分钟，手机会发热")
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
            .padding()
        case .done:
            doneView
        case .failed(let message):
            VStack(spacing: 16) {
                Text(message)
                    .multilineTextAlignment(.center)
                Button("重新开始") { model.reset() }
                    .buttonStyle(.borderedProminent)
            }
            .padding()
        }
    }

    private var intro: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                Text("绕着单个物件慢慢走一圈，手机自己拍、自己建模，出带纹理的 USDZ。")
                    .font(.headline)
                Text("• 用的是 Apple 官方 Object Capture（采集引导＋本机重建），不是扫房间；整间房、楼层仍用激光雷达扫描。")
                Text("• 物件要不透明、有纹理、别太反光，放在光线均匀的地方；每边至少约 8 厘米。")
                Text("• 官方建议绕三圈：平视一圈、高一点一圈、低一点一圈；能翻的物件可翻过来补底部。")
                Text("• iOS 只有 reduced 一档细节；照片原图会留着，想要更高细节可拿去 Mac 用官方工具重建。")
                Text("• 张数到本机上限会自动停拍；开始前需至少 1 GB 可用空间。旧的建模不会被自动删除。")
                if model.isSupported {
                    Button("开始拍物件") { model.startCapture() }
                        .buttonStyle(.borderedProminent)
                        .frame(maxWidth: .infinity)
                } else {
                    Text("这台设备不支持官方照片建模（需带激光雷达的 iPhone 12 Pro 或更新机型，iOS 17 以上）。")
                        .foregroundColor(.red)
                }
            }
            .padding()
        }
    }

    private func capture(session: ObjectCaptureSession) -> some View {
        ZStack {
            ObjectCaptureView(session: session)
            VStack {
                Text(hint(for: session))
                    .font(.headline)
                    .foregroundColor(.white)
                    .padding(8)
                    .background(Color.black.opacity(0.55))
                    .cornerRadius(8)
                    .padding(.top, 12)
                Spacer()
                controls(session: session)
                    .padding(.bottom, 24)
            }
        }
    }

    private func hint(for session: ObjectCaptureSession) -> String {
        switch session.state {
        case .initializing: return "相机启动中…"
        case .ready: return "把圆点对准物件，点「选这个物件」"
        case .detecting: return "拖动框把物件框准，再点「开始绕圈拍」"
        case .capturing:
            return session.userCompletedScanPass
                ? "这一圈拍满了：换高度再绕一圈、翻物件，或直接建模（已拍 \(session.numberOfShotsTaken) 张）"
                : "慢慢绕着物件走，保持物件在画面里（已拍 \(session.numberOfShotsTaken)/上限 \(session.maximumNumberOfInputImages) 张）"
        case .finishing: return "正在保存照片…"
        case .completed: return "拍完了，共 \(session.numberOfShotsTaken) 张"
        case .failed(let error): return "采集出错：\(error.localizedDescription)"
        @unknown default: return "采集准备中…"
        }
    }

    @ViewBuilder
    private func controls(session: ObjectCaptureSession) -> some View {
        switch session.state {
        case .ready:
            HStack(spacing: 16) {
                Button("取消") { model.cancelCapture() }
                    .buttonStyle(.bordered)
                Button("选这个物件") { _ = session.startDetecting() }
                    .buttonStyle(.borderedProminent)
            }
        case .detecting:
            HStack(spacing: 16) {
                Button("重选") { _ = session.resetDetection() }
                    .buttonStyle(.bordered)
                Button("开始绕圈拍") { session.startCapturing() }
                    .buttonStyle(.borderedProminent)
            }
        case .capturing:
            VStack(spacing: 10) {
                if session.userCompletedScanPass {
                    HStack(spacing: 12) {
                        Button("换高度再绕一圈") { session.beginNewScanPass() }
                            .buttonStyle(.bordered)
                        Button("翻物件补底部") { session.beginNewScanPassAfterFlip() }
                            .buttonStyle(.bordered)
                    }
                }
                HStack(spacing: 16) {
                    Button("取消") { model.cancelCapture() }
                        .buttonStyle(.bordered)
                    Button("拍完了，开始建模") { session.finish() }
                        .buttonStyle(.borderedProminent)
                        .disabled(!PhotoModelingLimits.canReconstruct(
                            shots: session.numberOfShotsTaken))
                }
                if !PhotoModelingLimits.canReconstruct(shots: session.numberOfShotsTaken) {
                    Text("至少拍 \(PhotoModelingLimits.minShots) 张才能建模")
                        .font(.caption)
                        .foregroundColor(.white)
                        .padding(6)
                        .background(Color.black.opacity(0.55))
                        .cornerRadius(6)
                }
            }
        case .completed:
            Button("在本机重建模型") { model.startReconstruction() }
                .buttonStyle(.borderedProminent)
        case .failed:
            Button("重新开始") { model.reset() }
                .buttonStyle(.borderedProminent)
        default:
            EmptyView()
        }
    }

    private var doneView: some View {
        VStack(spacing: 16) {
            Text("建模完成")
                .font(.title2.bold())
            Text("照片 \(model.shotsTaken) 张，模型 model.usdz（iOS reduced 档）。\n照片和模型都在文稿 PhotoModeling 目录本次文件夹里，旧的建模没动。")
                .multilineTextAlignment(.center)
                .foregroundColor(.secondary)
            if let url = model.modelURL {
                ShareLink(item: url) {
                    Label("导出模型 USDZ", systemImage: "square.and.arrow.up")
                }
                .buttonStyle(.borderedProminent)
            }
            if !model.shareItems.isEmpty {
                ShareLink(items: model.shareItems) {
                    Label("导出照片包＋模型＋说明", systemImage: "photo.stack")
                }
                .buttonStyle(.bordered)
            }
            Button("再建一个") { model.reset() }
                .buttonStyle(.bordered)
        }
        .padding()
    }
}
