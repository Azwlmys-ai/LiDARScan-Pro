import SwiftUI
import ARKit
import CoreImage
import CoreML
import SceneKit
import simd
import UIKit

/// 全 App 共用的唯一 AR 会话（A1 修法）。
/// 之前 Scanner / 路线规划 / 照片比对各开一个 ARSession，原点各不相同，
/// 规划的必经点、照片位姿拿到扫描坐标系里全是错的。
/// 现在只有一个会话：Scanner、路线规划、照片比对共用它，坐标系一致。
/// 会话用引用计数跑停：有 AR 画面在前台就跑（扫描页 / 规划页 / 比对页），
/// 都不在了就停。pause/resume 不 reset 原点，所以必经点一直有效。
/// 全景拍摄是独立功能、不与扫描对齐，继续用自己的会话。

/// AR 诊断状态：扫描页小字显示，跟踪失败/中断/错误不再静默。
final class ARDiagnostics: ObservableObject {
    @Published var text = "诊断：未启动"
    /// 会话失败/中断的独立警报（第一批）：扫描中诊断行藏起来后，胶囊
    /// 靠它报错误——失败后不再出帧，只靠反馈文字会冻在「扫描正常」。
    /// 失败/中断写入，中断结束或跟踪恢复正常的帧清除。
    @Published var alertText: String?
    /// 系统教练（ARCoachingOverlayView）是否正激活：ContentView 据此
    /// 藏胶囊/准星/计数，只留停止按钮。
    @Published var coachingActive = false
    /// 教练「重新开始」请求计数：Coordinator 只 +1，绝不走系统默认重置；
    /// ContentView 观察到变化弹确认弹窗，确认才走现有清空路。
    @Published var resetRequestToken = 0
    private var alertActive = false
    private var frameCount = 0
    private var meshCallbacks = 0
    private var lastPublish: TimeInterval = 0
    private var eventText = ""
    private let lock = NSLock()

    static func describe(_ state: ARCamera.TrackingState) -> String {
        switch state {
        case .notAvailable: return "不可用"
        case .normal: return "正常"
        case .limited(let reason):
            switch reason {
            case .initializing: return "受限·初始化中"
            case .excessiveMotion: return "受限·移动太快"
            case .insufficientFeatures: return "受限·特征不足"
            case .relocalizing: return "受限·重新定位"
            @unknown default: return "受限·未知原因"
            }
        }
    }

    func noteFrame(_ frame: ARFrame, scanning: Bool) {
        // 跟踪恢复正常的帧清掉中断/失败警报（无警报时是空转，见 clearAlert）
        if case .normal = frame.camera.trackingState { clearAlert() }
        lock.lock()
        frameCount += 1
        let now = frame.timestamp
        guard now - lastPublish >= 0.5 else { lock.unlock(); return }
        lastPublish = now
        let frames = frameCount
        let callbacks = meshCallbacks
        let event = eventText
        lock.unlock()
        let mesh = frame.anchors.filter { $0 is ARMeshAnchor }.count
        // 跟踪受限时给一句能照做的提示（大扫描拼不全多半是走太快/没回望）
        var hint = ""
        if scanning, case .limited(let reason) = frame.camera.trackingState {
            switch reason {
            case .excessiveMotion: hint = " · 走慢点、转身慢点"
            case .insufficientFeatures: hint = " · 画面太素/太暗，慢扫并回望已扫处"
            case .relocalizing: hint = " · 停下对准刚扫过的地方等恢复"
            default: break
            }
        }
        let line = "诊断：跟踪 \(Self.describe(frame.camera.trackingState)) · 扫描 \(scanning ? "开" : "关") · 帧 \(frames) · mesh锚点 \(mesh) · mesh回调 \(callbacks)" + hint + (event.isEmpty ? "" : " · \(event)")
        DispatchQueue.main.async { self.text = line }
    }

    func noteMeshCallbacks(_ n: Int) { lock.lock(); meshCallbacks += n; lock.unlock() }
    func noteEvent(_ s: String) {
        lock.lock(); eventText = s; lock.unlock()
        DispatchQueue.main.async { self.text = "诊断：\(s)" }
    }

    /// 写入会话警报（失败/中断）。alertActive 在锁内记，clearAlert
    /// 每帧调用时没警报就直接返回，不往主队列塞空更新。
    func noteAlert(_ s: String) {
        lock.lock(); alertActive = true; lock.unlock()
        DispatchQueue.main.async { self.alertText = s }
    }
    func clearAlert() {
        lock.lock()
        let wasActive = alertActive
        alertActive = false
        lock.unlock()
        guard wasActive else { return }
        DispatchQueue.main.async { self.alertText = nil }
    }
    func noteCoachingActive(_ active: Bool) {
        DispatchQueue.main.async {
            if self.coachingActive != active { self.coachingActive = active }
        }
    }
    /// 教练请求重新开始：只发 token 给 ContentView 弹确认，这里不动数据
    func requestSessionReset() {
        DispatchQueue.main.async { self.resetRequestToken += 1 }
    }
}

final class SharedARSession {
    static let shared = SharedARSession()
    let session = ARSession()
    /// 网格入库专用串行队列。注意：不要把 session.delegateQueue 设成后台队列——
    /// 2026-12-11 真机出现“会话出帧、轨迹点涨，但 ARSCNView 预览纯黑、mesh 为 0”，
    /// B5 改后台 delegateQueue 是最可疑的一处（Apple 默认主队列，ARSCNView 的
    /// 相机背景/节点更新不应被挪离主线程）。回调回主队列，重的 upsert 再派到这里。
    let workQueue = DispatchQueue(label: "com.lidarscan.mesh-work", qos: .userInitiated)
    /// 扫描页可见诊断（跟踪状态/错误/锚点数/帧数），别再静默吞失败
    let diagnostics = ARDiagnostics()
    /// 扫描控制权按页面分开记（2026-12-12 照片比对改本页实时扫描）：
    /// 比对页是 sheet，底下的 ScannerView 还活着、updateUIView 还会跑，
    /// 若共用一个布尔，它每轮 setScanning(false) 就会把比对页的扫描掐掉。
    /// 任一页要求扫描，共享会话就真采集；各页只动自己那一份。
    private var scannerPageScanning = false
    private var photoMatchScanning = false
    /// 是否正在扫描（共享状态，线程安全）：mesh/深度收取以它为准，
    /// 不依赖某个 Coordinator 的标志（SwiftUI 重建 Coordinator 时可能失同步）
    var isScanningNow: Bool {
        lock.lock(); defer { lock.unlock() }
        // 保存取世界地图期间、以及已保存扫描 AR 页占用会话期间，采集闸门
        // 一律关死：sheet/cover 底下的 ScannerView 每轮 updateUIView 还会
        // 按自己的 UI 状态 setScanning，只清标志不够，会被它下一轮重新打开。
        guard !worldMapCaptureInProgress, savedSessionEpoch == nil else { return false }
        return scannerPageScanning || photoMatchScanning
    }
    /// 是否正被已保存扫描 AR 页占用（那时的帧/anchor 是已保存扫描的坐标系，
    /// 绝不能喂给当前扫描的 MeshStore / 轨迹 / 路线，见 Coordinator 各回调）
    var isSavedScanSessionActive: Bool {
        lock.lock(); defer { lock.unlock() }
        return savedSessionEpoch != nil
    }
    /// 保存取世界地图是否在途。Coordinator 的帧回调也要认它：采集闸门
    /// （isScanningNow）只挡 mesh/深度收取，轨迹记录/路线/最新帧是每帧
    /// 无条件转发的，暂停后为取图短暂恢复会话时不挡住，恢复期间的帧
    /// 就会往轨迹里塞新点、污染正要保存的这份数据。
    var isWorldMapCaptureInProgress: Bool {
        lock.lock(); defer { lock.unlock() }
        return worldMapCaptureInProgress
    }
    /// 扫描页自己的扫描开关（不影响照片比对页）
    func setScanning(_ on: Bool) { lock.lock(); scannerPageScanning = on; lock.unlock() }
    /// 照片比对页自己的扫描开关（不影响扫描页）
    func setPhotoMatchScanning(_ on: Bool) { lock.lock(); photoMatchScanning = on; lock.unlock() }
    private var retainCount = 0
    private var running = false
    /// 会话是否曾经真启动过。保存时区分「扫完停下了」（可短暂恢复同一
    /// 会话取图）和「从未跑过」（没有地图可取，直接报错）。
    private var sessionHasRun = false
    private var resetRequested = false
    /// 保存时 getCurrentWorldMap 在途（采集闸门，见 isScanningNow）
    private var worldMapCaptureInProgress = false
    /// 已保存扫描 AR 会话的代数；nil = 没在看已保存扫描。
    /// 存代数而不是布尔：旧页面的结束调用认得出自己已被新会话顶掉，
    /// 只释放自己那份引用、不去重置别人的会话。
    private var savedSessionEpoch: Int?
    /// H4：会话代数。每次请求重置 +1；旧 session 的后台任务/补收凭旧代数会被丢弃。
    private var epoch = 0
    var currentEpoch: Int { lock.lock(); defer { lock.unlock() }; return epoch }
    var hasPendingReset: Bool { lock.lock(); defer { lock.unlock() }; return resetRequested }
    private let lock = NSLock()

    private init() {
        // session.delegateQueue 保持 Apple 默认的主队列（见 workQueue 注释）
    }

    /// 这台设备支不支持激光雷达场景重建（P1）
    static var supportsSceneReconstruction: Bool {
        ARWorldTrackingConfiguration.supportsSceneReconstruction(.meshWithClassification)
    }

    /// 共享会话配置：场景重建（扫 mesh）+ 水平面检测（路线点选地面 raycast）。
    /// 没激光雷达的机型不开场景重建（开了会话会失败），只做世界追踪。
    static func makeConfiguration() -> ARWorldTrackingConfiguration {
        let config = ARWorldTrackingConfiguration()
        if supportsSceneReconstruction {
            config.sceneReconstruction = .meshWithClassification
        }
        // 稠密深度点云：激光雷达深度图 + 置信度（粗网格之外的第二份数据）
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            config.frameSemantics.insert(.sceneDepth)
        }
        config.environmentTexturing = .automatic
        config.planeDetection = [.horizontal]
        return config
    }

    /// 占用会话：有 AR 画面要显示时调；没在跑就启动会话。
    /// running 在锁内先置位、session.run 在锁外：并发 acquire 不会重复
    /// 启动，回调里再拿锁（isScanningNow）也不会死锁。待重置只在这次
    /// 真启动时才消费——会话跑着时多一份引用不能把待重置悄悄清掉。
    func acquire() {
        lock.lock()
        retainCount += 1
        let shouldRun = !running
        let needsReset = shouldRun && resetRequested
        if shouldRun {
            resetRequested = false
            running = true
            sessionHasRun = true
        }
        lock.unlock()
        if shouldRun {
            if needsReset {
                session.run(Self.makeConfiguration(), options: [.resetTracking, .removeExistingAnchors])
            } else {
                session.run(Self.makeConfiguration())
            }
        }
    }

    /// 释放会话：AR 画面消失时调；计数 1→0 时暂停会话（不 reset，原点保留）。
    /// running 锁内先落位，免得 pause 途中进来的 acquire 以为还在跑、
    /// 最后相机停着没人重启。
    func release() {
        lock.lock()
        retainCount = max(0, retainCount - 1)
        let shouldPause = retainCount == 0 && running
        if shouldPause { running = false }
        lock.unlock()
        if shouldPause {
            session.pause()
        }
    }

    /// 清空重扫：跑着就立即重开会话清掉旧 anchor；停着就记下来，下次 acquire 时重开
    func requestReset() {
        lock.lock()
        epoch += 1
        resetRequested = true
        let isRunning = running
        lock.unlock()
        if isRunning {
            session.run(Self.makeConfiguration(), options: [.resetTracking, .removeExistingAnchors])
            lock.lock(); resetRequested = false; lock.unlock()
        }
    }

    // MARK: - 保存扫描：建图状态 / 世界地图 / 缩略图

    /// 会话此刻在不在跑。保存界面靠它提前明说：停着时抓定位地图会
    /// 短暂开启相机（画面可能短暂变黑），不是重新扫描。
    var isSessionRunning: Bool {
        lock.lock(); defer { lock.unlock() }
        return running
    }

    /// 当前帧的建图状态；没帧为 nil（保存前给用户看能不能认回位置）
    var currentWorldMappingStatus: ARFrame.WorldMappingStatus? {
        session.currentFrame?.worldMappingStatus
    }

    /// 建图状态的中文短文本（保存提示和 manifest 都用这一份口径）
    static func worldMappingStatusText(_ status: ARFrame.WorldMappingStatus?) -> String {
        guard let status else { return "未知" }
        switch status {
        case .notAvailable: return "不可用"
        case .limited: return "地图有限"
        case .extending: return "建图中"
        case .mapped: return "已建图"
        @unknown default: return "未知"
        }
    }

    private static func sessionError(_ message: String) -> Error {
        NSError(domain: "LiDARScan.SharedARSession", code: 1,
                userInfo: [NSLocalizedDescriptionKey: message])
    }

    /// 一次保存取图的结果：世界地图 + 取图那一帧的建图状态 + 同帧缩略图。
    /// 状态和缩略图都来自真正取图时的帧（暂停后恢复出来的新帧），不是
    /// 点保存那一刻可能为 nil 的旧状态——manifest 记的才是实情。
    struct CapturedWorldMapForSave {
        let worldMap: ARWorldMap
        let worldMappingStatus: ARFrame.WorldMappingStatus
        let thumbnailJPEG: Data?
    }

    /// 保存扫描时取世界地图。扫描中和停止扫描后都能存：
    /// - 会话跑着：占自己一份引用、关采集闸门，直接拿当前帧取图；
    /// - 会话停着（正常流程就是扫完点停止、关 3D 再点保存，此时会话已
    ///   pause）：自己占一份引用、用同一配置恢复同一会话——不带
    ///   resetTracking / removeExistingAnchors，原点、anchor、地图都还是
    ///   扫描那一份——等到恢复后的新帧再取图，取完释放引用、没别的引用
    ///   就重新暂停。恢复全程采集闸门关死（mesh/深度不收，Coordinator
    ///   按 isWorldMapCaptureInProgress 连轨迹/路线/最新帧也不转发），
    ///   恢复期间塞不进新点。
    ///
    /// 等新帧的口径：只认时间戳大于「恢复前旧帧时间戳与恢复时刻大者」的
    /// 帧（pause 后 currentFrame 可能还留着旧帧，不能拿它冒充恢复成功）；
    /// 第一帧新帧到后，再等跟踪回正常或最多多等 1.2 秒（恢复瞬间常是
    /// 初始化/重新定位，立刻取图状态难看、地图也可能还没稳；但用户已
    /// 走远或太暗时跟踪可能长期不正常，已有地图照样该存，不无限等）。
    /// 总共 5 秒没等到新帧就中文报错。getCurrentWorldMap 另有 10 秒
    /// 看门狗：它不回也不能让采集闸门和保存锁永久挂着。
    ///
    /// 绝不假装成功：有待重置（旧坐标的地图存下来以后认的也是错位置）、
    /// 正在看已保存扫描、已有一次保存在途、会话从未跑过、等不到新帧、
    /// getCurrentWorldMap 失败/返回空/超时、地图没特征点（以后认不出
    /// 位置）、取图期间会话被重置或被已保存页接管（代数对不上），一律
    /// 中文报错。待重置要在占引用之前在同一把锁里判：先恢复会把待重置
    /// 执行掉，旧地图就没了、还可能把重置后的空会话当成功存下去。
    /// completion 一律回主线程、只调一次。
    func captureWorldMapForSave(completion: @escaping (Result<CapturedWorldMapForSave, Error>) -> Void) {
        func fail(_ message: String) {
            DispatchQueue.main.async { completion(.failure(Self.sessionError(message))) }
        }
        lock.lock()
        if resetRequested {
            lock.unlock()
            fail("扫描已请求重置，旧坐标的世界地图不能保存；请重新扫描后再保存")
            return
        }
        if savedSessionEpoch != nil {
            lock.unlock()
            fail("正在查看已保存扫描，不能同时保存当前扫描")
            return
        }
        if worldMapCaptureInProgress {
            lock.unlock()
            fail("正在保存中，请稍等")
            return
        }
        guard sessionHasRun else {
            lock.unlock()
            fail("AR 会话还没开始过，没有世界地图可保存；请先开始扫描")
            return
        }
        let captureEpoch = epoch
        let needsResume = !running
        retainCount += 1
        scannerPageScanning = false
        photoMatchScanning = false
        worldMapCaptureInProgress = true
        running = true
        lock.unlock()

        // 收尾只走这一处且只走一次（看门狗和迟到的取图回调谁先到谁算）：
        // 开采集闸门、释放自己那份引用（没别的引用就重新暂停）、回主线程
        // 报结果。扫描标志不恢复——保存语义就是冻住这一份扫描，UI 随后置 false。
        let finishLock = NSLock()
        var didFinish = false
        func finish(_ result: Result<CapturedWorldMapForSave, Error>) {
            finishLock.lock()
            guard !didFinish else { finishLock.unlock(); return }
            didFinish = true
            finishLock.unlock()
            lock.lock()
            worldMapCaptureInProgress = false
            lock.unlock()
            release()
            DispatchQueue.main.async { completion(result) }
        }
        func stillValid() -> Bool {
            lock.lock(); defer { lock.unlock() }
            return epoch == captureEpoch && !resetRequested && savedSessionEpoch == nil
        }
        let invalidated = "保存期间扫描会话已重置，这份世界地图已作废；请重新扫描后再保存"

        // 拿到可用的帧后真取图：状态/缩略图先从这一帧取下，再调
        // getCurrentWorldMap（它的回调队列不保证，finish 自己回主线程）
        func requestWorldMap(frame: ARFrame) {
            let status = frame.worldMappingStatus
            let thumbnail = thumbnailJPEG(from: frame)
            DispatchQueue.main.asyncAfter(deadline: .now() + 10) {
                finish(.failure(Self.sessionError("获取世界地图超时；请对准已扫区域慢慢环视后再保存")))
            }
            session.getCurrentWorldMap { worldMap, error in
                // 取图期间会话被重置/接管：这份地图的坐标已经作废，丢弃报错
                guard stillValid() else {
                    finish(.failure(Self.sessionError(invalidated)))
                    return
                }
                if let error {
                    finish(.failure(Self.sessionError("获取世界地图失败：\(error.localizedDescription)")))
                    return
                }
                guard let worldMap else {
                    finish(.failure(Self.sessionError("没能生成世界地图；请对准已扫区域慢慢环视，等建图状态好转后再保存")))
                    return
                }
                guard !worldMap.rawFeaturePoints.points.isEmpty else {
                    finish(.failure(Self.sessionError("世界地图里没有可用的特征点，以后认不出位置；请多扫一些有纹理的区域再保存")))
                    return
                }
                finish(.success(CapturedWorldMapForSave(worldMap: worldMap,
                                                        worldMappingStatus: status,
                                                        thumbnailJPEG: thumbnail)))
            }
        }

        // 停着才恢复：下限在 run 之前取，恢复后的帧时间戳必大于它，
        // pause 前留下的旧帧必不大于。跑着时下限为 0，当前帧直接算数
        // （还没帧就同样轮询等，超时报错）。
        let frameBaseline: TimeInterval
        if needsResume {
            frameBaseline = max(session.currentFrame?.timestamp ?? 0,
                                ProcessInfo.processInfo.systemUptime)
            session.run(Self.makeConfiguration())
        } else {
            frameBaseline = 0
        }
        let deadline = ProcessInfo.processInfo.systemUptime + 5
        var firstNewFrameAt: TimeInterval?
        func poll() {
            guard stillValid() else {
                finish(.failure(Self.sessionError(invalidated)))
                return
            }
            let now = ProcessInfo.processInfo.systemUptime
            if let frame = session.currentFrame, frame.timestamp > frameBaseline {
                if firstNewFrameAt == nil { firstNewFrameAt = now }
                var trackingNormal = false
                if case .normal = frame.camera.trackingState { trackingNormal = true }
                let settled = !needsResume || trackingNormal
                    || now - (firstNewFrameAt ?? now) >= 1.2 || now >= deadline
                if settled {
                    requestWorldMap(frame: frame)
                    return
                }
            } else if now >= deadline {
                finish(.failure(Self.sessionError(needsResume
                    ? "恢复 AR 会话后 5 秒没拿到新画面，取不到世界地图；请确认相机没被遮住、光线够亮，再保存"
                    : "还没拿到相机画面，取不到世界地图；稍等一下再保存")))
                return
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) { poll() }
        }
        // 轮询一律在主队列（调用方本就在主线程点按钮，但不靠这个假设）
        DispatchQueue.main.async { poll() }
    }

    /// 一帧的缩略图 JPEG：传感器横图顺时针转正成竖屏、长边缩到
    /// 480 像素（只缩不放大）、质量 0.7。渲染失败返回 nil，
    /// 保存流程按无缩略图处理，不拖住保存。
    private func thumbnailJPEG(from frame: ARFrame) -> Data? {
        let oriented = CIImage(cvPixelBuffer: frame.capturedImage).oriented(.right)
        let extent = oriented.extent
        guard extent.width > 0, extent.height > 0,
              extent.width.isFinite, extent.height.isFinite else { return nil }
        let normalized = oriented.transformed(
            by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y))
        let factor = min(1, 480 / max(extent.width, extent.height))
        let scaled = factor == 1 ? normalized
            : normalized.transformed(by: CGAffineTransform(scaleX: factor, y: factor))
        guard let cgImage = CIContext().createCGImage(scaled, from: scaled.extent) else { return nil }
        return UIImage(cgImage: cgImage).jpegData(compressionQuality: 0.7)
    }

    // MARK: - 已保存扫描 AR 会话（initialWorldMap 重定位）

    /// 一次已保存扫描会话的凭据：代数（挡旧后台任务、认得出被顶掉）+
    /// 帧时间戳下限（只认重启之后的新帧，见 beginSavedScanSession）。
    struct SavedSessionToken {
        let epoch: Int
        let frameTimestampBaseline: TimeInterval
    }

    /// 打开已保存扫描：占自己一份引用、两页扫描标志全关、采集闸门关死、
    /// 代数 +1（旧后台任务/补收凭旧代数被丢），用 initialWorldMap
    /// resetTracking + removeExistingAnchors 重启共享会话。不假设扫描页
    /// 没 acquire：它那份引用还在也照常重启，旧 anchor 一并清掉；
    /// 已保存期间的帧不喂当前扫描（Coordinator 按 isSavedScanSessionActive 挡）。
    ///
    /// 旧帧防护：时间戳下限在 session.run 返回之后才取
    /// （systemUptime 与当时 currentFrame 时间戳取大者；ARFrame 时间戳与
    /// systemUptime 同一时钟）。重启前的旧帧、甚至重启瞬间在途的帧
    /// 时间戳都不大于下限，页面一律不认；真正的新帧随后源源不断，
    /// 误杀最初一两帧无所谓。
    func beginSavedScanSession(worldMap: ARWorldMap) -> SavedSessionToken {
        lock.lock()
        epoch += 1
        let tokenEpoch = epoch
        savedSessionEpoch = tokenEpoch
        scannerPageScanning = false
        photoMatchScanning = false
        resetRequested = false   // 这次重启本身就是干净重置，旧待重置一并作废
        retainCount += 1
        running = true
        sessionHasRun = true
        lock.unlock()
        let config = Self.makeConfiguration()
        config.initialWorldMap = worldMap
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        let baseline = max(ProcessInfo.processInfo.systemUptime,
                           session.currentFrame?.timestamp ?? 0)
        return SavedSessionToken(epoch: tokenEpoch, frameTimestampBaseline: baseline)
    }

    /// 结束已保存扫描：代数 +1、扫描标志全关、释放自己那份引用，并保证
    /// 已保存的 world map / anchor 进不了下一次扫描：
    /// - 没别的引用：暂停会话并记待重置，下一次 acquire 必走
    ///   resetTracking + removeExistingAnchors 才出帧；
    /// - 还有别的引用且在跑：当场用干净配置重置（别的页面相机不卡死、
    ///   也看不到已保存的 anchor），待重置不再挂着，免得它们随后
    ///   正常扫描、全部释放后再进来时被一次迟到的重置毁掉坐标；
    /// - 还有别的引用但没在跑：记待重置，下一次真启动时重置。
    /// 凭据已被新会话顶掉时只释放自己那份引用，不动别人的会话。
    /// 同一凭据只能结束一次（页面 stop 时置 nil 保证）。
    func endSavedScanSession(_ token: SavedSessionToken) {
        lock.lock()
        guard savedSessionEpoch == token.epoch else {
            lock.unlock()
            release()
            return
        }
        epoch += 1
        savedSessionEpoch = nil
        scannerPageScanning = false
        photoMatchScanning = false
        retainCount = max(0, retainCount - 1)
        let remaining = retainCount
        let wasRunning = running
        // 当场重置的那条路不挂待重置；其余都挂（下次启动必重置）
        let resetNow = remaining > 0 && wasRunning
        resetRequested = !resetNow
        if remaining == 0 { running = false }
        lock.unlock()
        if remaining == 0 {
            if wasRunning { session.pause() }
        } else if resetNow {
            session.run(Self.makeConfiguration(), options: [.resetTracking, .removeExistingAnchors])
        }
    }
}

/// 竖屏下真正的“屏幕右”方向（世界坐标，A2 修法）。
/// 不能直接用相机 X 轴（columns.0）：竖屏时传感器 X 轴指向屏幕下方。
/// 前向与世界重力上向叉乘，得到与前向垂直的水平右向，与设备朝向无关。
func screenRightVector(forward: SIMD3<Float>) -> SIMD3<Float> {
    let up = SIMD3<Float>(0, 1, 0)
    let right = simd_cross(forward, up)
    let len = simd_length(right)
    guard len > 1e-4 else { return SIMD3<Float>(1, 0, 0) }
    return right / len
}


// MARK: - YOLO11n-seg 试识别（2026-12-12 用户：「先装 YOLO11n-seg 试识别」）
//
// 模型：Ultralytics 官方 yolo-ios-app v8.3.0 预导出 INT8 分割模型
// （工程内 YOLO11nSeg.mlpackage，原名 yolo11n-seg.mlpackage，核验记录在
// 项目 hidden_files/yolo-model/YOLO11n-seg-CoreML-核验说明.md）。
// 许可证 AGPL-3.0：当前只是个人试识别；若闭源上架/商用，发布前必须先定
// 开源、购买企业许可或换宽松许可证模型，不能直接带着它发布。
// COCO 通用 80 类（人/椅子/桌子/电视等），没有墙、门、柜子，更没有工业
// 设备类：工业设备可能认错或认不出，界面小字如实说明，绝不宣称工业识别。
//
// 口径：默认关；只在扫描页可见 + 真扫描 + 跟踪正常时，约 2 次/秒单飞推理；
// 自己做 letterbox 直调 CoreML（不用 Vision scaleFit 混坐标口径），解码/
// NMS/mask 合成全自研（只用了核验说明里的张量形状等接口事实，未拷贝官方
// 示例代码）。深度只认同帧 sceneDepth：没有可靠深度就只画 2D、不编三维
// 位置；标注只在用户点按钮确认时才写，绝不每帧自动刷标注；不估尺寸。
//
// 坐标链（改一处必须全链一起改，独立测试镜像了这套公式）：
//   传感器横图 W x H（左上原点）顺时针转正（CIImage .right）成竖屏
//   pw=H、ph=W；传感器连续坐标 (xs,ys) -> 竖屏 (xp=H-ys, yp=xs)，
//   归一化后 xp_n = 1-ys_n、yp_n = xs_n（逆：xs_n=yp_n、ys_n=1-xp_n）。
//   竖屏图 letterbox 进模型 384x640（灰 114 填充、对称 padding）：
//   gain=min(384/pw,640/ph)，padX=(384-pw*gain)/2，padY=(640-ph*gain)/2；
//   模型点回竖屏：xp=(x-padX)/gain，yp=(y-padY)/gain。
//   预览叠加不猜 ARSCNView 的裁切：选帧时保存该帧
//   displayTransform(for:.portrait, viewportSize:)（传感器归一化左上原点
//   -> 视口归一化），overlay 用同一变换；预览尺寸变了旧结果直接不画。

enum YOLORecognitionConfig {
    static let modelWidth = 384
    static let modelHeight = 640
    /// 分数阈值（已 sigmoid 的类分数）：0.30，试识别宁可少报不刷屏
    static let confidenceThreshold: Float = 0.30
    /// 按类 NMS 的 IoU 阈值
    static let nmsIoUThreshold: CGFloat = 0.5
    /// 每帧最多画几个（NMS 后按分数降序截断）
    static let maximumDetections = 12
    /// 两次选帧最小间隔（秒，帧时间戳口径）：约 2 次/秒
    static let minimumInterval: TimeInterval = 0.5
    /// overlay 过期（秒）：推理停了/走远了，旧框不许赖在画面上
    static let overlayLifetime: TimeInterval = 1.5
    /// letterbox 填充灰（训练口径 114/255；图内已烘焙 1/255 归一化，
    /// Swift 侧绝不再对图像做 /255）
    static let letterboxGray: CGFloat = 114.0 / 255.0
    /// 深度量程（米），与稠密点云一致：房间 0.2-5、物件 0.2-3
    static let minimumDepth: Float = 0.2
    static let roomMaximumDepth: Float = 5.0
    static let objectMaximumDepth: Float = 3.0
    /// mask 内有效深度下限：至少 12 个像素、且占 mask 深度像素 15% 以上
    static let minimumDepthPixels = 12
    static let minimumDepthRatio = 0.15

    /// COCO 80 类中文名，下标与模型包内 names 一一对应
    /// （0 person … 79 toothbrush，见核验说明类别表）。
    static let classNamesCN: [String] = [
        "人", "自行车", "汽车", "摩托车", "飞机", "公交车", "火车", "卡车",
        "船", "红绿灯", "消防栓", "停车标志", "停车计时器", "长椅", "鸟", "猫",
        "狗", "马", "羊", "牛", "大象", "熊", "斑马", "长颈鹿",
        "背包", "雨伞", "手提包", "领带", "行李箱", "飞盘", "滑雪板", "单板滑雪板",
        "运动球", "风筝", "棒球棒", "棒球手套", "滑板", "冲浪板", "网球拍", "瓶子",
        "酒杯", "杯子", "叉子", "刀", "勺子", "碗", "香蕉", "苹果",
        "三明治", "橙子", "西兰花", "胡萝卜", "热狗", "披萨", "甜甜圈", "蛋糕",
        "椅子", "沙发", "盆栽", "床", "餐桌", "马桶", "电视", "笔记本电脑",
        "鼠标", "遥控器", "键盘", "手机", "微波炉", "烤箱", "烤面包机", "水槽",
        "冰箱", "书", "时钟", "花瓶", "剪刀", "泰迪熊", "吹风机", "牙刷",
    ]

    /// 类别颜色（RGB 0-255，按类下标取模；mask 半透明填充 + 框同色）
    static let palette: [(UInt8, UInt8, UInt8)] = [
        (0, 200, 255), (255, 170, 0), (80, 220, 120), (255, 90, 120),
        (170, 120, 255), (255, 220, 60), (60, 220, 210), (255, 120, 60),
        (130, 180, 255), (200, 255, 90), (255, 90, 200), (120, 255, 170),
    ]

    static func color(forClass classIndex: Int) -> (UInt8, UInt8, UInt8) {
        palette[((classIndex % palette.count) + palette.count) % palette.count]
    }
}

/// letterbox 变换（竖屏原图 <-> 模型 384x640），纯数学、独立测试镜像
struct YOLOLetterbox {
    let portraitWidth: CGFloat
    let portraitHeight: CGFloat
    let gain: CGFloat
    let padX: CGFloat
    let padY: CGFloat

    init?(portraitWidth: CGFloat, portraitHeight: CGFloat) {
        guard portraitWidth > 0, portraitHeight > 0,
              portraitWidth.isFinite, portraitHeight.isFinite else { return nil }
        self.portraitWidth = portraitWidth
        self.portraitHeight = portraitHeight
        gain = min(CGFloat(YOLORecognitionConfig.modelWidth) / portraitWidth,
                   CGFloat(YOLORecognitionConfig.modelHeight) / portraitHeight)
        padX = (CGFloat(YOLORecognitionConfig.modelWidth) - portraitWidth * gain) / 2
        padY = (CGFloat(YOLORecognitionConfig.modelHeight) - portraitHeight * gain) / 2
    }

    /// 模型里真正有图的那块（填充区之外）
    var contentRect: CGRect {
        CGRect(x: padX, y: padY,
               width: portraitWidth * gain, height: portraitHeight * gain)
    }

    /// 模型像素框 -> 竖屏归一化框（先夹到内容区，整框落在填充里返回 nil）
    func portraitNormalizedRect(fromModel rect: CGRect) -> CGRect? {
        let clipped = rect.intersection(contentRect)
        guard !clipped.isNull, clipped.width > 1, clipped.height > 1 else { return nil }
        let x = (clipped.minX - padX) / gain / portraitWidth
        let y = (clipped.minY - padY) / gain / portraitHeight
        let w = clipped.width / gain / portraitWidth
        let h = clipped.height / gain / portraitHeight
        let result = CGRect(x: x, y: y, width: w, height: h)
            .intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
        guard !result.isNull, result.width > 0.002, result.height > 0.002 else { return nil }
        return result
    }
}

/// 竖屏归一化 <-> 传感器归一化（顺时针转正的正逆，见本节开头坐标链）
enum YOLOFrameGeometry {
    static func sensorNormalizedRect(fromPortrait rect: CGRect) -> CGRect {
        // xs_n = yp_n，ys_n = 1 - xp_n：竖屏的 y 段变传感器的 x 段，
        // 竖屏的 x 段翻过来变传感器的 y 段
        CGRect(x: rect.minY, y: 1 - rect.maxX, width: rect.height, height: rect.width)
    }

    static func portraitNormalizedPoint(fromSensor point: CGPoint) -> CGPoint {
        CGPoint(x: 1 - point.y, y: point.x)
    }

    /// 传感器归一化框 -> 预览点坐标框（用选帧时保存的 displayTransform；
    /// 四角都变换再取包围盒，旋转/裁切都由变换自己说了算）
    static func displayRect(sensorNormalized rect: CGRect,
                            transform: CGAffineTransform, viewport: CGSize) -> CGRect {
        let corners = [
            CGPoint(x: rect.minX, y: rect.minY), CGPoint(x: rect.maxX, y: rect.minY),
            CGPoint(x: rect.minX, y: rect.maxY), CGPoint(x: rect.maxX, y: rect.maxY),
        ].map { corner -> CGPoint in
            let n = corner.applying(transform)
            return CGPoint(x: n.x * viewport.width, y: n.y * viewport.height)
        }
        let xs = corners.map(\.x)
        let ys = corners.map(\.y)
        guard let minX = xs.min(), let maxX = xs.max(),
              let minY = ys.min(), let maxY = ys.max() else { return .zero }
        return CGRect(x: minX, y: minY, width: maxX - minX, height: maxY - minY)
    }

    static func iou(_ a: CGRect, _ b: CGRect) -> CGFloat {
        let inter = a.intersection(b)
        guard !inter.isNull, inter.width > 0, inter.height > 0 else { return 0 }
        let interArea = inter.width * inter.height
        let union = a.width * a.height + b.width * b.height - interArea
        guard union > 0 else { return 0 }
        return interArea / union
    }
}

/// 一个识别结果：中文类 + 置信度 + 框（竖屏/传感器归一化各一份）+
/// 真分割 mask（框内二值网格 + 渲染好的半透明小图）+ 同帧深度落点。
/// worldPosition 是 mask 内实测深度的可见表面附近（中位数），不是物体
/// 中心；无可靠深度为 nil，界面只画 2D、标注不收。
struct YOLORecognitionItem: Identifiable {
    let id = UUID()
    let classIndex: Int
    let label: String
    let confidence: Float
    let boxPortrait: CGRect
    let boxSensor: CGRect
    let maskGrid: [Bool]
    let maskWidth: Int
    let maskHeight: Int
    let maskImage: CGImage?
    let worldPosition: SIMD3<Float>?
    /// 相机到落点的直线距离（米）；无深度为 nil
    let distance: Float?

    var displayLabel: String {
        let percent = Int((confidence * 100).rounded())
        if let distance {
            return "\(label) \(percent)% · \(String(format: "%.1f", distance))m"
        }
        return "\(label) \(percent)%"
    }

    /// 标注用的稳定文字：不写置信度/距离，去重才认得出是同一类
    var annotationText: String { "识别：\(label)" }

    /// 竖屏归一化点是否落在 mask 内部（四邻也得在 mask 里，边缘一圈
    /// 不算——分割边缘和深度边缘都最不可信，飞点多半出在那里）
    func maskInteriorContains(portrait point: CGPoint) -> Bool {
        guard maskWidth > 2, maskHeight > 2,
              maskGrid.count == maskWidth * maskHeight,
              boxPortrait.width > 0, boxPortrait.height > 0 else { return false }
        let fx = (point.x - boxPortrait.minX) / boxPortrait.width
        let fy = (point.y - boxPortrait.minY) / boxPortrait.height
        guard fx >= 0, fx < 1, fy >= 0, fy < 1 else { return false }
        let gx = min(maskWidth - 1, max(0, Int(fx * CGFloat(maskWidth))))
        let gy = min(maskHeight - 1, max(0, Int(fy * CGFloat(maskHeight))))
        guard gx > 0, gy > 0, gx < maskWidth - 1, gy < maskHeight - 1 else { return false }
        let c = gy * maskWidth + gx
        return maskGrid[c] && maskGrid[c - 1] && maskGrid[c + 1]
            && maskGrid[c - maskWidth] && maskGrid[c + maskWidth]
    }
}

/// 一帧的 overlay：结果 + 选帧时的显示变换与预览尺寸（尺寸变了不画）
struct YOLOOverlayFrame {
    let items: [YOLORecognitionItem]
    let displayTransform: CGAffineTransform
    let viewportSize: CGSize
}

/// YOLO 试识别引擎。识别自有串行队列 + 单飞，绝不借 mesh/深度/数据集
/// 队列；主线程只做便宜选帧 + 同帧深度小拷贝。暂停/清空只递增 token 清
/// 界面，在途推理结束自己清 busy、凭 token 丢旧结果——提前清 busy 会让
/// 两轮推理叠在一起抢模型。模型首次真扫描时后台懒加载；加载/推理失败
/// 中文状态停用本轮（关开关再开才重试），不强制解包、不反复报错。
final class YOLORecognizer: ObservableObject {
    @Published private(set) var overlay: YOLOOverlayFrame?
    @Published private(set) var statusText = "YOLO 识别未打开"
    /// 最近一帧带可靠深度的识别（用户点「把识别加入标注」时用；停止扫描
    /// 后短暂保留方便确认，清空/关开关/打开存档立刻清，写入时再验代数）
    @Published private(set) var recentDepthItems: [YOLORecognitionItem] = []
    private(set) var recentGeneration = -1

    private let queue = DispatchQueue(label: "com.lidarscan.yolo-recognition", qos: .userInitiated)
    private let lock = NSLock()
    private var enabled = false
    private var pageVisible = false
    private var busy = false
    private var failedThisRound = false
    private var token = 0
    private var lastAcceptedTimestamp: TimeInterval = -1_000
    private var resultSerial = 0
    /// 只在识别队列上碰（懒加载，一次建好复用，不每帧新建）
    private var modelStorage: MLModel?
    private var ciContextStorage: CIContext?

    // MARK: 开关 / 可见性 / 清理

    func setEnabled(_ on: Bool) {
        lock.lock()
        enabled = on
        token += 1
        if on { failedThisRound = false }
        lock.unlock()
        onMain {
            self.overlay = nil
            if !on {
                self.recentDepthItems = []
                self.recentGeneration = -1
            }
            self.statusText = on
                ? "YOLO 识别已打开：开始扫描后约每 0.5 秒识别一帧（首次要加载模型）"
                : "YOLO 识别未打开"
        }
    }

    /// 扫描页是否真在前台（切 Tab / 任何 sheet 盖住都算不可见）。
    /// 只看共享会话在不在扫描不够：照片比对 sheet 底下会话照样在扫，
    /// 那时识别必须停、overlay 必须清。
    func setPageVisible(_ visible: Bool) {
        lock.lock()
        let changed = pageVisible != visible
        pageVisible = visible
        if !visible { token += 1 }
        lock.unlock()
        if changed, !visible {
            onMain { self.overlay = nil }
        }
    }

    /// 停止扫描/保存/会话中断：停推理、清 overlay；clearRecent 时连
    /// 待确认标注一起清（清空重扫、打开存档必须清，旧坐标不能写新扫描）
    func pause(clearRecent: Bool) {
        lock.lock()
        token += 1
        lock.unlock()
        onMain {
            self.overlay = nil
            if clearRecent {
                self.recentDepthItems = []
                self.recentGeneration = -1
            }
        }
    }

    private func onMain(_ work: @escaping () -> Void) {
        if Thread.isMainThread { work() } else { DispatchQueue.main.async(execute: work) }
    }

    private func setStatus(_ text: String) {
        onMain { self.statusText = text }
    }

    // MARK: 选帧（主线程，ARSession delegate 调）

    /// 一帧快照：图像、同帧深度、时间戳、原图/预览尺寸、显示变换、
    /// 数据代数、会话代数、token、扫描模式。capturedImage 的
    /// CVPixelBuffer 持有引用期间不会被会话复用，且单飞最多压一帧。
    private struct Snapshot {
        let image: CVPixelBuffer
        let observation: ARDepthObservation?
        let timestamp: TimeInterval
        let sensorWidth: Int
        let sensorHeight: Int
        let viewportSize: CGSize
        let displayTransform: CGAffineTransform
        let generation: Int
        let epoch: Int
        let token: Int
        let mode: ScanMode
    }

    func consider(frame: ARFrame, meshStore: MeshStore, coordinatorScanning: Bool,
                  viewportSize: CGSize) {
        guard coordinatorScanning, SharedARSession.shared.isScanningNow,
              viewportSize.width > 10, viewportSize.height > 10,
              case .normal = frame.camera.trackingState else { return }
        lock.lock()
        guard enabled, pageVisible, !busy, !failedThisRound,
              frame.timestamp - lastAcceptedTimestamp >= YOLORecognitionConfig.minimumInterval
        else { lock.unlock(); return }
        busy = true
        lastAcceptedTimestamp = frame.timestamp
        let frameToken = token
        lock.unlock()

        let snapshot = Snapshot(
            image: frame.capturedImage,
            observation: ARFieldMath.observation(from: frame),
            timestamp: frame.timestamp,
            sensorWidth: CVPixelBufferGetWidth(frame.capturedImage),
            sensorHeight: CVPixelBufferGetHeight(frame.capturedImage),
            viewportSize: viewportSize,
            displayTransform: frame.displayTransform(for: .portrait, viewportSize: viewportSize),
            generation: meshStore.currentGeneration,
            epoch: SharedARSession.shared.currentEpoch,
            token: frameToken,
            mode: meshStore.scanMode)
        queue.async { [weak self] in
            guard let self else { return }
            self.runInference(snapshot, meshStore: meshStore)
        }
    }

    // MARK: 推理（识别队列）

    private func finishBusy() {
        lock.lock(); busy = false; lock.unlock()
    }

    private func failThisRound(_ message: String) {
        lock.lock()
        failedThisRound = true
        token += 1
        lock.unlock()
        onMain {
            self.overlay = nil
            self.statusText = message
        }
    }

    /// 懒加载模型：先找 Xcode 编译好的 .mlmodelc（.mlpackage 在
    /// Compile Sources 里编译期生成），没有再找原始 .mlpackage 现场
    /// 编译。装机阶段须查 .app 产物里到底是哪一份。
    private func loadModelIfNeeded() -> MLModel? {
        if let modelStorage { return modelStorage }
        setStatus("YOLO 识别：正在加载模型…")
        let config = MLModelConfiguration()
        // 相机 App 里别和 GPU 合成抢资源（部署目标 17，ANE 可用）
        config.computeUnits = .cpuAndNeuralEngine
        var url = Bundle.main.url(forResource: "YOLO11nSeg", withExtension: "mlmodelc")
        if url == nil, let package = Bundle.main.url(forResource: "YOLO11nSeg",
                                                     withExtension: "mlpackage") {
            url = try? MLModel.compileModel(at: package)
        }
        guard let url, let model = try? MLModel(contentsOf: url, configuration: config) else {
            return nil
        }
        modelStorage = model
        return model
    }

    /// 自己做 letterbox：传感器横图顺时针转正 -> 等比缩放 -> 灰 114
    /// 对称填充到 384x640。CoreImage 是左下原点，但填充上下对称、
    /// 左右对称，翻不翻轴 padding 都一样；图本身方向由 .right 保证
    /// （与照片比对实时画面同一口径）。不做 /255（图内已烘焙）。
    private func letterboxedBuffer(from snapshot: Snapshot,
                                   letterbox: YOLOLetterbox) -> CVPixelBuffer? {
        let context: CIContext
        if let ciContextStorage {
            context = ciContextStorage
        } else {
            context = CIContext(options: [.cacheIntermediates: false])
            ciContextStorage = context
        }
        let oriented = CIImage(cvPixelBuffer: snapshot.image).oriented(.right)
        let extent = oriented.extent
        guard extent.width > 0, extent.height > 0,
              extent.width.isFinite, extent.height.isFinite else { return nil }
        let normalized = oriented.transformed(
            by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y))
        let scaled = normalized
            .transformed(by: CGAffineTransform(scaleX: letterbox.gain, y: letterbox.gain))
            .transformed(by: CGAffineTransform(translationX: letterbox.padX,
                                               y: letterbox.padY))
        let gray = YOLORecognitionConfig.letterboxGray
        let canvas = CGRect(x: 0, y: 0,
                            width: YOLORecognitionConfig.modelWidth,
                            height: YOLORecognitionConfig.modelHeight)
        let background = CIImage(color: CIColor(red: gray, green: gray, blue: gray))
            .cropped(to: canvas)
        let composed = scaled.composited(over: background).cropped(to: canvas)
        var buffer: CVPixelBuffer?
        let attributes: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any],
        ]
        guard CVPixelBufferCreate(kCFAllocatorDefault,
                                  YOLORecognitionConfig.modelWidth,
                                  YOLORecognitionConfig.modelHeight,
                                  kCVPixelFormatType_32BGRA,
                                  attributes as CFDictionary, &buffer) == kCVReturnSuccess,
              let buffer else { return nil }
        context.render(composed, to: buffer)
        return buffer
    }

    private func runInference(_ snapshot: Snapshot, meshStore: MeshStore) {
        defer { finishBusy() }
        guard let letterbox = YOLOLetterbox(
            portraitWidth: CGFloat(snapshot.sensorHeight),
            portraitHeight: CGFloat(snapshot.sensorWidth)) else { return }
        guard let model = loadModelIfNeeded() else {
            failThisRound("YOLO 模型加载失败，本轮识别已停用；关掉开关再打开可重试（装机时须确认模型进了 App 包）")
            return
        }
        guard let buffer = letterboxedBuffer(from: snapshot, letterbox: letterbox) else {
            return // 这一帧图不对就跳过，不停用整轮
        }
        let output: MLFeatureProvider
        do {
            let input = try MLDictionaryFeatureProvider(
                dictionary: ["image": MLFeatureValue(pixelBuffer: buffer)])
            output = try model.prediction(from: input)
        } catch {
            failThisRound("YOLO 推理失败，本轮识别已停用：\(error.localizedDescription)")
            return
        }
        // 输出按形状区分，不认导出生成的名字：3 维是检测 [1,116,N]，
        // 4 维是 mask prototypes [1,32,160,96]
        var detection: MLMultiArray?
        var prototypes: MLMultiArray?
        for name in output.featureNames {
            guard let array = output.featureValue(for: name)?.multiArrayValue else { continue }
            if array.shape.count == 3 { detection = array }
            if array.shape.count == 4 { prototypes = array }
        }
        guard let detection, let prototypes,
              detection.dataType == .float32, prototypes.dataType == .float32 else {
            failThisRound("YOLO 模型输出形状不对，本轮识别已停用")
            return
        }
        let items = Self.decode(detection: detection, prototypes: prototypes,
                                letterbox: letterbox, snapshot: snapshot)
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            // 回主线程复核：token/代数/会话代数/仍在扫描/页面仍可见，
            // 任一对不上整帧丢（清空、切页、停止之后旧结果不许复活）
            self.lock.lock()
            let valid = self.enabled && self.pageVisible && !self.failedThisRound
                && self.token == snapshot.token
            self.resultSerial += 1
            let serial = self.resultSerial
            self.lock.unlock()
            guard valid,
                  meshStore.currentGeneration == snapshot.generation,
                  SharedARSession.shared.currentEpoch == snapshot.epoch,
                  SharedARSession.shared.isScanningNow else { return }
            self.overlay = YOLOOverlayFrame(items: items,
                                            displayTransform: snapshot.displayTransform,
                                            viewportSize: snapshot.viewportSize)
            let withDepth = items.filter { $0.worldPosition != nil }
            if !withDepth.isEmpty {
                self.recentDepthItems = withDepth
                self.recentGeneration = snapshot.generation
            }
            let viewport = CGRect(origin: .zero, size: snapshot.viewportSize)
            let visible = items.filter {
                YOLOFrameGeometry.displayRect(sensorNormalized: $0.boxSensor,
                                              transform: snapshot.displayTransform,
                                              viewport: snapshot.viewportSize)
                    .intersects(viewport)
            }.count
            self.statusText = items.isEmpty
                ? "YOLO 识别：本帧没认出通用物体（COCO 通用类，工业设备可能认错）"
                : "YOLO 识别：本帧 \(items.count) 个、画面内 \(visible) 个、带深度 \(withDepth.count) 个"
            // 短过期：到点还没有新结果就清框，旧框不赖在实时画面上
            DispatchQueue.main.asyncAfter(
                deadline: .now() + YOLORecognitionConfig.overlayLifetime) { [weak self] in
                guard let self else { return }
                self.lock.lock()
                let stillLatest = self.resultSerial == serial
                self.lock.unlock()
                if stillLatest { self.overlay = nil }
            }
        }
    }

    // MARK: 解码（自研；张量口径见核验说明）

    /// MLMultiArray 的 Float32 只读视图：必须用 strides 索引，
    /// CoreML 可能行填充，绝不假设连续内存。
    private struct FloatTensor {
        let shape: [Int]
        let strides: [Int]
        let pointer: UnsafePointer<Float>

        init?(_ array: MLMultiArray) {
            guard array.dataType == .float32 else { return nil }
            shape = array.shape.map(\.intValue)
            strides = array.strides.map(\.intValue)
            guard shape.count == strides.count, !shape.isEmpty,
                  shape.allSatisfy({ $0 > 0 }) else { return nil }
            pointer = UnsafePointer(array.dataPointer.bindMemory(to: Float.self,
                                                                 capacity: array.count))
        }
    }

    private struct Candidate {
        let classIndex: Int
        let confidence: Float
        /// 模型像素框（已夹到模型范围）
        let boxModel: CGRect
        let coefficients: [Float]
    }

    private static func decode(detection: MLMultiArray, prototypes: MLMultiArray,
                               letterbox: YOLOLetterbox,
                               snapshot: Snapshot) -> [YOLORecognitionItem] {
        guard let det = FloatTensor(detection), let proto = FloatTensor(prototypes),
              det.shape.count == 3, det.shape[0] == 1, det.shape[1] >= 4 + 80,
              proto.shape.count == 4, proto.shape[0] == 1 else { return [] }
        let channels = det.shape[1]
        let anchors = det.shape[2]
        let coefficientCount = min(32, channels - 84, proto.shape[1])
        guard coefficientCount > 0 else { return [] }
        func detValue(_ channel: Int, _ anchor: Int) -> Float {
            det.pointer[channel * det.strides[1] + anchor * det.strides[2]]
        }

        // 每 anchor 取最高类分数（已 sigmoid，无单独 objectness）
        var candidates: [Candidate] = []
        let modelRect = CGRect(x: 0, y: 0,
                               width: YOLORecognitionConfig.modelWidth,
                               height: YOLORecognitionConfig.modelHeight)
        for anchor in 0..<anchors {
            var bestClass = -1
            var bestScore: Float = 0
            for classIndex in 0..<80 {
                let score = detValue(4 + classIndex, anchor)
                if score > bestScore { bestScore = score; bestClass = classIndex }
            }
            guard bestClass >= 0, bestScore >= YOLORecognitionConfig.confidenceThreshold,
                  bestScore.isFinite else { continue }
            // 框已解码：x_center/y_center/width/height，模型输入像素
            let cx = CGFloat(detValue(0, anchor))
            let cy = CGFloat(detValue(1, anchor))
            let w = CGFloat(detValue(2, anchor))
            let h = CGFloat(detValue(3, anchor))
            guard cx.isFinite, cy.isFinite, w.isFinite, h.isFinite, w > 1, h > 1 else { continue }
            let box = CGRect(x: cx - w / 2, y: cy - h / 2, width: w, height: h)
                .intersection(modelRect)
            guard !box.isNull, box.width > 1, box.height > 1 else { continue }
            let coefficients = (0..<coefficientCount).map { detValue(84 + $0, anchor) }
            guard coefficients.allSatisfy(\.isFinite) else { continue }
            candidates.append(Candidate(classIndex: bestClass, confidence: bestScore,
                                        boxModel: box, coefficients: coefficients))
        }

        // 按类 NMS（IoU 0.5），再全局按分数降序截断到 12
        var kept: [Candidate] = []
        for classIndex in Set(candidates.map(\.classIndex)) {
            let sorted = candidates.filter { $0.classIndex == classIndex }
                .sorted { $0.confidence > $1.confidence }
            var classKept: [Candidate] = []
            for candidate in sorted where !classKept.contains(where: {
                YOLOFrameGeometry.iou($0.boxModel, candidate.boxModel)
                    > YOLORecognitionConfig.nmsIoUThreshold
            }) {
                classKept.append(candidate)
            }
            kept.append(contentsOf: classKept)
        }
        kept.sort { $0.confidence > $1.confidence }
        kept = Array(kept.prefix(YOLORecognitionConfig.maximumDetections))

        var items: [YOLORecognitionItem] = []
        for candidate in kept {
            guard let boxPortrait = letterbox.portraitNormalizedRect(fromModel: candidate.boxModel)
            else { continue }
            // mask 只在内容区内的框里算：letterbox 填充区先裁掉
            let boxModel = candidate.boxModel.intersection(letterbox.contentRect)
            guard !boxModel.isNull,
                  let mask = decodeMask(candidate: candidate, boxModel: boxModel,
                                        proto: proto) else { continue }
            let boxSensor = YOLOFrameGeometry.sensorNormalizedRect(fromPortrait: boxPortrait)
            var item = YOLORecognitionItem(
                classIndex: candidate.classIndex,
                label: YOLORecognitionConfig.classNamesCN[candidate.classIndex],
                confidence: candidate.confidence,
                boxPortrait: boxPortrait, boxSensor: boxSensor,
                maskGrid: mask.grid, maskWidth: mask.width, maskHeight: mask.height,
                maskImage: maskImage(grid: mask.grid, width: mask.width,
                                     height: mask.height,
                                     classIndex: candidate.classIndex),
                worldPosition: nil, distance: nil)
            if let observation = snapshot.observation,
               let placed = depthPlacement(for: item, observation: observation,
                                           mode: snapshot.mode) {
                item = YOLORecognitionItem(
                    classIndex: item.classIndex, label: item.label,
                    confidence: item.confidence, boxPortrait: item.boxPortrait,
                    boxSensor: item.boxSensor, maskGrid: item.maskGrid,
                    maskWidth: item.maskWidth, maskHeight: item.maskHeight,
                    maskImage: item.maskImage, worldPosition: placed.position,
                    distance: placed.distance)
            }
            items.append(item)
        }
        return items
    }

    /// mask 解码：logits = 系数 @ prototypes（只算框覆盖的 prototype
    /// 区域，框外给明显负值不画），双线性放大浮点 logits 后再按
    /// logits > 0（概率 > 0.5）阈值化，边缘比先二值化再放大平滑。
    /// 输出网格有界（宽 ≤160、高 ≤200），12 个实例也不刷性能。
    private static func decodeMask(candidate: Candidate, boxModel: CGRect,
                                   proto: FloatTensor)
        -> (grid: [Bool], width: Int, height: Int)? {
        let protoChannels = proto.shape[1]
        let protoHeight = proto.shape[2]
        let protoWidth = proto.shape[3]
        let scaleX = CGFloat(protoWidth) / CGFloat(YOLORecognitionConfig.modelWidth)
        let scaleY = CGFloat(protoHeight) / CGFloat(YOLORecognitionConfig.modelHeight)
        let px0 = max(0, Int((boxModel.minX * scaleX).rounded(.down)))
        let py0 = max(0, Int((boxModel.minY * scaleY).rounded(.down)))
        let px1 = min(protoWidth - 1, Int((boxModel.maxX * scaleX).rounded(.up)))
        let py1 = min(protoHeight - 1, Int((boxModel.maxY * scaleY).rounded(.up)))
        guard px1 >= px0, py1 >= py0 else { return nil }
        let regionWidth = px1 - px0 + 1
        let regionHeight = py1 - py0 + 1
        var logits = [Float](repeating: -100, count: regionWidth * regionHeight)
        let used = min(candidate.coefficients.count, protoChannels)
        for py in py0...py1 {
            for px in px0...px1 {
                // prototype 像素中心落在框外就不算（保持 -100）
                let modelX = (CGFloat(px) + 0.5) / scaleX
                let modelY = (CGFloat(py) + 0.5) / scaleY
                guard boxModel.contains(CGPoint(x: modelX, y: modelY)) else { continue }
                var sum: Float = 0
                for k in 0..<used {
                    sum += candidate.coefficients[k]
                        * proto.pointer[k * proto.strides[1] + py * proto.strides[2]
                                        + px * proto.strides[3]]
                }
                logits[(py - py0) * regionWidth + (px - px0)] = sum.isFinite ? sum : -100
            }
        }
        let outWidth = min(160, max(8, Int((boxModel.width / 2).rounded())))
        let outHeight = min(200, max(8, Int((boxModel.height / 2).rounded())))
        var grid = [Bool](repeating: false, count: outWidth * outHeight)
        for oy in 0..<outHeight {
            for ox in 0..<outWidth {
                // 输出像素中心 -> 模型坐标 -> prototype 连续坐标（像素中心口径）
                let modelX = boxModel.minX
                    + (CGFloat(ox) + 0.5) / CGFloat(outWidth) * boxModel.width
                let modelY = boxModel.minY
                    + (CGFloat(oy) + 0.5) / CGFloat(outHeight) * boxModel.height
                let fx = modelX * scaleX - 0.5 - CGFloat(px0)
                let fy = modelY * scaleY - 0.5 - CGFloat(py0)
                grid[oy * outWidth + ox] = bilinear(logits, width: regionWidth,
                                                    height: regionHeight,
                                                    x: fx, y: fy) > 0
            }
        }
        guard grid.contains(true) else { return nil }
        return (grid, outWidth, outHeight)
    }

    private static func bilinear(_ values: [Float], width: Int, height: Int,
                                 x: CGFloat, y: CGFloat) -> Float {
        guard width > 0, height > 0, values.count == width * height else { return -100 }
        let cx = min(CGFloat(width - 1), max(0, x))
        let cy = min(CGFloat(height - 1), max(0, y))
        let x0 = Int(cx.rounded(.down))
        let y0 = Int(cy.rounded(.down))
        let x1 = min(width - 1, x0 + 1)
        let y1 = min(height - 1, y0 + 1)
        let tx = Float(cx - CGFloat(x0))
        let ty = Float(cy - CGFloat(y0))
        let top = values[y0 * width + x0] * (1 - tx) + values[y0 * width + x1] * tx
        let bottom = values[y1 * width + x0] * (1 - tx) + values[y1 * width + x1] * tx
        return top * (1 - ty) + bottom * ty
    }

    /// mask 网格 -> 半透明 RGBA 小图（框内口径，overlay 直接拉到框大小）
    private static func maskImage(grid: [Bool], width: Int, height: Int,
                                  classIndex: Int) -> CGImage? {
        guard width > 0, height > 0, grid.count == width * height else { return nil }
        let (r, g, b) = YOLORecognitionConfig.color(forClass: classIndex)
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        for index in grid.indices where grid[index] {
            bytes[index * 4] = r
            bytes[index * 4 + 1] = g
            bytes[index * 4 + 2] = b
            bytes[index * 4 + 3] = 115
        }
        guard let provider = CGDataProvider(data: Data(bytes) as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8,
                       bitsPerPixel: 32, bytesPerRow: width * 4, space: space,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true,
                       intent: .defaultIntent)
    }

    /// 同帧深度落点：mask 缩到深度图逐像素验，只取内部像素、置信 ≥1、
    /// 量程内；有效像素不够（<12 或 <15%）就没有三维位置。深度中位数
    /// + MAD 剔背景/飞点，内点反投影取分量中位数——落点是可见表面
    /// 附近，不是物体中心，不宣称尺寸。
    private static func depthPlacement(for item: YOLORecognitionItem,
                                       observation: ARDepthObservation,
                                       mode: ScanMode)
        -> (position: SIMD3<Float>, distance: Float)? {
        let depth = observation.depth
        guard depth.width > 0, depth.height > 0,
              depth.values.count == depth.width * depth.height,
              depth.confidences.count == depth.values.count else { return nil }
        let maximum = mode == .room ? YOLORecognitionConfig.roomMaximumDepth
            : YOLORecognitionConfig.objectMaximumDepth
        let u0 = max(0, Int((item.boxSensor.minX * CGFloat(depth.width)).rounded(.down)))
        let v0 = max(0, Int((item.boxSensor.minY * CGFloat(depth.height)).rounded(.down)))
        let u1 = min(depth.width - 1,
                     Int((item.boxSensor.maxX * CGFloat(depth.width)).rounded(.up)))
        let v1 = min(depth.height - 1,
                     Int((item.boxSensor.maxY * CGFloat(depth.height)).rounded(.up)))
        guard u1 >= u0, v1 >= v0 else { return nil }
        var maskPixels = 0
        var samples: [(u: Int, v: Int, depth: Float)] = []
        for v in v0...v1 {
            for u in u0...u1 {
                let sensor = CGPoint(x: (CGFloat(u) + 0.5) / CGFloat(depth.width),
                                     y: (CGFloat(v) + 0.5) / CGFloat(depth.height))
                let portrait = YOLOFrameGeometry.portraitNormalizedPoint(fromSensor: sensor)
                guard item.maskInteriorContains(portrait: portrait) else { continue }
                maskPixels += 1
                let index = v * depth.width + u
                let value = depth.values[index]
                guard depth.confidences[index] >= 1, value.isFinite,
                      value >= YOLORecognitionConfig.minimumDepth,
                      value <= maximum else { continue }
                samples.append((u, v, value))
            }
        }
        guard maskPixels > 0,
              samples.count >= YOLORecognitionConfig.minimumDepthPixels,
              Double(samples.count) / Double(maskPixels)
                >= YOLORecognitionConfig.minimumDepthRatio else { return nil }
        let median = medianOf(samples.map(\.depth))
        let mad = medianOf(samples.map { abs($0.depth - median) })
        // 容差：至少 12cm（斜面/噪声），MAD 大就放宽，但封顶 60cm，
        // 免得把身后一整面墙都算进物体
        let tolerance = min(0.6, max(0.12, 3 * 1.4826 * mad))
        let inliers = samples.filter { abs($0.depth - median) <= tolerance }
        guard inliers.count >= 8 else { return nil }
        let points = inliers.map {
            ARFieldMath.unproject(observation, u: Float($0.u) + 0.5,
                                  v: Float($0.v) + 0.5, depth: $0.depth)
        }.filter { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }
        guard points.count >= 8 else { return nil }
        let position = SIMD3<Float>(medianOf(points.map(\.x)),
                                    medianOf(points.map(\.y)),
                                    medianOf(points.map(\.z)))
        let camera = observation.cameraTransform.columns.3
        let distance = simd_length(position - SIMD3<Float>(camera.x, camera.y, camera.z))
        guard distance.isFinite, distance > 0 else { return nil }
        return (position, distance)
    }

    private static func medianOf(_ values: [Float]) -> Float {
        let sorted = values.sorted()
        guard !sorted.isEmpty else { return 0 }
        let middle = sorted.count / 2
        return sorted.count % 2 == 1 ? sorted[middle]
            : (sorted[middle - 1] + sorted[middle]) / 2
    }
}

/// 预览上的识别叠加层：半透明真 mask + 框 + 中文标签（类别/置信度/
/// 有深度时带距离）。不吃触摸；240pt 横向视口裁掉的上下部分靠外层
/// 裁切，框画到界外也只是被裁。预览尺寸与选帧时对不上就整帧不画
/// （变换是按那个尺寸算的，硬画必错位）。
struct YOLOOverlayView: View {
    let frame: YOLOOverlayFrame

    var body: some View {
        GeometryReader { geometry in
            if abs(geometry.size.width - frame.viewportSize.width) < 1,
               abs(geometry.size.height - frame.viewportSize.height) < 1 {
                ForEach(frame.items) { item in
                    itemView(item, viewport: geometry.size)
                }
            }
        }
        .allowsHitTesting(false)
    }

    @ViewBuilder
    private func itemView(_ item: YOLORecognitionItem, viewport: CGSize) -> some View {
        let rect = YOLOFrameGeometry.displayRect(
            sensorNormalized: item.boxSensor, transform: frame.displayTransform,
            viewport: viewport)
        if rect.width > 2, rect.height > 2,
           rect.intersects(CGRect(origin: .zero, size: viewport)) {
            let (r, g, b) = YOLORecognitionConfig.color(forClass: item.classIndex)
            let color = Color(red: Double(r) / 255, green: Double(g) / 255,
                              blue: Double(b) / 255)
            ZStack(alignment: .topLeading) {
                if let mask = item.maskImage {
                    Image(decorative: mask, scale: 1)
                        .resizable()
                        .frame(width: rect.width, height: rect.height)
                }
                Rectangle()
                    .stroke(color, lineWidth: 2)
                    .frame(width: rect.width, height: rect.height)
                Text(item.displayLabel)
                    .font(.caption2.bold())
                    .foregroundColor(.black)
                    .padding(.horizontal, 4)
                    .padding(.vertical, 1)
                    .background(color.opacity(0.9))
                    .cornerRadius(3)
                    .fixedSize()
            }
            .frame(width: rect.width, height: rect.height, alignment: .topLeading)
            .position(x: rect.midX, y: rect.midY)
        }
    }
}

/// ARSCNView 封装：开场景重建、实时把 mesh anchor 画成线框、收进 MeshStore
struct ScannerView: UIViewRepresentable {
    let meshStore: MeshStore
    @Binding var isScanning: Bool
    /// 实时显示：false = 线框（三角面描边），true = 点云（顶点打点，1:1 贴在实景上）
    let pointCloud: Bool
    /// v2：轨迹记录 / 路线引导（可选；不传则只扫点云）。
    /// 必须经这里传：ARSession 只有一个 delegate，帧回调只能由 Coordinator 转发。
    let trajectoryStore: TrajectoryStore?
    let routePlanner: RoutePlanner?
    /// YOLO 试识别（ContentView 持有；帧回调只做便宜选帧转发）
    let recognizer: YOLORecognizer
    /// 扫描页是否真在前台（ContentView 的 scanPageVisible）：系统教练
    /// 闸门的一环，sheet/cover 盖住或切到「我的扫描」时教练绝不激活。
    let pageVisible: Bool
    /// 没激光雷达时点“开始扫描”的回调（P1）：ContentView 接住后把 isScanning 置回 false 并提示。
    var onScanUnavailable: (() -> Void)?

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.delegate = context.coordinator
        context.coordinator.previewView = view
        // 共用全 App 唯一会话（A1）：坐标系与路线规划、照片比对一致；
        // 本 Coordinator 是该会话的唯一 delegate，帧回调由它转发。
        view.session = SharedARSession.shared.session
        SharedARSession.shared.session.delegate = context.coordinator
        view.automaticallyUpdatesLighting = true
        view.isPlaying = true
        view.rendersContinuously = true
        // 闲置不开相机：没画面时就是黑底，界面明说点「开始扫描」，不装预览
        view.backgroundColor = .black
        // 系统教练（第一批）：全 App 只此一个、只在扫描页，贴 ARSCNView
        // 四边。它自己观察共享会话状态、不占 session.delegate，帧转发链
        // 不动。goal 必须 .tracking：扫描不依赖找平面，水平面目标在
        // 楼梯/素墙时会赖着不走。初始不自动激活，闸门在 updateUIView。
        let coaching = ARCoachingOverlayView()
        coaching.sessionProvider = view
        coaching.delegate = context.coordinator
        coaching.goal = .tracking
        coaching.activatesAutomatically = false
        coaching.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(coaching)
        NSLayoutConstraint.activate([
            coaching.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            coaching.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            coaching.topAnchor.constraint(equalTo: view.topAnchor),
            coaching.bottomAnchor.constraint(equalTo: view.bottomAnchor),
        ])
        context.coordinator.coachingView = coaching
        return view
    }

    func updateUIView(_ view: ARSCNView, context: Context) {
        // 有新的清空请求：先清 session（去掉全部旧 anchor + 画面上线框），
        // 再按扫描状态决定继续跑还是停住；只清 store 不清 session，旧 mesh 下一帧就回来。
        if meshStore.resetGeneration != context.coordinator.lastResetGeneration {
            context.coordinator.applyReset(on: view)
        }
        // 线框 / 点云切换：把已有的 anchor 节点全部按新模式重建几何
        if pointCloud != context.coordinator.pointCloud {
            context.coordinator.pointCloud = pointCloud
            context.coordinator.rebuildAllNodes()
        }
        // 距离色带量程随本轮模式（房间/物件）；模式变了重建点云材质，
        // 别让旧节点还按上一轮量程着色
        if context.coordinator.colorMode != meshStore.scanMode {
            context.coordinator.colorMode = meshStore.scanMode
            if pointCloud { context.coordinator.rebuildAllNodes() }
        }
        // P8：isScanning 从 false 变 true 的那一刻，把共享会话当前帧里
        // 已有的 mesh anchor 补收一遍（规划页/比对页开着时会话在跑、新 mesh
        // 因 isScanning == false 被丢了，之后不再更新就永远进不了 MeshStore）。
        // 线框节点不用补，ARSCNView 下一次更新时会自己重建。
        // 每轮确认绑定没被别的页面/重建换掉，并保持持续渲染
        if view.session !== SharedARSession.shared.session { view.session = SharedARSession.shared.session }
        SharedARSession.shared.session.delegate = context.coordinator
        view.isPlaying = true
        view.rendersContinuously = true
        context.coordinator.previewView = view
        let wasScanning = context.coordinator.isScanning
        context.coordinator.isScanning = isScanning
        // 停止扫描统一在这里停识别清 overlay（最近带深度结果保留，
        // 用户停下后还能点「把识别加入标注」确认；清空才连它一起清）
        if wasScanning && !isScanning { recognizer.pause(clearRecent: false) }
        SharedARSession.shared.setScanning(isScanning)
        if isScanning && !wasScanning && SharedARSession.shared.isScanningNow
            && !SharedARSession.shared.hasPendingReset {
            // H4/M2：待重置时绝不补收旧 session；补收后台做，入队时捕获代数。
            // isScanningNow 同时挡保存取图/已保存扫描页占用期间的补收
            let meshAnchors = (SharedARSession.shared.session.currentFrame?.anchors ?? [])
                .compactMap { $0 as? ARMeshAnchor }
            let generation = meshStore.currentGeneration
            let epoch = SharedARSession.shared.currentEpoch
            let store = meshStore
            SharedARSession.shared.workQueue.async {
                for anchor in meshAnchors { store.upsert(anchor: anchor, generation: generation, sessionEpoch: epoch) }
            }
        }
        // 教练闸门（第一批）：扫描中 + 扫描页真可见 + 有激光雷达 +
        // 非已保存扫描占用 + 非保存取图，才许它自动激活；不满足立刻关。
        // 必须排在下面的 acquire 之前——先开教练再启动会话，它才看得到
        // 初始化全程（会话已在初始化时才拨开，系统未必补激活，真机验）。
        // 已保存/取图期间 isScanning 与 pageVisible 本来就先落下，这里
        // 再显式判一次双保险。
        context.coordinator.setCoachingGate(
            isScanning && pageVisible
                && SharedARSession.supportsSceneReconstruction
                && !SharedARSession.shared.isSavedScanSessionActive
                && !SharedARSession.shared.isWorldMapCaptureInProgress)
        // A5 修法：会话只跑一次（引用计数在 SharedARSession 里）。
        // 之前这里每次 updateUIView 都调 session.run(config)，路线引导一开、
        // 状态一变就重跑，会话反复重启、扫描卡、线框闪。
        if isScanning {
            // P1：没激光雷达的机型不进扫描，回主线程报一次（只报一次，避免反复回调）
            if !SharedARSession.supportsSceneReconstruction {
                if !context.coordinator.unsupportedReported {
                    context.coordinator.unsupportedReported = true
                    DispatchQueue.main.async { self.onScanUnavailable?() }
                }
            } else if !context.coordinator.acquired {
                SharedARSession.shared.acquire()
                context.coordinator.acquired = true
            }
        } else {
            context.coordinator.unsupportedReported = false
            if context.coordinator.acquired {
                SharedARSession.shared.release()
                context.coordinator.acquired = false
            }
        }
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(meshStore: meshStore, trajectoryStore: trajectoryStore,
                    routePlanner: routePlanner, recognizer: recognizer)
    }

    /// 视图被拆掉只停识别器（会话引用计数仍走 updateUIView 的老口径）
    static func dismantleUIView(_ view: ARSCNView, coordinator: Coordinator) {
        coordinator.setCoachingGate(false)
        coordinator.recognizer.pause(clearRecent: false)
    }

    final class Coordinator: NSObject, ARSessionDelegate, ARSCNViewDelegate, ARCoachingOverlayViewDelegate {
        let meshStore: MeshStore
        let trajectoryStore: TrajectoryStore?
        let routePlanner: RoutePlanner?
        let recognizer: YOLORecognizer
        /// 预览视图弱引用：识别选帧要真实预览尺寸算 displayTransform
        weak var previewView: ARSCNView?
        /// 系统教练控件（ARSCNView 的子视图，弱引用，见 makeUIView）
        weak var coachingView: ARCoachingOverlayView?
        /// 教练闸门当前状态：updateUIView 每轮都调 setCoachingGate，
        /// 没变就别反复拨 activatesAutomatically / setActive
        private var coachingGateOn = false
        /// nodes / anchors 会在三个线程上动：AR 会话回调线程、SceneKit 渲染线程、主线程
        /// （updateUIView 调 rebuildAllNodes / applyReset）。不用锁会偶发闪退。
        private let stateLock = NSLock()
        private var nodes: [UUID: SCNNode] = [:]
        /// 切换显示模式时重建几何要用到最新的 anchor，这里留一份
        private var anchors: [UUID: ARMeshAnchor] = [:]
        /// 当前实时显示模式（false 线框 / true 点云），与 ScannerView.pointCloud 同步
        fileprivate var pointCloud = false
        /// 点云距离色带当前量程模式（updateUIView 同步）
        fileprivate var colorMode: ScanMode?
        /// 已处理到的清空请求计数（与 MeshStore.resetGeneration 对照）
        fileprivate var lastResetGeneration = 0
        /// 是否已占用共享会话（acquire/release 配对，见 updateUIView）
        fileprivate var acquired = false
        /// 没激光雷达时“不支持”提示是否已报过一次（P1，避免 updateUIView 反复回调）
        fileprivate var unsupportedReported = false
        /// 是否正在扫描（updateUIView 每轮同步）；只在扫描时才收 mesh，
        /// 路线规划 / 照片比对页开着时会话也在跑，但那时不扫、不收数据。
        fileprivate var isScanning = false
        /// 上次定期补色的帧时间戳（扫描中约 1 秒一轮，见 MeshStore.accumulateVisibleColors）
        private var lastColorPass: TimeInterval = 0

        init(meshStore: MeshStore, trajectoryStore: TrajectoryStore?,
             routePlanner: RoutePlanner?, recognizer: YOLORecognizer) {
            self.meshStore = meshStore
            self.trajectoryStore = trajectoryStore
            self.routePlanner = routePlanner
            self.recognizer = recognizer
        }

        /// 真正清空一次扫描：去掉画面上线框 + 请求共享会话重开、移除全部旧 anchor。
        /// 不在扫描状态时也先记下来，下次 acquire 时重开，否则下次点“开始扫描”旧 anchor 会直接回来。
        func applyReset(on view: ARSCNView) {
            lastResetGeneration = meshStore.resetGeneration
            stateLock.lock()
            let removed = Array(nodes.values)
            nodes.removeAll()
            anchors.removeAll()
            stateLock.unlock()
            for node in removed { node.removeFromParentNode() }
            // 清空重扫：识别 overlay 和待确认标注一起清，旧坐标不许留
            recognizer.pause(clearRecent: true)
            SharedARSession.shared.requestReset()
        }

        // 每帧回调：v2 轨迹记录 + 路线引导都靠它；同时更新 MeshStore 最新帧
        // （v1 的最新帧 从未被赋值，颜色导出恒为灰色；这里一并修了）
        func session(_ session: ARSession, didUpdate frame: ARFrame) {
            SharedARSession.shared.diagnostics.noteFrame(frame, scanning: SharedARSession.shared.isScanningNow)
            // 已保存扫描 AR 页占用期间：帧是已保存扫描坐标系的，只记诊断，
            // 不更新当前扫描的最新帧/轨迹/路线（anchor 收取已被采集闸门挡住）
            // 保存取图在途同理：暂停后为取图短暂恢复的帧不转发，轨迹/路线/
            // 最新帧都冻在点保存那一刻（mesh/深度已被采集闸门挡住）
            guard !SharedARSession.shared.isSavedScanSessionActive,
                  !SharedARSession.shared.isWorldMapCaptureInProgress else { return }
            meshStore.setLatestFrame(frame)
            // 轨迹只记真扫描帧（扫描页开始扫描或照片比对本页实时扫描）：
            // 偏好恢复为开时，路线/AR 页开着会话也不能提前采样/定原点。
            // isScanningNow 同时挡保存取图与已保存 AR 占用。
            if SharedARSession.shared.isScanningNow {
                trajectoryStore?.record(frame: frame)
            }
            if let planner = routePlanner {
                planner.update(cameraTransform: frame.camera.transform)
            }
            // 扫描中约 1 秒给附近已有块补一次色（后台队列，不卡预览）
            if SharedARSession.shared.isScanningNow, frame.timestamp - lastColorPass >= 1.0 {
                lastColorPass = frame.timestamp
                meshStore.scheduleVisibleColorPass()
            }
            // 稠密深度点云：扫描中每帧都送门控（位移/转角/速度/模糊判断和扫描
            // 反馈都在 MeshStore 内部，便宜判断在前、重活后台；不再做 0.15 秒
            // 单纯节流——走得快时 0.15 秒能挪十几厘米、转身处会漏，站着不动
            // 又白收重复帧。跟踪受限的帧也送，反馈要能及时变。
            if SharedARSession.shared.isScanningNow {
                meshStore.ingestDepth(frame: frame, viewportSize: previewView?.bounds.size ?? .zero)
            }
            // YOLO 试识别便宜选帧（默认关；开关/可见性/节流/单飞判断
            // 全在 recognizer 内部，主线程不做推理；delegateQueue 不动）
            recognizer.consider(frame: frame, meshStore: meshStore,
                                coordinatorScanning: isScanning,
                                viewportSize: previewView?.bounds.size ?? .zero)
        }

        func session(_ session: ARSession, didFailWithError error: Error) {
            recognizer.pause(clearRecent: false)
            SharedARSession.shared.diagnostics.noteEvent("会话失败：\(error.localizedDescription)")
            // 独立警报进胶囊：失败后不再出帧，反馈文字会冻住，诊断行扫描中又藏着
            SharedARSession.shared.diagnostics.noteAlert("AR 会话失败：\(error.localizedDescription)")
        }
        func sessionWasInterrupted(_ session: ARSession) {
            recognizer.pause(clearRecent: false)
            SharedARSession.shared.diagnostics.noteEvent("会话被中断")
            SharedARSession.shared.diagnostics.noteAlert("AR 会话被中断，正在等待恢复")
        }
        func sessionInterruptionEnded(_ session: ARSession) {
            SharedARSession.shared.diagnostics.noteEvent("中断已结束")
            SharedARSession.shared.diagnostics.clearAlert()
        }

        // MARK: - 系统教练（ARCoachingOverlayView）

        /// 闸门开关（判据见 updateUIView）：开 = 许它按会话状态自动激活；
        /// 关 = 撤自动激活并立刻退场、清 coachingActive，免得 HUD 一直藏着。
        func setCoachingGate(_ on: Bool) {
            guard on != coachingGateOn else { return }
            coachingGateOn = on
            guard let coachingView else { return }
            if on {
                coachingView.activatesAutomatically = true
            } else {
                coachingView.activatesAutomatically = false
                coachingView.setActive(false, animated: false)
                SharedARSession.shared.diagnostics.noteCoachingActive(false)
            }
        }

        func coachingOverlayViewWillActivate(_ coachingOverlayView: ARCoachingOverlayView) {
            SharedARSession.shared.diagnostics.noteCoachingActive(true)
        }
        func coachingOverlayViewDidDeactivate(_ coachingOverlayView: ARCoachingOverlayView) {
            SharedARSession.shared.diagnostics.noteCoachingActive(false)
        }
        /// 红线：教练的「重新开始」绝不能用系统默认行为（重置跟踪和锚点、
        /// 绕过现有清空流程，旧点云会留在新原点里静默拼错），也不能
        /// 不确认直接清。这里只发 token，ContentView 弹确认弹窗：
        /// 确认走现有清空路（clearCurrentScan），取消什么都不动。
        func coachingOverlayViewDidRequestSessionReset(_ coachingOverlayView: ARCoachingOverlayView) {
            SharedARSession.shared.diagnostics.requestSessionReset()
        }
        func session(_ session: ARSession, cameraDidChangeTrackingState camera: ARCamera) {
            SharedARSession.shared.diagnostics.noteEvent("跟踪变为\(ARDiagnostics.describe(camera.trackingState))")
            // 已保存页的重定位是它自己的事，不记进当前扫描
            if case .limited(.relocalizing) = camera.trackingState,
               !SharedARSession.shared.isSavedScanSessionActive,
               !SharedARSession.shared.isWorldMapCaptureInProgress { meshStore.noteRelocalizing() }
        }

        // 收到 / 更新 mesh anchor：收进 store、刷新线框（只在扫描时收；
        // 规划页 / 比对页开着时会话也在跑，但那时不扫、不收数据）
        func session(_ session: ARSession, didAdd anchors: [ARAnchor]) { update(anchors) }
        func session(_ session: ARSession, didUpdate anchors: [ARAnchor]) { update(anchors) }
        func session(_ session: ARSession, didRemove anchors: [ARAnchor]) {
            stateLock.lock()
            var removed: [SCNNode] = []
            for anchor in anchors {
                if let node = nodes[anchor.identifier] { removed.append(node) }
                nodes.removeValue(forKey: anchor.identifier)
                self.anchors.removeValue(forKey: anchor.identifier)
            }
            stateLock.unlock()
            for node in removed { node.removeFromParentNode() }
            // 数据一律保留：长距离大扫描 ARKit 会移除/合并远处 anchor，跟着删会掏空
            // 先扫的楼层（2026-12-12 爬 5 层楼碎片化的一因）。meshStore.remove 只把块
            // 标记为保留旧块，同区域新块进来时按重叠去重；真正清空只走清空重扫。
            // 实时画面节点照常摘掉（上面已做），不影响已存数据。
            // 已保存会话的 anchor（恢复的/新生的）与当前扫描无关，不通知 store；
            // 保存取图恢复期间的移除也不动正要保存的数据（画面节点上面已摘）
            guard !SharedARSession.shared.isSavedScanSessionActive,
                  !SharedARSession.shared.isWorldMapCaptureInProgress else { return }
            for anchor in anchors {
                meshStore.remove(anchor: anchor)
            }
        }

        private func update(_ anchors: [ARAnchor]) {
            guard SharedARSession.shared.isScanningNow else { return }
            var meshAnchors: [ARMeshAnchor] = []
            stateLock.lock()
            for anchor in anchors {
                guard let meshAnchor = anchor as? ARMeshAnchor else { continue }
                self.anchors[anchor.identifier] = meshAnchor
                meshAnchors.append(meshAnchor)
            }
            stateLock.unlock()
            SharedARSession.shared.diagnostics.noteMeshCallbacks(meshAnchors.count)
            // 回调在主队列，重的拷贝/攒颜色派到后台串行队列，别卡预览
            let store = meshStore
            let generation = store.currentGeneration // H4：入队时捕获
            let epoch = SharedARSession.shared.currentEpoch
            SharedARSession.shared.workQueue.async {
                for meshAnchor in meshAnchors { store.upsert(anchor: meshAnchor, generation: generation, sessionEpoch: epoch) }
            }
        }

        /// 线框 / 点云切换：把已有的 anchor 节点全部按当前模式重建几何
        func rebuildAllNodes() {
            stateLock.lock()
            let pairs = nodes.map { ($0.key, $0.value) }
            let anchorsCopy = anchors
            stateLock.unlock()
            for (id, node) in pairs {
                guard let anchor = anchorsCopy[id] else { continue }
                node.geometry = pointCloud ? SCNGeometry.pointCloud(from: anchor, mode: meshStore.scanMode) : SCNGeometry.fromMeshAnchor(anchor)
            }
        }

        // 实时线框：直接用 ARKit 的 buffer 建 SCNGeometry
        func renderer(_ renderer: SCNSceneRenderer, didAdd node: SCNNode, for anchor: ARAnchor) {
            guard SharedARSession.shared.isScanningNow, let meshAnchor = anchor as? ARMeshAnchor else { return }
            node.geometry = pointCloud ? SCNGeometry.pointCloud(from: meshAnchor, mode: meshStore.scanMode) : SCNGeometry.fromMeshAnchor(meshAnchor)
            node.simdTransform = meshAnchor.transform
            stateLock.lock()
            nodes[anchor.identifier] = node
            stateLock.unlock()
        }
        func renderer(_ renderer: SCNSceneRenderer, didUpdate node: SCNNode, for anchor: ARAnchor) {
            guard SharedARSession.shared.isScanningNow, let meshAnchor = anchor as? ARMeshAnchor else { return }
            node.geometry = pointCloud ? SCNGeometry.pointCloud(from: meshAnchor, mode: meshStore.scanMode) : SCNGeometry.fromMeshAnchor(meshAnchor)
            node.simdTransform = meshAnchor.transform
            stateLock.lock()
            nodes[anchor.identifier] = node // L2：非扫描时 didAdd 漏登记的节点在这里补上
            anchors[anchor.identifier] = meshAnchor
            stateLock.unlock()
        }
    }
}

extension SCNGeometry {
    /// 用 ARMeshAnchor 的原始 buffer 建线框几何（显示用，不参与导出）
    static func fromMeshAnchor(_ meshAnchor: ARMeshAnchor) -> SCNGeometry {
        let geometry = meshAnchor.geometry
        let vertices = geometry.vertices
        let faces = geometry.faces
        let vertexSource = SCNGeometrySource(
            buffer: vertices.buffer, vertexFormat: vertices.format,
            semantic: .vertex, vertexCount: vertices.count,
            dataOffset: vertices.offset, dataStride: vertices.stride)
        // B8：拷贝一份（不用 bytesNoCopy）：不持有 ARKit 的 buffer，
        // anchor 更新后原 buffer 失效也不会悬空。
        let faceData = Data(bytes: faces.buffer.contents(), count: faces.buffer.length)
        let element = SCNGeometryElement(
            data: faceData, primitiveType: .triangles,
            primitiveCount: faces.count, bytesPerIndex: faces.bytesPerIndex)
        let geo = SCNGeometry(sources: [vertexSource], elements: [element])
        let material = SCNMaterial()
        material.fillMode = .lines
        // 深饱和蓝 #004CFF、不透明、常量光照（2026-12-13 用户：旧浅青
        // 0.8 透明在白墙上看不见）。对白对比约 6.0、对黑约 3.5，
        // 亮暗背景都认得出；SceneKit 线宽固定 1px，靠饱和度不靠加粗
        material.diffuse.contents = UIColor(red: 0, green: 76.0 / 255, blue: 1, alpha: 1)
        material.lightingModel = .constant
        geo.materials = [material]
        return geo
    }

    /// 实时点云：每个顶点打一个点（无面、带显式下标），1:1 贴在实景上
    /// A6 修法：.point 图元必须给显式下标数据，data: nil 在 SceneKit 里画不出点。
    /// P4：点大小改走 element.pointSize（gl_PointSize 是 OpenGL 写法，Metal 下不生效，
    /// 点只有 1 像素）；着色器修饰器已删。
    static func pointCloud(from meshAnchor: ARMeshAnchor, mode: ScanMode) -> SCNGeometry {
        let vertices = meshAnchor.geometry.vertices
        let vertexSource = SCNGeometrySource(
            buffer: vertices.buffer, vertexFormat: vertices.format,
            semantic: .vertex, vertexCount: vertices.count,
            dataOffset: vertices.offset, dataStride: vertices.stride)
        var indices = [UInt32](repeating: 0, count: vertices.count)
        for i in indices.indices { indices[i] = UInt32(i) }
        let indexData = indices.withUnsafeBytes { Data($0) }
        let element = SCNGeometryElement(
            data: indexData, primitiveType: .point,
            primitiveCount: vertices.count, bytesPerIndex: 4)
        // pointSize 是世界单位（米）：旧版 5 = 5 米大的点，靠半径上限钳着
        element.pointSize = 0.02
        element.minimumPointScreenSpaceRadius = 3
        element.maximumPointScreenSpaceRadius = 8
        let geo = SCNGeometry(sources: [vertexSource], elements: [element])
        let material = SCNMaterial()
        // 底色只作 shader 没生效时的兜底（同样深蓝，不回浅青）
        material.diffuse.contents = UIColor(red: 0, green: 76.0 / 255, blue: 1, alpha: 1)
        material.lightingModel = .constant
        // 按距相机距离着色（2026-12-13）：fragment 里 _surface.position
        // 是视图空间坐标，长度就是到相机的米数，每帧 GPU 算——人走动
        // 颜色实时跟，不重建几何、不动原始点颜色/导出/3D 页真彩。
        // 扫描页新点提示是准星脉冲圈，不在点上高亮，两者不打架
        material.shaderModifiers = [.fragment: ScanDistancePalette.shader(for: mode)]
        geo.materials = [material]
        return geo
    }
}

/// 距离色带：近红 → 橙 → 绿 → 蓝 → 远紫，深饱和，白墙和暗背景都
/// 看得清。扫描页实时显示的量程与稠密采集对齐：扫物件 0.2–3 米、
/// 扫房间 0.3–5 米，超量程钳到两端色；导出「PLY 距离着色」不用
/// 这个固定量程（按本份数据的实际距离分布拉伸，见 Exporters），
/// 但共用 stops 这一份停靠色。图例（ContentView）、shader 与导出
/// 都从这里取色，别各写一份漂移（shader 里是同一组色的线性版）。
enum ScanDistancePalette {
    static func range(for mode: ScanMode) -> (near: Float, far: Float) {
        mode == .object ? (0.2, 3.0) : (0.3, 5.0)
    }

    /// 五个停靠点（sRGB 字节，近 → 远等距排布）：图例、shader
    /// （线性版写在 shader 字符串里）与导出距离着色的唯一色源
    static let stops: [SIMD3<UInt8>] = [
        SIMD3<UInt8>(212, 0, 0),
        SIMD3<UInt8>(230, 92, 0),
        SIMD3<UInt8>(0, 138, 61),
        SIMD3<UInt8>(0, 87, 255),
        SIMD3<UInt8>(123, 0, 212),
    ]

    /// 图例渐变色（就是 stops，不再另抄一份数字）
    static let legendColors: [Color] = stops.map {
        Color(red: Double($0.x) / 255, green: Double($0.y) / 255, blue: Double($0.z) / 255)
    }

    /// Swift 侧取色（导出「PLY 距离着色」用）：t 钳到 0...1，
    /// 在相邻两个停靠点之间按 sRGB 字节线性插值、四舍五入。
    /// shader 是在线性空间插值的，停靠点同色、段中间略有明暗差；
    /// 导出文件里 RGB 按 sRGB 解释，字节插值是点云软件的通行口径。
    /// 非有限 t（坏坐标）给中段绿，不让 UInt8 转换 trap。
    static func color(normalized t: Float) -> SIMD3<UInt8> {
        guard t.isFinite else { return stops[2] }
        let clamped = Swift.min(Swift.max(t, 0), 1)
        let scaled = clamped * Float(stops.count - 1)
        // t=1 时 scaled=4：下标钳到最后一段，fraction 正好 1 = 远紫
        let index = Swift.min(Int(scaled), stops.count - 2)
        let fraction = Double(scaled - Float(index))
        let a = stops[index]
        let b = stops[index + 1]
        func mix(_ x: UInt8, _ y: UInt8) -> UInt8 {
            UInt8((Double(x) + (Double(y) - Double(x)) * fraction).rounded())
        }
        return SIMD3<UInt8>(mix(a.x, b.x), mix(a.y, b.y), mix(a.z, b.z))
    }

    /// GLSL 片段（SceneKit 自动翻 Metal）；颜色值是上面 sRGB 的线性版，
    /// _output.color 按线性输出，显示回来就是图例那几个深色
    static func shader(for mode: ScanMode) -> String {
        let r = range(for: mode)
        return """
        float scanDistance = length(_surface.position);
        float scanT = clamp((scanDistance - \(r.near)) / \(r.far - r.near), 0.0, 1.0);
        vec3 scanColor;
        if (scanT < 0.25) {
            scanColor = mix(vec3(0.6584, 0.0, 0.0), vec3(0.7913, 0.1070, 0.0), scanT / 0.25);
        } else if (scanT < 0.5) {
            scanColor = mix(vec3(0.7913, 0.1070, 0.0), vec3(0.0, 0.2542, 0.0467), (scanT - 0.25) / 0.25);
        } else if (scanT < 0.75) {
            scanColor = mix(vec3(0.0, 0.2542, 0.0467), vec3(0.0, 0.0953, 1.0), (scanT - 0.5) / 0.25);
        } else {
            scanColor = mix(vec3(0.0, 0.0953, 1.0), vec3(0.1981, 0.0, 0.6584), (scanT - 0.75) / 0.25);
        }
        _output.color = vec4(scanColor, 1.0);
        """
    }
}
