import ARKit
import CoreImage
import Metal
import MetalKit
import SceneKit
import simd
import SwiftUI
import UIKit

/// 一张取样照片：JPEG 数据 + 拍照时的相机位姿 + 内参 + 时间戳 + 同帧深度
/// （位姿和内参是叠加着色、导出位姿 JSON 用的；拍照时从 ARFrame 里取。
/// T9：深度是叠加着色的遮挡判据——没深度就分不清点是真在照片里、
/// 还是被墙挡住只是投影落在墙上，那时全部保留扫描色、不贴照片色）
struct PhotoSample {
    let id = UUID()
    let imageData: Data
    let imageSize: CGSize
    let transform: simd_float4x4
    let intrinsics: simd_float3x3
    let timestamp: TimeInterval
    /// 拍照同帧的 sceneDepth 拷贝；无深度/格式不对/拷贝失败为 nil
    let depth: PhotoDepthData?
}

/// T9：拍照同帧 sceneDepth 的值拷贝（深度米 + 置信度 0/1/2 + 宽高）。
/// 必须拍照当下拷成普通数组：ARFrame 的 CVPixelBuffer 是会话复用的，
/// 留着引用下一帧就被改写，导出时读到的就不是拍照那一帧了。
/// 深度图与 capturedImage 已对齐、同一视场，只是分辨率低（着色时按比例折算）。
struct PhotoDepthData {
    let values: [Float]
    let confidences: [UInt8]
    let width: Int
    let height: Int

    /// 从一帧拷深度 + 置信度。任何一环对不上都返回 nil（调用方按无深度处理、
    /// 明说给用户），绝不拿半份/错位的数据去判遮挡：
    /// 无 sceneDepth 或无置信度图、平面格式、像素格式不是 DepthFloat32 /
    /// OneComponent8、两图尺寸不一致、行字节数不够、锁 buffer 失败。
    /// 逐行拷贝：bytesPerRow 可能带行尾填充，整块 memcpy 会把填充也拷进来错位。
    static func capture(from frame: ARFrame) -> PhotoDepthData? {
        guard let sceneDepth = frame.sceneDepth,
              let confidenceMap = sceneDepth.confidenceMap else { return nil }
        let depthMap = sceneDepth.depthMap
        guard !CVPixelBufferIsPlanar(depthMap), !CVPixelBufferIsPlanar(confidenceMap),
              CVPixelBufferGetPixelFormatType(depthMap) == kCVPixelFormatType_DepthFloat32,
              CVPixelBufferGetPixelFormatType(confidenceMap) == kCVPixelFormatType_OneComponent8
        else { return nil }
        let width = CVPixelBufferGetWidth(depthMap)
        let height = CVPixelBufferGetHeight(depthMap)
        let (count, countOverflow) = width.multipliedReportingOverflow(by: height)
        let (depthRowNeeded, rowOverflow) = width.multipliedReportingOverflow(by: MemoryLayout<Float>.size)
        guard width > 0, height > 0, !countOverflow, !rowOverflow,
              CVPixelBufferGetWidth(confidenceMap) == width,
              CVPixelBufferGetHeight(confidenceMap) == height,
              CVPixelBufferGetBytesPerRow(depthMap) >= depthRowNeeded,
              CVPixelBufferGetBytesPerRow(confidenceMap) >= width
        else { return nil }
        guard CVPixelBufferLockBaseAddress(depthMap, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }
        guard CVPixelBufferLockBaseAddress(confidenceMap, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(confidenceMap, .readOnly) }
        guard let depthBase = CVPixelBufferGetBaseAddress(depthMap),
              let confidenceBase = CVPixelBufferGetBaseAddress(confidenceMap) else { return nil }
        let depthRowBytes = CVPixelBufferGetBytesPerRow(depthMap)
        let confidenceRowBytes = CVPixelBufferGetBytesPerRow(confidenceMap)
        var values = [Float](repeating: 0, count: count)
        var confidences = [UInt8](repeating: 0, count: count)
        values.withUnsafeMutableBytes { dst in
            guard let dstBase = dst.baseAddress else { return }
            for row in 0..<height {
                dstBase.advanced(by: row * depthRowNeeded)
                    .copyMemory(from: depthBase.advanced(by: row * depthRowBytes),
                                byteCount: depthRowNeeded)
            }
        }
        confidences.withUnsafeMutableBytes { dst in
            guard let dstBase = dst.baseAddress else { return }
            for row in 0..<height {
                dstBase.advanced(by: row * width)
                    .copyMemory(from: confidenceBase.advanced(by: row * confidenceRowBytes),
                                byteCount: width)
            }
        }
        guard values.count == count, confidences.count == count else { return nil }
        return PhotoDepthData(values: values, confidences: confidences, width: width, height: height)
    }
}

/// M2：实时画面在 createCGImage 之前先等比缩到视图实际需要的像素数。
/// 旧写法每 0.1 秒把传感器整图（上千像素）渲染成 CGImage 再让 UIImageView
/// 缩小显示，主线程白干大半。按 bounds × 显示倍率算目标像素，取能盖满
/// scaleAspectFill 的最小等比系数（两轴同一系数、不拉伸；只缩不放大，
/// 视图比原图还大时原图直出、显示层自己放大）。
/// 注意：这只是显示图；AR 投影/内参仍按 capturedImage 原图尺寸算，不受影响。
/// bounds 为零（还没布局）直接跳过这一帧，下一轮定时器再来，不编默认尺寸。
private func scaledLiveCameraImage(from pixelBuffer: CVPixelBuffer, for view: UIView,
                                   context: CIContext) -> UIImage? {
    let bounds = view.bounds
    guard bounds.width > 0, bounds.height > 0 else { return nil }
    // capturedImage 是传感器方向横图，竖屏显示顺时针转 90 度；
    // oriented 后的 extent 原点不保证是零，先平移归零再缩放
    let oriented = CIImage(cvPixelBuffer: pixelBuffer).oriented(.right)
    let extent = oriented.extent
    guard extent.width > 0, extent.height > 0,
          extent.width.isFinite, extent.height.isFinite else { return nil }
    let traitScale = view.traitCollection.displayScale
    let rawScale = traitScale > 0 ? traitScale : view.contentScaleFactor
    let displayScale = rawScale > 0 ? rawScale : 1
    let targetWidth = bounds.width * displayScale
    let targetHeight = bounds.height * displayScale
    let factor = Swift.min(1, Swift.max(targetWidth / extent.width, targetHeight / extent.height))
    guard factor > 0, factor.isFinite else { return nil }
    let normalized = oriented.transformed(
        by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y))
    let scaled = factor == 1 ? normalized
        : normalized.transformed(by: CGAffineTransform(scaleX: factor, y: factor))
    guard let cgImage = context.createCGImage(scaled, from: scaled.extent) else { return nil }
    return UIImage(cgImage: cgImage, scale: displayScale, orientation: .up)
}

/// 实物照片与点云匹配：分屏实时比对（左点云、右视频），拍照取样、确认、叠加、导出。
/// 2026-12-12 用户纠正产品语义：不是先回上一级扫描页扫完再回来比对——
/// 进本页就直接用共享会话真扫描（稠密深度 + 网格照常入库），左右由同一
/// ARFrame 同步驱动：同一机位、同一裁切，区别只有左边点云、右边视频，
/// 移动手机两边一起动，当场就知道拍的位置偏没偏、是不是同一处物体。
/// A1 修法保留：共用全 App 唯一会话，照片位姿与点云同一坐标系。
struct PhotoMatchView: View {
    @ObservedObject var meshStore: MeshStore
    @Environment(\.dismiss) private var dismiss
    @State private var photo: PhotoSample?
    @State private var confirmed = false
    /// 叠加预览偏好（持久化）；只有确认同一处后才真显示，重拍不改偏好
    @State private var overlayOn = AppPreferences.photoOverlay
    @State private var shareURLs: [URL] = []
    @State private var showShare = false
    /// 叠加包后台导出中：按钮禁用防重复点击（全量稠密点着色 + 写 PLY 要几秒）
    @State private var isExporting = false
    @State private var statusText = SharedARSession.supportsSceneReconstruction
        ? "正在本页实时扫描：左右同机位，左边点云、右边视频；对准后拍照"
        : "这台设备没有激光雷达，不能实时扫描比对"

    var body: some View {
        NavigationStack {
            VStack(spacing: 12) {
                // 一个分屏视图、一个定时器、同一帧驱动左右（见 PhotoMatchSplitView）：
                // 左点云 / 右视频严格等宽等高。实心/俯瞰模式已移除——它们会让
                // 左边离开当前机位，破坏“左右同步、只差点云与视频”的语义。
                PhotoMatchSplitView(meshStore: meshStore, photo: photo, overlayOn: confirmed && overlayOn)
                    .frame(height: 380)

                // 实时扫描反馈（MeshStore 给的一句话：太快/太远/新增点数等）。
                // 只 live 时显示、固定占一行（空时也留行，按钮不上下跳）；
                // 冻结后隐藏，确认画面只剩状态文字和按钮。
                if photo == nil {
                    Text(meshStore.scanFeedback.isEmpty ? " " : meshStore.scanFeedback)
                        .font(.footnote)
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }

                Text(statusText)
                    .font(.footnote)
                    .foregroundColor(.secondary)

                if photo == nil {
                    Button("拍照取样") { takePhoto() }
                        .buttonStyle(.borderedProminent)
                        .disabled(!SharedARSession.supportsSceneReconstruction)
                } else if !confirmed {
                    HStack(spacing: 12) {
                        Button("确认是同一处") {
                            confirmed = true
                            statusText = "已确认；可开叠加预览，或直接导出叠加包"
                        }
                        .buttonStyle(.borderedProminent)
                        Button("重拍") {
                            // 分屏视图看到 photo 变 nil 就恢复实时同步扫描
                            photo = nil
                            confirmed = false
                            // overlayOn 是用户偏好，重拍不关；photo 为空本就不显示
                            statusText = "已恢复实时扫描：左右同机位，对准后拍照"
                        }
                        .buttonStyle(.bordered)
                    }
                } else {
                    Toggle("叠加预览（照片半透明盖在左侧上）", isOn: $overlayOn)
                    Button(isExporting ? "正在导出…" : "导出叠加包（PLY + 照片 + 位姿）") { exportPackage() }
                        .buttonStyle(.borderedProminent)
                        .disabled(isExporting)
                    if isExporting {
                        ProgressView()
                    }
                }
                Spacer()
            }
            .padding()
            .navigationTitle("照片比对")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") { dismiss() }
                }
            }
            .sheet(isPresented: $showShare) { ShareSheetMulti(items: shareURLs) }
            .onChange(of: overlayOn) { _, value in AppPreferences.photoOverlay = value }
        }
    }

    /// 拍照取样：存当前帧的 JPEG + 相机位姿 + 内参 + 同帧深度（T9）。
    /// 帧直接读共享会话的 currentFrame（与扫描同一坐标系），不用再攒回调。
    /// 深度必须和 JPEG 是同一帧：拿下一帧的深度判这一帧的遮挡，手一抖就错位。
    /// 深度图只有几万像素，当下在主线程拷完不卡；拷不到就是 nil，导出时明说。
    private func takePhoto() {
        guard SharedARSession.supportsSceneReconstruction else {
            statusText = "这台设备没有激光雷达，不能实时扫描比对"
            return
        }
        // 先停本页采集再取帧：确认期间左右冻结在拍照这一帧，
        // 左侧点云不再被后台扫描改动；拍照失败则恢复实时扫描。
        SharedARSession.shared.setPhotoMatchScanning(false)
        guard let frame = SharedARSession.shared.session.currentFrame else {
            SharedARSession.shared.setPhotoMatchScanning(true)
            statusText = "还没拿到相机画面，稍等一下再拍"
            return
        }
        // 深度先拷（buffer 是会话复用的，越早拷越不怕被后续帧改写），再渲染 JPEG
        let depth = PhotoDepthData.capture(from: frame)
        let pixelBuffer = frame.capturedImage
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        let context = CIContext()
        guard let cgImage = context.createCGImage(ciImage, from: ciImage.extent),
              let jpeg = UIImage(cgImage: cgImage).jpegData(compressionQuality: 0.9) else {
            SharedARSession.shared.setPhotoMatchScanning(true)
            statusText = "拍照失败，再试一次"
            return
        }
        photo = PhotoSample(
            imageData: jpeg,
            imageSize: CGSize(width: CVPixelBufferGetWidth(pixelBuffer),
                              height: CVPixelBufferGetHeight(pixelBuffer)),
            // 校正位姿：与点云同坐标系，跳变后照片着色不串位
            transform: meshStore.correctedCameraTransform(raw: frame.camera.transform),
            intrinsics: frame.camera.intrinsics,
            timestamp: frame.timestamp,
            depth: depth
        )
        statusText = depth == nil
            ? "已拍照，但这一帧没有可用深度；导出时会全部保留扫描色"
            : "已拍照并冻结左右画面；对照两边确认是同一处"
    }

    /// 导出叠加包：照片颜色按位姿 + 同帧深度写入点云（PLY 带 RGB）+ 原照片 JPG + 位姿 JSON。
    /// T9：稠密和网格都走 ColorSampler 的深度判遮挡着色——照片真看见的点换照片色，
    /// 被挡/画面外/低置信的保留扫描色；无深度全部保留扫描色并明说，不静默串色。
    /// M2：全量稠密点快照、逐点着色、写 PLY 全在后台（旧版在主线程，点一下冻几秒）；
    /// 入队前捕获 photo / store 值，后台不碰 SwiftUI 状态，完成后回主线程分享。
    private func exportPackage() {
        guard let photo, !isExporting else { return }
        isExporting = true
        statusText = "正在导出叠加包…"
        let store = meshStore
        enum Outcome {
            case success(urls: [URL], photoHits: Int, total: Int)
            case empty
            case failure(Error)
        }
        DispatchQueue.global(qos: .userInitiated).async {
            let outcome: Outcome
            do {
                // 有稠密点云就导稠密，fallback 是扫描同帧取的颜色；
                // 没有才退回网格顶点，fallback 走扫描中攒的颜色缓存
                let dense = store.denseSnapshot()
                let vertices: [SIMD3<Float>]
                let fallback: [SIMD3<UInt8>]
                if !dense.vertices.isEmpty {
                    vertices = dense.vertices
                    fallback = dense.colors
                } else {
                    let snapshot = store.snapshotForMatching(withColor: false)
                    vertices = snapshot.vertices
                    fallback = vertices.isEmpty ? [] : store.colors(for: snapshot.vertices)
                }
                if vertices.isEmpty {
                    outcome = .empty
                } else {
                    let sampled = ColorSampler.sampleColors(for: vertices, fallback: fallback, photo: photo)
                    let urls = try Exporters.exportMatchPackage(vertices: vertices, colors: sampled.colors, photo: photo)
                    outcome = .success(urls: urls, photoHits: sampled.photoHits, total: vertices.count)
                }
            } catch {
                outcome = .failure(error)
            }
            DispatchQueue.main.async {
                isExporting = false
                switch outcome {
                case .success(let urls, let photoHits, let total):
                    shareURLs = urls
                    showShare = true
                    statusText = photo.depth == nil
                        ? "这张照片没有可用深度，已全部保留扫描色：照片着色 \(photoHits) 点 / 共 \(total) 点（其余保留扫描色）"
                        : "照片着色 \(photoHits) 点 / 共 \(total) 点（其余保留扫描色）；叠加包共 \(urls.count) 个文件"
                case .empty:
                    statusText = "还没扫到点云，请重拍并稍等左侧出点后再导出"
                case .failure(let error):
                    statusText = "导出失败：\(error.localizedDescription)"
                }
            }
        }
    }
}

/// 分屏容器：左点云（优先 MTKView，Metal 不可用时回退 SCNView；浅色底、
/// 无视频背景）/ 右相机 UIImageView，严格等宽等高。绝不新增第二个
/// ARSCNView（2026-12-11 真机共用会话 EXC_BREAKPOINT 崩溃）；MTKView 和
/// 回退的 SCNView 都不是 ARSCNView，全 App 始终只有扫描页那一个
/// ARSCNView，本页定时读共享会话 currentFrame，一帧同时驱动左右两边。
/// 左边两个视图同框叠放、同时只显示一个（Coordinator 启动时定，之后不换）。
final class PhotoMatchSplitContainer: UIView {
    /// Metal 实时点云（正常路径；device 由 Coordinator 的渲染器建好才装上）
    let metalView = MTKView(frame: .zero, device: nil)
    /// 回退路径：旧 SceneKit 点云（Metal 设备/shader/管线任一失败时才用）
    let pointView = SCNView(frame: .zero)
    let cameraView = UIImageView(frame: .zero)
    /// 叠加预览：照片半透明盖在左侧点云上（确认后才可能显示）
    let overlayView = UIImageView(frame: .zero)
    let emptyLabel = UILabel(frame: .zero)
    /// 左栏标题（回退 SceneKit 时 Coordinator 改成兼容模式，真机一眼能看出来）
    let leftLabel = UILabel(frame: .zero)
    private let rightLabel = UILabel(frame: .zero)

    override init(frame: CGRect) {
        super.init(frame: frame)
        pointView.backgroundColor = UIColor(white: 0.85, alpha: 1.0)
        // 左边永远锁在相机机位：不许手指转开、没有俯瞰
        pointView.allowsCameraControl = false
        pointView.isUserInteractionEnabled = false
        pointView.isPlaying = true
        pointView.layer.cornerRadius = 12
        pointView.clipsToBounds = true
        // Metal 栏同样锁机位、不吃手势；渲染器没建好之前先藏着（见 Coordinator.start）
        metalView.backgroundColor = UIColor(white: 0.85, alpha: 1.0)
        metalView.isUserInteractionEnabled = false
        metalView.isHidden = true
        metalView.layer.cornerRadius = 12
        metalView.clipsToBounds = true
        cameraView.contentMode = .scaleAspectFill
        cameraView.clipsToBounds = true
        cameraView.backgroundColor = .black
        cameraView.isUserInteractionEnabled = false
        cameraView.layer.cornerRadius = 12
        overlayView.contentMode = .scaleAspectFill
        overlayView.clipsToBounds = true
        overlayView.alpha = 0.5
        overlayView.isHidden = true
        overlayView.isUserInteractionEnabled = false
        overlayView.layer.cornerRadius = 12
        emptyLabel.text = "正在启动扫描…\n左侧点云马上长出来"
        emptyLabel.numberOfLines = 0
        emptyLabel.textAlignment = .center
        emptyLabel.font = .preferredFont(forTextStyle: .subheadline)
        emptyLabel.textColor = .black
        emptyLabel.isUserInteractionEnabled = false
        for (label, text) in [(leftLabel, "  点云  "), (rightLabel, "  视频  ")] {
            label.text = text
            label.font = .preferredFont(forTextStyle: .caption1)
            label.textColor = .white
            label.backgroundColor = UIColor.black.withAlphaComponent(0.6)
            label.layer.cornerRadius = 6
            label.clipsToBounds = true
            label.isUserInteractionEnabled = false
        }
        for view in [pointView, metalView, cameraView, overlayView, emptyLabel, leftLabel, rightLabel] {
            addSubview(view)
        }
        setContentHuggingPriority(UILayoutPriority(1), for: .horizontal)
        setContentHuggingPriority(UILayoutPriority(1), for: .vertical)
        setContentCompressionResistancePriority(UILayoutPriority(1), for: .horizontal)
        setContentCompressionResistancePriority(UILayoutPriority(1), for: .vertical)
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) 未实现") }

    override func layoutSubviews() {
        super.layoutSubviews()
        let columnWidth = Swift.max(0, (bounds.width - 8) / 2)
        let left = CGRect(x: 0, y: 0, width: columnWidth, height: bounds.height)
        let right = CGRect(x: columnWidth + 8, y: 0, width: columnWidth, height: bounds.height)
        pointView.frame = left
        metalView.frame = left
        overlayView.frame = left
        emptyLabel.frame = left.insetBy(dx: 8, dy: 8)
        cameraView.frame = right
        for (label, column) in [(leftLabel, left), (rightLabel, right)] {
            label.sizeToFit()
            label.frame = CGRect(x: column.minX + 8, y: 8,
                                 width: label.bounds.width + 6, height: label.bounds.height + 8)
        }
    }
}

/// 后台备好、等着上 Metal 的一份点数据。布局固定 32 字节/点：
/// float4(世界坐标 xyz, 相对出生时刻) + float4(RGBA 0-1)，与 shader 的
/// PointIn 一一对应（两边都是两个 float4，无填充歧义）。
/// 出生时刻存相对值不存 ARFrame 时间戳原值：时间戳是开机至今秒数，
/// 开机几天后 Float32 精度只剩约 0.06 秒、十几天后约 1 秒，
/// “1 秒内高亮”会算不准；减掉 timeBase（备数据那一帧的时间戳）后
/// 数量级只剩扫描时长，uniform 的 now 同样减 timeBase，差值不变。
private struct PhotoMatchMetalUpload {
    let data: Data
    let count: Int
    let timeBase: TimeInterval
    /// 世界直径（米）：稠密 1.2cm、网格顶点 2.5cm（同旧 SceneKit 口径）
    let worldDiameter: Float
}

/// 一帧的 Metal 相机（Coordinator 按 ARFrame 算好、渲染器只管用）。
private struct PhotoMatchMetalCamera {
    let viewProjection: simd_float4x4
    /// fyP / 可见矩形高：乘 drawable 像素高 = drawable 里的焦距像素，
    /// 点的屏幕大小按它算（drawable 变大变小都自动对）
    let focalFraction: Float
    let timestamp: TimeInterval
    /// live 才高亮新点；冻结关掉，全部真实颜色（确认时不被青色干扰）
    let highlightNew: Bool
}

/// 左栏 Metal 实时点云渲染器（2026-12-12）：替代约 0.8 秒整包重建
/// SceneKit 几何的旧路径。双缓冲（各 20 万点 × 32 字节预分配、shared）：
/// 后台只备 Data，主线程把新数据拷进非在用那个缓冲再交换下标；
/// 非在用缓冲若还被 GPU 读着（inFlight > 0，更新间隔约 0.2 秒下极罕见），
/// 新数据先挂 pending，命令缓冲完成回调里重试，绝不边读边写。
/// MTKView 手动驱动：isPaused + enableSetNeedsDisplay，Coordinator 每轮
/// 同帧刷新后 setNeedsDisplay 一次，不开 MTKView 自己的定时器、
/// 不和同帧定时器错拍、也不忙等。全部 Metal 资源主线程创建/交换。
/// 建不出来（无 device、shader 编译失败、管线/深度状态/缓冲失败）返回 nil，
/// Coordinator 回退旧 SceneKit 路径，不黑屏。
private final class PhotoMatchMetalPointRenderer: NSObject, MTKViewDelegate {
    static let capacity = 200_000
    static let bytesPerPoint = 32

    /// drawable 尺寸变了通知 Coordinator 按新栏宽高重算相机
    /// （冻结时没有定时器，不通知的话投影还按旧栏宽高裁切）
    var onDrawableSizeChange: (() -> Void)?

    private let commandQueue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private let depthState: MTLDepthStencilState
    private let buffers: [MTLBuffer]
    private weak var view: MTKView?
    private var camera: PhotoMatchMetalCamera?
    private var activeIndex = 0
    private var activeCount = 0
    private var activeTimeBase: TimeInterval = 0
    private var activeDiameter: Float = 0.012
    private var pending: PhotoMatchMetalUpload?
    /// 每个缓冲正被几份已提交的命令缓冲读着（完成回调在别的线程减，单独加锁）
    private var inFlight = [0, 0]
    private let inFlightLock = NSLock()

    /// 与 shader Uniforms 同布局：float4x4(64) + float4(16) = 80 字节
    private struct Uniforms {
        var viewProjection: simd_float4x4
        /// x=now（相对 timeBase）y=drawable 焦距像素 z=世界直径米 w=高亮开关 0/1
        var params: SIMD4<Float>
    }

    private init(view: MTKView, commandQueue: MTLCommandQueue, pipeline: MTLRenderPipelineState,
                 depthState: MTLDepthStencilState, buffers: [MTLBuffer]) {
        self.view = view
        self.commandQueue = commandQueue
        self.pipeline = pipeline
        self.depthState = depthState
        self.buffers = buffers
        super.init()
    }

    /// shader 内嵌字符串、运行时编译（不能新增 .metal 文件）。
    /// 点大小：clip.w 就是 -Zcam（相机前方深度），世界直径 × 焦距像素 / 深度，
    /// 钳到 2-12 drawable 像素；新点约 1 秒内青白发亮、再略放大（钳完乘，
    /// 高亮时最多约 16 像素）。出生时刻在未来一丁点（快照比显示帧新一两帧）
    /// 时 age 为小负数，clamp 后照样全亮。网格点出生时刻记 -1000，永不高亮。
    /// 片元按 point_coord 丢圆外，点是圆的不是方的。
    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct PointIn {
        float4 positionBirth;
        float4 color;
    };

    struct Uniforms {
        float4x4 viewProjection;
        float4 params;
    };

    struct VertexOut {
        float4 position [[position]];
        float pointSize [[point_size]];
        float4 color;
    };

    vertex VertexOut photoMatchPointVertex(uint vid [[vertex_id]],
                                           const device PointIn *points [[buffer(0)]],
                                           constant Uniforms &u [[buffer(1)]]) {
        PointIn p = points[vid];
        float4 clip = u.viewProjection * float4(p.positionBirth.xyz, 1.0f);
        float age = u.params.x - p.positionBirth.w;
        float t = clamp(1.0f - age, 0.0f, 1.0f) * u.params.w;
        float glow = t * t * (3.0f - 2.0f * t);
        float depth = max(clip.w, 0.01f);
        float size = clamp(u.params.z * u.params.y / depth, 2.0f, 12.0f);
        VertexOut out;
        out.position = clip;
        out.pointSize = size * (1.0f + 0.35f * glow);
        out.color = float4(mix(p.color.rgb, float3(0.45f, 0.95f, 1.0f), 0.8f * glow), 1.0f);
        return out;
    }

    fragment float4 photoMatchPointFragment(VertexOut in [[stage_in]],
                                            float2 pc [[point_coord]]) {
        float2 d = pc - float2(0.5f);
        if (dot(d, d) > 0.25f) { discard_fragment(); }
        return in.color;
    }
    """

    static func make(view: MTKView) -> PhotoMatchMetalPointRenderer? {
        guard let device = MTLCreateSystemDefaultDevice(),
              let commandQueue = device.makeCommandQueue() else { return nil }
        view.device = device
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        // 浅灰底同 SceneKit 版（深色点看得见）；清深度 1 = Metal NDC 远平面
        view.clearColor = MTLClearColor(red: 0.85, green: 0.85, blue: 0.85, alpha: 1.0)
        view.clearDepth = 1.0
        view.autoResizeDrawable = true
        view.isPaused = true
        view.enableSetNeedsDisplay = true
        guard let library = try? device.makeLibrary(source: shaderSource, options: nil),
              let vertexFunction = library.makeFunction(name: "photoMatchPointVertex"),
              let fragmentFunction = library.makeFunction(name: "photoMatchPointFragment")
        else { return nil }
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = vertexFunction
        descriptor.fragmentFunction = fragmentFunction
        descriptor.colorAttachments[0].pixelFormat = view.colorPixelFormat
        descriptor.depthAttachmentPixelFormat = view.depthStencilPixelFormat
        guard let pipeline = try? device.makeRenderPipelineState(descriptor: descriptor)
        else { return nil }
        let depthDescriptor = MTLDepthStencilDescriptor()
        depthDescriptor.depthCompareFunction = .less
        depthDescriptor.isDepthWriteEnabled = true
        guard let depthState = device.makeDepthStencilState(descriptor: depthDescriptor)
        else { return nil }
        let buffers = (0..<2).compactMap { _ in
            device.makeBuffer(length: capacity * bytesPerPoint, options: .storageModeShared)
        }
        guard buffers.count == 2 else { return nil }
        let renderer = PhotoMatchMetalPointRenderer(view: view, commandQueue: commandQueue,
                                                     pipeline: pipeline, depthState: depthState,
                                                     buffers: buffers)
        view.delegate = renderer
        return renderer
    }

    func setCamera(_ camera: PhotoMatchMetalCamera) {
        self.camera = camera
        view?.setNeedsDisplay()
    }

    /// 装一份新点数据（主线程）：非在用缓冲空着就立刻拷+交换，
    /// 还被 GPU 读着就挂 pending（新的顶掉旧的 pending）。
    func install(_ upload: PhotoMatchMetalUpload) {
        pending = upload
        applyPendingIfPossible()
        view?.setNeedsDisplay()
    }

    /// 快照为空：清掉画面上的点（别留上一份装有数据）
    func clearPoints() {
        pending = nil
        activeCount = 0
        view?.setNeedsDisplay()
    }

    /// 状态切换（拍照/重拍/退出）时丢掉还没装上的旧数据，
    /// 免得 live 的一份在冻结后才被完成回调装上
    func discardPending() { pending = nil }

    @discardableResult
    private func applyPendingIfPossible() -> Bool {
        guard let upload = pending else { return false }
        let target = 1 - activeIndex
        inFlightLock.lock()
        let busy = inFlight[target] > 0
        inFlightLock.unlock()
        guard !busy else { return false }
        let count = Swift.min(upload.count, Self.capacity)
        guard count > 0, upload.data.count >= count * Self.bytesPerPoint else {
            pending = nil
            return false
        }
        upload.data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            buffers[target].contents().copyMemory(from: base,
                                                   byteCount: count * Self.bytesPerPoint)
        }
        activeIndex = target
        activeCount = count
        activeTimeBase = upload.timeBase
        activeDiameter = upload.worldDiameter
        pending = nil
        return true
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        // 栏宽高/倍率变了：先让 Coordinator 按新尺寸重算裁切，再重画
        onDrawableSizeChange?()
        view.setNeedsDisplay()
    }

    func draw(in view: MTKView) {
        applyPendingIfPossible()
        guard let descriptor = view.currentRenderPassDescriptor,
              let drawable = view.currentDrawable,
              let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor)
        else { return }
        // 没相机/没点也照常走完清屏（浅灰），不留黑栏
        if let camera, activeCount > 0, view.drawableSize.height > 0 {
            var uniforms = Uniforms(
                viewProjection: camera.viewProjection,
                params: SIMD4<Float>(Float(camera.timestamp - activeTimeBase),
                                     camera.focalFraction * Float(view.drawableSize.height),
                                     activeDiameter,
                                     camera.highlightNew ? 1 : 0))
            encoder.setRenderPipelineState(pipeline)
            encoder.setDepthStencilState(depthState)
            encoder.setVertexBuffer(buffers[activeIndex], offset: 0, index: 0)
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 1)
            encoder.drawPrimitives(type: .point, vertexStart: 0, vertexCount: activeCount)
            let drawnIndex = activeIndex
            inFlightLock.lock()
            inFlight[drawnIndex] += 1
            inFlightLock.unlock()
            commandBuffer.addCompletedHandler { [weak self] _ in
                guard let self else { return }
                self.inFlightLock.lock()
                self.inFlight[drawnIndex] -= 1
                self.inFlightLock.unlock()
                // 有 pending 在等这个缓冲的话，回主线程装上并重画
                // （冻结时没有定时器兜底，必须靠这一下）
                DispatchQueue.main.async {
                    if self.applyPendingIfPossible() { self.view?.setNeedsDisplay() }
                }
            }
        }
        encoder.endEncoding()
        commandBuffer.present(drawable)
        commandBuffer.commit()
    }
}

/// 照片比对分屏（2026-12-12 用户纠正后）：进页就真扫描、左右同帧同步。
///
/// 状态机：
/// - 进页（live）：acquire 共享会话 + setPhotoMatchScanning(true)。共享
///   delegate（扫描页 Coordinator）照常把稠密深度（关键帧门控收取）和
///   mesh anchor 收进 MeshStore，已有数据不清；待重置时 acquire 先重开
///   会话、绝不补收旧 anchor（H4），无待重置才补收当前帧已有 mesh。
///   扫描控制权按页面分开记，sheet 底下 ScannerView 的 setScanning(false)
///   掐不掉本页。无激光雷达：不 acquire、不扫描，页面明说。
/// - live 刷新：只有一个约 30fps 定时器，每轮只读一次 currentFrame，
///   同一帧画右侧视频 + 按同帧位姿/内参/竖屏轴变换/scaledToFill 可见
///   矩形摆左侧点云相机——左右逐轮同帧，不存在两个定时器错拍。
///   左侧优先 Metal（双缓冲点云、新点高亮），点数据按 MeshStore 的
///   denseRevision 变化单独节流更新（见 requestGeometry），位姿不等数据；
///   Metal 建不出来才回退旧 SceneKit 点云，状态机其余部分完全共用。
/// - 拍照（frozen）：takePhoto 先停本页采集再取帧；本视图看到 photo
///   就停定时器、右侧换拍照图、左侧相机锁拍照位姿/内参，并取一次
///   冻结快照。确认/叠加/导出期间左侧不再变化。
/// - 重拍：photo 变 nil，恢复采集 + 定时器，左右重新实时同步。
/// - 退出：停本页采集、停定时器、release 会话引用（配对一次）。
struct PhotoMatchSplitView: UIViewRepresentable {
    let meshStore: MeshStore
    let photo: PhotoSample?
    let overlayOn: Bool

    func makeUIView(context: Context) -> PhotoMatchSplitContainer {
        let container = PhotoMatchSplitContainer(frame: .zero)
        let scene = SCNScene()
        scene.background.contents = UIColor(white: 0.85, alpha: 1.0)
        let coordinator = context.coordinator
        coordinator.cameraNode.camera = SCNCamera()
        // B1：近裁剪面 0.01，离目标不到 1 米画面不被整片裁掉
        coordinator.cameraNode.camera?.zNear = 0.01
        coordinator.cameraNode.camera?.zFar = 100
        scene.rootNode.addChildNode(coordinator.cameraNode)
        container.pointView.scene = scene
        container.pointView.pointOfView = coordinator.cameraNode
        coordinator.start(container: container)
        return container
    }

    func updateUIView(_ view: PhotoMatchSplitContainer, context: Context) {
        context.coordinator.update(photo: photo, overlayOn: overlayOn)
    }

    func sizeThatFits(_ proposal: ProposedViewSize, uiView: PhotoMatchSplitContainer,
                      context: Context) -> CGSize? {
        proposal.replacingUnspecifiedDimensions()
    }

    static func dismantleUIView(_ view: PhotoMatchSplitContainer, coordinator: Coordinator) {
        coordinator.stop()
    }

    func makeCoordinator() -> Coordinator { Coordinator(meshStore: meshStore) }

    final class Coordinator {
        private let meshStore: MeshStore
        let cameraNode = SCNNode()
        private weak var container: PhotoMatchSplitContainer?
        private var pointsNode: SCNNode?
        private var timer: Timer?
        private let ciContext = CIContext()
        private var isActive = true
        private var acquired = false
        /// 当前冻结的照片；nil = live
        private var frozenPhotoID: UUID?
        /// Metal 渲染器；nil = 建不出来、走 SceneKit 回退（启动时定，之后不换）
        private var metalRenderer: PhotoMatchMetalPointRenderer?
        /// 数据请求代数：状态切换/新请求都 +1，旧后台结果回来直接丢
        private var requestID = 0
        private var geometryBusy = false
        private var lastGeometryCheckAt: TimeInterval = 0
        private var lastGeometryRequestAt: TimeInterval = 0
        /// 画面上这份稠密数据的 revision（快照实际返回的那个）；nil = 还没装过
        private var displayedRevision: Int?
        private var lastMeshCount = -1
        /// 上一轮画过的帧时间戳 + 栏尺寸：同一帧又来（会话出帧慢于定时器）
        /// 就别重复渲染视频图；尺寸变了不算重复（裁切要重算）
        private var lastRefreshedTimestamp: TimeInterval?
        private var lastRefreshedSize: CGSize = .zero
        /// 最近一帧/拍照的相机输入：drawable 变尺寸时按它重算，
        /// 备点数据时拿它的时间戳作出生时刻的 timeBase
        private var lastCameraInput: (transform: simd_float4x4, intrinsics: simd_float3x3,
                                      imageSize: CGSize, timestamp: TimeInterval,
                                      highlightNew: Bool)?

        init(meshStore: MeshStore) { self.meshStore = meshStore }

        func start(container: PhotoMatchSplitContainer) {
            self.container = container
            guard SharedARSession.supportsSceneReconstruction else {
                container.emptyLabel.text = "这台设备没有激光雷达\n不能实时扫描比对"
                container.emptyLabel.isHidden = false
                return
            }
            // 左侧优先 Metal：建得出来就藏 SceneKit 栏（停它的渲染，别白耗）；
            // 建不出来（无 device/shader/管线失败）整页回退旧 SceneKit 点云，
            // 标题标明兼容模式，不黑屏、不装死。shader 同步编译就这一次。
            metalRenderer = PhotoMatchMetalPointRenderer.make(view: container.metalView)
            if let metalRenderer {
                metalRenderer.onDrawableSizeChange = { [weak self] in self?.reapplyCamera() }
                container.metalView.isHidden = false
                container.pointView.isHidden = true
                container.pointView.isPlaying = false
            } else {
                container.leftLabel.text = "  点云（兼容模式）  "
                container.setNeedsLayout()
            }
            // H4：待重置时绝不补收旧会话 anchor（acquire 会先重开会话）；
            // 无待重置才把当前帧已有 mesh 补收一遍（入队时捕获代数）。
            let meshAnchors = SharedARSession.shared.hasPendingReset ? []
                : (SharedARSession.shared.session.currentFrame?.anchors ?? [])
                    .compactMap { $0 as? ARMeshAnchor }
            let generation = meshStore.currentGeneration
            let epoch = SharedARSession.shared.currentEpoch
            SharedARSession.shared.acquire()
            acquired = true
            SharedARSession.shared.setPhotoMatchScanning(true)
            if !meshAnchors.isEmpty {
                let store = meshStore
                SharedARSession.shared.workQueue.async { [weak self] in
                    for anchor in meshAnchors {
                        store.upsert(anchor: anchor, generation: generation, sessionEpoch: epoch)
                    }
                    DispatchQueue.main.async {
                        guard let self, self.isActive, self.frozenPhotoID == nil else { return }
                        // 让下一轮定时器立刻查数据，不等节流间隔
                        self.lastMeshCount = -1
                        self.lastGeometryCheckAt = 0
                    }
                }
            }
            startTimer()
            requestGeometry(force: true)
        }

        func stop() {
            isActive = false
            requestID += 1
            metalRenderer?.discardPending()
            timer?.invalidate()
            timer = nil
            SharedARSession.shared.setPhotoMatchScanning(false)
            if acquired {
                SharedARSession.shared.release()
                acquired = false
            }
        }

        func update(photo: PhotoSample?, overlayOn: Bool) {
            guard let container else { return }
            if photo?.id != frozenPhotoID {
                frozenPhotoID = photo?.id
                requestID += 1          // 在途的旧数据结果一律作废
                geometryBusy = false
                metalRenderer?.discardPending()
                lastRefreshedTimestamp = nil
                if let photo {
                    freeze(photo)
                } else if acquired {
                    // 重拍：恢复本页采集 + 同帧定时器，几何立刻刷一次
                    container.overlayView.isHidden = true
                    SharedARSession.shared.setPhotoMatchScanning(true)
                    startTimer()
                    requestGeometry(force: true)
                    refresh()
                }
            }
            container.overlayView.isHidden = !(overlayOn && photo != nil)
        }

        private func startTimer() {
            timer?.invalidate()
            // 约 30fps，左右整体同帧（宁可整体这个帧率，不拆两个定时器错拍）。
            // 右侧视频图已先缩到栏实际像素再渲染（scaledLiveCameraImage），
            // 左侧 Metal 每轮只换 uniform + 一次点绘制；主线程吃不消时
            // 定时器自然掉帧，左右还是一起掉、不会错位。
            let timer = Timer.scheduledTimer(withTimeInterval: 1.0 / 30.0, repeats: true) { [weak self] _ in
                self?.refresh()
            }
            timer.tolerance = 0.005
            self.timer = timer
        }

        /// live 一轮：只读一次 currentFrame，同一帧驱动右侧视频和左侧相机。
        private func refresh() {
            guard isActive, frozenPhotoID == nil, let container,
                  container.pointView.bounds.width > 0,
                  container.pointView.bounds.height > 0,
                  let frame = SharedARSession.shared.session.currentFrame else { return }
            // 还是上一轮那一帧、栏尺寸也没变：画面不会有任何变化
            // （高亮也按帧时间戳算），只查点数据要不要更新，别重渲染视频图
            if frame.timestamp == lastRefreshedTimestamp,
               container.pointView.bounds.size == lastRefreshedSize {
                requestGeometry(force: false)
                return
            }
            lastRefreshedTimestamp = frame.timestamp
            lastRefreshedSize = container.pointView.bounds.size
            if let image = scaledLiveCameraImage(from: frame.capturedImage,
                                                 for: container.cameraView, context: ciContext) {
                container.cameraView.image = image
            }
            applyCamera(transform: meshStore.correctedCameraTransform(raw: frame.camera.transform),
                        intrinsics: frame.camera.intrinsics,
                        imageSize: CGSize(width: CVPixelBufferGetWidth(frame.capturedImage),
                                          height: CVPixelBufferGetHeight(frame.capturedImage)),
                        viewport: container.pointView.bounds.size,
                        timestamp: frame.timestamp, highlightNew: true)
            if meshStore.densePointCount == 0 && meshStore.pointCount == 0 {
                container.emptyLabel.text = "正在扫描…\n左侧点云马上长出来"
                container.emptyLabel.isHidden = false
            } else {
                container.emptyLabel.isHidden = true
            }
            requestGeometry(force: false)
        }

        /// 拍照冻结：停定时器和本页采集（takePhoto 已先停采集，这里再兜底），
        /// 右侧拍照图、左侧锁拍照位姿/内参，取一次冻结快照后不再更新。
        private func freeze(_ photo: PhotoSample) {
            timer?.invalidate()
            timer = nil
            SharedARSession.shared.setPhotoMatchScanning(false)
            guard let container else { return }
            let image = Self.displayImage(photo)
            container.cameraView.image = image
            container.overlayView.image = image
            // 冻结关高亮：全部真实颜色，确认同一处时不被青色新点干扰
            applyCamera(transform: photo.transform, intrinsics: photo.intrinsics,
                        imageSize: photo.imageSize,
                        viewport: container.pointView.bounds.size,
                        timestamp: photo.timestamp, highlightNew: false)
            requestGeometry(force: true)
        }

        /// JPEG 存的是传感器横图（取色按内参用），显示时顺时针转正
        private static func displayImage(_ photo: PhotoSample) -> UIImage? {
            guard let raw = UIImage(data: photo.imageData), let cg = raw.cgImage else { return nil }
            return UIImage(cgImage: cg, scale: 1, orientation: .right)
        }

        /// drawable 变尺寸后按最近一帧/拍照的输入、当前栏尺寸重算相机
        private func reapplyCamera() {
            guard let input = lastCameraInput, let container,
                  container.pointView.bounds.width > 0,
                  container.pointView.bounds.height > 0 else { return }
            applyCamera(transform: input.transform, intrinsics: input.intrinsics,
                        imageSize: input.imageSize, viewport: container.pointView.bounds.size,
                        timestamp: input.timestamp, highlightNew: input.highlightNew)
        }

        /// 左侧相机 = ARKit 相机本身：竖屏轴变换 + 按内参和 scaledToFill
        /// 可见矩形造投影（与第 3 轮拍照严格同裁切、AR 原位对照同一套数学）。
        /// 传感器横图顺时针转 90 度显示：右 = 传感器上（旧 Y）、
        /// 上 = 传感器左（旧 -X）、朝向不变。竖屏内参 fx_p=fy, cx_p=H-cy,
        /// fy_p=fx, cy_p=cx；栏比图窄裁左右、比图宽裁上下，居中。
        ///
        /// Metal 与 SceneKit 共用上面全部，只差投影的深度行和谁乘视图矩阵。
        /// x/y 推导（相机空间 +X 右、+Y 上、-Z 前，w = -Zcam）：
        ///   竖屏像素 u = fxP·X/(-Z) + cxP，v = cyP - fyP·Y/(-Z)
        ///   NDCx = 2(u-x0)/visW - 1，NDCy = 1 - 2(v-y0)/visH
        /// 乘 w 得 clip.x = (2fxP/visW)·X - (2(cxP-x0)/visW - 1)·Z，
        /// clip.y = (2fyP/visH)·Y - (1 - 2(cyP-y0)/visH)·Z，
        /// 与 SceneKit 版换的那四个数逐个相同（列主序：第 2 列是 Z 的系数）。
        /// Metal 深度自己造（NDC z 0...1，near 0.01、far 100，同 SceneKit
        /// 的 zNear/zFar）：clip.z = A·Z + B，Z=-near 时 0、Z=-far 时 = w，
        /// 解得 A = -far/(far-near)，B = -far·near/(far-near)。
        private func applyCamera(transform: simd_float4x4, intrinsics: simd_float3x3,
                                 imageSize: CGSize, viewport: CGSize,
                                 timestamp: TimeInterval, highlightNew: Bool) {
            lastCameraInput = (transform, intrinsics, imageSize, timestamp, highlightNew)
            guard viewport.width > 0, viewport.height > 0,
                  imageSize.width > 0, imageSize.height > 0 else { return }
            var t = transform
            let sensorRight = t.columns.0
            let sensorUp = t.columns.1
            t.columns.0 = sensorUp
            t.columns.1 = -sensorRight
            let w = Float(imageSize.width), h = Float(imageSize.height)
            let pw = h, ph = w
            let fxP = intrinsics.columns.1.y
            let fyP = intrinsics.columns.0.x
            let cxP = h - intrinsics.columns.2.y
            let cyP = intrinsics.columns.2.x
            let aspect = Float(viewport.width / viewport.height)
            var visW = pw, visH = ph
            if aspect < pw / ph { visW = ph * aspect } else { visH = pw / aspect }
            let x0 = (pw - visW) / 2, y0 = (ph - visH) / 2
            let scaleX = 2 * fxP / visW
            let scaleY = 2 * fyP / visH
            let principalX = -(2 * (cxP - x0) / visW - 1)
            let principalY = -(1 - 2 * (cyP - y0) / visH)
            if let metalRenderer {
                let near: Float = 0.01, far: Float = 100
                let projection = simd_float4x4(columns: (
                    SIMD4<Float>(scaleX, 0, 0, 0),
                    SIMD4<Float>(0, scaleY, 0, 0),
                    SIMD4<Float>(principalX, principalY, -far / (far - near), -1),
                    SIMD4<Float>(0, 0, -far * near / (far - near), 0)))
                // t 是相机→世界（轴已换成竖屏），视图矩阵取逆
                metalRenderer.setCamera(PhotoMatchMetalCamera(
                    viewProjection: projection * simd_inverse(t),
                    focalFraction: fyP / visH,
                    timestamp: timestamp, highlightNew: highlightNew))
                return
            }
            guard let cam = cameraNode.camera else { return }
            cameraNode.simdTransform = t
            // 以 SceneKit 自己合成的投影为底（深度行不自己造），只换 x/y 缩放与主点
            cam.fieldOfView = 60
            var m = simd_float4x4(cam.projectionTransform(withViewportSize: viewport))
            m.columns.0.x = scaleX
            m.columns.1.y = scaleY
            m.columns.2.x = principalX
            m.columns.2.y = principalY
            cam.projectionTransform = SCNMatrix4(m)
        }

        /// 点数据节流：位姿/视频约 30fps，点数据单独走。
        /// Metal 路径约每 0.2 秒查一次 denseRevision，变了才在后台备一份
        /// 新数据（live 显示口径 liveDenseSnapshot：保守清理过、新点宽限
        /// 可见、带出生时刻；导出仍走原始 denseSnapshot，不受影响），
        /// 备好回主线程拷进非在用缓冲再交换——不再整包重建 SceneKit 几何。
        /// 稠密为空时退回网格顶点，网格没有 revision，按点数变了、
        /// 或最多 3 秒补一次（收颜色缓存）触发。SceneKit 回退路径整包
        /// 重建贵，检查间隔保持旧的 0.8 秒。
        /// 同时只许一份快照在后台跑，代数 token 防旧结果装上。
        /// live 抽稀 18 万点、冻结 20 万（半屏栏足够）；导出仍全量。
        private func requestGeometry(force: Bool) {
            guard isActive else { return }
            let now = Date.timeIntervalSinceReferenceDate
            if !force {
                guard now - lastGeometryCheckAt >= (metalRenderer == nil ? 0.8 : 0.2) else { return }
                lastGeometryCheckAt = now
                guard !geometryBusy else { return }
                let denseChanged = displayedRevision != meshStore.denseRevision
                // 稠密还没点时画面是网格顶点：网格变化不 bump denseRevision，单独看
                let meshChanged = meshStore.densePointCount == 0
                    && (meshStore.pointCount != lastMeshCount || now - lastGeometryRequestAt >= 3.0)
                guard denseChanged || meshChanged else { return }
            } else {
                guard !geometryBusy else { return }
                lastGeometryCheckAt = now
            }
            geometryBusy = true
            lastGeometryRequestAt = now
            lastMeshCount = meshStore.pointCount
            requestID += 1
            let requestID = requestID
            let cap = frozenPhotoID == nil ? 180_000 : 200_000
            let useMetal = metalRenderer != nil
            // 出生时刻的相对基准：最近一帧/拍照的时间戳（还没帧时用系统
            // 运行时间，与 ARFrame 时间戳同一时钟、数量级够近即可，见 Upload 注释）
            let timeBase = lastCameraInput?.timestamp ?? ProcessInfo.processInfo.systemUptime
            let store = meshStore
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                // 左边只要点云：稠密深度点优先；稠密为空（刚启动/旧数据）
                // 退回网格顶点打点，同样抽稀，不画实心面
                let live = store.liveDenseSnapshot(maxPoints: cap)
                let vertices: [SIMD3<Float>]
                let colors: [SIMD3<UInt8>]?
                let birthTimes: [TimeInterval]
                let isDense: Bool
                if !live.points.isEmpty {
                    vertices = live.points.map { $0.position }
                    colors = live.points.map { $0.color }
                    birthTimes = live.points.map { $0.birthTime }
                    isDense = true
                } else {
                    let snapshot = store.snapshotForMatching(withColor: true)
                    let stride = snapshot.vertices.count > cap
                        ? Int(ceil(Double(snapshot.vertices.count) / Double(cap))) : 1
                    var v: [SIMD3<Float>] = []
                    var c: [SIMD3<UInt8>] = []
                    var i = 0
                    while i < snapshot.vertices.count {
                        v.append(snapshot.vertices[i])
                        if let snapshotColors = snapshot.colors, i < snapshotColors.count {
                            c.append(snapshotColors[i])
                        }
                        i += stride
                    }
                    vertices = v
                    colors = c.count == v.count ? c : nil
                    birthTimes = [TimeInterval](repeating: 0, count: v.count)
                    isDense = false
                }
                // Metal 路径后台就编码成 32 字节/点的 Data（主线程只拷+交换）；
                // 回退路径保留数组，回主线程建 SceneKit 几何（M2 同口径）
                let upload: PhotoMatchMetalUpload? = useMetal && !vertices.isEmpty
                    ? Self.metalUpload(vertices: vertices, colors: colors,
                                       birthTimes: birthTimes, isDense: isDense,
                                       timeBase: timeBase)
                    : nil
                DispatchQueue.main.async {
                    guard let self, self.isActive, self.requestID == requestID,
                          let container = self.container else { return }
                    self.geometryBusy = false
                    self.displayedRevision = live.revision
                    guard !vertices.isEmpty else {
                        self.metalRenderer?.clearPoints()
                        self.pointsNode?.removeFromParentNode()
                        self.pointsNode = nil
                        if self.frozenPhotoID != nil {
                            container.emptyLabel.text = "还没有扫到点云\n重拍并稍等左侧出点"
                            container.emptyLabel.isHidden = false
                        }
                        return
                    }
                    container.emptyLabel.isHidden = true
                    if let metalRenderer = self.metalRenderer, let upload {
                        metalRenderer.install(upload)
                    } else {
                        self.pointsNode?.removeFromParentNode()
                        let node = SCNNode(geometry: SCNGeometry.points(vertices: vertices,
                                                                        colors: colors, dense: isDense))
                        self.pointsNode = node
                        container.pointView.scene?.rootNode.addChildNode(node)
                    }
                }
            }
        }

        /// 编码 Metal 点数据：float4(坐标, 相对出生时刻) + float4(RGBA)。
        /// 出生时刻 0（网格点）记 -1000，shader 里永不进高亮窗口；
        /// 没颜色给青色（同 SceneKit 版，绝不黑）。后台调，只碰普通数组。
        private static func metalUpload(vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>]?,
                                        birthTimes: [TimeInterval], isDense: Bool,
                                        timeBase: TimeInterval) -> PhotoMatchMetalUpload {
            var floats = [Float](repeating: 0, count: vertices.count * 8)
            for i in vertices.indices {
                let v = vertices[i]
                let c = colors?[i] ?? SIMD3<UInt8>(0, 153, 204)
                let o = i * 8
                floats[o] = v.x
                floats[o + 1] = v.y
                floats[o + 2] = v.z
                floats[o + 3] = birthTimes[i] > 0 ? Float(birthTimes[i] - timeBase) : -1000
                floats[o + 4] = Float(c.x) / 255
                floats[o + 5] = Float(c.y) / 255
                floats[o + 6] = Float(c.z) / 255
                floats[o + 7] = 1
            }
            return PhotoMatchMetalUpload(data: floats.withUnsafeBytes { Data($0) },
                                         count: vertices.count, timeBase: timeBase,
                                         worldDiameter: isDense ? 0.012 : 0.025)
        }
    }
}

extension SCNGeometry {
    /// 点云画成 SCNGeometry 的点（带顶点颜色）。
    /// A6 修法：.point 图元必须给显式下标数据，data: nil 在 SceneKit 里画不出点。
    /// P4：点大小改走 element.pointSize（gl_PointSize 是 OpenGL 写法，Metal 下不生效）；
    /// 颜色源改 float4、stride 16（之前 float3、stride 12，会触发 Metal 断言闪退，
    /// 写法参考 ModelViewer 的 modelMesh）。
    static func points(vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>]?, dense: Bool = false) -> SCNGeometry {
        var floats: [Float] = []
        floats.reserveCapacity(vertices.count * 3)
        for v in vertices { floats.append(contentsOf: [v.x, v.y, v.z]) }
        let vertexData = floats.withUnsafeBytes { Data($0) }
        var sources: [SCNGeometrySource] = [
            SCNGeometrySource(data: vertexData, semantic: .vertex, vectorCount: vertices.count,
                              usesFloatComponents: true, componentsPerVector: 3,
                              bytesPerComponent: MemoryLayout<Float>.size, dataOffset: 0,
                              dataStride: MemoryLayout<Float>.size * 3)
        ]
        if let colors {
            var colorFloats: [Float] = []
            colorFloats.reserveCapacity(colors.count * 4)
            for c in colors {
                colorFloats.append(contentsOf: [Float(c.x) / 255, Float(c.y) / 255, Float(c.z) / 255, 1.0])
            }
            let colorData = colorFloats.withUnsafeBytes { Data($0) }
            sources.append(SCNGeometrySource(data: colorData, semantic: .color, vectorCount: colors.count,
                                             usesFloatComponents: true, componentsPerVector: 4,
                                             bytesPerComponent: MemoryLayout<Float>.size, dataOffset: 0,
                                             dataStride: MemoryLayout<Float>.size * 4))
        }
        // .point 图元要显式下标：0..<N，data: nil 画不出点（A6）
        var indices = [UInt32](repeating: 0, count: vertices.count)
        for i in indices.indices { indices[i] = UInt32(i) }
        let indexData = indices.withUnsafeBytes { Data($0) }
        let element = SCNGeometryElement(data: indexData, primitiveType: .point,
                                         primitiveCount: vertices.count, bytesPerIndex: 4)
        // pointSize 是世界单位（米），不是像素！旧版写 5 = 5 米大的点，
        // 靠屏幕半径上限钳着，深色点糊满整栏看着就是黑的（2026-12-12）。
        // 稠密点按 1.2cm、稀疏网格顶点 2.5cm，屏幕半径再兜底。
        element.pointSize = dense ? 0.012 : 0.025
        element.minimumPointScreenSpaceRadius = dense ? 1.5 : 2
        element.maximumPointScreenSpaceRadius = dense ? 6 : 8
        let geometry = SCNGeometry(sources: sources, elements: [element])
        let material = SCNMaterial()
        material.lightingModel = .constant
        // diffuse 必须设白：不设时顶点色可能被乘成黑，点云整片黑屏
        // 有顶点色用白底乘色；没颜色给青色，绝不黑
        material.diffuse.contents = colors == nil
            ? UIColor(displayP3Red: 0.0, green: 0.6, blue: 0.8, alpha: 1.0) : UIColor.white
        geometry.materials = [material]
        return geometry
    }
}

// MARK: - AR 现场工具（当前原位 / 已保存共用）
//
// 安全方案不变：全 App 始终只有一个 ARSCNView（扫描页那个）。AR 页定时读
// 共享会话 currentFrame，一帧同时画相机图 + 摆透明 SCNView 的相机位姿/
// 内参投影，模型/测量/标注/差异是四个分开的节点根，互不重建。已保存页
// 没认出位置时整个内容根隐藏；复扫帧只存本页 Coordinator 内存，绝不喂
// MeshStore、绝不写存档。

private enum ARFieldTool: Hashable {
    case view, measure, annotate, compare
}

private struct ARAnnotationDraft {
    /// nil = 新增；有值 = 改这一条（坐标不动，只改文字）
    let annotationID: UUID?
    let position: SIMD3<Float>
    let initialText: String
}

private enum ARFieldSheet: Identifiable {
    case annotationList
    case annotationEditor(ARAnnotationDraft)
    /// id 恒定：列表里点“编辑”直接在同一个 sheet 里换内容，
    /// 不玩先关再开的时序
    var id: String { "ar-field-sheet" }
}

/// 已保存扫描的重定位状态。内容只在 recognized 时显示：没确认认出位置
/// 之前模型/标注/测量/差异一律隐藏，不拿没贴合的东西装样子。
private enum SavedScanLocationStatus: Equatable {
    case starting
    case relocalizing
    case stabilizing
    case recognized
    /// 跟踪受限/不可用/会话被重置，整句中文说明直接带在状态里
    case unavailable(String)

    var isRecognized: Bool { self == .recognized }

    var text: String {
        switch self {
        case .starting, .relocalizing:
            return "正在认位置，请回到扫描起点慢慢环视"
        case .stabilizing:
            return "快认出来了，正在确认位置，请保持慢慢移动"
        case .recognized:
            return "已认出位置"
        case .unavailable(let message):
            return message
        }
    }
}

/// AR 现场页的全部界面状态（只在主线程读写：定时器在主队列，后台结果
/// 都先回主线程再写）。显示偏好进页时从 AppPreferences 读、面板 onChange
/// 写回；融合失败回退点云只改实际显示，绝不动 displayMode 偏好。
private final class ARFieldModel: ObservableObject {
    let isSaved: Bool
    let annotationWarning: String?
    @Published var scanMode: ScanMode
    @Published var displayMode = AppPreferences.arDisplayMode   // 0 关 / 1 点云 / 2 融合
    @Published var opacity: Double = AppPreferences.arOpacity
    @Published var sceneDim: Double = AppPreferences.arSceneDim
    @Published var differenceVisible = AppPreferences.arDifferenceVisible
    @Published var tool: ARFieldTool = .view
    @Published var message = ""
    @Published var fusionLoading = true
    @Published var fusionReady = false
    @Published var fusionFailure: String?
    @Published var measurementPoints: [SIMD3<Float>] = []
    @Published var annotations: [ScanAnnotation]
    @Published var annotationSaving = false
    @Published var sheet: ARFieldSheet?
    /// 已保存页专用：重定位状态 + 建图小字；当前页 contentVisible 恒真
    @Published var savedStatus: SavedScanLocationStatus = .starting
    @Published var mappingHint = ""
    @Published var contentVisible: Bool
    /// 前后对比（只已保存页）：复扫帧本体在 Coordinator 内存，这里只有计数/结果
    @Published var isRescanning = false
    @Published var rescanFrameCount = 0
    @Published var compareBusy = false
    @Published var compareMessage = ""
    @Published var outcome: ARDifferenceOutcome?
    /// 结果代数：Coordinator 靠它判差异节点要不要重建（outcome 本身不可比）
    @Published var differenceRevision = 0

    /// Coordinator 在 start 时接线，stop 时断开
    var onAnnotationsChanged: (([ScanAnnotation], [ScanAnnotation]) -> Void)?
    var onStartRescan: (() -> Void)?
    var onStopRescan: (() -> Void)?

    init(isSaved: Bool, scanMode: ScanMode, annotations: [ScanAnnotation],
         annotationWarning: String? = nil) {
        self.isSaved = isSaved
        self.scanMode = scanMode
        self.annotations = annotations
        self.annotationWarning = annotationWarning
        self.contentVisible = !isSaved
    }

    /// 标注整组替换的唯一入口：先上界面，再交 Coordinator 落地
    /// （当前扫描同步 MeshStore；已保存后台写回，失败由它回滚到旧组）。
    /// 写回在途时不接受新改动，免得两份写回乱序、回滚回错版本。
    func commitAnnotations(_ new: [ScanAnnotation]) {
        guard !annotationSaving else {
            message = "标注正在保存，请稍等"
            return
        }
        let old = annotations
        annotations = new
        onAnnotationsChanged?(new, old)
    }
}


/// AR 浮层专用高对比样式。不能用系统 segmented / bordered：App 没强制深色，
/// 浅色模式下它们是浅色半透明底，再叠白字和相机实景就几乎看不见。
private enum ARFieldStyle {
    static let panel = Color.black.opacity(0.92)
    static let control = Color(white: 0.18)
    static let selected = Color(red: 0.0, green: 0.48, blue: 0.62)
    static let destructive = Color(red: 0.72, green: 0.10, blue: 0.10)
    static let disabled = Color(white: 0.30)
    static let border = Color.white.opacity(0.65)
    static let accent = Color(red: 0.20, green: 0.85, blue: 1.0)
}

private struct ARFieldButtonStyle: ButtonStyle {
    var selected = false
    var destructive = false
    var prominent = false
    var fillsWidth = false
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        let fill = !isEnabled ? ARFieldStyle.disabled
            : destructive ? ARFieldStyle.destructive
            : (selected || prominent) ? ARFieldStyle.selected
            : ARFieldStyle.control
        return configuration.label
            .font(.footnote.weight(.semibold))
            .foregroundColor(isEnabled ? .white : Color(white: 0.82))
            .multilineTextAlignment(.center)
            .lineLimit(1)
            .minimumScaleFactor(0.85)
            .padding(.horizontal, 10)
            .frame(maxWidth: fillsWidth ? CGFloat.infinity : nil, minHeight: 44)
            .background(RoundedRectangle(cornerRadius: 10).fill(fill))
            .overlay(RoundedRectangle(cornerRadius: 10)
                .stroke(selected && isEnabled ? ARFieldStyle.accent : ARFieldStyle.border,
                        lineWidth: selected && isEnabled ? 2 : 1))
            .shadow(color: .black.opacity(0.45), radius: 3, y: 1)
            .opacity(configuration.isPressed ? 0.72 : 1)
            .contentShape(RoundedRectangle(cornerRadius: 10))
    }
}

private extension View {
    func arFieldSurface(cornerRadius: CGFloat = 12) -> some View {
        background(RoundedRectangle(cornerRadius: cornerRadius).fill(ARFieldStyle.panel))
            .overlay(RoundedRectangle(cornerRadius: cornerRadius)
                .stroke(ARFieldStyle.border, lineWidth: 1))
            .shadow(color: .black.opacity(0.5), radius: 5, y: 2)
    }
}

/// 底部紧凑面板：工具分段控件 + 当前工具那一小块，不挡满画面。
/// 显示档/透明度/压暗只在“查看”里调；测量/标注/对比时画面尽量让给点选。
private struct ARFieldPanel: View {
    @ObservedObject var field: ARFieldModel

    var body: some View {
        VStack(spacing: 6) {
            HStack(spacing: 6) {
                toolButton("查看", .view)
                toolButton("测量", .measure)
                toolButton("标注", .annotate)
                if field.isSaved {
                    toolButton("前后对比", .compare)
                }
            }
            .disabled(field.isRescanning || field.compareBusy)
            switch field.tool {
            case .view: viewControls
            case .measure: measureControls
            case .annotate: annotateControls
            case .compare: compareControls
            }
            if !field.message.isEmpty {
                Text(field.message)
                    .font(.caption)
                    .foregroundColor(.yellow)
                    .lineLimit(3)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .font(.footnote).foregroundColor(.white)
        .padding(10)
        .arFieldSurface()
        .onChange(of: field.displayMode) { _, value in AppPreferences.arDisplayMode = value }
        .onChange(of: field.opacity) { _, value in AppPreferences.arOpacity = value }
        .onChange(of: field.sceneDim) { _, value in AppPreferences.arSceneDim = value }
        .onChange(of: field.differenceVisible) { _, value in AppPreferences.arDifferenceVisible = value }
    }

    private var hiddenHint: String? {
        field.isSaved && !field.contentVisible ? "认出位置之前模型、标注、测量和差异都不显示" : nil
    }

    private func toolButton(_ title: String, _ tool: ARFieldTool) -> some View {
        Button(title) { field.tool = tool }
            .buttonStyle(ARFieldButtonStyle(selected: field.tool == tool, fillsWidth: true))
            .accessibilityAddTraits(field.tool == tool ? .isSelected : [])
    }

    private func displayButton(_ title: String, _ mode: Int) -> some View {
        Button(title) { field.displayMode = mode }
            .buttonStyle(ARFieldButtonStyle(selected: field.displayMode == mode, fillsWidth: true))
            .accessibilityAddTraits(field.displayMode == mode ? .isSelected : [])
    }

    @ViewBuilder private var viewControls: some View {
        HStack(spacing: 6) {
            displayButton("关模型", 0)
            displayButton("点云", 1)
            displayButton("融合", 2)
        }
        HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 2) {
                Text("模型不透明度 \(Int((field.opacity * 100).rounded()))%")
                    .foregroundColor(.white).lineLimit(1).minimumScaleFactor(0.85)
                Slider(value: $field.opacity, in: 0.2...1.0)
                    .tint(ARFieldStyle.accent)
                    .frame(minHeight: 44)
            }
            VStack(alignment: .leading, spacing: 2) {
                Text("实景压暗 \(Int((field.sceneDim * 100).rounded()))%")
                    .foregroundColor(.white).lineLimit(1).minimumScaleFactor(0.85)
                Slider(value: $field.sceneDim, in: 0...0.8)
                    .tint(ARFieldStyle.accent)
                    .frame(minHeight: 44)
            }
        }
        if let hiddenHint {
            Text(hiddenHint).font(.caption2)
        } else if field.displayMode == 2 && field.fusionLoading {
            Text("融合模型生成中，先显示点云").font(.caption2)
        } else if field.displayMode == 2, let failure = field.fusionFailure {
            Text("\(failure)，已自动回退点云（你的融合偏好没改）").font(.caption2)
        } else {
            Text("模型没有真实遮挡，墙后的部分也会透出来；标记按深度显示，不做全透视")
                .font(.caption2)
        }
    }

    @ViewBuilder private var measureControls: some View {
        if let hiddenHint {
            Text(hiddenHint).font(.caption)
        } else if field.measurementPoints.count == 2 {
            let m = ARFieldMath.measurement(a: field.measurementPoints[0],
                                            b: field.measurementPoints[1])
            Text(String(format: "直线 %.2f 米 · 水平 %.2f 米 · 高差 %.2f 米（%@）",
                        m.straightDistance, m.horizontalDistance, abs(m.heightDifference),
                        m.heightDifference >= 0 ? "第二点更高" : "第二点更低"))
                .font(.subheadline).bold()
            Text("再点画面就重新量；手机激光雷达估算，不是工程验收精度").font(.caption2)
        } else {
            Text(field.measurementPoints.isEmpty
                 ? "点画面选第一个点（只认激光雷达实测深度）"
                 : "已选第一个点，再点第二个点")
                .font(.caption)
            Text("手机激光雷达估算，不是工程验收精度").font(.caption2)
        }
        if !field.measurementPoints.isEmpty {
            Button("清除测量") { field.measurementPoints = [] }
                .buttonStyle(ARFieldButtonStyle())
        }
    }

    @ViewBuilder private var annotateControls: some View {
        if let hiddenHint {
            Text(hiddenHint).font(.caption)
        } else {
            HStack {
                Text("点画面在实测位置加标注 · 已有 \(field.annotations.count)/\(ScanAnnotation.maxCount) 条")
                    .font(.caption)
                Spacer()
                Button("标注列表") { field.sheet = .annotationList }
                    .buttonStyle(ARFieldButtonStyle())
                    .disabled(field.annotationSaving)
            }
            if field.annotationSaving {
                Text("标注保存中…").font(.caption2)
            }
        }
        if let warning = field.annotationWarning {
            Text(warning).font(.caption2).foregroundColor(.orange)
        }
    }

    @ViewBuilder private var compareControls: some View {
        if let hiddenHint, !field.isRescanning {
            Text("\(hiddenHint)；认出位置后才能开始复扫").font(.caption)
        }
        HStack(spacing: 10) {
            if field.isRescanning {
                Button("停止并对比") { field.onStopRescan?() }
                    .buttonStyle(ARFieldButtonStyle(destructive: true))
                Text("复扫中：已采 \(field.rescanFrameCount)/120 帧，慢慢走动环视要比的区域")
                    .font(.caption)
            } else if field.compareBusy {
                ProgressView().tint(.white)
                Text("正在对比…").font(.caption)
            } else {
                Button(field.outcome == nil ? "开始复扫" : "重新复扫") { field.onStartRescan?() }
                    .buttonStyle(ARFieldButtonStyle(prominent: true))
                    .disabled(!field.contentVisible)
                if field.outcome != nil {
                    Button(field.differenceVisible ? "差异层：开" : "差异层：关") {
                        field.differenceVisible.toggle()
                    }
                    .buttonStyle(ARFieldButtonStyle(selected: field.differenceVisible))
                }
            }
            Spacer()
        }
        if let outcome = field.outcome {
            Text(String(format: "覆盖率 %.0f%% · 新增 %d 个体素（绿）· 消失 %d 个体素（红）· 复扫 %d 帧",
                        outcome.coverage * 100, outcome.added.count,
                        outcome.removed.count, outcome.frameCount))
                .font(.caption).bold()
                .frame(maxWidth: .infinity, alignment: .leading)
            Text(outcome.message).font(.caption2)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        if !field.compareMessage.isEmpty {
            Text(field.compareMessage).font(.caption).foregroundColor(.yellow)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        Text("口径：挪动表现为原处消失+新处新增；旧扫描没扫到的区域复扫扫到可能算新增；小于约 12cm 的变化看不出来。本轮只现场对比，不保存复扫、不动原存档。")
            .font(.caption2)
            .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// 标注文字输入（新增/改共用）。上限按 trim 后字数算，和存档层同口径。
private struct ARAnnotationEditor: View {
    @ObservedObject var field: ARFieldModel
    let draft: ARAnnotationDraft
    @State private var text: String

    init(field: ARFieldModel, draft: ARAnnotationDraft) {
        self.field = field
        self.draft = draft
        _text = State(initialValue: draft.initialText)
    }

    private var trimmed: String {
        text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var body: some View {
        NavigationStack {
            VStack(alignment: .leading, spacing: 12) {
                TextField("标注文字", text: $text, axis: .vertical)
                    .lineLimit(2...4)
                    .textFieldStyle(.roundedBorder)
                Text("\(trimmed.count)/\(ScanAnnotation.maxTextLength) 字")
                    .font(.caption)
                    .foregroundColor(trimmed.count > ScanAnnotation.maxTextLength ? .red : .secondary)
                Spacer()
            }
            .padding()
            .navigationTitle(draft.annotationID == nil ? "新增标注" : "修改标注")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("取消") { field.sheet = nil }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("保存") { save() }
                        .disabled(trimmed.isEmpty
                                  || trimmed.count > ScanAnnotation.maxTextLength
                                  || field.annotationSaving)
                }
            }
        }
    }

    private func save() {
        var all = field.annotations
        if let id = draft.annotationID {
            guard let index = all.firstIndex(where: { $0.id == id }) else {
                field.sheet = nil
                field.message = "这条标注已经不在了，没有保存"
                return
            }
            all[index].text = trimmed
        } else {
            guard all.count < ScanAnnotation.maxCount else {
                field.sheet = nil
                field.message = "标注已满 \(ScanAnnotation.maxCount) 条，先删一条再加"
                return
            }
            all.append(ScanAnnotation(text: trimmed, worldPosition: draft.position))
        }
        field.sheet = nil
        field.commitAnnotations(all)
    }
}

/// 标注列表：改文字、删条。坐标是点选时钉死的，挪位置就删掉重新点。
private struct ARAnnotationList: View {
    @ObservedObject var field: ARFieldModel

    var body: some View {
        NavigationStack {
            Group {
                if field.annotations.isEmpty {
                    Text("还没有标注。关掉列表，点画面就能加。")
                        .foregroundColor(.secondary).padding()
                } else {
                    List {
                        ForEach(field.annotations) { annotation in
                            HStack {
                                Text(annotation.text).lineLimit(2)
                                Spacer()
                                Button("编辑") {
                                    field.sheet = .annotationEditor(ARAnnotationDraft(
                                        annotationID: annotation.id,
                                        position: annotation.worldPosition,
                                        initialText: annotation.text))
                                }
                                Button("删除", role: .destructive) {
                                    field.commitAnnotations(
                                        field.annotations.filter { $0.id != annotation.id })
                                }
                            }
                            .buttonStyle(.borderless)
                            .disabled(field.annotationSaving)
                        }
                    }
                }
            }
            .navigationTitle("标注（\(field.annotations.count)/\(ScanAnnotation.maxCount)）")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") { field.sheet = nil }
                }
            }
        }
    }
}

private extension View {
    /// 两页共用的标注 sheet
    func arFieldSheet(_ field: ARFieldModel) -> some View {
        // isPresented + 直接读 field.sheet：列表点“编辑”在同一 sheet 里换内容
        sheet(isPresented: Binding(get: { field.sheet != nil },
                                   set: { if !$0 { field.sheet = nil } })) {
            switch field.sheet {
            case .annotationList:
                ARAnnotationList(field: field)
            case .annotationEditor(let draft):
                ARAnnotationEditor(field: field, draft: draft)
                    .presentationDetents([.medium])
            case nil:
                EmptyView()
            }
        }
    }
}

/// AR 原位对照：共享会话原坐标模型叠在实时相机画面上，可切融合/点云/关，
/// 带测量和标注。限制：模型没有真实遮挡，墙后面的部分也会透出来；会话
/// 暂停再恢复靠 ARKit 重新定位，回到原处对准已扫处等跟踪正常再看
/// （测量/标注选点本身要求跟踪正常，见 ARFieldMath.pickPoint）。
struct AROverlayView: View {
    @ObservedObject var meshStore: MeshStore
    @Environment(\.dismiss) private var dismiss
    @StateObject private var field: ARFieldModel

    init(meshStore: MeshStore) {
        self.meshStore = meshStore
        _field = StateObject(wrappedValue: ARFieldModel(
            isSaved: false, scanMode: meshStore.scanMode,
            annotations: meshStore.annotationsSnapshot()))
    }

    var body: some View {
        ZStack {
            ARFieldRepresentable(source: .current(meshStore), field: field)
                .ignoresSafeArea()
            VStack {
                HStack {
                    Text("AR 原位对照 · 稠密 \(meshStore.densePointCount) 点")
                        .font(.subheadline).bold()
                        .padding(8)
                        .foregroundColor(.white).arFieldSurface(cornerRadius: 8)
                    Spacer()
                    Button("关闭") { dismiss() }
                        .buttonStyle(ARFieldButtonStyle())
                }
                Spacer()
                ARFieldPanel(field: field)
            }
            .padding()
        }
        .arFieldSheet(field)
    }
}

/// 已保存扫描 AR 页：用保存时的 ARWorldMap 重启共享会话重定位，认出位置后
/// 才显示模型/标注/测量/差异，并可现场复扫做前后对比。会话开关全走
/// SharedARSession 的 begin/endSavedScanSession：本页自己持一份引用，扫描
/// 标志全关、采集闸门关死，退出干净重置，已保存的地图/anchor 进不了
/// 下一次扫描；复扫帧只在本页内存，不保存、不污染原存档和普通扫描。
struct SavedScanARView: View {
    let loaded: LoadedSavedScan
    @Environment(\.dismiss) private var dismiss
    @StateObject private var field: ARFieldModel

    init(loaded: LoadedSavedScan) {
        self.loaded = loaded
        _field = StateObject(wrappedValue: ARFieldModel(
            isSaved: true,
            scanMode: loaded.summary.manifest?.mode == "object" ? .object : .room,
            annotations: loaded.annotations,
            annotationWarning: loaded.annotationWarning))
    }

    private var titleText: String {
        guard let manifest = loaded.summary.manifest else {
            return "已保存扫描 · \(loaded.vertices.count) 点"
        }
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "zh_CN")
        formatter.dateStyle = .medium
        formatter.timeStyle = .short
        return "已保存扫描 · \(manifest.pointCount) 点 · \(formatter.string(from: manifest.createdAt))"
    }

    var body: some View {
        // 防御：界面已禁用无地图档的 AR 按钮，万一绕进来也绝不启动
        // 没有 initialWorldMap 的会话冒充原位对照
        if loaded.worldMap == nil {
            ContentUnavailableView {
                Label("这份存档没有定位地图", systemImage: "mappin.slash")
            } description: {
                Text("不能 AR 原位对照；回「我的扫描」可看 3D 点云、导 PLY。")
            } actions: {
                Button("关闭") { dismiss() }
            }
        } else {
        ZStack {
            ARFieldRepresentable(source: .saved(loaded), field: field)
                .ignoresSafeArea()
            VStack(spacing: 10) {
                HStack {
                    Text(titleText)
                        .font(.subheadline).bold()
                        .padding(8)
                        .foregroundColor(.white).arFieldSurface(cornerRadius: 8)
                    Spacer()
                    Button("关闭") { dismiss() }
                        .buttonStyle(ARFieldButtonStyle())
                }
                // 重定位状态醒目横幅：没认出是橙底、认出是绿底
                Text(field.savedStatus.text)
                    .font(.headline)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: .infinity)
                    .padding(12)
                    .background(field.savedStatus.isRecognized
                        ? Color(red: 0.05, green: 0.45, blue: 0.18) : Color(red: 0.72, green: 0.36, blue: 0.0))
                    .foregroundColor(.white)
                    .cornerRadius(12)
                    .overlay(RoundedRectangle(cornerRadius: 12)
                        .stroke(ARFieldStyle.border, lineWidth: 1))
                    .shadow(color: .black.opacity(0.5), radius: 5, y: 2)
                if !field.mappingHint.isEmpty {
                    Text(field.mappingHint)
                        .font(.caption)
                        .padding(.horizontal, 8).padding(.vertical, 4)
                        .foregroundColor(.white).arFieldSurface(cornerRadius: 8)
                }
                if let warning = field.annotationWarning {
                    Text(warning)
                        .font(.caption)
                        .padding(.horizontal, 8).padding(.vertical, 4)
                        .foregroundColor(.orange).arFieldSurface(cornerRadius: 8)
                }
                Spacer()
                ARFieldPanel(field: field)
            }
            .padding()
        }
        .arFieldSheet(field)
        }
    }
}

private enum ARFieldSource {
    case current(MeshStore)
    case saved(LoadedSavedScan)
}

private struct ARFieldRepresentable: UIViewRepresentable {
    let source: ARFieldSource
    // 必须是 @ObservedObject：updateUIView -> applyState() 是面板状态
    // 落到图像的唯一通道，裸引用时 @Published 变化不触发 updateUIView，
    // 面板动、图像不动（2026-12-13 真机反馈 AR 对照选项不生效）
    @ObservedObject var field: ARFieldModel

    func makeUIView(context: Context) -> UIView { context.coordinator.makeContainer() }
    func updateUIView(_ view: UIView, context: Context) { context.coordinator.applyState() }
    static func dismantleUIView(_ view: UIView, coordinator: Coordinator) { coordinator.stop() }
    func makeCoordinator() -> Coordinator { Coordinator(source: source, field: field) }

    final class Coordinator: NSObject {
        private let source: ARFieldSource
        private let field: ARFieldModel
        private var isActive = true
        /// 加载/对比代数：拆页时 +1，后台结果回来对不上就丢
        private var loadToken = 0
        private var compareToken = 0
        private var timer: Timer?
        private let ciContext = CIContext()
        private weak var imageView: UIImageView?
        private weak var dimView: UIView?
        private weak var scn: SCNView?
        private weak var cameraNode: SCNNode?
        /// 节点分层：内容根（已保存没认出整棵隐藏）下模型/测量/标注/差异
        /// 四个根分开，改标注不重建融合，换差异不动模型
        private let contentRoot = SCNNode()
        private let modelRoot = SCNNode()
        private let measurementRoot = SCNNode()
        private let annotationRoot = SCNNode()
        private let differenceRoot = SCNNode()
        private var pointsNode: SCNNode?
        private var pointsMaterial: SCNMaterial?
        /// 融合整页后台生成一次就缓存这个节点，切档/调透明度不重跑
        private var fusionNode: SCNNode?
        /// 已画进场景的版本，applyState 靠它跳过无变化的重建（拖滑杆不重画标签）
        private var drawnMeasurement: [SIMD3<Float>] = []
        private var drawnAnnotations: [ScanAnnotation]?
        private var drawnDifferenceRevision = -1
        // 当前页会话引用配对 / 已保存页会话凭据与稳定判定
        private var acquired = false
        private var sessionToken: SharedARSession.SavedSessionToken?
        private var normalSince: TimeInterval?
        private var normalFrameCount = 0
        private var lastEvaluatedTimestamp: TimeInterval?
        /// 复扫帧：只在本页内存，停止对比后即清，绝不喂 MeshStore/存档
        private var observations: [ARDepthObservation] = []

        init(source: ARFieldSource, field: ARFieldModel) {
            self.source = source
            self.field = field
        }

        func makeContainer() -> UIView {
            let container = UIView(frame: .zero)
            container.backgroundColor = .black
            let imageView = UIImageView(frame: .zero)
            imageView.contentMode = .scaleAspectFill
            imageView.clipsToBounds = true
            imageView.autoresizingMask = [.flexibleWidth, .flexibleHeight]
            imageView.isUserInteractionEnabled = false
            container.addSubview(imageView)
            // 实景压暗层夹在相机图和模型之间：只暗实景，不暗模型/标记
            let dimView = UIView(frame: .zero)
            dimView.backgroundColor = .black
            dimView.alpha = CGFloat(field.sceneDim)
            dimView.autoresizingMask = [.flexibleWidth, .flexibleHeight]
            dimView.isUserInteractionEnabled = false
            container.addSubview(dimView)
            let scn = SCNView(frame: .zero)
            scn.autoresizingMask = [.flexibleWidth, .flexibleHeight]
            scn.backgroundColor = .clear
            scn.isOpaque = false
            scn.isPlaying = true
            scn.allowsCameraControl = false
            scn.isUserInteractionEnabled = false
            let scene = SCNScene()
            scene.background.contents = UIColor.clear
            let cameraNode = SCNNode()
            cameraNode.camera = SCNCamera()
            cameraNode.camera?.zNear = 0.01
            cameraNode.camera?.zFar = 100
            scene.rootNode.addChildNode(cameraNode)
            for root in [modelRoot, differenceRoot, measurementRoot, annotationRoot] {
                contentRoot.addChildNode(root)
            }
            scene.rootNode.addChildNode(contentRoot)
            scn.scene = scene
            scn.pointOfView = cameraNode
            container.addSubview(scn)
            self.imageView = imageView
            self.dimView = dimView
            self.scn = scn
            self.cameraNode = cameraNode
            // 点选挂在容器上，坐标换算到相机图自身（见 handleTap）；
            // SwiftUI 面板在更上层，点面板不会穿到这里
            container.addGestureRecognizer(
                UITapGestureRecognizer(target: self, action: #selector(handleTap(_:))))
            field.onAnnotationsChanged = { [weak self] new, old in
                self?.persistAnnotations(new, old: old)
            }
            field.onStartRescan = { [weak self] in self?.startRescan() }
            field.onStopRescan = { [weak self] in self?.stopRescan(auto: false) }
            switch source {
            case .current:
                SharedARSession.shared.acquire()
                acquired = true
            case .saved(let loaded):
                // 先用 initialWorldMap 重启共享会话（自己一份引用、代数 +1、
                // 旧帧时间戳下限），再开定时器读新帧判重定位
                // 无地图档在页面层已被拦；这里再防御一次，不编假地图
                if let worldMap = loaded.worldMap {
                    sessionToken = SharedARSession.shared.beginSavedScanSession(worldMap: worldMap)
                }
            }
            timer = Timer.scheduledTimer(withTimeInterval: 1.0 / 15.0, repeats: true) { [weak self] _ in
                self?.refresh()
            }
            applyState()
            loadData()
            refresh()
            return container
        }

        func stop() {
            isActive = false
            loadToken += 1
            compareToken += 1
            timer?.invalidate()
            timer = nil
            observations = []
            field.onAnnotationsChanged = nil
            field.onStartRescan = nil
            field.onStopRescan = nil
            if let sessionToken {
                // 结束已保存会话：代数 +1、干净重置（或记待重置）、释放本页
                // 引用，下一次新扫描带不进已保存的地图/anchor
                SharedARSession.shared.endSavedScanSession(sessionToken)
                self.sessionToken = nil
            }
            if acquired {
                SharedARSession.shared.release()
                acquired = false
            }
        }

        // MARK: 数据加载（后台取数/生成，主线程挂节点，相机不卡）

        private func loadData() {
            loadToken += 1
            let token = loadToken
            switch source {
            case .current(let store):
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                    // 等深度处理排空再取快照：稠密点/融合帧/模式同一轮，
                    // 不差一帧。显示抽稀 20 万点保帧率
                    store.waitForPendingDepthProcessing()
                    let dense = store.denseSnapshot(maxPoints: 200_000)
                    let frames = store.fusionSnapshot()
                    let mode = store.scanMode
                    DispatchQueue.main.async {
                        guard let self, self.isActive, self.loadToken == token else { return }
                        self.field.scanMode = mode
                        self.attachPoints(vertices: dense.vertices, colors: dense.colors)
                    }
                    self?.prepareFusion(frames: frames, mode: mode,
                                        emptyText: "这次扫描没有融合关键帧", token: token)
                }
            case .saved(let loaded):
                let mode = field.scanMode
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                    // 显示抽稀 20 万；前后对比另用 loaded 全量点，不用这份
                    let display = Self.decimate(vertices: loaded.vertices,
                                                colors: loaded.colors, cap: 200_000)
                    DispatchQueue.main.async {
                        guard let self, self.isActive, self.loadToken == token else { return }
                        self.attachPoints(vertices: display.vertices, colors: display.colors)
                    }
                    self?.prepareFusion(frames: loaded.fusionFrames, mode: mode,
                                        emptyText: loaded.fusionWarning ?? "这份存档没有融合关键帧",
                                        token: token)
                }
            }
        }

        /// 后台线程调：融合整页只生成这一次。无帧/失败都只记中文原因，
        /// 实际显示回退点云（applyState），用户偏好不动
        private func prepareFusion(frames: [FusionKeyframe], mode: ScanMode,
                                   emptyText: String, token: Int) {
            let preparation: ARFusionModel.Preparation = frames.isEmpty
                ? .failure(emptyText)
                : ARFusionModel.prepare(frames: frames, mode: mode)
            DispatchQueue.main.async { [weak self] in
                guard let self, self.isActive, self.loadToken == token else { return }
                self.field.fusionLoading = false
                switch preparation {
                case .success(let prepared):
                    let node = ARFusionModel.makeNode(from: prepared, opacity: self.field.opacity)
                    self.fusionNode = node
                    self.modelRoot.addChildNode(node)
                    self.field.fusionReady = true
                case .failure(let text):
                    self.field.fusionFailure = text
                    if self.field.displayMode == 2 {
                        self.field.message = "\(text)，已自动回退点云（你的融合偏好没改）"
                    }
                }
                self.applyState()
            }
        }

        private func attachPoints(vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>]?) {
            guard !vertices.isEmpty, pointsNode == nil else { return }
            let geometry = SCNGeometry.points(vertices: vertices, colors: colors, dense: true)
            let node = SCNNode(geometry: geometry)
            pointsNode = node
            pointsMaterial = geometry.firstMaterial
            modelRoot.addChildNode(node)
            applyState()
        }

        /// 等距抽稀：超过上限就按 i × 总数 / 上限 均匀取满上限个点
        /// （不是整数步长，20 万零 1 个点不会被砍成 10 万）。颜色与顶点
        /// 对不上时整份不要颜色（点云画青色），绝不串色。后台调。
        private static func decimate(vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>],
                                     cap: Int) -> (vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>]?) {
            let matchedColors: [SIMD3<UInt8>]? = colors.count == vertices.count ? colors : nil
            guard vertices.count > cap, cap > 0 else { return (vertices, matchedColors) }
            var pickedVertices: [SIMD3<Float>] = []
            pickedVertices.reserveCapacity(cap)
            var pickedColors: [SIMD3<UInt8>] = []
            if matchedColors != nil { pickedColors.reserveCapacity(cap) }
            for i in 0..<cap {
                let index = Int(Int64(i) * Int64(vertices.count) / Int64(cap))
                pickedVertices.append(vertices[index])
                if let matchedColors { pickedColors.append(matchedColors[index]) }
            }
            return (pickedVertices, matchedColors == nil ? nil : pickedColors)
        }

        // MARK: 状态 -> 节点

        func applyState() {
            guard isActive else { return }
            contentRoot.isHidden = !field.contentVisible
            dimView?.alpha = CGFloat(field.sceneDim)
            // 融合档但节点还没到/生成失败：显示点云兜底，偏好不改
            let showFusion = field.displayMode == 2 && fusionNode != nil
            fusionNode?.isHidden = !showFusion
            pointsNode?.isHidden = !(field.displayMode != 0 && !showFusion)
            // 点云只设 transparency，不切 transparencyMode：默认 .aOne
            // 本就按颜色的 alpha 通道算透明（1.0 为不透明），transparency
            // 会乘进最终透明度，半透明能生效；融合 setOpacity 切
            // .singleLayer 是为减少纹理面片自重叠反复混合，点图元没有
            // 面片自重叠问题，保持默认口径最稳妥
            pointsMaterial?.transparency = CGFloat(field.opacity)
            if let fusionNode { ARFusionModel.setOpacity(field.opacity, on: fusionNode) }
            differenceRoot.isHidden = !field.differenceVisible
            if drawnMeasurement != field.measurementPoints {
                drawnMeasurement = field.measurementPoints
                rebuildMeasurement()
            }
            if drawnAnnotations != field.annotations {
                drawnAnnotations = field.annotations
                rebuildAnnotations()
            }
            if drawnDifferenceRevision != field.differenceRevision {
                drawnDifferenceRevision = field.differenceRevision
                rebuildDifference()
            }
        }

        /// 标记深度口径：不透明 + 照读照写深度 + 高渲染顺序。半透明模型
        /// 在不透明标记之后混合，标记压得住模型表面；但被真实几何挡住时
        /// 仍按深度藏，不做穿墙全透视（面板已明说）。
        private func markerNode(at position: SIMD3<Float>, color: UIColor,
                                radius: CGFloat = 0.016) -> SCNNode {
            let sphere = SCNSphere(radius: radius)
            sphere.firstMaterial?.diffuse.contents = color
            sphere.firstMaterial?.lightingModel = .constant
            let node = SCNNode(geometry: sphere)
            node.simdPosition = position
            node.renderingOrder = 20
            return node
        }

        private func rebuildMeasurement() {
            measurementRoot.childNodes.forEach { $0.removeFromParentNode() }
            let points = field.measurementPoints
            for (index, point) in points.enumerated() {
                measurementRoot.addChildNode(markerNode(
                    at: point, color: index == 0 ? .systemGreen : .systemRed))
            }
            guard points.count == 2 else { return }
            let delta = points[1] - points[0]
            let length = simd_length(delta)
            guard length > 0.001 else { return }
            // 连线用细圆柱不用 .line：线宽恒 1 像素，压在模型上看不见
            let cylinder = SCNCylinder(radius: 0.005, height: CGFloat(length))
            cylinder.firstMaterial?.diffuse.contents = UIColor.systemYellow
            cylinder.firstMaterial?.lightingModel = .constant
            let node = SCNNode(geometry: cylinder)
            node.simdPosition = (points[0] + points[1]) * 0.5
            node.simdOrientation = simd_quatf(from: SIMD3<Float>(0, 1, 0),
                                              to: delta / length)
            node.renderingOrder = 20
            measurementRoot.addChildNode(node)
        }

        private func rebuildAnnotations() {
            annotationRoot.childNodes.forEach { $0.removeFromParentNode() }
            for annotation in field.annotations {
                annotationRoot.addChildNode(markerNode(
                    at: annotation.worldPosition, color: .systemOrange, radius: 0.014))
                let label = Self.labelNode(annotation.text)
                // 标签抬到标记上方 6cm，锚点仍是世界坐标
                label.simdPosition = annotation.worldPosition + SIMD3<Float>(0, 0.06, 0)
                label.renderingOrder = 21
                annotationRoot.addChildNode(label)
            }
        }

        /// 标注标签：文字画图贴小平面 + 广告牌约束。没用 sceneLabelNode：
        /// 那个是固定 200px 图 + 42 号字，给“+3m”用的，中文标注会溢出。
        /// 这里按实测文字宽出图，显示截到 16 字（全文在列表里），平面宽
        /// 随字数走并封顶，长标注不糊满画面。
        private static func labelNode(_ text: String) -> SCNNode {
            let shown = text.count > 16 ? String(text.prefix(15)) + "…" : text
            let font = UIFont.systemFont(ofSize: 34, weight: .semibold)
            let attrs: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: UIColor.white]
            let textSize = (shown as NSString).size(withAttributes: attrs)
            let size = CGSize(width: ceil(textSize.width) + 28, height: 56)
            let image = UIGraphicsImageRenderer(size: size).image { _ in
                UIColor.black.withAlphaComponent(0.65).setFill()
                UIBezierPath(roundedRect: CGRect(origin: .zero, size: size),
                             cornerRadius: 14).fill()
                (shown as NSString).draw(
                    at: CGPoint(x: (size.width - textSize.width) / 2,
                                y: (size.height - textSize.height) / 2),
                    withAttributes: attrs)
            }
            let width = min(0.44, max(0.12, CGFloat(shown.count) * 0.028))
            let plane = SCNPlane(width: width, height: width * size.height / size.width)
            plane.firstMaterial?.diffuse.contents = image
            plane.firstMaterial?.lightingModel = .constant
            plane.firstMaterial?.isDoubleSided = true
            let node = SCNNode(geometry: plane)
            node.constraints = [SCNBillboardConstraint()]
            return node
        }

        private func rebuildDifference() {
            differenceRoot.childNodes.forEach { $0.removeFromParentNode() }
            guard let outcome = field.outcome, outcome.isConclusive else { return }
            // 新增绿、消失红，4cm 点（5cm 体素质心，太小看不见）；
            // 每类显示封顶 2 万等距抽，计数仍按 outcome 全量报
            for (centers, color) in [(outcome.added, UIColor.systemGreen),
                                     (outcome.removed, UIColor.systemRed)] where !centers.isEmpty {
                let cap = 20_000
                let shown: [SIMD3<Float>] = centers.count <= cap ? centers : (0..<cap).map {
                    centers[Int(Int64($0) * Int64(centers.count) / Int64(cap))]
                }
                let geometry = SCNGeometry.points(vertices: shown, colors: nil, dense: true)
                geometry.firstMaterial?.diffuse.contents = color
                if let element = geometry.elements.first {
                    element.pointSize = 0.04
                    element.minimumPointScreenSpaceRadius = 3
                    element.maximumPointScreenSpaceRadius = 12
                }
                let node = SCNNode(geometry: geometry)
                node.renderingOrder = 10
                differenceRoot.addChildNode(node)
            }
        }

        // MARK: 点选（测量 / 标注）

        @objc private func handleTap(_ gesture: UITapGestureRecognizer) {
            guard field.tool == .measure || field.tool == .annotate,
                  let imageView else { return }
            guard field.contentVisible else {
                field.message = "还没认出位置，认出后再点"
                return
            }
            if field.tool == .annotate {
                guard !field.annotationSaving else {
                    field.message = "标注正在保存，请稍等"
                    return
                }
                guard field.annotations.count < ScanAnnotation.maxCount else {
                    field.message = "标注已满 \(ScanAnnotation.maxCount) 条，先删一条再加"
                    return
                }
            }
            guard let frame = validCurrentFrame() else {
                field.message = "现在没有可用的相机帧，请稍等再点"
                return
            }
            // 坐标必须是相机图自身的：容器 ignoresSafeArea 铺满全屏、
            // 相机图铺满容器，但仍显式换算到 imageView 坐标系，安全区/
            // 布局怎么变都不带偏移（pickPoint 的前提）
            let tap = gesture.location(in: imageView)
            let maxDepth = field.scanMode == .object
                ? ARFieldMath.objectMaxDepth : ARFieldMath.roomMaxDepth
            switch ARFieldMath.pickPoint(frame: frame, tap: tap,
                                         viewport: imageView.bounds.size,
                                         maxDepth: maxDepth) {
            case .failure(let error):
                field.message = error.localizedDescription
            case .success(let point):
                field.message = ""
                if field.tool == .measure {
                    // 已有两点时第三次点 = 重新开始量（面板已明说）
                    field.measurementPoints = field.measurementPoints.count >= 2
                        ? [point] : field.measurementPoints + [point]
                    // 加固：不只靠 SwiftUI 下一轮 updateUIView，改完当场落图像
                    // （applyState 幂等：只读 field、按 drawn* 版本跳过无变化重建）
                    applyState()
                } else {
                    field.sheet = .annotationEditor(ARAnnotationDraft(
                        annotationID: nil, position: point, initialText: ""))
                }
            }
        }

        /// 当前帧且坐标系可信：已保存页还要代数没变、帧在重启下限之后，
        /// 和 refresh 同一套防护，绝不拿别的会话的帧选点/采样
        private func validCurrentFrame() -> ARFrame? {
            guard let frame = SharedARSession.shared.session.currentFrame else { return nil }
            if case .saved = source {
                guard let sessionToken,
                      SharedARSession.shared.currentEpoch == sessionToken.epoch,
                      frame.timestamp > sessionToken.frameTimestampBaseline else { return nil }
            }
            return frame
        }

        // MARK: 标注落地

        private func persistAnnotations(_ new: [ScanAnnotation], old: [ScanAnnotation]) {
            // commitAnnotations 已先把 field.annotations 换成 new 再调这里，
            // 当场落图像，不等 SwiftUI 下一轮 updateUIView
            applyState()
            switch source {
            case .current(let store):
                store.replaceAnnotations(new)
            case .saved(let loaded):
                field.annotationSaving = true
                let summary = loaded.summary
                DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                    // 原子写回（临时文件+回读校验+替换，见 SavedScanStore）；
                    // 页面拆了写回照常完成，只是不再回写界面
                    let failure: String?
                    do {
                        try SavedScanStore.writeAnnotations(new, for: summary)
                        failure = nil
                    } catch {
                        failure = error.localizedDescription
                    }
                    DispatchQueue.main.async {
                        guard let self, self.isActive else { return }
                        self.field.annotationSaving = false
                        if let failure {
                            // 回滚界面到写之前，绝不假装保存成功
                            self.field.annotations = old
                            self.field.message = "标注未保存，已恢复原样：\(failure)"
                        } else {
                            self.field.message = ""
                        }
                        // 回滚（或成功确认）后当场落图像，标记与界面一致
                        self.applyState()
                    }
                }
            }
        }

        // MARK: 前后对比复扫（只已保存页）

        private func startRescan() {
            guard case .saved = source, field.contentVisible,
                  !field.isRescanning, !field.compareBusy else { return }
            observations = []
            field.outcome = nil
            field.differenceRevision += 1
            field.compareMessage = ""
            field.message = ""
            field.rescanFrameCount = 0
            field.isRescanning = true
            // outcome 已清、differenceRevision 已 +1：当场摘掉旧差异节点
            applyState()
        }

        private func stopRescan(auto: Bool) {
            guard case .saved(let loaded) = source, field.isRescanning else { return }
            field.isRescanning = false
            let frames = observations
            observations = []
            guard !frames.isEmpty else {
                field.compareMessage = "一帧都没采到：请认出位置后慢慢走动环视再停止"
                return
            }
            field.compareBusy = true
            field.compareMessage = auto ? "已采满 120 帧，自动停止对比" : ""
            compareToken += 1
            let token = compareToken
            let oldPoints = loaded.vertices   // 全量点对比，不用显示抽稀
            let mode = field.scanMode
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                let outcome = ARFieldMath.compare(oldPoints: oldPoints,
                                                  observations: frames, mode: mode)
                DispatchQueue.main.async {
                    guard let self, self.isActive, self.compareToken == token else { return }
                    self.field.compareBusy = false
                    self.field.outcome = outcome
                    self.field.differenceRevision += 1
                    // 对比完成当场画新增/消失差异节点，不等下一轮 updateUIView
                    self.applyState()
                }
            }
        }

        /// 跟踪丢/会话重置：复扫整份作废，不下结论、不留半份帧
        private func invalidateRescan(_ reason: String) {
            guard field.isRescanning else { return }
            field.isRescanning = false
            observations = []
            field.rescanFrameCount = 0
            field.compareMessage = reason
        }

        /// 关键帧采样门控（refresh 每轮调，只在复扫+已认出时）：第一帧
        /// 直接收；之后必须距上一收帧至少 0.4 秒，且位移够（房间 15cm/
        /// 物件 7cm）或朝向转够 10°，连拍的几乎同一帧进不来——compare 的
        /// “至少 2 帧支持”才真等于两个视角。满 120 帧自动停止对比。
        private func sampleRescan(frame: ARFrame) {
            guard field.isRescanning, field.contentVisible else { return }
            if let last = observations.last {
                guard frame.timestamp - last.timestamp >= 0.4 else { return }
                let moved = simd_length(Self.translation(frame.camera.transform)
                                        - Self.translation(last.cameraTransform))
                let turned = Self.forwardAngleDegrees(frame.camera.transform, last.cameraTransform)
                let moveThreshold: Float = field.scanMode == .object ? 0.07 : 0.15
                guard moved >= moveThreshold || turned >= 10 else { return }
            }
            // observation 本身再判跟踪正常+同帧深度拷贝，对不上跳过这一帧
            guard let observation = ARFieldMath.observation(from: frame) else { return }
            observations.append(observation)
            field.rescanFrameCount = observations.count
            if observations.count >= ARFieldMath.maximumObservations {
                stopRescan(auto: true)
            }
        }

        private static func translation(_ t: simd_float4x4) -> SIMD3<Float> {
            SIMD3<Float>(t.columns.3.x, t.columns.3.y, t.columns.3.z)
        }

        private static func forwardAngleDegrees(_ a: simd_float4x4, _ b: simd_float4x4) -> Float {
            func forward(_ t: simd_float4x4) -> SIMD3<Float> {
                -SIMD3<Float>(t.columns.2.x, t.columns.2.y, t.columns.2.z)
            }
            let dot = min(1, max(-1, simd_dot(forward(a), forward(b))))
            return acos(dot) * 180 / .pi
        }

        // MARK: 定时刷新 / 重定位判定

        private func setSavedStatus(_ newStatus: SavedScanLocationStatus) {
            guard newStatus != field.savedStatus else { return }
            field.savedStatus = newStatus
            field.contentVisible = newStatus.isRecognized
            applyState()
        }

        /// 重定位判定：只认重启后的新帧（refresh 已按时间戳下限和代数
        /// 挡过旧帧）。按 Apple 口径，带 initialWorldMap 重启后重定位期间
        /// 跟踪是 limited(.relocalizing)，认回保存地图后才回 normal，
        /// 认不出会长期停在 relocalizing——所以认出与否看跟踪状态本身。
        /// worldMappingStatus 不是成功条件：认回之后继续走动很容易是
        /// .extending（在已认回的地图上扩建），要求 .mapped 会让真机
        /// 长期不显示内容；它只作状态小字提示。
        ///
        /// 稳定门槛保留：跟踪 normal 要连续至少 8 个不重复帧、且首尾帧
        /// 时间戳跨度至少 0.5 秒才认出，挡启动瞬间的抖动（定时器约
        /// 15Hz 采样 currentFrame，8 帧约半秒）。relocalizing / 其他
        /// limited / notAvailable 一律隐藏全部内容并清稳定计数，复扫在途
        /// 的一并作废，恢复正常后重新走一遍稳定判定。
        private func evaluate(frame: ARFrame) {
            guard frame.timestamp != lastEvaluatedTimestamp else { return }
            lastEvaluatedTimestamp = frame.timestamp
            let hint = "建图状态：\(SharedARSession.worldMappingStatusText(frame.worldMappingStatus))（只作提示）"
            if hint != field.mappingHint { field.mappingHint = hint }
            switch frame.camera.trackingState {
            case .normal:
                if let normalSince {
                    normalFrameCount += 1
                    if normalFrameCount >= 8, frame.timestamp - normalSince >= 0.5 {
                        setSavedStatus(.recognized)
                    } else if !field.savedStatus.isRecognized {
                        setSavedStatus(.stabilizing)
                    }
                } else {
                    normalSince = frame.timestamp
                    normalFrameCount = 1
                    setSavedStatus(.stabilizing)
                }
            case .notAvailable:
                normalSince = nil
                normalFrameCount = 0
                invalidateRescan("复扫中跟踪丢了，这次复扫已作废，没有下结论；认出位置后请重新复扫")
                setSavedStatus(.unavailable("跟踪不可用，尚未认出位置"))
            case .limited(let reason):
                normalSince = nil
                normalFrameCount = 0
                invalidateRescan("复扫中跟踪丢了，这次复扫已作废，没有下结论；认出位置后请重新复扫")
                switch reason {
                case .initializing:
                    setSavedStatus(.starting)
                case .relocalizing:
                    setSavedStatus(.relocalizing)
                case .excessiveMotion:
                    setSavedStatus(.unavailable("尚未认出位置：移动太快，请停下后慢慢环视"))
                case .insufficientFeatures:
                    setSavedStatus(.unavailable("尚未认出位置：跟踪受限，画面特征不足或太暗，请回到扫描起点慢慢环视有纹理的区域"))
                @unknown default:
                    setSavedStatus(.unavailable("跟踪受限，尚未认出位置，请回到扫描起点慢慢环视"))
                }
            }
        }

        private func refresh() {
            guard isActive, let scn, scn.bounds.width > 0, scn.bounds.height > 0 else { return }
            if case .saved = source {
                guard let sessionToken else { return }
                // 会话被别处重置/接管（代数变了）：这页的坐标已经作废，
                // 隐藏全部内容、复扫作废，绝不继续拿别的会话的帧贴东西
                guard SharedARSession.shared.currentEpoch == sessionToken.epoch else {
                    normalSince = nil
                    normalFrameCount = 0
                    invalidateRescan("AR 会话已被重置，这次复扫已作废，没有下结论")
                    setSavedStatus(.unavailable("AR 会话已被重置，请关闭后重新打开这份扫描"))
                    return
                }
            }
            // 已保存页 validCurrentFrame 还挡重启前/重启瞬间的旧帧
            guard let frame = validCurrentFrame() else { return }
            if case .saved = source {
                evaluate(frame: frame)
                sampleRescan(frame: frame)
            }
            draw(frame: frame)
        }

        /// 同一帧：先画相机图，再按同帧位姿+内参摆模型相机（竖屏轴变换/
        /// scaledToFill 可见矩形/主点数学与照片比对严格同裁切那套，
        /// pickPoint 是它的逆；显示图先缩到视图像素，投影仍用原图宽高 +
        /// 原内参）。相机图没认出位置时也照常出（用户要靠它环视）。
        private func draw(frame: ARFrame) {
            guard let scn, let cameraNode else { return }
            if let imageView,
               let image = scaledLiveCameraImage(from: frame.capturedImage,
                                                 for: imageView, context: ciContext) {
                imageView.image = image
            }
            var t = frame.camera.transform
            let sensorRight = t.columns.0
            let sensorUp = t.columns.1
            t.columns.0 = sensorUp
            t.columns.1 = -sensorRight
            cameraNode.simdTransform = t
            guard let cam = cameraNode.camera else { return }
            let w = Float(CVPixelBufferGetWidth(frame.capturedImage))
            let h = Float(CVPixelBufferGetHeight(frame.capturedImage))
            guard w > 0, h > 0 else { return }
            let intr = frame.camera.intrinsics
            let pw = h, ph = w
            let fxP = intr.columns.1.y, fyP = intr.columns.0.x
            let cxP = h - intr.columns.2.y, cyP = intr.columns.2.x
            let viewport = scn.bounds.size
            let aspect = Float(viewport.width / viewport.height)
            var visW = pw, visH = ph
            if aspect < pw / ph { visW = ph * aspect } else { visH = pw / aspect }
            let x0 = (pw - visW) / 2, y0 = (ph - visH) / 2
            cam.fieldOfView = 60
            var m = simd_float4x4(cam.projectionTransform(withViewportSize: viewport))
            m.columns.0.x = 2 * fxP / visW
            m.columns.1.y = 2 * fyP / visH
            m.columns.2.x = -(2 * (cxP - x0) / visW - 1)
            m.columns.2.y = -(1 - 2 * (cyP - y0) / visH)
            cam.projectionTransform = SCNMatrix4(m)
        }
    }
}

// MARK: - AR 现场工具纯逻辑（测量选点 + 前后对比）
//
// 本节只有纯数学/算法，不碰界面、Coordinator 和共享会话：界面把同帧
// ARFrame、点选位置或复扫攒下的观察帧送进来，拿结果去画。坐标口径与
// MeshStore 稠密深度点云、ColorSampler 正向投影、AR 页竖屏投影严格一致：
//   相机坐标 +X 朝传感器右、+Y 朝上、-Z 朝正前方；深度 d 是沿光轴的距离；
//   cam.x = (u - cx) / fx * d，cam.y = -(v - cy) / fy * d，cam.z = -d
//   （u/v 是深度图连续坐标，像素中心取整数 + 0.5）；
//   world = cameraTransform * (cam, 1)；正向投影是它的逆运算。
// 深度图与 capturedImage 已对齐、同一视场，只是分辨率低，内参按宽高比
// 折算到深度图分辨率后存进 ARDepthObservation，后面不再需要原图尺寸。

/// 一帧复扫观察：同帧 sceneDepth 值拷贝 + 同帧相机位姿 + 深度图内参 +
/// 帧时间戳。深度、位姿、内参必须同帧——混帧等于拿上一刻的深度配这一刻
/// 的位姿，点全会偏。由 ARFieldMath.observation(from:) 生成最稳妥；
/// compare 对手工构造的观察也会再验一遍尺寸/内参/位姿，对不上整帧丢。
struct ARDepthObservation {
    let depth: PhotoDepthData
    let cameraTransform: simd_float4x4
    /// 深度图分辨率下的内参（不是 capturedImage 的原内参）
    let fx: Float
    let fy: Float
    let cx: Float
    let cy: Float
    let timestamp: TimeInterval
}

/// 前后对比结果。added/removed 是 5cm 体素质心（世界坐标，与旧扫描同一
/// ARWorldMap 坐标系），不是物体个数；只分新增/消失两类，挪动表现为
/// 原处消失 + 新处新增。isConclusive 为 false 时 added/removed 必为空，
/// message 说明差在哪（帧太少/复扫太少/覆盖太低等），界面不要画差异。
struct ARDifferenceOutcome {
    let added: [SIMD3<Float>]
    let removed: [SIMD3<Float>]
    /// 被真正观察到的旧体素 / 旧体素总数（0...1）。没扫到、被遮挡的
    /// 旧体素不算覆盖，更不算消失。
    let coverage: Double
    let oldVoxelCount: Int
    let observedOldVoxelCount: Int
    /// 复扫 5cm 体素总数（至少 1 帧看见过；新增判定另要求至少 2 帧支持）
    let newVoxelCount: Int
    /// 实际参与对比的帧数（验过、去过重复时间戳、封顶后的）
    let frameCount: Int
    let isConclusive: Bool
    let message: String
}

/// 两点测量结果（米）。heightDifference 带符号：b.y - a.y，正数是
/// 第二个点更高（ARKit 世界 +Y 朝上）；界面要绝对高差自己取 abs。
struct ARMeasurement {
    let straightDistance: Float
    let horizontalDistance: Float
    let heightDifference: Float
}

/// 点选失败原因。选点只认同帧激光雷达实测深度，绝不用平面/网格猜测，
/// 所以点在玻璃、黑面、边缘、量程外是会明确失败的，界面把
/// localizedDescription 直接给用户看即可。
enum ARFieldPickError: Error, LocalizedError {
    case invalidInput
    case trackingNotNormal
    case noDepth
    case lowConfidence
    case tooNear
    case tooFar
    case edgeAmbiguous

    var errorDescription: String? {
        switch self {
        case .invalidInput:
            return "点选位置或画面尺寸不对，请重新点一次"
        case .trackingNotNormal:
            return "跟踪还不稳定，等位置认准、画面稳住后再点"
        case .noDepth:
            return "这一点没有激光雷达深度（玻璃、黑面、镜面常见），换个位置点"
        case .lowConfidence:
            return "这一点深度置信度太低，换个位置点"
        case .tooNear:
            return "离得太近，退后一点再点"
        case .tooFar:
            return "离得太远，靠近一点再点"
        case .edgeAmbiguous:
            return "这一点在物体边缘上，深度分不清是哪一面，请点物体中间"
        }
    }
}

enum ARFieldMath {
    // MARK: 阈值（保守口径：宁可少报，不冤枉没扫到的地方）

    /// 深度可用下限（米），与 MeshStore 稠密点云一致；再近激光雷达不可信
    static let minimumDepth: Float = 0.2
    /// 对比量程上限（米），与扫描时一致：房间 5、物件 3。背景远到量程外
    /// 时拿不到自由空间证明，旧物不会被判消失（见 compare 限制说明）
    static let roomMaxDepth: Float = 5.0
    static let objectMaxDepth: Float = 3.0
    /// 点选邻域半径（深度像素）：中心 ±2 共 5x5。深度图典型 256x192，
    /// 2 像素约半度视角，够兜手指误差，又不至于够到远处的另一面
    static let pickRadius = 2
    /// 点选深度一致性：邻像素与锚点深度差在 max(5cm, 深度 3%) 内才算
    /// 同一面。5cm 兜激光雷达噪声和斜面在 5 像素内的深度变化；台阶小于
    /// 这个数的两面本来就分不清，不装能分
    static let pickConsistencyFloor: Float = 0.05
    static let pickConsistencyRatio: Float = 0.03
    /// 点选同面支持下限：锚点同面像素至少 3 个（中心本身高置信可例外，
    /// 护住椅腿这类细物）；孤零零一个中置信像素多半是边缘飞点
    static let pickMinimumSupport = 3

    /// 对比体素边长（米）：5cm。旧点先体素化再比，90 万点也压到万级
    static let differenceVoxelSize: Float = 0.05
    /// 新旧匹配半径（米）：12cm。兜 ARWorldMap 重定位几厘米误差 + 体素
    /// 质心抖动 + 深度噪声；代价是挪动/增减小于约 12cm 的变化看不出来
    static let matchRadius: Float = 0.12
    /// 新增支持下限：至少 2 帧看见过同一体素（调用方应按关键帧采样，
    /// 别把连拍的几乎同一帧灌进来，否则 2 帧不等于两个视角）
    static let minimumAddedSupport = 2
    /// 非孤立下限：26 邻域内至少 2 个同样有 2 帧支持的新体素。
    /// 2 而不是更多，是护住细长物（椅腿一列体素每个只有上下两个邻居）
    static let minimumAddedNeighbors = 2
    /// 消失证明下限：至少 2 帧自由空间证明，且从没被表面观察否决过
    static let minimumFreeSpaceFrames = 2
    /// 自由空间余量：实测深度比旧点远 max(12cm, 实测 6%) 以上才算
    /// 这条视线是空的（与 MeshStore 自由空间矛盾检查同一口径）
    static let freeSpaceMarginFloor: Float = 0.12
    static let freeSpaceMarginRatio: Float = 0.06
    /// 投影落点离深度图边缘至少 2 像素才作数，边缘深度最不可信
    static let projectionBorder = 2

    /// 有结论的最低门槛，任一不够就 isConclusive=false、差异清空：
    /// 帧至少 6、旧体素至少 20、复扫体素房间 200/物件 40（小茶壶
    /// 5cm 体素也就几十个，物件门槛不能按房间定）、覆盖率房间 20%/
    /// 物件 25%（只复扫了一小角就下全屋结论，新增会满屏误报）
    static let minimumCompareFrames = 6
    static let minimumOldVoxels = 20
    static let roomMinimumNewVoxels = 200
    static let objectMinimumNewVoxels = 40
    static let roomMinimumCoverage = 0.20
    static let objectMinimumCoverage = 0.25

    /// 有界护栏：旧点超 90 万等距抽到 90 万、观察帧超 120 等距抽到 120、
    /// 新体素封顶 25 万（5cm 体素 25 万已是大楼量级，正常房间远够不着）
    static let maximumOldPoints = 900_000
    static let maximumObservations = 120
    static let maximumNewVoxels = 250_000
    /// 世界坐标合理范围（米）：超出按坏点丢，也护住体素键 Int32 不溢出
    private static let maximumCoordinate: Float = 1_000

    // MARK: 观察帧

    /// 从一帧生成观察：跟踪必须正常（受限/重定位中的位姿不可信，拿来
    /// 对比会整片错位）、同帧 sceneDepth 拷贝成功、内参和位姿有限且
    /// 焦距为正，任一对不上返回 nil，调用方跳过这一帧即可。
    static func observation(from frame: ARFrame) -> ARDepthObservation? {
        guard case .normal = frame.camera.trackingState else { return nil }
        guard let depth = PhotoDepthData.capture(from: frame) else { return nil }
        let imageWidth = Float(CVPixelBufferGetWidth(frame.capturedImage))
        let imageHeight = Float(CVPixelBufferGetHeight(frame.capturedImage))
        guard imageWidth > 0, imageHeight > 0, frame.timestamp.isFinite else { return nil }
        let intr = frame.camera.intrinsics
        // 内参是 capturedImage 分辨率下的，按宽高比折算到深度图（同 MeshStore）
        let observation = ARDepthObservation(
            depth: depth,
            cameraTransform: frame.camera.transform,
            fx: intr.columns.0.x * Float(depth.width) / imageWidth,
            fy: intr.columns.1.y * Float(depth.height) / imageHeight,
            cx: intr.columns.2.x * Float(depth.width) / imageWidth,
            cy: intr.columns.2.y * Float(depth.height) / imageHeight,
            timestamp: frame.timestamp)
        return isValid(observation) ? observation : nil
    }

    // MARK: 测量选点

    /// 屏幕点选 -> 世界坐标。只用这一帧的 sceneDepth 实测深度，
    /// 绝不用平面检测/网格/历史点云猜测；点不准就明确失败。
    ///
    /// 映射公式（与 AR 页显示/投影严格互逆，改一处必须两处一起改）：
    /// 传感器横图 W x H，显示时顺时针转正成竖屏 pw=H、ph=W
    /// （CIImage .right；AR 页投影里 cxP = H - cy、cyP = cx 就是这一步）。
    /// scaleAspectFill 只显示居中可见矩形：aspect = 视口宽/高，
    /// aspect < pw/ph 时 visW = ph*aspect、visH = ph，否则 visH = pw/aspect、
    /// visW = pw；x0 = (pw-visW)/2，y0 = (ph-visH)/2。
    ///   竖屏连续坐标 xp = x0 + tap.x/视口宽*visW，yp = y0 + tap.y/视口高*visH
    ///   传感器连续坐标 xs = yp，ys = H - xp   （顺时针转正的逆）
    ///   深度图连续坐标 ud = xs*深度宽/W，vd = ys*深度高/H
    /// 显示图被等比缩小过不影响：宽高比不变，这里全按原图尺寸算。
    /// 前提：tap/viewport 是相机图那个视图自己的坐标（图铺满视图、
    /// scaleAspectFill、竖屏），界面别把带安全区偏移的坐标直接送进来。
    ///
    /// 邻域规则（不跨边缘乱吸附）：只看中心 ±2 像素。
    /// 中心像素可信（置信 >=1、深度有限）就以它为锚、绝不换到别的面，
    /// 太近/太远也照实报；深度取同面像素（差在 max(5cm,3%) 内）的中位数
    /// 去噪，射线仍过锚点像素中心。中心不可信才退到离点选最近的可信
    /// 像素；最近的几个像素（距离差 0.25 像素内）深度互相矛盾，说明正
    /// 点在边缘上，直接失败让用户点中间。同面支持少于 3 个也失败
    /// （中心本身高置信例外，护细物）。
    static func pickPoint(frame: ARFrame, tap: CGPoint, viewport: CGSize,
                          maxDepth: Float) -> Result<SIMD3<Float>, ARFieldPickError> {
        guard viewport.width > 0, viewport.height > 0,
              viewport.width.isFinite, viewport.height.isFinite,
              tap.x.isFinite, tap.y.isFinite,
              tap.x >= 0, tap.x <= viewport.width,
              tap.y >= 0, tap.y <= viewport.height,
              maxDepth.isFinite, maxDepth > minimumDepth
        else { return .failure(.invalidInput) }
        guard case .normal = frame.camera.trackingState else {
            return .failure(.trackingNotNormal)
        }
        guard let observation = observation(from: frame) else { return .failure(.noDepth) }
        let imageWidth = Float(CVPixelBufferGetWidth(frame.capturedImage))
        let imageHeight = Float(CVPixelBufferGetHeight(frame.capturedImage))
        guard imageWidth > 0, imageHeight > 0 else { return .failure(.noDepth) }
        let depth = observation.depth

        // scaleAspectFill 可见矩形（竖屏图坐标），公式见上
        let pw = imageHeight
        let ph = imageWidth
        let aspect = Float(viewport.width / viewport.height)
        var visW = pw
        var visH = ph
        if aspect < pw / ph { visW = ph * aspect } else { visH = pw / aspect }
        let x0 = (pw - visW) / 2
        let y0 = (ph - visH) / 2
        let xp = x0 + Float(tap.x / viewport.width) * visW
        let yp = y0 + Float(tap.y / viewport.height) * visH
        let ud = yp * Float(depth.width) / imageWidth
        let vd = (imageHeight - xp) * Float(depth.height) / imageHeight
        guard ud.isFinite, vd.isFinite else { return .failure(.invalidInput) }
        // 点在视口最边缘时连续坐标可能恰好等于宽/高，钳回最后一个像素
        let centerU = Swift.min(depth.width - 1, Swift.max(0, Int(ud.rounded(.down))))
        let centerV = Swift.min(depth.height - 1, Swift.max(0, Int(vd.rounded(.down))))

        struct Candidate {
            let u: Int
            let v: Int
            let depth: Float
            let confidence: UInt8
            let distance: Float   // 像素中心到点选连续坐标的距离（深度像素）
        }
        var candidates: [Candidate] = []
        var sawLowConfidenceDepth = false
        for v in Swift.max(0, centerV - pickRadius)...Swift.min(depth.height - 1, centerV + pickRadius) {
            for u in Swift.max(0, centerU - pickRadius)...Swift.min(depth.width - 1, centerU + pickRadius) {
                let index = v * depth.width + u
                let value = depth.values[index]
                guard value.isFinite, value > 0 else { continue }
                guard depth.confidences[index] >= 1 else {
                    sawLowConfidenceDepth = true
                    continue
                }
                let du = Float(u) + 0.5 - ud
                let dv = Float(v) + 0.5 - vd
                candidates.append(Candidate(u: u, v: v, depth: value,
                                            confidence: depth.confidences[index],
                                            distance: (du * du + dv * dv).squareRoot()))
            }
        }
        guard !candidates.isEmpty else {
            return .failure(sawLowConfidenceDepth ? .lowConfidence : .noDepth)
        }

        let anchor: Candidate
        let anchorIsCenter: Bool
        if let center = candidates.first(where: { $0.u == centerU && $0.v == centerV }) {
            // 中心可信就认中心：邻居再多也不把点吸到旁边的面上去
            anchor = center
            anchorIsCenter = true
        } else {
            let nearest = candidates.map(\.distance).min() ?? 0
            let contenders = candidates.filter { $0.distance <= nearest + 0.25 }
            let depths = contenders.map(\.depth)
            if let low = depths.min(), let high = depths.max(),
               high - low > pickConsistency(for: low) {
                return .failure(.edgeAmbiguous)
            }
            // 距离近者优先，其次置信高者，再按行列定序，结果确定
            anchor = contenders.sorted {
                if $0.distance != $1.distance { return $0.distance < $1.distance }
                if $0.confidence != $1.confidence { return $0.confidence > $1.confidence }
                if $0.v != $1.v { return $0.v < $1.v }
                return $0.u < $1.u
            }[0]
            anchorIsCenter = false
        }
        guard anchor.depth >= minimumDepth else { return .failure(.tooNear) }
        guard anchor.depth <= maxDepth else { return .failure(.tooFar) }

        let tolerance = pickConsistency(for: anchor.depth)
        let inliers = candidates.filter {
            $0.depth >= minimumDepth && $0.depth <= maxDepth
                && abs($0.depth - anchor.depth) <= tolerance
        }
        guard inliers.count >= pickMinimumSupport
                || (anchorIsCenter && anchor.confidence >= 2)
        else { return .failure(.edgeAmbiguous) }
        let sortedDepths = inliers.map(\.depth).sorted()
        let median = sortedDepths.count % 2 == 1
            ? sortedDepths[sortedDepths.count / 2]
            : (sortedDepths[sortedDepths.count / 2 - 1] + sortedDepths[sortedDepths.count / 2]) / 2
        return .success(unproject(observation, u: Float(anchor.u) + 0.5,
                                  v: Float(anchor.v) + 0.5, depth: median))
    }

    private static func pickConsistency(for depth: Float) -> Float {
        Swift.max(pickConsistencyFloor, depth * pickConsistencyRatio)
    }

    /// 两点距离：直线 / 水平（XZ 平面）/ 带符号高差（b.y - a.y），单位米
    static func measurement(a: SIMD3<Float>, b: SIMD3<Float>) -> ARMeasurement {
        let d = b - a
        return ARMeasurement(
            straightDistance: simd_length(d),
            horizontalDistance: (d.x * d.x + d.z * d.z).squareRoot(),
            heightDifference: d.y)
    }

    // MARK: 前后对比

    /// 同一 ARWorldMap 坐标系下，旧点云 vs 复扫观察帧，只分新增/消失。
    /// 后台线程可直接调（纯计算、无共享状态）；确定性：帧按时间戳排序、
    /// 输出按体素键排序，同输入必同输出；有界：旧点/帧数/新体素都封顶，
    /// 邻域查询走空间哈希，没有新旧全配对。
    ///
    /// 语义（最要紧的一条）：只比真正观察到的区域。没扫到、被遮挡
    /// （实测明显更近）、深度不可信的旧体素，绝不判消失，只是不算覆盖。
    /// - 旧点 5cm 体素化（质心）；复扫逐帧深度反投影、5cm 体素化，
    ///   一帧对一个体素只算一次支持。
    /// - 匹配：新旧质心距 <=12cm 算同一处还在（空间哈希查 27 格）。
    /// - 新增：至少 2 帧支持、12cm 内没有旧体素、26 邻域至少 2 个同样
    ///   有支持的新体素（非孤立）。注意旧扫描当时没扫到的区域，复扫
    ///   扫到了也会算新增——这是数据本身分不清的，界面文案别说死。
    /// - 消失：无新点匹配，且至少 2 帧自由空间证明（投影到复扫深度图，
    ///   中心像素高置信、实测比旧点远 max(12cm,6%) 以上、8 个邻像素
    ///   都没有接近旧点深度的表面），且没有任何一帧表面观察否决
    ///   （实测与旧点接近，或邻像素有接近的表面）。
    /// - 覆盖率 =（匹配 + 表面观察 + 至少 1 帧自由空间观察）/ 旧体素。
    /// - 帧/复扫/覆盖任一不够门槛：isConclusive=false、差异清空、
    ///   message 说清差在哪；覆盖率等计数照常给（能算多少算多少）。
    ///
    /// 性能：匹配过的新旧体素不再投影；只有未匹配旧体素逐帧投影，
    /// 一旦被表面观察否决就早退。最坏情况（复扫与旧扫描几乎不重叠）
    /// 是旧体素 x 120 帧的矩阵乘法，万级体素在后台是秒级。
    static func compare(oldPoints: [SIMD3<Float>],
                        observations: [ARDepthObservation],
                        mode: ScanMode) -> ARDifferenceOutcome {
        let isObject = mode == .object
        let maxDepth = isObject ? objectMaxDepth : roomMaxDepth
        let frames = preparedFrames(observations)
        let oldVoxels = voxelizeOld(oldPoints)

        func outcome(added: [SIMD3<Float>] = [], removed: [SIMD3<Float>] = [],
                     observed: Int = 0, newCount: Int = 0,
                     conclusive: Bool = false, message: String) -> ARDifferenceOutcome {
            ARDifferenceOutcome(
                added: added, removed: removed,
                coverage: oldVoxels.isEmpty ? 0 : Double(observed) / Double(oldVoxels.count),
                oldVoxelCount: oldVoxels.count,
                observedOldVoxelCount: observed,
                newVoxelCount: newCount,
                frameCount: frames.count,
                isConclusive: conclusive, message: message)
        }
        guard !oldVoxels.isEmpty else {
            return outcome(message: "旧扫描没有可用点云，没法对比")
        }
        guard !frames.isEmpty else {
            return outcome(message: "还没有复扫到可用画面，请认出位置后慢慢环视复扫")
        }

        let newVoxels = voxelizeNew(frames: frames, maxDepth: maxDepth)
        let oldIndex = spatialIndex(Array(oldVoxels.values))
        let newIndex = spatialIndex(newVoxels.values.map(\.centroid))
        let supportedKeys = Set(newVoxels.filter { $0.value.supportCount >= minimumAddedSupport }.keys)

        // 新增候选（门槛不够时整份丢弃，这里先算出来）
        var added: [SIMD3<Float>] = []
        for key in sortedKeys(newVoxels) where supportedKeys.contains(key) {
            guard let voxel = newVoxels[key] else { continue }
            guard !contains(oldIndex, within: matchRadius, of: voxel.centroid) else { continue }
            var neighbors = 0
            for dx in Int32(-1)...Int32(1) {
                for dy in Int32(-1)...Int32(1) {
                    for dz in Int32(-1)...Int32(1) where !(dx == 0 && dy == 0 && dz == 0) {
                        if supportedKeys.contains(key &+ SIMD3<Int32>(dx, dy, dz)) {
                            neighbors += 1
                        }
                    }
                }
            }
            if neighbors >= minimumAddedNeighbors { added.append(voxel.centroid) }
        }

        // 旧体素逐个定性：匹配的直接算覆盖；未匹配的逐帧投影找
        // 表面观察（否决消失、早退）或自由空间证明
        let viewMatrices = frames.map { simd_inverse($0.cameraTransform) }
        var removed: [SIMD3<Float>] = []
        var observedCount = 0
        for key in sortedKeys(oldVoxels) {
            guard let point = oldVoxels[key] else { continue }
            if contains(newIndex, within: matchRadius, of: point) {
                observedCount += 1
                continue
            }
            var surfaceObserved = false
            var freeSpaceFrames = 0
            for (frame, viewMatrix) in zip(frames, viewMatrices) {
                switch observe(point, in: frame, viewMatrix: viewMatrix, maxDepth: maxDepth) {
                case .surface:
                    surfaceObserved = true
                case .freeSpace:
                    freeSpaceFrames += 1
                case .unobserved:
                    break
                }
                if surfaceObserved { break }   // 还在，不用再看后面的帧
            }
            if surfaceObserved || freeSpaceFrames > 0 { observedCount += 1 }
            if !surfaceObserved, freeSpaceFrames >= minimumFreeSpaceFrames {
                removed.append(point)
            }
        }

        let coverage = Double(observedCount) / Double(oldVoxels.count)
        let minimumNew = isObject ? objectMinimumNewVoxels : roomMinimumNewVoxels
        let minimumCoverage = isObject ? objectMinimumCoverage : roomMinimumCoverage
        var reasons: [String] = []
        if frames.count < minimumCompareFrames {
            reasons.append("复扫画面太少（\(frames.count) 帧，至少要 \(minimumCompareFrames) 帧）")
        }
        if oldVoxels.count < minimumOldVoxels {
            reasons.append("旧扫描点云太少")
        }
        if newVoxels.count < minimumNew {
            reasons.append("复扫到的范围太小")
        }
        if coverage < minimumCoverage {
            reasons.append(String(format: "只复扫到旧扫描的 %.0f%%，至少要 %.0f%%",
                                  coverage * 100, minimumCoverage * 100))
        }
        guard reasons.isEmpty else {
            return outcome(observed: observedCount, newCount: newVoxels.count,
                           message: "还不能下结论：" + reasons.joined(separator: "；")
                               + "。请回到旧扫描的区域慢慢多扫一会儿")
        }
        return outcome(
            added: added, removed: removed,
            observed: observedCount, newCount: newVoxels.count, conclusive: true,
            message: String(format: "对比完成：覆盖旧扫描 %.0f%%，新增 %d 个 5 厘米体素，消失 %d 个。没复扫到的区域不算消失；挪动过的东西会显示为原处消失、新处新增",
                            coverage * 100, added.count, removed.count))
    }

    /// 一帧对一个旧点的观察结论。unobserved 包括：在相机背后/画面外/
    /// 量程外、深度缺失或置信太低、被更近的东西遮挡——这些都证明不了
    /// 旧点不在了。
    private enum PointObservation { case surface, freeSpace, unobserved }

    private static func observe(_ point: SIMD3<Float>, in frame: ARDepthObservation,
                                viewMatrix: simd_float4x4, maxDepth: Float) -> PointObservation {
        let cam = viewMatrix * SIMD4<Float>(point, 1.0)
        let pointDepth = -cam.z
        guard pointDepth.isFinite, pointDepth >= minimumDepth, pointDepth <= maxDepth
        else { return .unobserved }
        let depth = frame.depth
        // 正向投影与反投影互逆；Float 坐标先判界再 floor（同 ColorSampler）
        guard let u = ColorSampler.pixelIndex(frame.fx * cam.x / pointDepth + frame.cx,
                                              count: depth.width),
              let v = ColorSampler.pixelIndex(frame.cy - frame.fy * cam.y / pointDepth,
                                              count: depth.height),
              u >= projectionBorder, u < depth.width - projectionBorder,
              v >= projectionBorder, v < depth.height - projectionBorder
        else { return .unobserved }
        let index = v * depth.width + u
        let measured = depth.values[index]
        guard depth.confidences[index] >= 1, measured.isFinite,
              measured >= minimumDepth, measured <= maxDepth
        else { return .unobserved }
        let margin = Swift.max(freeSpaceMarginFloor, measured * freeSpaceMarginRatio)
        if abs(measured - pointDepth) <= margin { return .surface }
        // 实测明显更近 = 被遮挡，什么都证明不了
        guard measured - pointDepth > margin else { return .unobserved }
        // 邻像素有接近旧点深度的表面：多半是边缘真点投影偏了一像素，
        // 按还在算（否决消失），不冤枉它
        for nv in (v - 1)...(v + 1) {
            for nu in (u - 1)...(u + 1) where !(nu == u && nv == v) {
                let nIndex = nv * depth.width + nu
                let value = depth.values[nIndex]
                if depth.confidences[nIndex] >= 1, value.isFinite,
                   abs(value - pointDepth) <= margin {
                    return .surface
                }
            }
        }
        // 自由空间证明要中心像素高置信；中置信的远深度不作数
        return depth.confidences[index] >= 2 ? .freeSpace : .unobserved
    }

    // MARK: 体素化 / 空间哈希

    private struct NewVoxel {
        var centroidSum = SIMD3<Float>(repeating: 0)   // 各帧质心之和，帧间等权
        var supportCount = 0
        var centroid: SIMD3<Float> { centroidSum / Float(Swift.max(1, supportCount)) }
    }

    /// 旧点 5cm 体素化成质心。坏点（非有限/坐标离谱）丢；超 90 万
    /// 等距抽样（不是整数步长，抽满上限），结果确定。
    private static func voxelizeOld(_ points: [SIMD3<Float>]) -> [SIMD3<Int32>: SIMD3<Float>] {
        var sums: [SIMD3<Int32>: (sum: SIMD3<Float>, count: Int)] = [:]
        func ingest(_ point: SIMD3<Float>) {
            guard isUsable(point) else { return }
            let key = voxelKey(point, size: differenceVoxelSize)
            var entry = sums[key] ?? (SIMD3<Float>(repeating: 0), 0)
            entry.sum += point
            entry.count += 1
            sums[key] = entry
        }
        if points.count > maximumOldPoints {
            for i in 0..<maximumOldPoints {
                ingest(points[Int(Int64(i) * Int64(points.count) / Int64(maximumOldPoints))])
            }
        } else {
            for point in points { ingest(point) }
        }
        return sums.mapValues { $0.sum / Float($0.count) }
    }

    /// 复扫逐帧反投影体素化：同帧同体素先聚合（一帧只算一次支持，
    /// 近处一个体素落几十个像素也不能一帧洗白），帧间质心等权平均。
    /// 步长 2（深度图异常大时 4）：3 米处像素间距约 1.2cm，步长 2
    /// 仍密于 5cm 体素，不漏体素。只收中/高置信、量程内深度。
    private static func voxelizeNew(frames: [ARDepthObservation],
                                    maxDepth: Float) -> [SIMD3<Int32>: NewVoxel] {
        var voxels: [SIMD3<Int32>: NewVoxel] = [:]
        for frame in frames {
            let depth = frame.depth
            let step = depth.width * depth.height > 100_000 ? 4 : 2
            var frameSums: [SIMD3<Int32>: (sum: SIMD3<Float>, count: Int)] = [:]
            var v = 0
            while v < depth.height {
                var u = 0
                while u < depth.width {
                    defer { u += step }
                    let index = v * depth.width + u
                    guard depth.confidences[index] >= 1 else { continue }
                    let value = depth.values[index]
                    guard value.isFinite, value >= minimumDepth, value <= maxDepth else { continue }
                    let world = unproject(frame, u: Float(u) + 0.5,
                                          v: Float(v) + 0.5, depth: value)
                    guard isUsable(world) else { continue }
                    let key = voxelKey(world, size: differenceVoxelSize)
                    var entry = frameSums[key] ?? (SIMD3<Float>(repeating: 0), 0)
                    entry.sum += world
                    entry.count += 1
                    frameSums[key] = entry
                }
                v += step
            }
            // 按键排序再合并：封顶时留哪些体素也确定，不看字典迭代顺序
            for key in sortedKeys(frameSums) {
                guard let entry = frameSums[key] else { continue }
                if voxels[key] == nil, voxels.count >= maximumNewVoxels { continue }
                var voxel = voxels[key] ?? NewVoxel()
                voxel.centroidSum += entry.sum / Float(entry.count)
                voxel.supportCount += 1
                voxels[key] = voxel
            }
        }
        return voxels
    }

    /// 空间哈希：格边长 = 匹配半径，查半径内有没有点只需看 27 格。
    /// 新旧各建一份，匹配判定不用全配对。
    private static func spatialIndex(_ points: [SIMD3<Float>]) -> [SIMD3<Int32>: [SIMD3<Float>]] {
        var index: [SIMD3<Int32>: [SIMD3<Float>]] = [:]
        for point in points {
            index[voxelKey(point, size: matchRadius), default: []].append(point)
        }
        return index
    }

    private static func contains(_ index: [SIMD3<Int32>: [SIMD3<Float>]],
                                 within radius: Float, of point: SIMD3<Float>) -> Bool {
        let center = voxelKey(point, size: matchRadius)
        let radiusSquared = radius * radius
        for dx in Int32(-1)...Int32(1) {
            for dy in Int32(-1)...Int32(1) {
                for dz in Int32(-1)...Int32(1) {
                    guard let bucket = index[center &+ SIMD3<Int32>(dx, dy, dz)] else { continue }
                    for candidate in bucket
                    where simd_length_squared(candidate - point) <= radiusSquared {
                        return true
                    }
                }
            }
        }
        return false
    }

    // MARK: 共用小件

    /// 深度图连续坐标 + 深度 -> 世界坐标（公式见本节开头）
    /// YOLO 识别落点共用同一反投影公式（ScannerView），故非 private
    static func unproject(_ observation: ARDepthObservation,
                                  u: Float, v: Float, depth: Float) -> SIMD3<Float> {
        let cam = SIMD3<Float>((u - observation.cx) / observation.fx * depth,
                               -(v - observation.cy) / observation.fy * depth,
                               -depth)
        let world = observation.cameraTransform * SIMD4<Float>(cam, 1.0)
        return SIMD3<Float>(world.x, world.y, world.z)
    }

    /// 观察帧整理：丢坏帧、按时间戳排序、同时间戳只留第一帧、
    /// 超 120 帧等距抽满 120（保住时间跨度，不是只留开头）
    private static func preparedFrames(_ observations: [ARDepthObservation]) -> [ARDepthObservation] {
        var frames: [ARDepthObservation] = []
        for observation in observations.filter({ isValid($0) }).sorted(by: { $0.timestamp < $1.timestamp }) {
            if frames.last?.timestamp != observation.timestamp { frames.append(observation) }
        }
        guard frames.count > maximumObservations else { return frames }
        return (0..<maximumObservations).map {
            frames[Int(Int64($0) * Int64(frames.count) / Int64(maximumObservations))]
        }
    }

    private static func isValid(_ observation: ARDepthObservation) -> Bool {
        let depth = observation.depth
        guard depth.width > 0, depth.height > 0,
              depth.width <= 2_048, depth.height <= 2_048,
              depth.values.count == depth.width * depth.height,
              depth.confidences.count == depth.width * depth.height,
              observation.fx.isFinite, observation.fx > 0,
              observation.fy.isFinite, observation.fy > 0,
              observation.cx.isFinite, observation.cy.isFinite,
              observation.timestamp.isFinite
        else { return false }
        let t = observation.cameraTransform
        return [t.columns.0, t.columns.1, t.columns.2, t.columns.3].allSatisfy {
            $0.x.isFinite && $0.y.isFinite && $0.z.isFinite && $0.w.isFinite
        }
    }

    private static func isUsable(_ point: SIMD3<Float>) -> Bool {
        point.x.isFinite && point.y.isFinite && point.z.isFinite
            && abs(point.x) <= maximumCoordinate
            && abs(point.y) <= maximumCoordinate
            && abs(point.z) <= maximumCoordinate
    }

    private static func voxelKey(_ point: SIMD3<Float>, size: Float) -> SIMD3<Int32> {
        SIMD3<Int32>(Int32((point.x / size).rounded(.down)),
                     Int32((point.y / size).rounded(.down)),
                     Int32((point.z / size).rounded(.down)))
    }

    /// 体素键定序（字典迭代顺序每轮运行都可能不同，输出/封顶不能靠它）
    private static func sortedKeys<Value>(_ dictionary: [SIMD3<Int32>: Value]) -> [SIMD3<Int32>] {
        dictionary.keys.sorted {
            if $0.x != $1.x { return $0.x < $1.x }
            if $0.y != $1.y { return $0.y < $1.y }
            return $0.z < $1.z
        }
    }
}
