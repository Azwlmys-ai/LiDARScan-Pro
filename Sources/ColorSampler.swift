import ARKit
import CoreImage
import simd
import UIKit

/// 颜色采样：把每个世界坐标顶点投影回相机画面，取该像素的 RGB。
/// P5 修法：投影按内参直接算对——相机坐标 +Y 朝上、图像像素 y 朝下，
/// 所以 py = cy - fy * cam.y / (-cam.z)（之前符号反了，又靠行翻转抵消，
/// 两处错误叠在一起碰巧对上）；CIContext.render(toBitmap:) 输出的
/// 第 0 行就是图片顶行，不用再翻转。
enum ColorSampler {
    /// T9：投影坐标先留 Float 判界，再 floor + clamp 成像素下标。
    /// 旧写法直接 Int(...) 是向零截断：-0.5 会变成 0，画面外半个像素的点
    /// 被当成边缘像素取色。判界必须在 clamp 之前——先 clamp 再判界等于
    /// 把画面外所有点都钳到边缘串色；clamp 只兜浮点边界（恰好贴边之类）。
    /// 坐标不在 [0, count) 内返回 nil（调用方保留原色/灰色）。
    static func pixelIndex(_ value: Float, count: Int) -> Int? {
        guard count > 0, value.isFinite, value >= 0, value < Float(count) else { return nil }
        return min(count - 1, max(0, Int(value.rounded(.down))))
    }

    /// 一帧的颜色源：BGRA 字节 + 内参 + 视图矩阵，渲染一次、反复取色。
    /// MeshStore 每帧只建一个，upsert 里所有顶点共用，不用每顶点重渲染整图。
    struct ColorSource {
        let bgra: [UInt8]
        let width: Int
        let height: Int
        let viewMatrix: simd_float4x4
        let intrinsics: simd_float3x3

        /// 世界坐标顶点取色；投影不到画面内或在相机背后返回 nil（调用方填灰色）
        func color(for world: SIMD3<Float>) -> SIMD3<UInt8>? {
            let cam = viewMatrix * SIMD4<Float>(world, 1.0)
            guard cam.z < -0.01 else { return nil }
            let fx = intrinsics.columns.0.x
            let fy = intrinsics.columns.1.y
            let cx = intrinsics.columns.2.x
            let cy = intrinsics.columns.2.y
            // 公式不变，只改取整：Float 坐标判界后 floor/clamp（见 pixelIndex）
            guard let px = ColorSampler.pixelIndex(fx * cam.x / -cam.z + cx, count: width),
                  // P5：相机 +Y 朝上、像素 y 朝下，py = cy - fy * cam.y / (-cam.z)；
                  // render(toBitmap:) 第 0 行就是顶行，直接用 py 当行号，不翻转
                  let py = ColorSampler.pixelIndex(cy - fy * cam.y / -cam.z, count: height)
            else { return nil }
            let offset = (py * width + px) * 4
            return SIMD3<UInt8>(bgra[offset + 2], bgra[offset + 1], bgra[offset])
        }

        /// 按归一化坐标取色（稠密深度点云同帧取色用）：ARKit 的 sceneDepth
        /// 深度图与 capturedImage 已对齐、同一视场，只是分辨率不同，
        /// 所以深度像素的 (u/宽, v/高) 直接对应照片同一位置。
        /// 颜色和深度来自同一帧同一像素，天然没有遮挡串色。
        func color(u: Float, v: Float) -> SIMD3<UInt8> {
            let px = min(width - 1, max(0, Int((u * Float(width)).rounded(.down))))
            let py = min(height - 1, max(0, Int((v * Float(height)).rounded(.down))))
            let offset = (py * width + px) * 4
            return SIMD3<UInt8>(bgra[offset + 2], bgra[offset + 1], bgra[offset])
        }
    }

    /// P6：先把图缩小到长边 960 再渲染（着色精度够用，省内存省时间）；
    /// fx、fy、cx、cy 按同一比例缩放，width、height 用缩小后的尺寸。
    static func makeSource(from frame: ARFrame,
                           cameraTransform: simd_float4x4? = nil) -> ColorSource? {
        let pixelBuffer = frame.capturedImage
        let fullWidth = CVPixelBufferGetWidth(pixelBuffer)
        let fullHeight = CVPixelBufferGetHeight(pixelBuffer)
        let longEdge = max(fullWidth, fullHeight)
        let scale: CGFloat = longEdge > 960 ? 960 / CGFloat(longEdge) : 1.0
        guard let (bgra, width, height) = bgraBuffer(from: pixelBuffer, scale: scale) else { return nil }
        var intrinsics = frame.camera.intrinsics
        let s = Float(scale)
        intrinsics.columns.0.x *= s
        intrinsics.columns.1.y *= s
        intrinsics.columns.2.x *= s
        intrinsics.columns.2.y *= s
        return ColorSource(
            bgra: bgra,
            width: width,
            height: height,
            // cameraTransform 是校正后位姿（重定位跳变修正，见 MeshStore）；
            // 顶点都在校正坐标系，投影必须用校正位姿，否则跳变后串色
            viewMatrix: simd_inverse(cameraTransform ?? frame.camera.transform),
            intrinsics: intrinsics
        )
    }

    /// 导出 / 3D 模型用：用一帧给全部顶点着色（没进画面的填灰色）。
    /// 想要多帧累积的颜色，走 MeshStore.colors(for:)（按位置缓存，扫描中逐步攒）。
    static func sampleColors(for vertices: [SIMD3<Float>], frame: ARFrame?) -> [SIMD3<UInt8>] {
        guard let frame = frame, let source = makeSource(from: frame) else {
            return Array(repeating: SIMD3<UInt8>(128, 128, 128), count: vertices.count)
        }
        return vertices.map { source.color(for: $0) ?? SIMD3<UInt8>(128, 128, 128) }
    }

    /// capturedImage 是 YCbCr 双平面格式，先用 CoreImage 一次性转成 BGRA 字节数组。
    /// 注意：CIContext.render(toBitmap:) 输出的第 0 行是图片顶行（P5）。
    /// CIContext 全 App 共用一个（新建很贵，扫描中每帧都渲染不能每次都建）。
    private static let sharedContext = CIContext()

    /// 帧图转 BGRA：scale < 1 时先按比例缩小再渲染（P6，长边缩到 960）。
    /// 返回字节 + 缩小后的宽高（和 ColorSource 里的 width/height 一致）。
    private static func bgraBuffer(from pixelBuffer: CVPixelBuffer, scale: CGFloat) -> (bytes: [UInt8], width: Int, height: Int)? {
        var ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        if scale != 1.0 {
            ciImage = ciImage.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        }
        let width = Int((CGFloat(CVPixelBufferGetWidth(pixelBuffer)) * scale).rounded())
        let height = Int((CGFloat(CVPixelBufferGetHeight(pixelBuffer)) * scale).rounded())
        guard width > 0, height > 0 else { return nil }
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        sharedContext.render(ciImage, toBitmap: &bytes, rowBytes: width * 4,
                             bounds: CGRect(x: 0, y: 0, width: width, height: height),
                             format: .BGRA8, colorSpace: CGColorSpaceCreateDeviceRGB())
        return (bytes, width, height)
    }

    // MARK: - v2：用一张指定照片（带拍照位姿 + 内参 + 同帧深度）给顶点着色——叠加导出用

    /// T9 照片着色：只给「这张照片当时真看见」的点换照片色，其余一律保留 fallback
    /// （扫描时攒的颜色），不再填灰、更不串色。稠密点云和网格顶点都走这一个函数。
    ///
    /// - fallback 必须与 vertices 同长（稠密传 dense.colors，网格传
    ///   meshStore.colors(for:)）；万一不等长，缺的位置填灰、多的截掉，绝不越界。
    /// - 照片没有可用深度（photo.depth == nil）：直接全部保留 fallback、
    ///   photoHits = 0。没深度就分不清「点在照片里」和「点被墙挡住只是投影
    ///   落在墙上」，宁可一张照片色都不贴，也不静默串色；调用方要把这事
    ///   明说给用户（见 PhotoMatchView.exportPackage）。
    /// - 逐点保留 fallback 的情形：相机背后 / 投影在画面外 / 深度置信度 < 1 /
    ///   深度无效（非有限或 <= 0）/ 点比照片深度远超过容差（被挡住）/
    ///   点比照片深度近超过容差（照片里那个像素是后面的东西，点本身当时
    ///   不在那个位置或深度图没打到它，贴过去一样是串色）。
    ///
    /// 容差公式：tolerance = max(0.08, d * 0.04)，d 是照片深度（米），
    /// 点深（-cam.z，与深度图同为光轴方向距离，不是欧氏距离）落在
    /// [d - tolerance, d + tolerance] 内才算同一个表面。
    /// 8 cm 下限兜近处：稠密体素 0.5/1 cm、粗网格平滑挪位、位姿漂移、
    /// 深度图低分辨率（一格盖照片几十像素）叠起来，近处也要几厘米；
    /// 4% 让容差随距离放宽（2 m 处正好接上 8 cm，5 m 处 20 cm），因为
    /// 激光雷达噪声、位姿误差折到深度上都随距离长。代价：贴着墙 8 cm
    /// 以内的薄物件、边缘混合像素仍可能少量串色，这是容差换命中率的取舍。
    ///
    /// 返回 (colors, photoHits)：photoHits 是真换上照片色的点数，
    /// 调用方拿它报「照片着色 N 点 / 共 M 点」。
    static func sampleColors(for vertices: [SIMD3<Float>], fallback: [SIMD3<UInt8>],
                             photo: PhotoSample) -> (colors: [SIMD3<UInt8>], photoHits: Int) {
        var colors: [SIMD3<UInt8>]
        if fallback.count == vertices.count {
            colors = fallback
        } else {
            colors = (0..<vertices.count).map {
                $0 < fallback.count ? fallback[$0] : SIMD3<UInt8>(128, 128, 128)
            }
        }
        // 无深度：全部保留扫描色，连 JPEG 都不用解
        guard let depth = photo.depth else { return (colors, 0) }
        let (depthCount, depthOverflow) = depth.width.multipliedReportingOverflow(by: depth.height)
        guard depth.width > 0, depth.height > 0, !depthOverflow,
              depth.values.count == depthCount, depth.confidences.count == depthCount
        else { return (colors, 0) }
        let width = Int(photo.imageSize.width)
        let height = Int(photo.imageSize.height)
        // JPEG 解出来的尺寸必须和拍照时记的 imageSize 一字不差，
        // 不然内参投影和字节行宽对不上，整张会错位取色
        guard width > 0, height > 0,
              let decoded = bgraBuffer(fromJPEGData: photo.imageData),
              decoded.width == width, decoded.height == height,
              decoded.bytes.count >= width * height * 4
        else { return (colors, 0) }
        let bgra = decoded.bytes
        // 内参：fx、fy、cx、cy（公式与帧版完全一致，不推翻竖屏轴/内参投影）
        let fx = photo.intrinsics.columns.0.x
        let fy = photo.intrinsics.columns.1.y
        let cx = photo.intrinsics.columns.2.x
        let cy = photo.intrinsics.columns.2.y
        guard fx > 0, fy > 0 else { return (colors, 0) }
        let viewMatrix = simd_inverse(photo.transform)
        var photoHits = 0
        for i in vertices.indices {
            let cam = viewMatrix * SIMD4<Float>(vertices[i], 1.0)
            // 相机朝向 -Z：前方点的 z 为负；z >= -0.01 在相机背后或贴着镜头
            guard cam.z < -0.01 else { continue }
            let pointDepth = -cam.z
            guard pointDepth.isFinite else { continue }
            // Float 坐标先判界再 floor/clamp（见 pixelIndex）；
            // P5：py = cy - fy * cam.y / (-cam.z)，不翻转行
            let pxF = fx * cam.x / pointDepth + cx
            let pyF = cy - fy * cam.y / pointDepth
            guard let px = pixelIndex(pxF, count: width),
                  let py = pixelIndex(pyF, count: height) else { continue }
            // sceneDepth 与 capturedImage 已对齐、同一视场，只是分辨率低：
            // 照片 Float 坐标按宽高比例折到深度图，再 floor/clamp
            guard let dx = pixelIndex(pxF * Float(depth.width) / Float(width), count: depth.width),
                  let dy = pixelIndex(pyF * Float(depth.height) / Float(height), count: depth.height)
            else { continue }
            let depthIndex = dy * depth.width + dx
            // 置信度 0 低 / 1 中 / 2 高：低置信多是边缘飞点和玻璃，
            // 拿它当遮挡判据不可靠，保留扫描色
            guard depth.confidences[depthIndex] >= 1 else { continue }
            let d = depth.values[depthIndex]
            guard d.isFinite, d > 0 else { continue }
            let tolerance = max(0.08, d * 0.04)
            // 两边都挡：远了是被挡住，近了是像素里其实是后面的东西
            guard pointDepth <= d + tolerance, pointDepth >= d - tolerance else { continue }
            let offset = (py * width + px) * 4
            colors[i] = SIMD3<UInt8>(bgra[offset + 2], bgra[offset + 1], bgra[offset])
            photoHits += 1
        }
        return (colors, photoHits)
    }

    /// JPEG 数据解成 BGRA 字节数组（与 bgraBuffer 同一套像素顺序：B、G、R、A），
    /// 连解出来的宽高一起返回，调用方核对与拍照尺寸一致才取色
    private static func bgraBuffer(fromJPEGData data: Data) -> (bytes: [UInt8], width: Int, height: Int)? {
        guard let image = UIImage(data: data), let cgImage = image.cgImage else { return nil }
        let ciImage = CIImage(cgImage: cgImage)
        let width = cgImage.width
        let height = cgImage.height
        guard width > 0, height > 0 else { return nil }
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        sharedContext.render(ciImage, toBitmap: &bytes, rowBytes: width * 4,
                             bounds: CGRect(x: 0, y: 0, width: width, height: height),
                             format: .BGRA8, colorSpace: CGColorSpaceCreateDeviceRGB())
        return (bytes, width, height)
    }
}
