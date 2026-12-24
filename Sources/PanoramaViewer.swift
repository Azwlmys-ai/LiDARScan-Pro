import Combine
import CoreImage
import Foundation
import MetalKit
import PhotosUI
import SceneKit
import simd
import SwiftUI
import UIKit

/// 全景浏览：拍到的照片按拍摄位姿排在球面上，相机在球心，拖动看四周。
/// 不是像素级无缝拼接——照片之间是按位姿对齐的，缝在重叠处可见，后续版本再做拼接。
struct PanoramaViewerView: View {
    let shots: [PanoramaSession.Shot]
    @State private var shareURLs: [URL] = []
    @State private var showShare = false
    @State private var statusText = ""

    var body: some View {
        VStack(spacing: 0) {
            if shots.isEmpty {
                ContentUnavailableView("还没有拍到照片", systemImage: "photo",
                                       description: Text("返回重新拍一圈"))
            } else {
                PanoramaSphereView(shots: shots)
                HStack {
                    Text("已拍 \(shots.count) 张 · 拖动查看四周")
                        .font(.footnote)
                        .foregroundColor(.secondary)
                    Spacer()
                    Button("导出全景包") { export() }
                        .buttonStyle(.bordered)
                }
                .padding()
            }
            if !statusText.isEmpty {
                Text(statusText)
                    .font(.footnote)
                    .foregroundColor(.secondary)
                    .padding(.horizontal)
            }
        }
        .sheet(isPresented: $showShare) { ShareSheetMulti(items: shareURLs) }
    }

    /// 导出：照片 pano_00.jpg… + poses.json（每张的 yaw/pitch/完整位姿矩阵）
    private func export() {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("panorama-\(Int(Date().timeIntervalSince1970))", isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            var urls: [URL] = []
            var poses: [[String: Any]] = []
            for (i, shot) in shots.enumerated() {
                let name = String(format: "pano_%02d.jpg", i)
                let url = dir.appendingPathComponent(name)
                try shot.jpegData.write(to: url)
                urls.append(url)
                let m = shot.transform
                let matrix = [m.columns.0, m.columns.1, m.columns.2, m.columns.3]
                    .flatMap { [$0.x, $0.y, $0.z, $0.w] }
                poses.append(["file": name,
                              "yaw_degrees": shot.yaw * 180 / .pi,
                              "pitch_degrees": shot.pitch * 180 / .pi,
                              "transform": matrix])
            }
            let posesData = try JSONSerialization.data(withJSONObject: ["shots": poses], options: .prettyPrinted)
            let posesURL = dir.appendingPathComponent("poses.json")
            try posesData.write(to: posesURL)
            urls.append(posesURL)
            shareURLs = urls
            showShare = true
            statusText = "已生成 \(shots.count) 张照片 + poses.json"
        } catch {
            statusText = "导出失败：\(error.localizedDescription)"
        }
    }
}

/// 球面浏览：每张照片一块平面，放在拍摄方向 3 米处，法线朝回球心；相机在球心拖动看
struct PanoramaSphereView: UIViewRepresentable {
    let shots: [PanoramaSession.Shot]

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView(frame: .zero)
        view.backgroundColor = .black
        // 不用系统自带的 allowsCameraControl：它会绕着场景中心转圈，
        // 相机就跑到球外面去了。改成自定义拖动：相机定在球心原地转，看四周。
        view.allowsCameraControl = false
        view.autoenablesDefaultLighting = true
        view.isPlaying = true
        // 拼接边缘抗锯齿：之前未设置，斜边直接是像素台阶
        view.antialiasingMode = .multisampling4X
        let scene = SCNScene()
        view.scene = scene
        // 2026-12-13 修拼接锯齿。旧写法是所有照片不透明、同一半径、8×8 粗网格
        // 互相重叠：顶点在球面上、三角面是弦，朝向不同的两块面相交线只能沿
        // 三角形走，必然是锯齿，还会深度打架。改成两层：
        // 1) 不透明底层，每张半径错开 6mm，交界确定、不打架，也保证不露黑底；
        // 2) 同一组照片的羽化透明层（四边 smoothstep 淡出，不写深度），
        //    重叠区前后两张交叉淡入淡出，硬缝被约 10° 的过渡带盖住。
        // 这是呈现层平滑，不是特征匹配的像素级拼接：近景视差（人没站定
        // 转动中心）和位姿误差会从“错位硬缝”变成过渡带里的轻微重影。
        for (index, shot) in shots.enumerated() {
            // 照片按内参贴成球面片（B3）：不再用写死的 halfYaw/halfPitch，
            // 每个顶点按真实内参算光线，相邻照片按位姿对齐。
            // 48×48：每格约 1.2°，弦面贴球误差可忽略（8×8 时每格约 9°）
            let base = SCNGeometry.sphericalPatch(
                shot: shot, radius: 3.0 - Float(index) * 0.006, segments: 48, feathered: false)
            scene.rootNode.addChildNode(SCNNode(geometry: base))
        }
        for (index, shot) in shots.enumerated() {
            let blend = SCNGeometry.sphericalPatch(
                shot: shot, radius: 2.92, segments: 48, feathered: true)
            let node = SCNNode(geometry: blend)
            // 透明层按拍摄顺序画（节点都在原点，不写死顺序排序不确定）
            node.renderingOrder = 10 + index
            scene.rootNode.addChildNode(node)
        }
        let cameraNode = SCNNode()
        cameraNode.camera = SCNCamera()
        cameraNode.camera?.zNear = 0.1
        // 球半径只有 3 米，远平面收到 20 米给深度缓冲更多精度
        cameraNode.camera?.zFar = 20
        scene.rootNode.addChildNode(cameraNode)
        // 相机在球心，站在中间看四周（不是在外面绕着照片转）
        view.pointOfView = cameraNode
        context.coordinator.cameraNode = cameraNode
        // P7：打开时正对第一张照片——初始 yaw 取第一张拍摄方向的水平角；
        // Coordinator 的 yaw 也同步设好，不然第一次拖动画面会跳一下
        if let first = shots.first {
            let f = SIMD3<Float>(-first.transform.columns.2.x, 0, -first.transform.columns.2.z)
            if length(f) > 1e-4 {
                let initialYaw = atan2(-f.x, -f.z)
                cameraNode.eulerAngles = SCNVector3(0, initialYaw, 0)
                context.coordinator.yaw = initialYaw
            }
        }
        let pan = UIPanGestureRecognizer(target: context.coordinator,
                                         action: #selector(Coordinator.handlePan(_:)))
        view.addGestureRecognizer(pan)
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {}

    func makeCoordinator() -> Coordinator { Coordinator() }

    final class Coordinator: NSObject {
        weak var cameraNode: SCNNode?
        /// 当前 yaw（P7：makeUIView 里按第一张照片设初始值，拖动时同步改）
        var yaw: Float = 0
        private var pitch: Float = 0

        /// 拖动 = 原地转头：左右转 yaw，上下转 pitch；相机不动，始终在球心
        @objc func handlePan(_ gesture: UIPanGestureRecognizer) {
            guard let node = cameraNode else { return }
            let translation = gesture.translation(in: gesture.view)
            yaw -= Float(translation.x) * 0.005
            pitch -= Float(translation.y) * 0.005
            pitch = max(-1.4, min(1.4, pitch))
            node.eulerAngles = SCNVector3(pitch, yaw, 0)
            gesture.setTranslation(.zero, in: gesture.view)
        }
    }
}

extension SCNGeometry {
    /// 球面片：把一张透视照片按拍摄时的光线方向贴到球面上（球心在原点、半径 radius），
    /// 全景浏览是圆的、不是一块块有棱角的平板；照片用 .constant 材质，亮度不被灯光压暗。
    /// B3 重写：不再用写死的 halfYaw/halfPitch，改按 Shot 里存的真实相机内参贴图——
    /// 网格每个顶点对应竖图上的纹理坐标 (u, v)：u 向右、v=0 是顶部。
    /// 先换算回传感器横图上的像素：px = v * W、py = (1 - u) * H（W、H 是传感器图的宽高），
    /// 再算相机坐标系下的光线：ray = normalize(((px-cx)/fx, -(py-cy)/fy, -1))，
    /// 最后顶点位置 = 拍摄时的旋转（transform 的 3 列，不含平移）* ray * radius，
    /// 纹理坐标直接用 (u, v)。
    /// px、py 的映射是这么推出来的：jpegData 里 .oriented(.right) 把传感器横图
    /// 顺时针转 90° 变成竖图——横图的左边缘转成竖图的顶边缘（px=0 ↔ v=0），
    /// 横图的底边缘转成竖图的左边缘（py=H ↔ u=0），所以 px = v*W、py = (1-u)*H。
    /// 光线已经是传感器坐标系下的了，旋转直接用 transform 原始的 columns.0/1/2，
    /// 上一轮改的 columns.1 / -columns.0 不再需要（已恢复）。
    /// P7：v=0 是顶部，UV 不用再翻（之前 j=0 对应照片下边缘、v=0 却是顶部，上下颠倒）。
    static func sphericalPatch(shot: PanoramaSession.Shot, radius: Float, segments: Int,
                               feathered: Bool) -> SCNGeometry {
        let t = shot.transform
        let rotation = simd_float3x3(
            SIMD3<Float>(t.columns.0.x, t.columns.0.y, t.columns.0.z),
            SIMD3<Float>(t.columns.1.x, t.columns.1.y, t.columns.1.z),
            SIMD3<Float>(t.columns.2.x, t.columns.2.y, t.columns.2.z))
        let fx = shot.intrinsics.columns.0.x
        let fy = shot.intrinsics.columns.1.y
        let cx = shot.intrinsics.columns.2.x
        let cy = shot.intrinsics.columns.2.y
        let W = Float(shot.sensorSize.width)
        let H = Float(shot.sensorSize.height)
        let n = max(2, segments)
        var vertices: [SIMD3<Float>] = []
        var uvs: [SIMD2<Float>] = []
        vertices.reserveCapacity((n + 1) * (n + 1))
        uvs.reserveCapacity((n + 1) * (n + 1))
        for j in 0...n {
            for i in 0...n {
                let u = Float(i) / Float(n)
                let v = Float(j) / Float(n)
                // 竖图 (u, v) → 传感器横图像素（.oriented(.right) 顺时针转 90°）
                let px = v * W
                let py = (1 - u) * H
                let ray = simd_normalize(SIMD3<Float>((px - cx) / fx, -(py - cy) / fy, -1))
                vertices.append((rotation * ray) * radius)
                uvs.append(SIMD2<Float>(u, v))
            }
        }
        var indices: [UInt32] = []
        for j in 0..<n {
            for i in 0..<n {
                let a = UInt32(j * (n + 1) + i)
                let b = a + 1
                let c = a + UInt32(n + 1)
                let d = c + 1
                indices.append(contentsOf: [a, b, c, b, d, c])
            }
        }
        // 顶点必须摊平成 [Float]：[SIMD3<Float>] 数组步长 16 字节（对齐填充），
        // 直接声明 dataStride 12 会从第二个顶点起全错位（2026-12-11 修，写法同 PhotoMatchView）。
        // UV 是 [SIMD2<Float>]，步长就是 8，无填充，可直接用。
        var vertexFloats: [Float] = []
        vertexFloats.reserveCapacity(vertices.count * 3)
        for v in vertices { vertexFloats.append(contentsOf: [v.x, v.y, v.z]) }
        let vertexData = vertexFloats.withUnsafeBytes { Data($0) }
        let vertexSource = SCNGeometrySource(data: vertexData, semantic: .vertex,
                                             vectorCount: vertices.count, usesFloatComponents: true,
                                             componentsPerVector: 3, bytesPerComponent: 4,
                                             dataOffset: 0, dataStride: 12)
        let uvData = uvs.withUnsafeBytes { Data($0) }
        let uvSource = SCNGeometrySource(data: uvData, semantic: .texcoord,
                                         vectorCount: uvs.count, usesFloatComponents: true,
                                         componentsPerVector: 2, bytesPerComponent: 4,
                                         dataOffset: 0, dataStride: 8)
        let indexData = indices.withUnsafeBytes { Data($0) }
        let element = SCNGeometryElement(data: indexData, primitiveType: .triangles,
                                         primitiveCount: indices.count / 3, bytesPerIndex: 4)
        let geometry = SCNGeometry(sources: [vertexSource, uvSource], elements: [element])
        let material = SCNMaterial()
        material.diffuse.contents = shot.image
        // 之前未设置过滤：缩小时采样跳变，缝附近和细纹理都会闪/锯齿
        material.diffuse.magnificationFilter = .linear
        material.diffuse.minificationFilter = .linear
        material.diffuse.mipFilter = .linear
        material.diffuse.wrapS = .clamp
        material.diffuse.wrapT = .clamp
        material.lightingModel = .constant
        material.isDoubleSided = true
        if feathered {
            // 羽化层：alpha 蒙版让四边渐隐；不写深度，避免透明片互相挡住，
            // 只对不透明底层做深度测试
            material.transparent.contents = panoramaFeatherMask
            material.transparent.magnificationFilter = .linear
            material.transparent.minificationFilter = .linear
            material.transparent.mipFilter = .linear
            material.transparent.wrapS = .clamp
            material.transparent.wrapT = .clamp
            material.transparencyMode = .aOne
            material.blendMode = .alpha
            material.writesToDepthBuffer = false
            material.readsFromDepthBuffer = true
        }
        geometry.materials = [material]
        return geometry
    }

}

/// 羽化蒙版（只生成一次）：白色、alpha = 四边 smoothstep。
/// 横向淡出 18%、纵向 14%：竖屏照片水平视场约 56°、相邻目标隔 45°，
/// 重叠约 11°（约 20% 宽）；纵向与抬头/低头张重叠约 11°（约 15% 高）。
/// 淡出带略窄于名义重叠，位姿差几度时仍有过渡；蒙版四边对称，
/// UV 上下方向不影响结果。
private let panoramaFeatherMask: UIImage = {
    let size = 512
    func smoothstep(_ edge0: Float, _ edge1: Float, _ x: Float) -> Float {
        let t = max(0, min(1, (x - edge0) / (edge1 - edge0)))
        return t * t * (3 - 2 * t)
    }
    var pixels = [UInt8](repeating: 0, count: size * size * 4)
    for y in 0..<size {
        let v = (Float(y) + 0.5) / Float(size)
        let fy = smoothstep(0, 0.14, v) * smoothstep(0, 0.14, 1 - v)
        for x in 0..<size {
            let u = (Float(x) + 0.5) / Float(size)
            let fx = smoothstep(0, 0.18, u) * smoothstep(0, 0.18, 1 - u)
            let a = UInt8(max(0, min(255, fx * fy * 255)))
            let i = (y * size + x) * 4
            // 预乘白色：RGB = alpha，SceneKit 按 alpha 通道取不透明度
            pixels[i] = a
            pixels[i + 1] = a
            pixels[i + 2] = a
            pixels[i + 3] = a
        }
    }
    let data = Data(pixels)
    guard let provider = CGDataProvider(data: data as CFData),
          let cgImage = CGImage(width: size, height: size, bitsPerComponent: 8,
                                bitsPerPixel: 32, bytesPerRow: size * 4,
                                space: CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGBitmapInfo(rawValue:
                                    CGImageAlphaInfo.premultipliedLast.rawValue),
                                provider: provider, decode: nil,
                                shouldInterpolate: true, intent: .defaultIntent)
    else { return UIImage() }
    return UIImage(cgImage: cgImage)
}()

// MARK: - 高斯泼溅（2026-12-15 五步改进：椭球/对账优化/致密剪枝/球谐/标准 PLY）
//
// 实话口径，先把做到的和没做到的写在同一处：
//
// 做到的：
// 1) 椭球替圆点。每个高斯的朝向和三轴尺度来自邻居点位置的局部
//    协方差 PCA（自研 Jacobi 特征分解），法线方向压扁；渲染是 Metal
//    实例化 quad，把 3D 协方差按相机投影雅可比压成 2D 协方差
//    （EWA 泼溅的公开基本做法），片元按真实二次型衰减，不是圆点精灵。
// 2) 关键帧对账迭代优化。把每个高斯中心投影回融合关键帧（同像素
//    实测深度对账、被挡住的样本不收），得到多视角颜色观测；颜色
//    系数（直流 + 1 阶球谐）对加权颜色 MSE 做真实的梯度下降
//    （损失、梯度、步长、正则见 trainColors 注释），不透明度和
//    尺度按每高斯残差/覆盖做启发式调整，界面报优化前后的中心
//    样本 MAE/PSNR。致密化之后再对账一轮、再优化一轮。
// 3) 致密化和剪枝。残差大或覆盖稀疏的高斯沿长轴分裂成两个小的，
//    低不透明度/无观测孤立点剪掉，总数硬上限不变。
// 4) 1 阶球谐颜色（每通道直流 + 3 个方向系数，基函数和方向约定
//    按官方 3DGS 公开约定）。观测太少或视角几乎同方向时冻结方向
//    系数为 0、退化为常色，状态里报球谐生效比例。
// 5) 导出标准 3DGS PLY（二进制小端，字段/对数尺度/logit 不透明度/
//    wxyz 四元数按官方约定，1 阶球谐即 f_rest 9 个），附 README
//    说明坐标系。
//
// 没做到的（界面同样明说，不冒充）：这不是完整的 3DGS 梯度训练。
// 没有可微光栅化——损失只在高斯中心投影样本上算，不是整幅渲染图
// 与照片逐像素比；位置和旋转全程冻结（几何只信激光雷达，分裂的
// 子高斯也只在父高斯足印内挪）；不透明度/尺度是启发式不是梯度；
// 遮挡对账靠关键帧实测深度、不是渲染出来的透射率；球谐只到 1 阶
// （关键帧至多 64 张、单高斯观测更少，2 阶多半是拟合噪声）；
// 曝光/白平衡逐帧差异没有建模，残差里含这一份。没扫到的地方依然
// 没有高斯，不编造几何。
//
// 自研实现：只用了公开算法常识（高斯基元、EWA 投影、PCA、球谐基、
// 梯度下降）和官方 3DGS 的公开文件约定，没检出/运行/复制任何
// 外部项目代码。
//
// 数据安全：只读 MeshStore 快照（fineDenseSnapshot 清理口径 +
// fusionSnapshot），结果只存本页内存；失败/取消/过热停训/数据被
// 清空都不动原始点云、融合帧和存档。硬上限 64 万（2026-12-18
// 办公室重扫 84.4 万点定版：播种格 5.6cm/29.9 万仍糊，离线实测
// 本档种子数 格5.6cm=30.1万、4.5cm=45.6万、4.0cm=52.8万、
// 3.7cm=57.7万、3.4cm=63.8万、3.0cm=70.3万；真 3.0cm 要 70 万
// 播种/74 万上限、每种子只摊 1.20 个源点，颗粒化与排序代价都
// 过头，不取。播种封 60 万预期落格约 3.5-4.0cm、每种子约
// 1.4-1.6 个源点、孤立种子约 0.07%）：每高斯 GPU 112 字节
// 约 72 MB、双份下标约 5.1 MB、训练观测仍封顶 80 万条约 30 MB
// 量级且训完即放。密度涨但 sigma 同比收小（格 5.6->3.7cm 时
// sigma 面积约降到 44%、个数约 1.9 倍，过绘制总量约持平）；
// 涨的是顶点实例数（64 万×6=384 万/帧）、CPU 深度排序
// （64 万后台合并、只在相机动时跑）和播种/PCA 构建耗时
// （约随种子数线性，约 1.9 倍），发热/帧率待真机验。
// 播种封 60 万，给致密化留 4 万名额。

/// 一个各向异性高斯（与 shader 的 SplatIn 同布局：7 个 float4 = 112 字节）
private struct GaussianSplat {
    /// xyz = 世界位置（米，ARKit Y-up），w = 不透明度 0-1
    var positionOpacity: SIMD4<Float>
    /// xyz = 三轴 sigma（米，长切轴/短切轴/法线轴），w 空
    var scale: SIMD4<Float>
    /// 旋转四元数 wxyz（与 3DGS PLY 的 rot_0..3 同序）
    var rotation: SIMD4<Float>
    /// xyz = 球谐直流系数 f_dc，w 空
    var dc: SIMD4<Float>
    /// 1 阶球谐方向系数（每通道 3 个，序同官方基：-y / z / -x 对应的系数）
    var shR: SIMD4<Float>
    var shG: SIMD4<Float>
    var shB: SIMD4<Float>
}

private struct GaussianSplatPrototypeModel {
    let id = UUID()
    let generation: Int
    let splats: [GaussianSplat]
    let minP: SIMD3<Float>
    let maxP: SIMD3<Float>
    let scanMode: ScanMode
    let statsText: String
    /// 训练口径一行（优化前后误差/没训练的原因），界面单独显示
    let trainingText: String
    /// SHARP 单图模型：原照片机位（Y-up 坐标）与竖直视场，
    /// 打开即原视角；本机高斯为 nil，走包围盒取景
    var initialEye: SIMD3<Float>? = nil
    var initialFovRadians: Float? = nil
}

/// 构建/训练期间的 CPU 工作高斯（训完摊成 GaussianSplat）
private struct GaussianWork {
    var position: SIMD3<Float>
    var scales: SIMD3<Float>          // 长切轴 / 短切轴 / 法线轴 sigma（米）
    var rotation: SIMD4<Float>        // wxyz
    var dc: SIMD3<Float>
    var restR = SIMD3<Float>.zero
    var restG = SIMD3<Float>.zero
    var restB = SIMD3<Float>.zero
    var opacity: Float
    var neighborCount: Int
    var meanSupport: Float
    var baseSigma: Float
    /// PCA 成功给了朝向/压扁尺度才为 true；邻居不足的各向同性退化为 false。
    /// 分裂子高斯整份拷贝父高斯，自动继承；最终计数按本标志数，不靠尺度猜
    var isEllipsoid = false
    var shEnabled = false
}

private enum GaussianSplatBuilder {
    /// 高斯硬上限（理由见文件头：内存 + 填充率 + CPU 排序）
    static let splatCap = 640_000
    /// 播种上限：给致密化留名额，总数仍以 splatCap 封顶。
    /// 2026-12-17 两轮锐化封 32 万（小场景格约 3.0cm）；2026-12-18
    /// 办公室大场景 84.4 万源点在 32 万封顶下格被撑到 5.6cm 仍糊，
    /// 离线种子数对照（见文件头）后封 60 万，预期格约 3.5-4.0cm。
    /// 真 3.0cm 需 70.3 万播种，不冲（代价见文件头）。
    static let seedCap = 600_000
    /// 训练关键帧至多 16 张（关键帧本身至多 64 张，按时间均匀抽；
    /// 每多一帧多一轮全高斯投影 + 一次 JPEG 解码，16 张是手机上
    /// 两轮对账都跑得动的量）
    static let maxTrainingFrames = 16
    static let maxObservationsPerSplat = 12
    static let maxObservations = 800_000
    /// 颜色梯度下降步数：致密化前 20 步、致密化后再对账 10 步
    static let firstIterations = 20
    static let secondIterations = 10
    /// 训练耗时上限（从第一轮对账起算）：超了停在当前系数、照常出
    /// 模型并在状态里写明，不让用户无限等、也不把半成品说成训完
    static let trainingBudgetSeconds: TimeInterval = 90
    /// 官方 3DGS 球谐常数：C0 = 1/(2*sqrt(pi))，C1 = sqrt(3)/(2*sqrt(pi))
    static let shC0: Float = 0.28209479177387814
    static let shC1: Float = 0.4886025119029199

    private struct Cell {
        var positionSum = SIMD3<Float>.zero
        var weight: Float = 0
        var supportSum: Float = 0
        var count = 0
        /// 代表点颜色（离格中心最近的真实点，0-255 口径）：体素内
        /// 颜色平均会把边缘洗白，第二轮离线对照代表点色锐度
        /// 指标再高约 7%、饱和度也回来一截
        var bestColor = SIMD3<Float>.zero
        var bestDist2 = Float.greatestFiniteMagnitude
    }

    private struct Seed {
        let key: SIMD3<Int32>
        var position: SIMD3<Float>
        var color: SIMD3<Float>             // 0-255 口径
        let meanSupport: Float
    }

    /// 一条关键帧观测：高斯中心投影到某帧、深度对账通过的照片颜色。
    /// direction 是官方约定（高斯位置 - 相机中心，归一化），球谐按它求值。
    private struct Observation {
        var splat: Int32
        var direction: SIMD3<Float>
        var color: SIMD3<Float>             // 0-1
        var weight: Float
    }

    private struct TrainingReport {
        var beforeMAE: Float = 0
        var afterMAE: Float = 0
        var beforePSNR: Float = 0
        var afterPSNR: Float = 0
        var iterationsDone = 0
        var stopNote = ""
        var perSplatMAE: [Float] = []
        var perSplatCount: [Int] = []
    }

    private static func clamp(_ v: Float, _ lo: Float, _ hi: Float) -> Float {
        min(hi, max(lo, v))
    }

    private static func cellKey(_ p: SIMD3<Float>, cell: Float) -> SIMD3<Int32>? {
        let x = floor(p.x / cell), y = floor(p.y / cell), z = floor(p.z / cell)
        guard x.isFinite, y.isFinite, z.isFinite,
              abs(x) < 2_000_000, abs(y) < 2_000_000, abs(z) < 2_000_000 else { return nil }
        return SIMD3<Int32>(Int32(x), Int32(y), Int32(z))
    }

    // MARK: 构建主线

    /// 后台构建。progress 返回 false = 已取消，整份丢弃。
    /// 输入全是值类型快照，不碰 MeshStore 本体、不碰 SceneKit/SwiftUI。
    /// recovered = 崩溃恢复只读档（无关键帧，训练不可用要明说）。
    static func build(points: [MeshStore.FineDensePoint], denseVoxel: Float,
                      frames: [FusionKeyframe], mode: ScanMode, generation: Int,
                      recovered: Bool,
                      progress: (Double, String) -> Bool)
        -> (model: GaussianSplatPrototypeModel?, error: String?) {
        let finite = points.filter {
            $0.position.x.isFinite && $0.position.y.isFinite && $0.position.z.isFinite
        }
        guard finite.count >= 10 else { return (nil, "稠密点太少（\(finite.count) 点），播种不了高斯") }
        guard progress(0.03, "播种高斯…") else { return (nil, "已取消") }

        // ① 体素聚合播种 + 抽稀到播种上限（口径同上一版原型）。
        // 起始格按点数估，估不准按实际种子数放大或缩小重聚
        // （最多 10 轮），落进上限的 80%-100% 就停；
        // 最后一轮仍超就按格键排序后均匀抽，状态里如实写。
        func aggregate(cell: Float) -> [Seed]? {
            var cells: [SIMD3<Int32>: Cell] = [:]
            cells.reserveCapacity(min(finite.count, seedCap * 2))
            for (i, point) in finite.enumerated() {
                if i > 0, i % 200_000 == 0, !progress(0.05, "播种高斯…") { return nil }
                guard let key = cellKey(point.position, cell: cell) else { continue }
                let support = Float(min(max(Int(point.supportCount), 1), 16))
                var entry = cells[key] ?? Cell()
                entry.positionSum += point.position * support
                entry.weight += support
                entry.supportSum += support
                entry.count += 1
                let center = (SIMD3<Float>(Float(key.x), Float(key.y), Float(key.z))
                              + SIMD3<Float>(repeating: 0.5)) * cell
                let delta = point.position - center
                let dist2 = simd_dot(delta, delta)
                if dist2 < entry.bestDist2 {
                    entry.bestDist2 = dist2
                    entry.bestColor = SIMD3<Float>(Float(point.color.x),
                                                   Float(point.color.y),
                                                   Float(point.color.z))
                }
                cells[key] = entry
            }
            return cells.compactMap { key, entry in
                guard entry.weight > 0, entry.count > 0 else { return nil }
                // 饱和度微提 1.12（绕亮度）：稠密点颜色本身经多帧
                // 平均已偏灰，离线对照提饱和不破洞、颜色回来一截；
                // 有关键帧时训练会再对账覆盖，这只是初值/无帧口径
                let raw = entry.bestColor
                let lum = 0.299 * raw.x + 0.587 * raw.y + 0.114 * raw.z
                let boosted = SIMD3<Float>(
                    clamp(lum + (raw.x - lum) * 1.12, 0, 255),
                    clamp(lum + (raw.y - lum) * 1.12, 0, 255),
                    clamp(lum + (raw.z - lum) * 1.12, 0, 255))
                return Seed(key: key,
                            position: entry.positionSum / entry.weight,
                            color: boosted,
                            meanSupport: entry.supportSum / Float(entry.count))
            }
        }

        var cell = max(denseVoxel.isFinite ? denseVoxel : 0.01, 0.002)
        if finite.count > seedCap {
            // 1.75 是经验系数：种子数随格边长约按平方反比涨，
            // 纯 sqrt 估的起始格太小、要多聚几轮才落到上限附近。
            // 但 denseVoxel 本身偏大时（扫房间 2cm）起始格会估过头：
            // 67.4 万点估出 5.1cm、只播 9.6 万种子（2026-12-17 真机），
            // 故下面循环种子不足上限 80% 时要缩小格重聚，不能只放大。
            cell *= sqrt(Float(finite.count) / Float(seedCap)) * 1.75
        }
        // 格边长下限：防稀疏点云种子怎么缩都不涨时死循环；
        // 5mm 以下已细于激光雷达稠密点间距，再缩只剩空转
        let cellFloor: Float = 0.005
        var seeds: [Seed] = []
        for attempt in 0..<10 {
            guard progress(0.04 + 0.015 * Double(attempt), "播种高斯（格 \(String(format: "%.1f", cell * 100))cm）…")
            else { return (nil, "已取消") }
            guard let aggregated = aggregate(cell: cell) else { return (nil, "已取消") }
            seeds = aggregated
            if attempt == 9 { break }
            if seeds.count > seedCap {
                cell *= max(1.05, sqrt(Float(seeds.count) / Float(seedCap)))
            } else if seeds.count < seedCap * 4 / 5, cell > cellFloor,
                      seeds.count < finite.count {
                // 种子太少：按平方反比缩格贴近上限。单步最多缩到
                // 原格的 45%，防种子数对格边长比平方更敏感时一脚
                // 踩过头、来回震荡；缩过头下一轮放大档会收回来
                let shrink = max(sqrt(Float(max(seeds.count, 1)) / Float(seedCap)), 0.45)
                cell = max(cell * shrink, cellFloor)
            } else {
                break
            }
        }
        guard !seeds.isEmpty else { return (nil, "播种后没有有效高斯") }
        var strideCapped = false
        if seeds.count > seedCap {
            strideCapped = true
            seeds.sort { ($0.key.x, $0.key.y, $0.key.z) < ($1.key.x, $1.key.y, $1.key.z) }
            let total = seeds.count
            seeds = (0..<seedCap).map { seeds[$0 * total / seedCap] }
        }

        // ② 椭球初始化：邻居距离定基准 sigma（同上一版），邻居位置
        // 协方差 PCA 定朝向和三轴比例。协方差的绝对大小不用——邻居是
        // 格中心、半径由查格范围决定，拿它当 sigma 会系统性偏大；
        // 只取特征方向和特征值比例，大小锚回基准 sigma：切轴按比例
        // 拉伸/收缩（钳住防针状），法线轴压到基准的 12%-40%。
        // 邻居不足 5 个估不出可信法线，退化各向同性（不装有方向）。
        var indexByKey: [SIMD3<Int32>: Int] = [:]
        indexByKey.reserveCapacity(seeds.count)
        for (i, seed) in seeds.enumerated() { indexByKey[seed.key] = i }
        var works: [GaussianWork] = []
        works.reserveCapacity(seeds.count)
        for i in seeds.indices {
            if i % 10_000 == 0 {
                guard progress(0.20 + 0.15 * Double(i) / Double(max(seeds.count, 1)),
                               "估表面方向、定椭球…") else { return (nil, "已取消") }
            }
            func neighborIndices(radius: Int32) -> [(index: Int, distance: Float)] {
                var found: [(index: Int, distance: Float)] = []
                for dx in -radius...radius {
                    for dy in -radius...radius {
                        for dz in -radius...radius {
                            if dx == 0, dy == 0, dz == 0 { continue }
                            guard let j = indexByKey[seeds[i].key &+ SIMD3<Int32>(dx, dy, dz)]
                            else { continue }
                            let d = simd_length(seeds[j].position - seeds[i].position)
                            if d > 0.0001 { found.append((j, d)) }
                        }
                    }
                }
                return found
            }
            var neighbors = neighborIndices(radius: 1)
            if neighbors.count < 4 { neighbors = neighborIndices(radius: 2) }
            neighbors.sort { $0.distance < $1.distance }
            let baseSigma: Float
            let opacity: Float
            if neighbors.isEmpty {
                baseSigma = 0.26 * cell
                opacity = 0.55
            } else {
                let nearest = neighbors.prefix(6)
                let mean = nearest.reduce(Float(0)) { $0 + $1.distance } / Float(nearest.count)
                // 糊的主因是 sigma 太大+不透明度太低，层层半透明叠糊；
                // 两轮离线对照（同存档）sigma 0.52->0.38->0.30 倍邻距、
                // 不透明度抬到 0.80 起，边缘收紧且不破洞；再小
                // （0.26 倍+锐化 2.5）开始颗粒化破洞，不取
                baseSigma = clamp(0.30 * mean, 0.18 * cell, 0.75 * cell)
                let neighborFactor = min(1, Float(neighbors.count) / 8)
                let supportFactor = min(1, max(0, (seeds[i].meanSupport - 1) / 5))
                opacity = 0.80 + 0.12 * neighborFactor + 0.06 * supportFactor
            }
            var scales = SIMD3<Float>(repeating: baseSigma)
            var rotation = SIMD4<Float>(1, 0, 0, 0)
            var isEllipsoid = false
            if neighbors.count >= 5 {
                let pts = [seeds[i].position]
                    + neighbors.prefix(24).map { seeds[$0.index].position }
                if let pca = principalAxes(pts) {
                    let s0 = sqrt(max(pca.values.x, 0))
                    let s1 = sqrt(max(pca.values.y, 0))
                    let s2 = sqrt(max(pca.values.z, 0))
                    let tangentMean = max((s0 + s1) / 2, 1e-6)
                    // 长切轴拉伸上限 1.7->1.35：椭球沿表面拉太长
                    // 会把边缘抹开，第二轮一并收
                    scales = SIMD3<Float>(
                        clamp(baseSigma * clamp(s0 / tangentMean, 0.8, 1.35),
                              0.15 * cell, 1.4 * cell),
                        clamp(baseSigma * clamp(s1 / tangentMean, 0.45, 1.15),
                              0.12 * cell, 1.5 * cell),
                        clamp(baseSigma * clamp(s2 / tangentMean, 0.12, 0.40),
                              0.05 * cell, 0.6 * cell))
                    rotation = quaternion(axis0: pca.axis0, axis1: pca.axis1,
                                          axis2: pca.axis2)
                    isEllipsoid = true
                }
            }
            // 初始直流 = 稠密点原色（f_dc = (颜色 - 0.5) / C0，官方约定）；
            // 训练的「优化前」误差就对这个初值算，不拿照片色当起点刷数字
            let color = SIMD3<Float>(clamp(seeds[i].color.x / 255, 0, 1),
                                     clamp(seeds[i].color.y / 255, 0, 1),
                                     clamp(seeds[i].color.z / 255, 0, 1))
            works.append(GaussianWork(
                position: seeds[i].position, scales: scales, rotation: rotation,
                dc: (color - SIMD3<Float>(repeating: 0.5)) / shC0,
                opacity: opacity, neighborCount: neighbors.count,
                meanSupport: seeds[i].meanSupport, baseSigma: baseSigma,
                isEllipsoid: isEllipsoid))
        }
        seeds = []
        indexByKey = [:]

        // ③ 关键帧对账优化 + 致密化/剪枝 + 再对账一轮。
        // 无关键帧（恢复档或没采到融合帧）：训练和球谐不可用、只做
        // 孤立点剪枝，椭球显示和导出照常，原因写进 trainingText。
        let trainingFrames = selectTrainingFrames(frames)
        var trainingText = ""
        var framesUsed = 0
        var prunedCount = 0
        var splitCount = 0
        var observationCount = 0
        if trainingFrames.isEmpty {
            let before = works.count
            // 孤立种子（26 邻格无邻居）且支持弱：飞点嫌疑，只在高斯层隐藏。
            // 2026-12-18 重扫离线：3.7cm 格孤立种子 412 个（0.07%），
            // 含脱离主体的 2 点小块；大块脱离段是真路线（覆盖缺口），
            // 连通性不在这里判，绝不整块隐藏。
            works = works.filter { !($0.neighborCount == 0 && $0.meanSupport < 3) }
            prunedCount = before - works.count
            trainingText = recovered
                ? "恢复档没有关键帧照片：对账优化和球谐不可用，只做椭球显示（颜色为稠密点原色）；重新扫描才有关键帧可训"
                : "没有关键帧照片：对账优化和球谐不可用，只做椭球显示（颜色为稠密点原色）"
        } else {
            let trainingStart = Date()
            guard let first = collectObservations(
                works: works, frames: trainingFrames, mode: mode,
                progressStart: 0.36, progressEnd: 0.52,
                label: "关键帧对账", progress: progress)
            else { return (nil, "已取消") }
            framesUsed = first.framesUsed
            observationCount = first.observations.count
            if first.observations.isEmpty {
                trainingText = "关键帧对账没有一条通过深度检查的观测（位姿或深度对不上）：没训练，颜色为稠密点原色"
            } else {
                guard let report = trainColors(
                    works: &works, observations: first.observations,
                    plannedIterations: firstIterations, cell: cell,
                    trainingStart: trainingStart,
                    progressStart: 0.52, progressEnd: 0.68,
                    label: "对账优化", progress: progress)
                else { return (nil, "已取消") }
                let densified = densifyAndPrune(works: works, report: report, cell: cell)
                works = densified.works
                prunedCount = densified.pruned
                splitCount = densified.split
                var secondNote = ""
                var totalIterations = report.iterationsDone
                // 第二轮：子高斯位置变了，观测必须重新对账才算数。
                // 过热（serious 起）或超时就跳过第二轮、保留第一轮系数
                // （子高斯继承父系数），原因写明，不硬撑。
                let thermal = ProcessInfo.processInfo.thermalState
                if thermal == .serious || thermal == .critical {
                    secondNote = "；设备发热，跳过致密化后的第二轮优化"
                } else if Date().timeIntervalSince(trainingStart) > trainingBudgetSeconds {
                    secondNote = "；已到 \(Int(trainingBudgetSeconds)) 秒训练上限，跳过第二轮优化"
                } else {
                    guard let second = collectObservations(
                        works: works, frames: trainingFrames, mode: mode,
                        progressStart: 0.70, progressEnd: 0.82,
                        label: "致密化后重新对账", progress: progress)
                    else { return (nil, "已取消") }
                    if !second.observations.isEmpty {
                        guard let secondReport = trainColors(
                            works: &works, observations: second.observations,
                            plannedIterations: secondIterations, cell: cell,
                            trainingStart: trainingStart,
                            progressStart: 0.82, progressEnd: 0.93,
                            label: "第二轮优化", progress: progress)
                        else { return (nil, "已取消") }
                        totalIterations += secondReport.iterationsDone
                        observationCount = second.observations.count
                        secondNote = "；第二轮中心样本 MAE "
                            + String(format: "%.3f", secondReport.beforeMAE)
                            + "→" + String(format: "%.3f", secondReport.afterMAE)
                            + "（高斯集已变，不与第一轮直接比）"
                            + (secondReport.stopNote.isEmpty
                               ? "" : "；" + secondReport.stopNote)
                    }
                }
                let shCount = works.filter(\.shEnabled).count
                trainingText = "中心样本对账优化 \(totalIterations) 步"
                    + "（\(framesUsed) 帧、末轮 \(observationCount) 条观测）："
                    + "第一轮 MAE \(String(format: "%.3f", report.beforeMAE))"
                    + "→\(String(format: "%.3f", report.afterMAE))"
                    + "，PSNR \(String(format: "%.1f", report.beforePSNR))"
                    + "→\(String(format: "%.1f", report.afterPSNR)) dB"
                    + "（高斯中心样本口径，不是整幅渲染图）；"
                    + "1 阶球谐生效 \(shCount * 100 / max(works.count, 1))%"
                    + "（其余观测太少或视角太集中，退化常色）"
                    + (report.stopNote.isEmpty ? "" : "；" + report.stopNote)
                    + secondNote
            }
        }
        guard !works.isEmpty else { return (nil, "剪枝后没有有效高斯") }
        if works.count > splatCap { works = Array(works.prefix(splatCap)) }

        guard progress(0.96, "整理高斯…") else { return (nil, "已取消") }
        let splats = works.map { w in
            GaussianSplat(
                positionOpacity: SIMD4<Float>(w.position.x, w.position.y, w.position.z,
                                              clamp(w.opacity, 0.01, 0.99)),
                scale: SIMD4<Float>(w.scales.x, w.scales.y, w.scales.z, 0),
                rotation: normalizedQuaternion(w.rotation),
                dc: SIMD4<Float>(w.dc.x, w.dc.y, w.dc.z, 0),
                shR: SIMD4<Float>(w.restR.x, w.restR.y, w.restR.z, 0),
                shG: SIMD4<Float>(w.restG.x, w.restG.y, w.restG.z, 0),
                shB: SIMD4<Float>(w.restB.x, w.restB.y, w.restB.z, 0))
        }
        let (minP, maxP) = robustBounds(works.map(\.position))
        let ellipsoidCount = works.filter(\.isEllipsoid).count
        var stats = "高斯 \(splats.count) 个 · 播种格 \(String(format: "%.1f", cell * 100))cm"
            + " · 椭球 \(ellipsoidCount) 个 · 原稠密 \(finite.count) 点"
        if splitCount > 0 { stats += " · 分裂 \(splitCount)" }
        if prunedCount > 0 { stats += " · 剪枝 \(prunedCount)" }
        if strideCapped { stats += " · 点太分散已均匀抽到上限" }
        guard progress(1, "完成") else { return (nil, "已取消") }
        return (GaussianSplatPrototypeModel(generation: generation, splats: splats,
                                            minP: minP, maxP: maxP, scanMode: mode,
                                            statsText: stats,
                                            trainingText: trainingText), nil)
    }

    // MARK: PCA / 四元数（自研）

    /// 局部协方差主轴：循环 Jacobi 特征分解（对称 3x3，最多 12 扫）。
    /// 特征值降序，axis2 强制 = axis0 x axis1（右手系、行列式 +1，
    /// 法线正负号对椭球无所谓）。点太少或协方差退化返回 nil。
    private static func principalAxes(_ pts: [SIMD3<Float>])
        -> (values: SIMD3<Float>, axis0: SIMD3<Float>,
            axis1: SIMD3<Float>, axis2: SIMD3<Float>)? {
        guard pts.count >= 5 else { return nil }
        var mean = SIMD3<Float>.zero
        for p in pts { mean += p }
        mean /= Float(pts.count)
        var xx: Float = 0, xy: Float = 0, xz: Float = 0
        var yy: Float = 0, yz: Float = 0, zz: Float = 0
        for p in pts {
            let d = p - mean
            xx += d.x * d.x; xy += d.x * d.y; xz += d.x * d.z
            yy += d.y * d.y; yz += d.y * d.z; zz += d.z * d.z
        }
        let inv = 1 / Float(pts.count)
        // 行优先 3x3；v 累积旋转，列是特征向量
        var a: [Float] = [xx * inv, xy * inv, xz * inv,
                          xy * inv, yy * inv, yz * inv,
                          xz * inv, yz * inv, zz * inv]
        var v: [Float] = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        for _ in 0..<12 {
            let off = sqrt(a[1] * a[1] + a[2] * a[2] + a[5] * a[5])
            if off < 1e-12 { break }
            for (p, q) in [(0, 1), (0, 2), (1, 2)] {
                let apq = a[p * 3 + q]
                if abs(apq) < 1e-15 { continue }
                let tau = (a[q * 3 + q] - a[p * 3 + p]) / (2 * apq)
                let t = (tau >= 0 ? Float(1) : Float(-1))
                    / (abs(tau) + sqrt(1 + tau * tau))
                let c = 1 / sqrt(1 + t * t)
                let s = t * c
                // A <- G^T A G，G 的 p/q 平面旋转为 Gpp=Gqq=c、Gpq=s、Gqp=-s。
                // 先右乘（只动 p/q 两列），再左乘转置（只动 p/q 两行）
                for r in 0..<3 {
                    let arp = a[r * 3 + p], arq = a[r * 3 + q]
                    a[r * 3 + p] = c * arp - s * arq
                    a[r * 3 + q] = s * arp + c * arq
                }
                for col in 0..<3 {
                    let apc = a[p * 3 + col], aqc = a[q * 3 + col]
                    a[p * 3 + col] = c * apc - s * aqc
                    a[q * 3 + col] = s * apc + c * aqc
                }
                for r in 0..<3 {
                    let vrp = v[r * 3 + p], vrq = v[r * 3 + q]
                    v[r * 3 + p] = c * vrp - s * vrq
                    v[r * 3 + q] = s * vrp + c * vrq
                }
            }
        }
        let order = [0, 1, 2].sorted { a[$0 * 3 + $0] > a[$1 * 3 + $1] }
        func column(_ j: Int) -> SIMD3<Float> {
            SIMD3<Float>(v[j], v[3 + j], v[6 + j])
        }
        var axis0 = column(order[0])
        var axis1 = column(order[1])
        guard simd_length(axis0) > 1e-6, simd_length(axis1) > 1e-6 else { return nil }
        axis0 = simd_normalize(axis0)
        // 数值上再正交化一次，免得 Jacobi 残差让三轴不正交
        axis1 = axis1 - axis0 * simd_dot(axis0, axis1)
        guard simd_length(axis1) > 1e-6 else { return nil }
        axis1 = simd_normalize(axis1)
        let axis2 = simd_cross(axis0, axis1)
        let values = SIMD3<Float>(a[order[0] * 3 + order[0]],
                                  a[order[1] * 3 + order[1]],
                                  a[order[2] * 3 + order[2]])
        guard values.x.isFinite, values.x > 0 else { return nil }
        return (values, axis0, axis1, axis2)
    }

    /// 旋转矩阵（三列 = 三轴）转四元数 wxyz（迹法，数值稳的那支）
    private static func quaternion(axis0: SIMD3<Float>, axis1: SIMD3<Float>,
                                   axis2: SIMD3<Float>) -> SIMD4<Float> {
        let m00 = axis0.x, m10 = axis0.y, m20 = axis0.z
        let m01 = axis1.x, m11 = axis1.y, m21 = axis1.z
        let m02 = axis2.x, m12 = axis2.y, m22 = axis2.z
        let trace = m00 + m11 + m22
        var q: SIMD4<Float>
        if trace > 0 {
            let s = sqrt(trace + 1) * 2
            q = SIMD4<Float>(s / 4, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s)
        } else if m00 > m11 && m00 > m22 {
            let s = sqrt(max(1 + m00 - m11 - m22, 1e-12)) * 2
            q = SIMD4<Float>((m21 - m12) / s, s / 4, (m01 + m10) / s, (m02 + m20) / s)
        } else if m11 > m22 {
            let s = sqrt(max(1 + m11 - m00 - m22, 1e-12)) * 2
            q = SIMD4<Float>((m02 - m20) / s, (m01 + m10) / s, s / 4, (m12 + m21) / s)
        } else {
            let s = sqrt(max(1 + m22 - m00 - m11, 1e-12)) * 2
            q = SIMD4<Float>((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, s / 4)
        }
        return normalizedQuaternion(q)
    }

    private static func normalizedQuaternion(_ q: SIMD4<Float>) -> SIMD4<Float> {
        let n = simd_length(q)
        guard n > 1e-8, n.isFinite else { return SIMD4<Float>(1, 0, 0, 0) }
        return q / n
    }

    /// 四元数 wxyz 的三轴（旋转矩阵三列）；shader 里是同一套公式
    static func axes(of qIn: SIMD4<Float>)
        -> (axis0: SIMD3<Float>, axis1: SIMD3<Float>, axis2: SIMD3<Float>) {
        let q = normalizedQuaternion(qIn)
        let w = q.x, x = q.y, y = q.z, z = q.w
        return (
            SIMD3<Float>(1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
            SIMD3<Float>(2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
            SIMD3<Float>(2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)))
    }

    // MARK: 关键帧对账观测

    /// 训练帧：按时间排序后均匀抽至多 16 张（首尾都留）
    private static func selectTrainingFrames(_ frames: [FusionKeyframe]) -> [FusionKeyframe] {
        let sorted = frames.sorted { $0.timestamp < $1.timestamp }
        guard sorted.count > maxTrainingFrames else { return sorted }
        var picked: [FusionKeyframe] = []
        var lastIndex = -1
        for i in 0..<maxTrainingFrames {
            let index = i * (sorted.count - 1) / (maxTrainingFrames - 1)
            if index != lastIndex {
                picked.append(sorted[index])
                lastIndex = index
            }
        }
        return picked
    }

    /// 逐帧解码（用完即放）、逐高斯中心投影：同像素实测深度须与投影
    /// 深度一致才收观测——被墙挡住、位姿漂移对不上的样本进不了损失。
    /// 照片就是关键帧存的图（长边至多 1280），只在高斯中心取样，
    /// 这就是本实现的「训练分辨率」口径，不假装整幅渲染。
    /// 每高斯至多 12 条、总至多 80 万条（先到先得，帧已按时间均匀抽，
    /// 偏倚有限；状态报实际观测数）。返回 nil = 已取消。
    private static func collectObservations(
        works: [GaussianWork], frames: [FusionKeyframe], mode: ScanMode,
        progressStart: Double, progressEnd: Double, label: String,
        progress: (Double, String) -> Bool)
        -> (observations: [Observation], framesUsed: Int)? {
        var observations: [Observation] = []
        observations.reserveCapacity(min(maxObservations, works.count * 4))
        // 高斯涨到 30 万量级后观测总上限不变：单高斯上限降到 4，
        // 免得前几帧就把 80 万条吃满、后面的帧一条观测都进不来
        let perSplatCap = works.count > 200_000 ? 4 : maxObservationsPerSplat
        var perSplat = [Int](repeating: 0, count: works.count)
        var framesUsed = 0
        let maxDepth: Float = (mode == .object ? 3.0 : 5.0) + 0.5
        let ciContext = CIContext()
        for (frameIndex, frame) in frames.enumerated() {
            guard progress(progressStart + (progressEnd - progressStart)
                               * Double(frameIndex) / Double(max(frames.count, 1)),
                           "\(label) \(frameIndex + 1)/\(frames.count)…")
            else { return nil }
            if observations.count >= maxObservations { break }
            guard frame.depthWidth > 0, frame.depthHeight > 0,
                  frame.depths.count == frame.depthWidth * frame.depthHeight,
                  frame.confidences.count == frame.depths.count,
                  frame.imageWidth > 0, frame.imageHeight > 0,
                  frame.imageWidth <= 4096, frame.imageHeight <= 4096,
                  frame.fx > 0, frame.fy > 0,
                  let bgra = decodeBGRA(frame, context: ciContext) else { continue }
            framesUsed += 1
            let view = simd_inverse(frame.transform)
            let camera = SIMD3<Float>(frame.transform.columns.3.x,
                                      frame.transform.columns.3.y,
                                      frame.transform.columns.3.z)
            for i in works.indices {
                if perSplat[i] >= perSplatCap { continue }
                if observations.count >= maxObservations { break }
                let p = works[i].position
                let cam = view * SIMD4<Float>(p.x, p.y, p.z, 1)
                let d = -cam.z
                guard d >= 0.15, d <= maxDepth else { continue }
                let u = frame.fx * cam.x / d + frame.cx
                let v = frame.cy - frame.fy * cam.y / d
                guard let du = pixelIndex(u, count: frame.depthWidth),
                      let dv = pixelIndex(v, count: frame.depthHeight) else { continue }
                let idx = dv * frame.depthWidth + du
                let measured = frame.depths[idx]
                guard frame.confidences[idx] >= 1, measured.isFinite, measured > 0,
                      abs(measured - d) <= max(0.08, measured * 0.04) else { continue }
                guard let px = pixelIndex(u / Float(frame.depthWidth) * Float(frame.imageWidth),
                                          count: frame.imageWidth),
                      let py = pixelIndex(v / Float(frame.depthHeight) * Float(frame.imageHeight),
                                          count: frame.imageHeight) else { continue }
                let toSplat = p - camera
                guard simd_length(toSplat) > 1e-6 else { continue }
                let nx = u / Float(frame.depthWidth) * 2 - 1
                let ny = v / Float(frame.depthHeight) * 2 - 1
                let radial2 = min(1, (nx * nx + ny * ny) / 2)
                let weight = (1 / (1 + 0.5 * d)) * max(0.1, 1 - 0.6 * radial2)
                let offset = (py * frame.imageWidth + px) * 4
                observations.append(Observation(
                    splat: Int32(i),
                    direction: simd_normalize(toSplat),
                    color: SIMD3<Float>(Float(bgra[offset + 2]) / 255,
                                        Float(bgra[offset + 1]) / 255,
                                        Float(bgra[offset]) / 255),
                    weight: weight))
                perSplat[i] += 1
            }
        }
        return (observations, framesUsed)
    }

    /// 1 阶球谐求值（官方基：0.5 + C0*dc + C1*(-y, z, -x) 方向项），不钳
    private static func shColor(_ w: GaussianWork, direction d: SIMD3<Float>) -> SIMD3<Float> {
        let basis = SIMD3<Float>(-shC1 * d.y, shC1 * d.z, -shC1 * d.x)
        return SIMD3<Float>(repeating: 0.5) + w.dc * shC0 + SIMD3<Float>(
            simd_dot(w.restR, basis), simd_dot(w.restG, basis), simd_dot(w.restB, basis))
    }

    /// 中心样本指标：颜色钳到显示范围 0-1 后算加权 MAE / PSNR
    private static func metrics(works: [GaussianWork], observations: [Observation])
        -> (mae: Float, psnr: Float) {
        var weightSum: Double = 0, absSum: Double = 0, sqSum: Double = 0
        for obs in observations {
            let predicted = shColor(works[Int(obs.splat)], direction: obs.direction)
            let clamped = SIMD3<Float>(clamp(predicted.x, 0, 1), clamp(predicted.y, 0, 1),
                                       clamp(predicted.z, 0, 1))
            let e = clamped - obs.color
            let w = Double(obs.weight)
            weightSum += w
            absSum += w * Double(abs(e.x) + abs(e.y) + abs(e.z)) / 3
            sqSum += w * Double(simd_dot(e, e)) / 3
        }
        guard weightSum > 0 else { return (0, 0) }
        let mse = sqSum / weightSum
        let psnr = mse > 1e-12 ? Float(-10 * log10(mse)) : Float(99)
        return (Float(absSum / weightSum), psnr)
    }

    // MARK: 对账优化（真实梯度下降 + 启发式透明度/尺度）

    /// 损失（逐高斯）：L = (sum w * |SH(dir) - 照片色|^2) / (sum w)
    ///              + 0.01 * |方向系数|^2，颜色不钳（钳了梯度就是假的，
    /// 指标才钳到显示范围）。SH 对系数是线性的，全批量梯度下降：
    /// 基向量模长平方约 0.32、海森最大特征值至多约 0.64，步长 2.2
    /// 在稳定域内（< 2/0.64 约 3.1）；每步后系数投影回合理范围防爆。
    /// 观测 <3 条或视角方向太集中（平均方向模长 >0.998）的高斯冻结
    /// 方向系数为 0、只训直流——方向信息不够就别拟合。
    /// 位置/旋转冻结（几何信激光雷达）；训完按每高斯残差启发式调
    /// 不透明度/切轴尺度：残差大的变淡变小（少抹错色），残差小又
    /// 稀疏的略放大补覆盖。这两样不是梯度，文件头已明说。
    /// 热保护：critical 立刻停、serious 至多跑一半步数；超时停。
    /// 停训都保留当前系数并写 stopNote。返回 nil = 用户取消。
    private static func trainColors(
        works: inout [GaussianWork], observations: [Observation],
        plannedIterations: Int, cell: Float, trainingStart: Date,
        progressStart: Double, progressEnd: Double, label: String,
        progress: (Double, String) -> Bool) -> TrainingReport? {
        var report = TrainingReport()
        let count = works.count
        var weightSums = [Float](repeating: 0, count: count)
        var counts = [Int](repeating: 0, count: count)
        var directionSums = [SIMD3<Float>](repeating: .zero, count: count)
        for obs in observations {
            let i = Int(obs.splat)
            weightSums[i] += obs.weight
            counts[i] += 1
            directionSums[i] += obs.direction
        }
        for i in works.indices {
            let meanLength = counts[i] > 0
                ? simd_length(directionSums[i]) / Float(counts[i]) : 1
            works[i].shEnabled = counts[i] >= 3 && meanLength <= 0.998
            if !works[i].shEnabled {
                works[i].restR = .zero; works[i].restG = .zero; works[i].restB = .zero
            }
        }
        let before = metrics(works: works, observations: observations)
        report.beforeMAE = before.mae
        report.beforePSNR = before.psnr

        let learningRate: Float = 2.2
        let ridge: Float = 0.01
        var done = 0
        for iteration in 0..<plannedIterations {
            let thermal = ProcessInfo.processInfo.thermalState
            if thermal == .critical {
                report.stopNote = "设备过热，优化提前停（\(done)/\(plannedIterations) 步）"
                break
            }
            if thermal == .serious && done >= max(1, plannedIterations / 2) {
                report.stopNote = "设备发热，优化降档（\(done)/\(plannedIterations) 步）"
                break
            }
            if Date().timeIntervalSince(trainingStart) > trainingBudgetSeconds {
                report.stopNote = "已到 \(Int(trainingBudgetSeconds)) 秒训练上限（\(done)/\(plannedIterations) 步）"
                break
            }
            guard progress(progressStart + (progressEnd - progressStart)
                               * Double(iteration) / Double(max(plannedIterations, 1)),
                           "\(label) \(iteration + 1)/\(plannedIterations) 步…")
            else { return nil }
            var gradDC = [SIMD3<Float>](repeating: .zero, count: count)
            var gradR = [SIMD3<Float>](repeating: .zero, count: count)
            var gradG = [SIMD3<Float>](repeating: .zero, count: count)
            var gradB = [SIMD3<Float>](repeating: .zero, count: count)
            for obs in observations {
                let i = Int(obs.splat)
                let d = obs.direction
                let basis = SIMD3<Float>(-shC1 * d.y, shC1 * d.z, -shC1 * d.x)
                let error = shColor(works[i], direction: d) - obs.color
                let twoW = 2 * obs.weight
                gradDC[i] += error * (twoW * shC0)
                if works[i].shEnabled {
                    gradR[i] += basis * (twoW * error.x)
                    gradG[i] += basis * (twoW * error.y)
                    gradB[i] += basis * (twoW * error.z)
                }
            }
            for i in works.indices where weightSums[i] > 0 {
                let inv = 1 / weightSums[i]
                works[i].dc -= gradDC[i] * (learningRate * inv)
                works[i].dc = SIMD3<Float>(clamp(works[i].dc.x, -2.5, 2.5),
                                           clamp(works[i].dc.y, -2.5, 2.5),
                                           clamp(works[i].dc.z, -2.5, 2.5))
                if works[i].shEnabled {
                    works[i].restR -= (gradR[i] * inv + works[i].restR * (2 * ridge)) * learningRate
                    works[i].restG -= (gradG[i] * inv + works[i].restG * (2 * ridge)) * learningRate
                    works[i].restB -= (gradB[i] * inv + works[i].restB * (2 * ridge)) * learningRate
                    works[i].restR = clampComponents(works[i].restR, -1.5, 1.5)
                    works[i].restG = clampComponents(works[i].restG, -1.5, 1.5)
                    works[i].restB = clampComponents(works[i].restB, -1.5, 1.5)
                }
            }
            done += 1
        }
        report.iterationsDone = done
        let after = metrics(works: works, observations: observations)
        report.afterMAE = after.mae
        report.afterPSNR = after.psnr

        // 每高斯残差（致密化/剪枝和启发式调整共用）
        var absSums = [Float](repeating: 0, count: count)
        for obs in observations {
            let i = Int(obs.splat)
            let predicted = shColor(works[i], direction: obs.direction)
            let e = SIMD3<Float>(clamp(predicted.x, 0, 1), clamp(predicted.y, 0, 1),
                                 clamp(predicted.z, 0, 1)) - obs.color
            absSums[i] += obs.weight * (abs(e.x) + abs(e.y) + abs(e.z)) / 3
        }
        report.perSplatMAE = (0..<count).map {
            weightSums[$0] > 0 ? absSums[$0] / weightSums[$0] : 0
        }
        report.perSplatCount = counts
        for i in works.indices where counts[i] > 0 {
            let mae = report.perSplatMAE[i]
            if mae > 0.12 {
                works[i].opacity *= 0.82
                works[i].scales.x = max(works[i].scales.x * 0.90, 0.10 * cell)
                works[i].scales.y = max(works[i].scales.y * 0.90, 0.08 * cell)
            } else if mae < 0.04 {
                works[i].opacity = min(0.95, works[i].opacity * 1.08 + 0.02)
                if works[i].neighborCount <= 3 {
                    works[i].scales.x = min(works[i].scales.x * 1.12, 1.8 * cell)
                    works[i].scales.y = min(works[i].scales.y * 1.12, 1.5 * cell)
                }
            }
            works[i].opacity = clamp(works[i].opacity, 0.01, 0.99)
        }
        return report
    }

    private static func clampComponents(_ v: SIMD3<Float>, _ lo: Float,
                                        _ hi: Float) -> SIMD3<Float> {
        SIMD3<Float>(clamp(v.x, lo, hi), clamp(v.y, lo, hi), clamp(v.z, lo, hi))
    }

    // MARK: 致密化 / 剪枝

    /// 剪枝：不透明度 <0.07、或无观测的孤立低支持点（飘点嫌疑；
    /// 原始点云不动，只是高斯层不画）。致密化：残差大（MAE>0.07 且
    /// 观测>=2）或覆盖稀疏（邻居<=4、基准 sigma 大、有观测）的高斯
    /// 沿长切轴分裂成两个（各挪 0.55 个长轴 sigma、长轴缩到 62%，
    /// 只在父足印内，不发明新几何），按 残差 x 尺度 排序先分最差的；
    /// 预算 = min(上限余量, 现有数 1/4)，防爆内存。子高斯继承父系数，
    /// 第二轮对账再各自优化（跳过第二轮时继承值就是最终值，状态写明）。
    private static func densifyAndPrune(works: [GaussianWork], report: TrainingReport,
                                        cell: Float)
        -> (works: [GaussianWork], pruned: Int, split: Int) {
        var kept: [(work: GaussianWork, mae: Float, observed: Int)] = []
        var pruned = 0
        for i in works.indices {
            let w = works[i]
            let observed = i < report.perSplatCount.count ? report.perSplatCount[i] : 0
            let mae = i < report.perSplatMAE.count ? report.perSplatMAE[i] : 0
            let finite = w.position.x.isFinite && w.position.y.isFinite
                && w.position.z.isFinite && w.scales.x.isFinite
            if !finite || w.opacity < 0.07
                || (w.neighborCount == 0 && observed == 0 && w.meanSupport < 3) {
                pruned += 1
                continue
            }
            kept.append((w, mae, observed))
        }
        let budget = max(0, min(splatCap - kept.count, kept.count / 4))
        var candidates: [(index: Int, score: Float)] = []
        for (index, entry) in kept.enumerated() {
            let highError = entry.mae > 0.07 && entry.observed >= 2
            let sparse = entry.work.neighborCount <= 4
                && entry.work.baseSigma > 0.9 * cell && entry.observed >= 1
            guard highError || sparse else { continue }
            let score = entry.mae * entry.work.scales.x / max(cell, 1e-6)
                + (sparse ? 0.02 : 0)
            candidates.append((index, score))
        }
        candidates.sort { $0.score > $1.score }
        let splitSet = Set(candidates.prefix(budget).map { $0.index })
        var result: [GaussianWork] = []
        result.reserveCapacity(kept.count + splitSet.count)
        for (index, entry) in kept.enumerated() {
            guard splitSet.contains(index) else {
                result.append(entry.work)
                continue
            }
            let parent = entry.work
            let axis = axes(of: parent.rotation).axis0
            for sign: Float in [-1, 1] {
                var child = parent
                child.position = parent.position + axis * (sign * 0.55 * parent.scales.x)
                child.scales = SIMD3<Float>(max(parent.scales.x * 0.62, 0.08 * cell),
                                            parent.scales.y * 0.92,
                                            parent.scales.z)
                child.opacity = clamp(parent.opacity * 0.92, 0.01, 0.99)
                result.append(child)
            }
        }
        return (result, pruned, splitSet.count)
    }

    // MARK: 标准 3DGS PLY 导出

    /// 官方 3DGS PLY 约定（二进制小端 float）：x y z, nx ny nz,
    /// f_dc_0..2, f_rest_0..8（1 阶：通道优先，R 三个、G 三个、B 三个），
    /// opacity = logit(不透明度)，scale_0..2 = log(sigma)，
    /// rot_0..3 = 四元数 wxyz。法线写法线轴（官方训练里法线是 0，
    /// 这里有真实 PCA 法线就如实写，查看器不用也不碍事）。
    /// 坐标系如实标注：ARKit 世界系 Y-up、米；多数 3DGS 查看器按
    /// COLMAP 的 Y-down 习惯摆相机，打开可能上下颠倒/需要翻转，
    /// README 和 PLY 头注释都写明，不偷偷改坐标冒充。
    static func exportPLY(model: GaussianSplatPrototypeModel) throws -> [URL] {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("gaussian-\(Int(Date().timeIntervalSince1970))",
                                    isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var header = "ply\nformat binary_little_endian 1.0\n"
            + "comment Saoyisao Pro gaussian splats: ARKit world coordinates, Y-up, meters\n"
            + "comment SH degree 1; viewers expecting COLMAP Y-down may show it upside down\n"
            + "element vertex \(model.splats.count)\n"
        let fields = ["x", "y", "z", "nx", "ny", "nz",
                      "f_dc_0", "f_dc_1", "f_dc_2"]
            + (0..<9).map { "f_rest_\($0)" }
            + ["opacity", "scale_0", "scale_1", "scale_2",
               "rot_0", "rot_1", "rot_2", "rot_3"]
        for field in fields { header += "property float \(field)\n" }
        header += "end_header\n"
        var floats: [Float] = []
        floats.reserveCapacity(model.splats.count * fields.count)
        for s in model.splats {
            let normal = axes(of: s.rotation).axis2
            let opacity = clamp(s.positionOpacity.w, 0.001, 0.999)
            let q = normalizedQuaternion(s.rotation)
            floats.append(contentsOf: [
                s.positionOpacity.x, s.positionOpacity.y, s.positionOpacity.z,
                normal.x, normal.y, normal.z,
                s.dc.x, s.dc.y, s.dc.z,
                s.shR.x, s.shR.y, s.shR.z,
                s.shG.x, s.shG.y, s.shG.z,
                s.shB.x, s.shB.y, s.shB.z,
                log(opacity / (1 - opacity)),
                log(max(s.scale.x, 1e-5)), log(max(s.scale.y, 1e-5)),
                log(max(s.scale.z, 1e-5)),
                q.x, q.y, q.z, q.w])
        }
        var data = Data(header.utf8)
        // iOS arm64 是小端，[Float] 原始字节即 binary_little_endian
        data += floats.withUnsafeBytes { Data($0) }
        let plyURL = dir.appendingPathComponent("gaussian-splats.ply")
        try data.write(to: plyURL)
        let readme = """
        扫一扫 Pro 高斯泼溅导出
        =========================

        文件：gaussian-splats.ply（标准 3DGS PLY，二进制小端）
        高斯数：\(model.splats.count)
        球谐阶数：1（f_dc 3 个 + f_rest 9 个，通道优先 R/G/B）
        字段：x y z, nx ny nz, f_dc_0..2, f_rest_0..8, opacity(logit),
              scale_0..2(log sigma，米), rot_0..3(四元数 wxyz)

        坐标系：ARKit 世界坐标，Y-up，单位米，原点是扫描开始附近。
        多数 3DGS 查看器按 COLMAP 的 Y-down 习惯摆相机，本文件直接
        打开可能上下颠倒或朝向别扭，在查看器里翻转 Y（或旋转 180 度）
        即可；数据本身没有偷偷改坐标。

        实话口径：几何来自 iPhone 激光雷达稠密点云（椭球朝向为局部
        PCA），颜色为关键帧中心样本对账优化（梯度下降）+ 1 阶球谐，
        不是完整可微光栅化 3DGS 训练；位置/旋转未参与优化，无关键帧
        时颜色为点云原色、球谐方向系数为 0。没扫到的地方没有高斯。

        \(model.statsText)
        \(model.trainingText)
        """
        let readmeURL = dir.appendingPathComponent("README.txt")
        try Data(readme.utf8).write(to: readmeURL)
        return [plyURL, readmeURL]
    }

    /// Float 坐标先判界再取整（同 ColorSampler.pixelIndex 口径，
    /// 本文件自带一份，免得并行改动互相牵连）
    private static func pixelIndex(_ value: Float, count: Int) -> Int? {
        guard count > 0, value.isFinite, value >= 0, value < Float(count) else { return nil }
        return min(count - 1, max(0, Int(value.rounded(.down))))
    }

    /// JPEG 解成 BGRA（第 0 行是顶行）；尺寸与记录对不上整帧不用
    private static func decodeBGRA(_ frame: FusionKeyframe, context: CIContext) -> [UInt8]? {
        guard let image = CIImage(data: frame.imageJPEG),
              Int(image.extent.width.rounded()) == frame.imageWidth,
              Int(image.extent.height.rounded()) == frame.imageHeight else { return nil }
        var bytes = [UInt8](repeating: 0, count: frame.imageWidth * frame.imageHeight * 4)
        context.render(image, toBitmap: &bytes, rowBytes: frame.imageWidth * 4,
                       bounds: CGRect(x: 0, y: 0, width: frame.imageWidth,
                                      height: frame.imageHeight),
                       format: .BGRA8, colorSpace: CGColorSpaceCreateDeviceRGB())
        return bytes
    }

    /// 稳健包围盒：每轴 1%-99% 百分位，孤点不把取景撑爆
    static func robustBounds(_ pts: [SIMD3<Float>]) -> (SIMD3<Float>, SIMD3<Float>) {
        guard !pts.isEmpty else { return (.zero, SIMD3<Float>(repeating: 1)) }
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
}

/// 高斯页状态：生成在后台串行跑，取消标志加锁（进度回调里查）。
/// 结果只存本页内存，不进存档/自动档；数据代数变了（清空重扫）
/// 旧结果丢弃，不拿旧扫描的高斯装新数据。
private final class GaussianSplatController: ObservableObject {
    @Published var model: GaussianSplatPrototypeModel?
    @Published var busy = false
    @Published var exporting = false
    @Published var fraction: Double = 0
    @Published var status = ""
    private let lock = NSLock()
    private var cancelled = false
    private let queue = DispatchQueue(label: "com.lidarscan.gaussian-splat", qos: .userInitiated)

    func cancel() {
        lock.lock(); cancelled = true; lock.unlock()
    }

    func generate(meshStore: MeshStore) {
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
            let outcome = GaussianSplatBuilder.build(
                points: dense.points, denseVoxel: dense.voxel, frames: frames,
                mode: meshStore.scanMode, generation: dense.generation,
                recovered: meshStore.recoveredReadOnly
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
                    if meshStore.currentGeneration == model.generation {
                        self.model = model
                        self.status = model.statsText
                    } else {
                        self.status = "扫描数据已清空，本次高斯丢弃"
                    }
                } else {
                    self.status = (outcome.error ?? "生成失败") + "；原始点云和融合档不受影响"
                }
            }
        }
    }

    /// 导出标准 3DGS PLY + README（后台写，回调回主线程）
    func exportPLY(completion: @escaping ([URL]) -> Void) {
        guard let model, !exporting else { return }
        exporting = true
        queue.async { [weak self] in
            let result = Result { try GaussianSplatBuilder.exportPLY(model: model) }
            DispatchQueue.main.async {
                guard let self else { return }
                self.exporting = false
                switch result {
                case .success(let urls):
                    self.status = "已生成标准 3DGS PLY（\(model.splats.count) 个高斯，Y-up 米制，查看器可能需翻转）+ README"
                    completion(urls)
                case .failure(let error):
                    self.status = "PLY 导出失败：\(error.localizedDescription)；模型和原始数据不受影响"
                }
            }
        }
    }
}

/// 高斯泼溅页（入口名仍叫原型：对账优化不是完整 3DGS 训练）。
/// 只需要当前扫描的 MeshStore；进页不自动生成（重活，用户点按钮
/// 才跑），结果只存本页内存，离页即弃。恢复档无关键帧也能生成
/// 椭球显示和导出，训练不可用在页内明说。
struct GaussianSplatPrototypeView: View {
    let meshStore: MeshStore
    @StateObject private var controller = GaussianSplatController()
    @State private var sizeScale = 1.0
    @State private var opacityScale = 1.0
    @State private var insideView = false
    @State private var metalUnavailable = false
    @State private var resetToken = 0
    @State private var shareURLs: [URL] = []
    @State private var showShare = false

    var body: some View {
        VStack(spacing: 10) {
            if let model = controller.model, !metalUnavailable {
                GaussianSplatMetalView(model: model, sizeScale: Float(sizeScale),
                                       opacityScale: Float(opacityScale),
                                       insideView: insideView, resetToken: resetToken,
                                       onUnavailable: { metalUnavailable = true })
                    .id(model.id)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                Spacer()
                Image(systemName: "sparkles").font(.largeTitle)
                    .foregroundColor(.secondary)
                Text(metalUnavailable
                     ? "这台设备上 Metal 渲染建不起来，高斯显示不了；原始点云和其它档位不受影响。"
                     : "高斯泼溅：激光雷达稠密点播种成贴表面压扁的椭球，关键帧照片对账迭代优化颜色（1 阶球谐，颜色随视角变），误差大处分裂、飘点剪枝，可导出标准 3DGS PLY。实话：不是完整 3DGS 梯度训练——无可微光栅化，损失只在高斯中心样本上算，位置冻结信激光雷达；没扫到的地方不会编出来。只存内存，原始数据不动。")
                    .font(.footnote).foregroundColor(.secondary)
                    .multilineTextAlignment(.center).padding(.horizontal)
                Spacer()
            }
            if controller.busy {
                ProgressView(value: controller.fraction)
                Text(controller.status).font(.footnote).foregroundColor(.secondary)
                Button("取消生成", role: .destructive) { controller.cancel() }
            } else {
                if let model = controller.model, !metalUnavailable {
                    HStack(spacing: 8) {
                        Text("点大小").font(.footnote).foregroundColor(.secondary)
                        Slider(value: $sizeScale, in: 0.4...2.5)
                        Text(String(format: "%.2f×", sizeScale))
                            .font(.footnote).foregroundColor(.secondary)
                            .frame(width: 48, alignment: .trailing)
                    }
                    HStack(spacing: 8) {
                        Text("不透明度").font(.footnote).foregroundColor(.secondary)
                        Slider(value: $opacityScale, in: 0.3...1.0)
                        Text(String(format: "%.0f%%", opacityScale * 100))
                            .font(.footnote).foregroundColor(.secondary)
                            .frame(width: 48, alignment: .trailing)
                    }
                    HStack(spacing: 8) {
                        Text("单指转 · 双指移 · 捏合缩放 · 双击复位")
                            .font(.caption2).foregroundColor(.secondary)
                        Spacer()
                        if model.scanMode == .room {
                            Picker("视角", selection: $insideView) {
                                Text("屋外").tag(false)
                                Text("屋内").tag(true)
                            }
                            .pickerStyle(.segmented)
                            .frame(width: 120)
                        }
                        Button("重置视角") { resetToken += 1 }
                            .buttonStyle(.bordered)
                    }
                }
                if !controller.status.isEmpty {
                    Text(controller.status).font(.footnote).foregroundColor(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                if let model = controller.model, !model.trainingText.isEmpty {
                    Text(model.trainingText)
                        .font(.caption2).foregroundColor(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                Text("对账优化非完整 3DGS 训练：无可微光栅化、位置冻结、球谐 1 阶；PLY 为 Y-up 米制，查看器可能需翻转")
                    .font(.caption2).foregroundColor(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                HStack(spacing: 12) {
                    Button(controller.model == nil ? "生成高斯" : "重新生成") {
                        metalUnavailable = false
                        controller.generate(meshStore: meshStore)
                    }
                    .buttonStyle(.borderedProminent)
                    if controller.model != nil {
                        Button(controller.exporting ? "导出中…" : "导出 3DGS PLY") {
                            controller.exportPLY { urls in
                                shareURLs = urls
                                showShare = true
                            }
                        }
                        .buttonStyle(.bordered)
                        .disabled(controller.exporting)
                        Button("删除", role: .destructive) {
                            controller.model = nil
                            controller.status = "高斯已删，原始数据还在"
                        }
                        .buttonStyle(.bordered)
                    }
                }
            }
        }
        .padding(.horizontal)
        .padding(.bottom, 8)
        .sheet(isPresented: $showShare) { ShareSheetMulti(items: shareURLs) }
        .onDisappear { controller.cancel() }
    }
}

/// Metal 椭球高斯渲染器：实例化 quad + EWA 2D 协方差 + 1 阶球谐。
///
/// 每高斯一个实例、6 个顶点：顶点着色器把 3D 协方差
/// Sigma = R diag(sigma^2) R^T 先转到相机系，再用透视投影雅可比
/// 压成屏幕 2D 协方差（加 0.3 像素^2 低通防亚像素闪烁），quad 按
/// 2D 主轴 3 个 sigma 展开；片元按二次型 exp(-0.5 d^T Sigma^-1 d)
/// 衰减。点精灵画不出椭圆朝向，所以换 quad。半径钳 160 像素
/// （填充率保护，贴脸时高斯被截断而不是糊满屏）。
///
/// 混合取舍同上一版：普通 alpha 混合 + CPU 前向深度远到近排序，
/// 深度只测不写；每高斯只有一个中心深度、交叉处像素级不精确，
/// 拖动中排序后台追最新相机（合并请求）。下标双缓冲、GPU 在用
/// 的那份绝不边读边写。MTKView 手动驱动，不动不画；建不出来
/// 返回 nil，界面明说。
private final class GaussianSplatRenderer: NSObject, MTKViewDelegate {
    struct Camera {
        var eye: SIMD3<Float>
        var target: SIMD3<Float>
        var fovRadians: Float
        var zNear: Float
        var zFar: Float
    }

    private let positions: [SIMD3<Float>]
    private let commandQueue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private let depthState: MTLDepthStencilState
    private let splatBuffer: MTLBuffer
    private let indexBuffers: [MTLBuffer]
    private weak var view: MTKView?
    private var camera: Camera?
    var sizeScale: Float = 1
    var opacityScale: Float = 1
    private var activeIndex = 0
    private var pendingIndices: [UInt32]?
    private var pendingToken = 0
    private var installedToken = 0
    private var inFlight = [0, 0]
    private let inFlightLock = NSLock()
    private let sortQueue = DispatchQueue(label: "com.lidarscan.gaussian-sort", qos: .userInitiated)
    private let sortLock = NSLock()
    private var sortRunning = false
    private var sortToken = 0
    private var latestSort: (eye: SIMD3<Float>, forward: SIMD3<Float>, token: Int)?

    /// 与 shader Uniforms 同布局：两个 float4x4 + 两个 float4 = 160 字节
    private struct Uniforms {
        var viewProjection: simd_float4x4
        var view: simd_float4x4
        /// xyz = 相机世界位置，w = 大小倍率
        var cameraSize: SIMD4<Float>
        /// x = 焦距像素，y = drawable 宽，z = drawable 高，w = 不透明度倍率
        var params: SIMD4<Float>
    }

    private init(view: MTKView, positions: [SIMD3<Float>], commandQueue: MTLCommandQueue,
                 pipeline: MTLRenderPipelineState, depthState: MTLDepthStencilState,
                 splatBuffer: MTLBuffer, indexBuffers: [MTLBuffer]) {
        self.view = view
        self.positions = positions
        self.commandQueue = commandQueue
        self.pipeline = pipeline
        self.depthState = depthState
        self.splatBuffer = splatBuffer
        self.indexBuffers = indexBuffers
        super.init()
    }

    /// shader 内嵌字符串、运行时编译（不能新增 .metal 文件）。
    /// 相机系右手、看 -z，深度 d = -z；屏幕偏移以像素计、y 向上，
    /// 雅可比两行：du = (f/d, 0, f*x/d^2)，dv = (0, f/d, f*y/d^2)
    ///（方像素，fx = fy = f）。球谐方向 = 高斯 - 相机（官方约定），
    /// 基 (C0, -C1*y, C1*z, -C1*x)。相机后面的高斯退化成屏外点。
    private static let shaderSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct SplatIn {
        float4 positionOpacity;
        float4 scale;
        float4 rotation;
        float4 dc;
        float4 shR;
        float4 shG;
        float4 shB;
    };

    struct Uniforms {
        float4x4 viewProjection;
        float4x4 view;
        float4 cameraSize;
        float4 params;
    };

    struct VertexOut {
        float4 position [[position]];
        float4 color;
        float2 offset;
        float3 conic;
    };

    vertex VertexOut gaussianSplatVertex(uint vid [[vertex_id]],
                                         uint iid [[instance_id]],
                                         const device SplatIn *splats [[buffer(0)]],
                                         constant Uniforms &u [[buffer(1)]],
                                         const device uint *order [[buffer(2)]]) {
        SplatIn s = splats[order[iid]];
        VertexOut out;
        out.color = float4(0.0f);
        out.offset = float2(0.0f);
        out.conic = float3(1.0f, 0.0f, 1.0f);
        float4 cam4 = u.view * float4(s.positionOpacity.xyz, 1.0f);
        float depth = -cam4.z;
        if (depth < 0.02f) {
            out.position = float4(2.0f, 2.0f, 0.5f, 1.0f);
            return out;
        }
        float4 q = s.rotation;
        float w = q.x; float x = q.y; float y = q.z; float z = q.w;
        float3 axis0 = float3(1.0f - 2.0f * (y * y + z * z),
                              2.0f * (x * y + w * z), 2.0f * (x * z - w * y));
        float3 axis1 = float3(2.0f * (x * y - w * z),
                              1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z + w * x));
        float3 axis2 = float3(2.0f * (x * z + w * y),
                              2.0f * (y * z - w * x), 1.0f - 2.0f * (x * x + y * y));
        float3 a0 = axis0 * (s.scale.x * u.cameraSize.w);
        float3 a1 = axis1 * (s.scale.y * u.cameraSize.w);
        float3 a2 = axis2 * (s.scale.z * u.cameraSize.w);
        float3x3 sigma = float3x3(a0 * a0.x, a0 * a0.y, a0 * a0.z)
                       + float3x3(a1 * a1.x, a1 * a1.y, a1 * a1.z)
                       + float3x3(a2 * a2.x, a2 * a2.y, a2 * a2.z);
        float3x3 rot = float3x3(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
        float3x3 covCam = rot * sigma * transpose(rot);
        float f = u.params.x;
        float3 j0 = float3(f / depth, 0.0f, f * cam4.x / (depth * depth));
        float3 j1 = float3(0.0f, f / depth, f * cam4.y / (depth * depth));
        float ca = dot(j0, covCam * j0) + 0.3f;
        float cb = dot(j0, covCam * j1);
        float cc = dot(j1, covCam * j1) + 0.3f;
        float det = ca * cc - cb * cb;
        if (det <= 0.0f) {
            out.position = float4(2.0f, 2.0f, 0.5f, 1.0f);
            return out;
        }
        float mid = 0.5f * (ca + cc);
        float disc = sqrt(max(0.0f, mid * mid - det));
        float l1 = mid + disc;
        float l2 = max(mid - disc, 0.01f);
        float2 v1;
        if (abs(cb) > 1e-6f) {
            v1 = normalize(float2(cb, l1 - ca));
        } else {
            v1 = ca >= cc ? float2(1.0f, 0.0f) : float2(0.0f, 1.0f);
        }
        float2 v2 = float2(-v1.y, v1.x);
        float r1 = min(3.0f * sqrt(l1), 160.0f);
        float r2 = min(3.0f * sqrt(l2), 160.0f);
        float2 corner;
        if (vid == 0 || vid == 3) { corner = float2(-1.0f, -1.0f); }
        else if (vid == 1) { corner = float2(1.0f, -1.0f); }
        else if (vid == 2 || vid == 4) { corner = float2(1.0f, 1.0f); }
        else { corner = float2(-1.0f, 1.0f); }
        float2 offset = corner.x * v1 * r1 + corner.y * v2 * r2;
        float4 clip = u.viewProjection * float4(s.positionOpacity.xyz, 1.0f);
        clip.x += offset.x * 2.0f / u.params.y * clip.w;
        clip.y += offset.y * 2.0f / u.params.z * clip.w;
        out.position = clip;
        out.offset = offset;
        out.conic = float3(cc, -cb, ca) / det;
        float3 dir = normalize(s.positionOpacity.xyz - u.cameraSize.xyz);
        float3 basis = float3(-0.4886025f * dir.y, 0.4886025f * dir.z,
                              -0.4886025f * dir.x);
        float3 color = float3(0.5f) + s.dc.xyz * 0.2820948f
            + float3(dot(s.shR.xyz, basis), dot(s.shG.xyz, basis),
                     dot(s.shB.xyz, basis));
        out.color = float4(clamp(color, float3(0.0f), float3(1.0f)),
                           s.positionOpacity.w * u.params.w);
        return out;
    }

    fragment float4 gaussianSplatFragment(VertexOut in [[stage_in]]) {
        float2 d = in.offset;
        // 2.0 倍锐化指数：尾巴衰减更快，少一层雾感（两轮离线对照
        // 1.5->2.0 定版；等效 sigma 再收约 29%，quad 展开半径
        // 不变；2.5 开始颗粒化破洞，不取）
        float power = 2.0f * (-0.5f * (in.conic.x * d.x * d.x + in.conic.z * d.y * d.y)
                    - in.conic.y * d.x * d.y);
        if (power > 0.0f) { discard_fragment(); }
        float alpha = min(0.99f, in.color.a * exp(power));
        if (alpha < 0.004f) { discard_fragment(); }
        return float4(in.color.rgb, alpha);
    }
    """

    static func make(view: MTKView, model: GaussianSplatPrototypeModel) -> GaussianSplatRenderer? {
        guard !model.splats.isEmpty,
              MemoryLayout<GaussianSplat>.stride == 112,
              MemoryLayout<Uniforms>.stride == 160,
              let device = MTLCreateSystemDefaultDevice(),
              let commandQueue = device.makeCommandQueue() else { return nil }
        view.device = device
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.clearColor = MTLClearColor(red: 0.07, green: 0.07, blue: 0.08, alpha: 1.0)
        view.clearDepth = 1.0
        view.autoResizeDrawable = true
        view.isPaused = true
        view.enableSetNeedsDisplay = true
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: shaderSource, options: nil)
        } catch {
            print("[GaussianSplat] Metal shader 编译失败: \(error)")
            return nil
        }
        guard let vertexFunction = library.makeFunction(name: "gaussianSplatVertex"),
              let fragmentFunction = library.makeFunction(name: "gaussianSplatFragment")
        else { return nil }
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = vertexFunction
        descriptor.fragmentFunction = fragmentFunction
        descriptor.colorAttachments[0].pixelFormat = view.colorPixelFormat
        descriptor.colorAttachments[0].isBlendingEnabled = true
        descriptor.colorAttachments[0].rgbBlendOperation = .add
        descriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        descriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        descriptor.colorAttachments[0].alphaBlendOperation = .add
        descriptor.colorAttachments[0].sourceAlphaBlendFactor = .one
        descriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        descriptor.depthAttachmentPixelFormat = view.depthStencilPixelFormat
        guard let pipeline = try? device.makeRenderPipelineState(descriptor: descriptor)
        else { return nil }
        let depthDescriptor = MTLDepthStencilDescriptor()
        depthDescriptor.depthCompareFunction = .lessEqual
        depthDescriptor.isDepthWriteEnabled = false
        guard let depthState = device.makeDepthStencilState(descriptor: depthDescriptor)
        else { return nil }
        let splatBuffer: MTLBuffer? = model.splats.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return nil }
            return device.makeBuffer(bytes: base,
                                     length: model.splats.count * MemoryLayout<GaussianSplat>.stride,
                                     options: .storageModeShared)
        }
        let indexBuffers = (0..<2).compactMap { _ in
            device.makeBuffer(length: model.splats.count * MemoryLayout<UInt32>.stride,
                              options: .storageModeShared)
        }
        guard let splatBuffer, indexBuffers.count == 2 else { return nil }
        let initial = [UInt32](0..<UInt32(model.splats.count))
        initial.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                indexBuffers[0].contents().copyMemory(from: base, byteCount: raw.count)
            }
        }
        let renderer = GaussianSplatRenderer(
            view: view,
            positions: model.splats.map {
                SIMD3<Float>($0.positionOpacity.x, $0.positionOpacity.y, $0.positionOpacity.z)
            },
            commandQueue: commandQueue, pipeline: pipeline, depthState: depthState,
            splatBuffer: splatBuffer, indexBuffers: indexBuffers)
        view.delegate = renderer
        return renderer
    }

    func setCamera(_ camera: Camera) {
        self.camera = camera
        let forward = simd_normalize(camera.target - camera.eye)
        requestSort(eye: camera.eye, forward: forward)
        view?.setNeedsDisplay()
    }

    func redraw() { view?.setNeedsDisplay() }

    // MARK: 深度排序（后台合并请求，只算最新相机）

    private func requestSort(eye: SIMD3<Float>, forward: SIMD3<Float>) {
        sortLock.lock()
        sortToken += 1
        latestSort = (eye, forward, sortToken)
        if sortRunning { sortLock.unlock(); return }
        sortRunning = true
        sortLock.unlock()
        sortQueue.async { [weak self] in self?.sortLoop() }
    }

    private func sortLoop() {
        while true {
            sortLock.lock()
            guard let job = latestSort else {
                sortRunning = false
                sortLock.unlock()
                return
            }
            latestSort = nil
            sortLock.unlock()
            let depths = positions.map { simd_dot($0 - job.eye, job.forward) }
            var order = [UInt32](0..<UInt32(positions.count))
            order.sort { depths[Int($0)] > depths[Int($1)] }
            let token = job.token
            DispatchQueue.main.async { [weak self] in
                self?.installSorted(order, token: token)
            }
        }
    }

    private func installSorted(_ order: [UInt32], token: Int) {
        guard token > installedToken, token >= pendingToken else { return }
        pendingIndices = order
        pendingToken = token
        applyPendingIfPossible()
        view?.setNeedsDisplay()
    }

    @discardableResult
    private func applyPendingIfPossible() -> Bool {
        guard let order = pendingIndices, order.count == positions.count else { return false }
        let target = 1 - activeIndex
        inFlightLock.lock()
        let busy = inFlight[target] > 0
        inFlightLock.unlock()
        guard !busy else { return false }
        order.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                indexBuffers[target].contents().copyMemory(from: base, byteCount: raw.count)
            }
        }
        activeIndex = target
        installedToken = pendingToken
        pendingIndices = nil
        return true
    }

    // MARK: 相机矩阵（Metal NDC：z 0 到 1，右手系相机看 -z）

    static func basis(eye: SIMD3<Float>, target: SIMD3<Float>)
        -> (right: SIMD3<Float>, up: SIMD3<Float>, forward: SIMD3<Float>) {
        var forward = target - eye
        forward = simd_length(forward) > 1e-6 ? simd_normalize(forward) : SIMD3<Float>(0, 0, -1)
        var right = simd_cross(forward, SIMD3<Float>(0, 1, 0))
        right = simd_length(right) > 1e-6 ? simd_normalize(right) : SIMD3<Float>(1, 0, 0)
        return (right, simd_cross(right, forward), forward)
    }

    static func viewMatrix(camera: Camera) -> simd_float4x4 {
        let (right, up, forward) = basis(eye: camera.eye, target: camera.target)
        let back = -forward
        let eye = camera.eye
        return simd_float4x4(
            SIMD4<Float>(right.x, up.x, back.x, 0),
            SIMD4<Float>(right.y, up.y, back.y, 0),
            SIMD4<Float>(right.z, up.z, back.z, 0),
            SIMD4<Float>(-simd_dot(right, eye), -simd_dot(up, eye), -simd_dot(back, eye), 1))
    }

    static func viewProjection(camera: Camera, aspect: Float) -> simd_float4x4 {
        let f = 1 / tan(camera.fovRadians / 2)
        let near = camera.zNear, far = camera.zFar
        let projection = simd_float4x4(
            SIMD4<Float>(f / max(aspect, 0.01), 0, 0, 0),
            SIMD4<Float>(0, f, 0, 0),
            SIMD4<Float>(0, 0, far / (near - far), -1),
            SIMD4<Float>(0, 0, far * near / (near - far), 0))
        return projection * viewMatrix(camera: camera)
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        view.setNeedsDisplay()
    }

    func draw(in view: MTKView) {
        applyPendingIfPossible()
        guard let descriptor = view.currentRenderPassDescriptor,
              let drawable = view.currentDrawable,
              let commandBuffer = commandQueue.makeCommandBuffer(),
              let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor)
        else { return }
        if let camera, !positions.isEmpty,
           view.drawableSize.width > 0, view.drawableSize.height > 0 {
            let aspect = Float(view.drawableSize.width / view.drawableSize.height)
            var uniforms = Uniforms(
                viewProjection: Self.viewProjection(camera: camera, aspect: aspect),
                view: Self.viewMatrix(camera: camera),
                cameraSize: SIMD4<Float>(camera.eye.x, camera.eye.y, camera.eye.z,
                                         sizeScale),
                params: SIMD4<Float>(
                    Float(view.drawableSize.height) * 0.5 / tan(camera.fovRadians / 2),
                    Float(view.drawableSize.width), Float(view.drawableSize.height),
                    opacityScale))
            encoder.setRenderPipelineState(pipeline)
            encoder.setDepthStencilState(depthState)
            encoder.setVertexBuffer(splatBuffer, offset: 0, index: 0)
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 1)
            encoder.setVertexBuffer(indexBuffers[activeIndex], offset: 0, index: 2)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6,
                                   instanceCount: positions.count)
            let drawnIndex = activeIndex
            inFlightLock.lock()
            inFlight[drawnIndex] += 1
            inFlightLock.unlock()
            commandBuffer.addCompletedHandler { [weak self] _ in
                guard let self else { return }
                self.inFlightLock.lock()
                self.inFlight[drawnIndex] -= 1
                self.inFlightLock.unlock()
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

/// MTKView 封装 + 轨道相机：单指转、双指移、捏合缩放、双击复位。
/// 屋内档相机贴近中心看四周（距离小、视场 70 度），屋外按稳健
/// 包围盒看全；模型换了由父视图 .id(model.id) 整份重建，不在本
/// 视图里换缓冲。
private struct GaussianSplatMetalView: UIViewRepresentable {
    let model: GaussianSplatPrototypeModel
    let sizeScale: Float
    let opacityScale: Float
    let insideView: Bool
    let resetToken: Int
    let onUnavailable: () -> Void

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: nil)
        view.backgroundColor = UIColor(white: 0.07, alpha: 1)
        let coordinator = context.coordinator
        coordinator.renderer = GaussianSplatRenderer.make(view: view, model: model)
        if coordinator.renderer == nil {
            // makeUIView 里不直接改 SwiftUI 状态，下一轮再报
            let report = onUnavailable
            DispatchQueue.main.async { report() }
            return view
        }
        coordinator.view = view
        let rotate = UIPanGestureRecognizer(target: coordinator,
                                            action: #selector(Coordinator.handleRotate(_:)))
        rotate.maximumNumberOfTouches = 1
        view.addGestureRecognizer(rotate)
        let pan = UIPanGestureRecognizer(target: coordinator,
                                         action: #selector(Coordinator.handlePan(_:)))
        pan.minimumNumberOfTouches = 2
        pan.maximumNumberOfTouches = 2
        view.addGestureRecognizer(pan)
        view.addGestureRecognizer(UIPinchGestureRecognizer(
            target: coordinator, action: #selector(Coordinator.handlePinch(_:))))
        let doubleTap = UITapGestureRecognizer(target: coordinator,
                                               action: #selector(Coordinator.handleDoubleTap(_:)))
        doubleTap.numberOfTapsRequired = 2
        view.addGestureRecognizer(doubleTap)
        coordinator.apply(sizeScale: sizeScale, opacityScale: opacityScale,
                          inside: insideView, resetToken: resetToken)
        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {
        context.coordinator.apply(sizeScale: sizeScale, opacityScale: opacityScale,
                                  inside: insideView, resetToken: resetToken)
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(model: model, inside: insideView, resetToken: resetToken)
    }

    final class Coordinator: NSObject {
        var renderer: GaussianSplatRenderer?
        weak var view: MTKView?
        private let center: SIMD3<Float>
        private let sceneRadius: Float
        private let initialEye: SIMD3<Float>?
        private let initialFovRadians: Float?
        private var inside: Bool
        private var lastResetToken: Int
        private var yaw: Float = 0.7
        private var pitch: Float = 0.42
        private var distance: Float = 3
        private var target: SIMD3<Float>

        init(model: GaussianSplatPrototypeModel, inside: Bool, resetToken: Int) {
            center = (model.minP + model.maxP) * 0.5
            sceneRadius = max(simd_length(model.maxP - model.minP) * 0.5, 0.15)
            initialEye = model.initialEye
            initialFovRadians = model.initialFovRadians
            self.inside = inside
            lastResetToken = resetToken
            target = (model.minP + model.maxP) * 0.5
            super.init()
            resetCamera()
        }

        private func resetCamera() {
            // SHARP：回到原照片机位（眼在 initialEye、看向场景中心
            // 深度处），yaw/pitch 归零后轨道拖动从原视角起步
            if let eye0 = initialEye {
                target = SIMD3<Float>(eye0.x, eye0.y, center.z)
                yaw = 0
                pitch = 0
                distance = max(abs(center.z - eye0.z), 0.3)
                return
            }
            target = center
            yaw = 0.7
            if inside {
                pitch = 0.08
                distance = max(0.25, sceneRadius * 0.18)
            } else {
                pitch = 0.42
                // 竖直视场 60 度看全 + 15% 余量（同 sceneFitDistance 口径）
                distance = sceneRadius / tan(Float.pi / 6) * 1.15
            }
        }

        func apply(sizeScale: Float, opacityScale: Float, inside: Bool, resetToken: Int) {
            guard let renderer else { return }
            var cameraDirty = false
            if inside != self.inside {
                self.inside = inside
                resetCamera()
                cameraDirty = true
            }
            if resetToken != lastResetToken {
                lastResetToken = resetToken
                resetCamera()
                cameraDirty = true
            }
            if renderer.sizeScale != sizeScale || renderer.opacityScale != opacityScale {
                renderer.sizeScale = sizeScale
                renderer.opacityScale = opacityScale
                renderer.redraw()
            }
            // 首帧相机还没给过时 cameraDirty 为假，靠下面这个标志兜底
            if cameraDirty || !cameraSent { sendCamera() }
        }

        private var cameraSent = false

        private var eye: SIMD3<Float> {
            target + distance * SIMD3<Float>(cos(pitch) * sin(yaw), sin(pitch),
                                              cos(pitch) * cos(yaw))
        }

        private func sendCamera() {
            cameraSent = true
            renderer?.setCamera(GaussianSplatRenderer.Camera(
                eye: eye, target: target,
                fovRadians: initialFovRadians
                    ?? (inside ? 70 : 60) * Float.pi / 180,
                zNear: 0.01,
                zFar: distance + sceneRadius * 4 + 10))
        }

        @objc func handleRotate(_ gesture: UIPanGestureRecognizer) {
            let t = gesture.translation(in: gesture.view)
            yaw -= Float(t.x) * 0.008
            pitch = max(-1.35, min(1.35, pitch + Float(t.y) * 0.008))
            gesture.setTranslation(.zero, in: gesture.view)
            sendCamera()
        }

        @objc func handlePan(_ gesture: UIPanGestureRecognizer) {
            let t = gesture.translation(in: gesture.view)
            let height = max(Float(gesture.view?.bounds.height ?? 600), 1)
            let fov: Float = (inside ? 70 : 60) * Float.pi / 180
            let metersPerPoint = distance * 2 * tan(fov / 2) / height
            let (right, up, _) = GaussianSplatRenderer.basis(eye: eye, target: target)
            // 拖着场景走：手指右移场景右移（目标左移），手指下移同理
            target -= right * (Float(t.x) * metersPerPoint)
            target += up * (Float(t.y) * metersPerPoint)
            gesture.setTranslation(.zero, in: gesture.view)
            sendCamera()
        }

        @objc func handlePinch(_ gesture: UIPinchGestureRecognizer) {
            guard gesture.scale > 0 else { return }
            distance = max(0.12, min(sceneRadius * 8 + 5, distance / Float(gesture.scale)))
            gesture.scale = 1
            sendCamera()
        }

        @objc func handleDoubleTap(_ gesture: UITapGestureRecognizer) {
            resetCamera()
            sendCamera()
        }
    }
}

// MARK: - SHARP 离线增强（2026-12-24）
//
// 选一张照片上传云端 agent-host 跑苹果 SHARP，瘦身约 20 万高斯
// PLY 回手机，用上面的 Metal 高斯渲染器看。云端是试用机
// （2027-03-15 到期），只是离线增强：断了扫描本体照常。
// 坐标：SHARP 是相机系（x 右、y 下、z 前），转 Y-up
// (x,-y,-z) 后原机位在原点看 -z，打开即照片视角。
// 内置地址/令牌/示例任务在装机版注入，源码原件留空，
// 设置页可改（隧道重启地址会变）。

enum SharpConfig {
    static let defaultServerURL = "" // SHARP_BUILD_URL
    static let defaultToken = "" // SHARP_BUILD_TOKEN
    static let defaultJobID = "" // SHARP_BUILD_JOB

    static var serverURL: String {
        let stored = UserDefaults.standard.string(forKey: "sharp.serverURL") ?? ""
        let value = stored.trimmingCharacters(in: .whitespacesAndNewlines)
        let chosen = value.isEmpty ? defaultServerURL : value
        return chosen.hasSuffix("/") ? String(chosen.dropLast()) : chosen
    }

    static var token: String {
        let stored = UserDefaults.standard.string(forKey: "sharp.token") ?? ""
        let value = stored.trimmingCharacters(in: .whitespacesAndNewlines)
        return value.isEmpty ? defaultToken : value
    }

    static var lastJobID: String {
        get {
            let stored = UserDefaults.standard.string(forKey: "sharp.lastJobID") ?? ""
            return stored.isEmpty ? defaultJobID : stored
        }
        set { UserDefaults.standard.set(newValue, forKey: "sharp.lastJobID") }
    }
}

private enum SharpError: LocalizedError {
    case notConfigured
    case http(Int, String)
    case badResponse(String)
    case failed(String)
    case timeout

    var errorDescription: String? {
        switch self {
        case .notConfigured:
            return "SHARP 服务器还没配：到设置页填服务器地址和访问令牌"
        case .http(let code, let body):
            return "服务器返回 \(code)\(body.isEmpty ? "" : "：\(body)")"
        case .badResponse(let why):
            return "服务器响应看不懂：\(why)"
        case .failed(let why):
            return "云端生成失败：\(why)"
        case .timeout:
            return "等太久了（25 分钟）：云端可能还在跑，稍后点「看上次结果」"
        }
    }
}

private enum SharpClient {
    private static func request(_ path: String, method: String = "GET",
                                body: Data? = nil,
                                contentType: String? = nil) throws -> URLRequest {
        let base = SharpConfig.serverURL
        guard !base.isEmpty, let url = URL(string: base + path) else {
            throw SharpError.notConfigured
        }
        var req = URLRequest(url: url)
        req.httpMethod = method
        req.timeoutInterval = 120
        if !SharpConfig.token.isEmpty {
            req.setValue("Bearer \(SharpConfig.token)",
                         forHTTPHeaderField: "Authorization")
        }
        if let body { req.httpBody = body }
        if let contentType {
            req.setValue(contentType, forHTTPHeaderField: "Content-Type")
        }
        return req
    }

    private static func send(_ req: URLRequest) async throws -> Data {
        let (data, response) = try await URLSession.shared.data(for: req)
        guard let http = response as? HTTPURLResponse else {
            throw SharpError.badResponse("不是 HTTP 响应")
        }
        guard (200..<300).contains(http.statusCode) else {
            let text = String(data: data.prefix(300), encoding: .utf8) ?? ""
            throw SharpError.http(http.statusCode, text)
        }
        return data
    }

    private static func jsonObject(_ data: Data) throws -> [String: Any] {
        guard let obj = try? JSONSerialization.jsonObject(with: data),
              let dict = obj as? [String: Any] else {
            throw SharpError.badResponse("不是 JSON 对象")
        }
        return dict
    }

    static func upload(jpeg: Data) async throws -> String {
        let req = try request("/jobs", method: "POST", body: jpeg,
                              contentType: "image/jpeg")
        let dict = try jsonObject(try await send(req))
        for key in ["id", "job_id", "jobId"] {
            if let id = dict[key] as? String, !id.isEmpty { return id }
        }
        throw SharpError.badResponse("上传响应里没有任务 id")
    }

    static func status(jobID: String) async throws -> (status: String, error: String) {
        let req = try request("/jobs/\(jobID)")
        let dict = try jsonObject(try await send(req))
        let status = (dict["status"] as? String)
            ?? (dict["state"] as? String) ?? ""
        let error = (dict["error"] as? String)
            ?? (dict["message"] as? String) ?? ""
        return (status.lowercased(), error)
    }

    static func downloadResult(jobID: String) async throws -> Data {
        let req = try request("/jobs/\(jobID)/result")
        let data = try await send(req)
        guard data.count > 100,
              String(data: data.prefix(3), encoding: .utf8) == "ply" else {
            throw SharpError.badResponse("结果不是 PLY 文件（\(data.count) 字节）")
        }
        return data
    }
}

/// SHARP 瘦身 PLY 解析（二进制小端）：vertex 字段
/// x y z f_dc_0..2 opacity(logit) scale_0..2(log) rot_0..3(wxyz)，
/// 外加 intrinsic/image_size 元数据元素。转 Y-up 后摊成渲染器
/// 的 GaussianSplat；球谐只有直流项，方向系数补 0。
private enum SharpPLYParser {
    private struct Element {
        let name: String
        let count: Int
        let properties: [(name: String, type: String)]
        var stride: Int { properties.reduce(0) { $0 + typeSize($1.type) } }
    }

    private static func typeSize(_ type: String) -> Int {
        switch type {
        case "char", "uchar", "int8", "uint8": return 1
        case "short", "ushort", "int16", "uint16": return 2
        case "int", "uint", "int32", "uint32", "float", "float32": return 4
        case "double", "float64": return 8
        default: return 0
        }
    }

    static func parse(_ data: Data) throws -> GaussianSplatPrototypeModel {
        guard let headerEnd = data.range(of: Data("end_header".utf8)),
              let newline = data.range(of: Data("\n".utf8),
                                       in: headerEnd.upperBound..<data.count)
        else { throw SharpError.badResponse("PLY 头不完整") }
        let headerText = String(data: data[..<headerEnd.lowerBound],
                                encoding: .utf8) ?? ""
        guard headerText.contains("binary_little_endian") else {
            throw SharpError.badResponse("PLY 不是二进制小端")
        }
        var elements: [Element] = []
        for line in headerText.split(separator: "\n") {
            let parts = line.split(separator: " ").map(String.init)
            if parts.count == 3, parts[0] == "element",
               let count = Int(parts[2]) {
                elements.append(Element(name: parts[1], count: count,
                                        properties: []))
            } else if parts.count == 3, parts[0] == "property",
                      !elements.isEmpty {
                let last = elements.removeLast()
                elements.append(Element(
                    name: last.name, count: last.count,
                    properties: last.properties + [(parts[2], parts[1])]))
            } else if parts.first == "property", parts.contains("list") {
                throw SharpError.badResponse("PLY 含 list 属性，解析不了")
            }
        }
        guard let vertex = elements.first(where: { $0.name == "vertex" }),
              vertex.count > 0 else {
            throw SharpError.badResponse("PLY 里没有 vertex")
        }
        var offsets: [String: Int] = [:]
        var cursor = newline.upperBound
        for element in elements {
            offsets[element.name] = cursor
            cursor += element.count * element.stride
        }
        guard cursor <= data.count else {
            throw SharpError.badResponse("PLY 数据截断")
        }
        var fieldOffset: [String: Int] = [:]
        var acc = 0
        for prop in vertex.properties {
            fieldOffset[prop.name] = acc
            acc += typeSize(prop.type)
        }
        for required in ["x", "y", "z", "f_dc_0", "opacity",
                         "scale_0", "rot_0"] where fieldOffset[required] == nil {
            throw SharpError.badResponse("PLY 缺字段 \(required)")
        }

        // 元数据：内参 fy + 图像高 -> 竖直视场（读不到就用 60 度）
        var fov: Float = 60 * .pi / 180
        if let intr = elements.first(where: { $0.name == "intrinsic" }),
           let img = elements.first(where: { $0.name == "image_size" }),
           let intrOff = offsets["intrinsic"], let imgOff = offsets["image_size"],
           intr.count >= 9, img.count >= 2 {
            let fy = readFloat(data, intrOff + 4 * 4)
            let height = readInt(data, imgOff + 4)
            if fy > 10, height > 10 {
                fov = min(max(2 * atan(Float(height) / (2 * fy)),
                              20 * .pi / 180), 100 * .pi / 180)
            }
        }

        let stride = vertex.stride
        let base = offsets["vertex"] ?? 0
        let step = max(1, vertex.count / 450_000)
        var splats: [GaussianSplat] = []
        splats.reserveCapacity(min(vertex.count, 450_000))
        var positions: [SIMD3<Float>] = []
        positions.reserveCapacity(splats.capacity)
        func field(_ i: Int, _ name: String) -> Float {
            guard let off = fieldOffset[name] else { return 0 }
            return readFloat(data, base + i * stride + off)
        }
        var i = 0
        while i < vertex.count {
            defer { i += step }
            let x = field(i, "x"), y = field(i, "y"), z = field(i, "z")
            guard x.isFinite, y.isFinite, z.isFinite,
                  z > 0.05, z < 100 else { continue }
            let opacity = 1 / (1 + exp(-field(i, "opacity")))
            guard opacity.isFinite, opacity > 0.02 else { continue }
            func sigma(_ name: String) -> Float {
                let s = exp(field(i, name))
                return s.isFinite ? min(max(s, 0.0005), 0.5) : 0.005
            }
            // 相机系 -> Y-up：(x,-y,-z)；四元数共轭同变换
            // (w,x,y,z) -> (w,x,-y,-z)
            var q = SIMD4<Float>(field(i, "rot_0"), field(i, "rot_1"),
                                 -field(i, "rot_2"), -field(i, "rot_3"))
            let qLen = simd_length(q)
            q = qLen > 1e-6 ? q / qLen : SIMD4<Float>(1, 0, 0, 0)
            let pos = SIMD3<Float>(x, -y, -z)
            positions.append(pos)
            splats.append(GaussianSplat(
                positionOpacity: SIMD4<Float>(pos.x, pos.y, pos.z,
                                              min(opacity, 0.99)),
                scale: SIMD4<Float>(sigma("scale_0"), sigma("scale_1"),
                                    sigma("scale_2"), 0),
                rotation: q,
                dc: SIMD4<Float>(field(i, "f_dc_0"), field(i, "f_dc_1"),
                                 field(i, "f_dc_2"), 0),
                shR: .zero, shG: .zero, shB: .zero))
        }
        guard splats.count >= 100 else {
            throw SharpError.badResponse("PLY 有效高斯太少（\(splats.count)）")
        }
        let (minP, maxP) = GaussianSplatBuilder.robustBounds(positions)
        return GaussianSplatPrototypeModel(
            generation: 0, splats: splats, minP: minP, maxP: maxP,
            scanMode: .object,
            statsText: "SHARP 高斯 \(splats.count) 个（单图生成，瘦身回手机）",
            trainingText: "单图推断：边缘和遮挡后是猜的，不替代激光实测",
            initialEye: .zero, initialFovRadians: fov)
    }

    private static func readFloat(_ data: Data, _ offset: Int) -> Float {
        guard offset + 4 <= data.count else { return 0 }
        return data.withUnsafeBytes { raw in
            raw.loadUnaligned(fromByteOffset: offset, as: Float.self)
        }
    }

    private static func readInt(_ data: Data, _ offset: Int) -> Int {
        guard offset + 4 <= data.count else { return 0 }
        return data.withUnsafeBytes { raw in
            Int(raw.loadUnaligned(fromByteOffset: offset, as: Int32.self))
        }
    }
}

private final class SharpController: ObservableObject {
    @Published var model: GaussianSplatPrototypeModel?
    @Published var busy = false
    @Published var status = ""
    private var task: Task<Void, Never>?

    /// 进页自动看上次结果（没有就只显示说明，不自动上传）
    func loadLastIfNeeded() {
        guard model == nil, !busy else { return }
        let jobID = SharpConfig.lastJobID
        guard !jobID.isEmpty, !SharpConfig.serverURL.isEmpty else { return }
        resume(jobID: jobID, announce: "正在取上次的 SHARP 结果…")
    }

    func start(jpeg: Data) {
        guard !busy else { return }
        busy = true
        status = "正在上传照片（\(jpeg.count / 1024) KB）…"
        task = Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                let jobID = try await SharpClient.upload(jpeg: jpeg)
                SharpConfig.lastJobID = jobID
                self.status = "已上传，云端生成中（约7分钟，可先关页稍后看上次结果）…"
                try await self.pollAndLoad(jobID: jobID)
            } catch is CancellationError {
                self.status = "已停止等待；云端任务可能还在跑，稍后点「看上次结果」"
            } catch {
                self.status = (error as? LocalizedError)?.errorDescription
                    ?? "失败：\(error.localizedDescription)"
            }
            self.busy = false
        }
    }

    func resume(jobID: String, announce: String) {
        guard !busy else { return }
        busy = true
        status = announce
        task = Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                try await self.pollAndLoad(jobID: jobID)
            } catch is CancellationError {
                self.status = "已停止等待"
            } catch {
                self.status = (error as? LocalizedError)?.errorDescription
                    ?? "失败：\(error.localizedDescription)"
            }
            self.busy = false
        }
    }

    func cancel() { task?.cancel() }

    @MainActor private func pollAndLoad(jobID: String) async throws {
        let deadline = Date().addingTimeInterval(25 * 60)
        let started = Date()
        while true {
            let (state, error) = try await SharpClient.status(jobID: jobID)
            switch state {
            case "done", "completed", "complete", "success", "succeeded":
                status = "生成完成，正在下载高斯（约11MB）…"
                let data = try await SharpClient.downloadResult(jobID: jobID)
                status = "正在解析高斯…"
                let parsed = try await Task.detached(priority: .userInitiated) {
                    try SharpPLYParser.parse(data)
                }.value
                model = parsed
                status = parsed.statsText
                return
            case "failed", "error", "cancelled", "canceled":
                throw SharpError.failed(error.isEmpty ? state : error)
            default:
                if Date() > deadline { throw SharpError.timeout }
                let waited = Int(Date().timeIntervalSince(started))
                status = "云端生成中（\(state.isEmpty ? "排队" : state)，"
                    + "已等 \(waited / 60) 分 \(waited % 60) 秒，约7分钟）…"
                try await Task.sleep(nanoseconds: 5_000_000_000)
            }
        }
    }
}

/// SHARP 增强页：选照片 -> 上传云端 -> 瘦身高斯回手机渲染。
/// 不碰扫描数据；结果只存本页内存。
struct SharpEnhanceView: View {
    @StateObject private var controller = SharpController()
    @State private var pickedItem: PhotosPickerItem?
    @State private var sizeScale = 1.5
    @State private var opacityScale = 1.0
    @State private var resetToken = 0
    @State private var metalUnavailable = false

    var body: some View {
        VStack(spacing: 10) {
            if let model = controller.model, !metalUnavailable {
                GaussianSplatMetalView(model: model, sizeScale: Float(sizeScale),
                                       opacityScale: Float(opacityScale),
                                       insideView: false, resetToken: resetToken,
                                       onUnavailable: { metalUnavailable = true })
                    .id(model.id)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                Spacer()
                Image(systemName: "wand.and.stars").font(.largeTitle)
                    .foregroundColor(.secondary)
                Text(metalUnavailable
                     ? "这台设备上 Metal 渲染建不起来，SHARP 高斯显示不了；扫描本体不受影响。"
                     : "选一张照片上传云端 SHARP，单图生成 3D 高斯，瘦身到约20万个回手机看，打开就是照片视角，拖动可看邻近角度。云端约7分钟一张；边缘和遮挡后是推断猜的，不替代激光实测。")
                    .font(.footnote).foregroundColor(.secondary)
                    .multilineTextAlignment(.center).padding(.horizontal)
                Spacer()
            }
            if controller.model != nil, !metalUnavailable {
                HStack(spacing: 8) {
                    Text("点大小").font(.footnote).foregroundColor(.secondary)
                    Slider(value: $sizeScale, in: 0.4...2.5)
                    Text(String(format: "%.2f×", sizeScale))
                        .font(.footnote).foregroundColor(.secondary)
                        .frame(width: 48, alignment: .trailing)
                }
                HStack(spacing: 8) {
                    Text("单指转 · 双指移 · 捏合缩放 · 双击回原视角")
                        .font(.caption2).foregroundColor(.secondary)
                    Spacer()
                    Button("回原视角") { resetToken += 1 }
                        .buttonStyle(.bordered)
                }
            }
            if controller.busy {
                ProgressView()
                Text(controller.status).font(.footnote)
                    .foregroundColor(.secondary)
                    .multilineTextAlignment(.center)
                Button("停止等待", role: .destructive) { controller.cancel() }
            } else {
                if !controller.status.isEmpty {
                    Text(controller.status).font(.footnote)
                        .foregroundColor(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                HStack(spacing: 12) {
                    PhotosPicker(selection: $pickedItem, matching: .images) {
                        Label("选照片生成", systemImage: "photo.badge.plus")
                    }
                    .buttonStyle(.borderedProminent)
                    if !SharpConfig.lastJobID.isEmpty {
                        Button("看上次结果") {
                            metalUnavailable = false
                            controller.resume(
                                jobID: SharpConfig.lastJobID,
                                announce: "正在取上次的 SHARP 结果…")
                        }
                        .buttonStyle(.bordered)
                    }
                }
            }
        }
        .padding(.horizontal)
        .padding(.bottom, 8)
        .onAppear { controller.loadLastIfNeeded() }
        .onChange(of: pickedItem) { _, item in
            guard let item else { return }
            Task {
                guard let data = try? await item.loadTransferable(type: Data.self),
                      let jpeg = Self.prepareJPEG(data) else {
                    controller.status = "这张照片读不出来，换一张试试"
                    return
                }
                metalUnavailable = false
                controller.start(jpeg: jpeg)
            }
        }
    }

    /// 扶正方向 + 长边压到 1920 + JPEG：上传快，SHARP 够用
    private static func prepareJPEG(_ data: Data) -> Data? {
        guard let image = UIImage(data: data) else { return nil }
        let longEdge = max(image.size.width, image.size.height)
        let scale = longEdge > 1920 ? 1920 / longEdge : 1
        let size = CGSize(width: image.size.width * scale,
                          height: image.size.height * scale)
        let renderer = UIGraphicsImageRenderer(size: size)
        let upright = renderer.image { _ in
            image.draw(in: CGRect(origin: .zero, size: size))
        }
        return upright.jpegData(compressionQuality: 0.85)
    }
}
