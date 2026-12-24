import ARKit
import Combine
import Foundation
import ImageIO
import MetalKit
import ModelIO
import SceneKit
import simd
import UIKit

/// 导出器：PLY / XYZ（纯文本，一定能打开）、OBJ（走 ModelIO）、USDZ，
/// 外加 2026-12-13 原型验证后逐字节翻译的 E57 / LAS / PCD / PTS
/// （Z-up 点云）与 COLMAP 文本模型（数据集帧 + 稠密点抽稀）。
/// 2026-12-13 距离显示：稠密点没存采集距离（MeshStore.DensePoint
/// 只有 position/color/samples/birthTime/support/contradiction），
/// 不编造、也不改存档格式；统一用距 AR 世界原点 (0,0,0) 的欧氏
/// 距离（会话原点、米，见 distanceFromOrigin）。Z-up 变换是换轴
/// 加变号、保长，Y-up / Z-up 算出的距离一字不差；现有稠密点、
/// 网格回退、旧存档都直接可用。真彩一律保留，距离只进标量/
/// intensity 字段；唯独「PLY 距离着色」一项把 RGB 换成色带。
/// XYZ / OBJ / USDZ / COLMAP 不动。
enum Exporters {
    /// 返回 (文件 URL, 灰点比例%)。灰点比例 = 颜色为 (128,128,128) 的顶点占比，
    /// 只在带颜色导出时算（P6：扫完房间导出 PLY 后，状态文字里显示灰点比例）。
    static func export(meshStore: MeshStore, format: ExportFormat, withColor: Bool) throws -> (url: URL, grayRatio: Int?) {
        let stamp0 = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
        // PLY 清理点云：只走 MeshStore 的清理后稠密快照（全量，不抽稀）。
        // 没稠密点就中文报错、绝不退回网格顶点冒充清理结果；清理后一个点不剩同样报错。
        // 颜色开关语义与原始 PLY 一致（稠密同帧色，没有灰点一说，grayRatio 返回 nil）。
        if format == .plyCleaned {
            guard meshStore.hasDensePoints else {
                throw NSError(domain: "LiDARScan", code: 6,
                              userInfo: [NSLocalizedDescriptionKey: "还没稠密点云，先开始扫描走一圈"])
            }
            let cleaned = meshStore.cleanedDenseSnapshot()
            guard !cleaned.vertices.isEmpty else {
                throw NSError(domain: "LiDARScan", code: 7,
                              userInfo: [NSLocalizedDescriptionKey: "清理后没有可导出的点，换个位置再扫一圈"])
            }
            // writePLY 按顶点下标取色：带颜色导出时两组长度必须一致，不一致宁可报错不越界
            guard !withColor || cleaned.colors.count == cleaned.vertices.count else {
                throw NSError(domain: "LiDARScan", code: 8,
                              userInfo: [NSLocalizedDescriptionKey: "清理点云颜色数据不完整，请重扫后再导出"])
            }
            let url = FileManager.default.temporaryDirectory.appendingPathComponent("scan-cleaned-\(stamp0).ply")
            try writePLY(vertices: cleaned.vertices, colors: withColor ? cleaned.colors : nil, to: url)
            return (url, nil)
        }
        // E57 / LAS / PCD / PTS：优先稠密原始全量、无稠密退回网格顶点，
        // 转 Z-up（与 PLY 的 Y-up 不同），详见本文件 Z-up 点云一节
        if format == .e57 || format == .las || format == .pcd || format == .pts {
            return try exportZUp(format: format, meshStore: meshStore,
                                 withColor: withColor, stamp: stamp0)
        }
        // 原始 PLY / 距离着色 PLY / XYZ 优先稠密深度点云（原始全量、不清理；
        // 后台队列调用方已保证；颜色同帧取的，没有灰点一说，grayRatio
        // 返回 nil）。没稠密点才退回网格顶点。OBJ / USDZ 仍是网格
        // （点云没有面）。距离着色与原始 PLY 同一份数据，只换 RGB，
        // 且不看「导出带颜色」开关（选了这一项就是要看色带）。
        if format == .ply || format == .plyDistanceColored || format == .xyz, meshStore.hasDensePoints {
            let dense = meshStore.denseSnapshot()
            if format == .ply {
                let url = FileManager.default.temporaryDirectory.appendingPathComponent("scan-dense-\(stamp0).ply")
                try writePLY(vertices: dense.vertices, colors: withColor ? dense.colors : nil, to: url)
                return (url, nil)
            }
            if format == .plyDistanceColored {
                let url = FileManager.default.temporaryDirectory.appendingPathComponent("scan-distance-\(stamp0).ply")
                try writePLY(vertices: dense.vertices,
                             colors: distanceColors(vertices: dense.vertices), to: url)
                return (url, nil)
            }
            let url = FileManager.default.temporaryDirectory.appendingPathComponent("scan-dense-\(stamp0).xyz")
            try writeXYZ(vertices: dense.vertices, colors: withColor ? dense.colors : nil, to: url)
            return (url, nil)
        }
        // 不过滤环境：扫物件按分类砍墙地天花板会把模型砍成悬空碎片
        //（2026-12-12 AR/3D 实看）；物件隔离靠 3D 页范围裁剪看，导出给全量
        let (vertices, normals, faces) = meshStore.mergedVerticesAndFaces(includeEnvironment: true)
        guard !vertices.isEmpty else {
            throw NSError(domain: "LiDARScan", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "还没扫到点，先开始扫描走一圈"])
        }
        // T8：清理 PLY 与 E57/LAS/PCD/PTS 已在上面单独返回（grayRatio nil），
        // 走到这里的只有退回网格顶点的原始 PLY 需要取真彩、算灰点比例
        // （距离着色的颜色由坐标现算，不碰颜色缓存）。XYZ 只有坐标、
        // OBJ 没写颜色、USDZ 是深青单色（AR Quick Look 不读顶点色），
        // 这三种取了色也用不上，还白白扫一遍颜色缓存/渲染最新帧。
        // 颜色走扫描中攒的缓存（按位置查），不是只拿最后一帧现算
        let colors: [SIMD3<UInt8>]? = ((format == .ply || format == .xyz || format == .obj) && withColor)
            ? meshStore.colors(for: vertices) : nil
        let grayRatio: Int? = colors.map { list in
            guard !list.isEmpty else { return 0 }
            let gray = list.filter { $0 == SIMD3<UInt8>(128, 128, 128) }.count
            return Int(Float(gray) / Float(list.count) * 100)
        }
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
        let dir = FileManager.default.temporaryDirectory
        switch format {
        case .ply:
            let url = dir.appendingPathComponent("scan-\(stamp).ply")
            try writePLY(vertices: vertices, colors: colors, to: url)
            return (url, grayRatio)
        case .plyCleaned:
            // 上面已单独处理（有稠密点返回清理版、没有直接报错），正常走不到这里；
            // 为 switch 穷尽保留，口径一致：不拿网格顶点冒充清理点云
            throw NSError(domain: "LiDARScan", code: 6,
                          userInfo: [NSLocalizedDescriptionKey: "还没稠密点云，先开始扫描走一圈"])
        case .plyDistanceColored:
            // 网格回退（没稠密点）：与原始 PLY 退回同一份网格顶点，
            // RGB 换距离色带、不看颜色开关，scalar_distance 照写
            let url = dir.appendingPathComponent("scan-distance-\(stamp).ply")
            try writePLY(vertices: vertices, colors: distanceColors(vertices: vertices), to: url)
            return (url, nil)
        case .xyz:
            let url = dir.appendingPathComponent("scan-\(stamp).xyz")
            try writeXYZ(vertices: vertices, colors: colors, to: url)
            return (url, nil)
        case .obj:
            let url = dir.appendingPathComponent("scan-\(stamp).obj")
            try writeOBJ(vertices: vertices, normals: normals, faces: faces, colors: colors, to: url)
            return (url, nil)
        case .usdz:
            let url = dir.appendingPathComponent("scan-\(stamp).usdz")
            // T8：colors 明确传 nil（深青单色，见 writeUSDZ 注释），灰点比例也不报
            try writeUSDZ(vertices: vertices, normals: normals, faces: faces, colors: nil, to: url)
            return (url, nil)
        case .e57, .las, .pcd, .pts:
            // 上面已单独处理（稠密优先、退回网格都在 zUpCloud 里），
            // 正常走不到这里；为 switch 穷尽保留，口径同一份实现
            return try exportZUp(format: format, meshStore: meshStore,
                                 withColor: withColor, stamp: stamp)
        }
    }

    /// Depth Pro 2 补洞估算层单独导出（2026-12-24）：默认导出
    /// （PLY/XYZ/E57/CAD 包等）一律不混入估算点；要拿估算层只能走
    /// 这里，文件名带 depthfill-estimated，文件头 comment 明说估算、
    /// 非实测、勿用于尺寸，并多一列 scalar_confidence（原激光
    /// 置信度 0/1，conf0 补出质量明显更差，见补洞报告）。
    static func exportDepthFillPLY(meshStore: MeshStore) throws -> URL {
        let points = meshStore.depthFillSnapshot()
        guard !points.isEmpty else {
            throw NSError(domain: "LiDARScan", code: 210,
                          userInfo: [NSLocalizedDescriptionKey:
                                        "还没有补洞估算层，先在设置页补一帧"])
        }
        let stamp = ISO8601DateFormatter().string(from: Date())
            .replacingOccurrences(of: ":", with: "")
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("scan-depthfill-estimated-\(stamp).ply")
        var data = Data()
        data.reserveCapacity(points.count * 20 + 512)
        func append(_ s: String) { data.append(contentsOf: s.utf8) }
        append("ply\nformat binary_little_endian 1.0\n")
        append("comment ESTIMATED layer: Depth Pro 2 depth completion, "
               + "laser-anchored scale; NOT measured points, "
               + "do not use for dimensions\n")
        append("comment scalar_confidence: original LiDAR confidence "
               + "(0 low / 1 medium); filled where confidence < 2, depth <= 5m\n")
        append("comment scalar_distance: meters from AR world origin "
               + "(0,0,0); not capture range\n")
        append("element vertex \(points.count)\n")
        append("property float x\nproperty float y\nproperty float z\n")
        append("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        append("property float scalar_distance\n")
        append("property uchar scalar_confidence\n")
        append("end_header\n")
        for point in points {
            let v = point.position
            let c = point.color
            appendLE32(v.x.bitPattern, to: &data)
            appendLE32(v.y.bitPattern, to: &data)
            appendLE32(v.z.bitPattern, to: &data)
            data.append(c.x); data.append(c.y); data.append(c.z)
            appendLE32(distanceFromOrigin(v).bitPattern, to: &data)
            data.append(point.confidence)
        }
        try data.write(to: url)
        return url
    }

    /// 距 AR 世界原点 (0,0,0) 的欧氏距离（米）。这是会话原点
    /// （开始扫描时手机所在处附近、ARKit 定下的原点），不是采集
    /// 那一刻距手机的距离——后者根本没存，不编造。Double 里算再
    /// 收回 Float：坐标本身是 Float，平方和不先掉精度。各格式共用
    /// 这一份，同一份扫描导出的距离值互相对得上（LAS 毫米量化、
    /// PTS 四位小数除外）。
    private static func distanceFromOrigin(_ p: SIMD3<Float>) -> Float {
        let x = Double(p.x), y = Double(p.y), z = Double(p.z)
        return Float((x * x + y * y + z * z).squareRoot())
    }

    /// 「PLY 距离着色」的 RGB：近红 → 橙 → 绿 → 蓝 → 远紫
    /// （ScanDistancePalette.stops，与扫描页同色），按本份数据的
    /// 实际距离拉伸，但两端取 1% / 99% 百分位而不是 min/max：
    /// 稠密原始点云里几个飞点就能把 max 顶到几十米，按 min/max
    /// 拉伸整团点会挤成一片红。百分位外的点钳到两端色（标量
    /// scalar_distance 仍是真值，想看全量程在 CloudCompare 里
    /// 切标量场自己拉）。百分位口径：排序后下标 =
    /// round(p * (n-1))。百分位区间退化（点太少/大半同距）退回
    /// min/max；全同距给中段绿。
    private static func distanceColors(vertices: [SIMD3<Float>]) -> [SIMD3<UInt8>] {
        guard !vertices.isEmpty else { return [] }
        let distances = vertices.map { distanceFromOrigin($0) }
        let sorted = distances.sorted()
        func percentile(_ p: Double) -> Float {
            let index = Swift.min(sorted.count - 1,
                                  Swift.max(0, Int((p * Double(sorted.count - 1)).rounded())))
            return sorted[index]
        }
        var near = percentile(0.01)
        var far = percentile(0.99)
        if !(far > near) {
            near = sorted[0]
            far = sorted[sorted.count - 1]
        }
        guard far > near else {
            return [SIMD3<UInt8>](repeating: ScanDistancePalette.color(normalized: 0.5),
                                  count: vertices.count)
        }
        return distances.map {
            ScanDistancePalette.color(normalized: ($0 - near) / (far - near))
        }
    }

    /// PLY binary_little_endian 1.0（2026-12-24 由 ASCII 改二进制：
    /// 98 万点 49MB -> 约 19MB，第三方加载快得多；CloudCompare/
    /// MeshLab/Blender/Open3D 均认）。element vertex N / float x y z
    /// [+ uchar r g b] + float scalar_distance（距 AR 世界原点米数，
    /// scalar_ 前缀是 CloudCompare 认标量场的口径）。标量放颜色之后；
    /// 「导出带颜色」关时标量照写。所有 PLY 出口共用这一份。
    // fileprivate：同文件的 SavedScanStore.exportPLY 复用，不另抄。
    fileprivate static func writePLY(vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>]?, to url: URL) throws {
        var data = Data()
        data.reserveCapacity(vertices.count * (colors == nil ? 16 : 19) + 384)
        func append(_ s: String) { data.append(contentsOf: s.utf8) }
        append("ply\nformat binary_little_endian 1.0\n")
        append("comment scalar_distance: meters from AR world origin (0,0,0); not capture range\n")
        append("element vertex \(vertices.count)\n")
        append("property float x\nproperty float y\nproperty float z\n")
        if colors != nil {
            append("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        }
        append("property float scalar_distance\n")
        append("end_header\n")
        for (i, v) in vertices.enumerated() {
            appendLE32(v.x.bitPattern, to: &data)
            appendLE32(v.y.bitPattern, to: &data)
            appendLE32(v.z.bitPattern, to: &data)
            if let c = colors?[i] {
                data.append(c.x); data.append(c.y); data.append(c.z)
            }
            appendLE32(distanceFromOrigin(v).bitPattern, to: &data)
        }
        try data.write(to: url)
    }

    /// XYZ：带颜色时 6 列 "x y z r g b"（XYZRGB，CloudCompare/MeshLab
    /// 认；2026-12-24 补色，此前只有坐标），无色 3 列。无文件头可写
    /// 口径，列数本身即口径。
    private static func writeXYZ(vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>]?, to url: URL) throws {
        var data = Data()
        data.reserveCapacity(vertices.count * (colors == nil ? 24 : 36))
        for (i, v) in vertices.enumerated() {
            if let c = colors?[i] {
                data.append(contentsOf: "\(v.x) \(v.y) \(v.z) \(c.x) \(c.y) \(c.z)\n".utf8)
            } else {
                data.append(contentsOf: "\(v.x) \(v.y) \(v.z)\n".utf8)
            }
        }
        try data.write(to: url)
    }

    /// 网格面过滤（OBJ/USDZ 共用，2026-12-24）：ARKit 粗网格偶有
    /// 跨空拉长的桥接面（边长数米），把包围盒撑到点云外、形状看着
    /// 外扩。边长 >0.75 米的面丢弃并压缩顶点；正常网格三角边约
    /// 厘米级，不受影响。丢面数返回供文件头明示。注意这治不了
    /// 网格本身比稠密点云范围大的部分（网格是另一套重建），尺寸
    /// 仍以点云为准，文件头写明。
    private static func filteredMesh(vertices: [SIMD3<Float>], normals: [SIMD3<Float>],
                                     faces: [UInt32], colors: [SIMD3<UInt8>]?)
        -> (vertices: [SIMD3<Float>], normals: [SIMD3<Float>], faces: [UInt32],
            colors: [SIMD3<UInt8>]?, droppedFaces: Int) {
        let colors = (colors?.count == vertices.count) ? colors : nil
        var keptFaces: [UInt32] = []
        keptFaces.reserveCapacity(faces.count)
        var dropped = 0
        let maxEdge2: Float = 0.75 * 0.75
        for f in stride(from: 0, to: faces.count - 2, by: 3) {
            let a = Int(faces[f]), b = Int(faces[f + 1]), c = Int(faces[f + 2])
            guard a < vertices.count, b < vertices.count, c < vertices.count else {
                dropped += 1; continue
            }
            let va = vertices[a], vb = vertices[b], vc = vertices[c]
            func edge2(_ p: SIMD3<Float>, _ q: SIMD3<Float>) -> Float {
                let d = p - q; return simd_dot(d, d)
            }
            if edge2(va, vb) > maxEdge2 || edge2(vb, vc) > maxEdge2 || edge2(vc, va) > maxEdge2 {
                dropped += 1; continue
            }
            keptFaces.append(contentsOf: [faces[f], faces[f + 1], faces[f + 2]])
        }
        // 压缩未被任何面引用的顶点
        var remap: [UInt32: UInt32] = [:]
        var outV: [SIMD3<Float>] = []; var outN: [SIMD3<Float>] = []
        var outC: [SIMD3<UInt8>]? = colors == nil ? nil : []
        var outF: [UInt32] = []; outF.reserveCapacity(keptFaces.count)
        for idx in keptFaces {
            if let mapped = remap[idx] {
                outF.append(mapped)
            } else {
                let mapped = UInt32(outV.count)
                remap[idx] = mapped
                outV.append(vertices[Int(idx)])
                if Int(idx) < normals.count { outN.append(normals[Int(idx)]) }
                if colors != nil { outC?.append(colors![Int(idx)]) }
                outF.append(mapped)
            }
        }
        if outN.count != outV.count { outN = [] }
        return (outV, outN, outF, outC, dropped)
    }

    /// OBJ（2026-12-24 改手写）：v 行带 0-1 顶点色（带颜色开关开时；
    /// 此前走 ModelIO 无色灰模）、vn 法线、f 用 v//vn。坐标 AR 世界
    /// Y-up 米，与稠密 PLY 同坐标系。网格是 ARKit 粗重建、范围可
    /// 大于稠密点云，只能看形状，量尺寸用点云，文件头明示。
    private static func writeOBJ(vertices: [SIMD3<Float>], normals: [SIMD3<Float>],
                                 faces: [UInt32], colors: [SIMD3<UInt8>]?, to url: URL) throws {
        let mesh = filteredMesh(vertices: vertices, normals: normals, faces: faces, colors: colors)
        guard !mesh.vertices.isEmpty, mesh.faces.count >= 3 else {
            throw NSError(domain: "LiDARScan", code: 4,
                          userInfo: [NSLocalizedDescriptionKey: "网格过滤后没有可导出的面，先扫一圈再导 OBJ"])
        }
        var data = Data()
        data.reserveCapacity(mesh.vertices.count * 80 + mesh.faces.count * 8)
        data.append(contentsOf: ("# LiDARScan OBJ mesh: ARKit coarse mesh, Y-up meters, "
            + "vertex colors when enabled; mesh extent may exceed dense point cloud, "
            + "do not measure dimensions from mesh\n"
            + "# dropped \(mesh.droppedFaces) stretched faces (edge > 0.75m)\n").utf8)
        for (i, v) in mesh.vertices.enumerated() {
            if let c = mesh.colors?[i] {
                data.append(contentsOf: "v \(v.x) \(v.y) \(v.z) \(Float(c.x) / 255) \(Float(c.y) / 255) \(Float(c.z) / 255)\n".utf8)
            } else {
                data.append(contentsOf: "v \(v.x) \(v.y) \(v.z)\n".utf8)
            }
        }
        let hasNormals = mesh.normals.count == mesh.vertices.count
        if hasNormals {
            for n in mesh.normals {
                data.append(contentsOf: "vn \(n.x) \(n.y) \(n.z)\n".utf8)
            }
        }
        for f in stride(from: 0, to: mesh.faces.count, by: 3) {
            let a = mesh.faces[f] + 1, b = mesh.faces[f + 1] + 1, c = mesh.faces[f + 2] + 1
            if hasNormals {
                data.append(contentsOf: "f \(a)//\(a) \(b)//\(b) \(c)//\(c)\n".utf8)
            } else {
                data.append(contentsOf: "f \(a) \(b) \(c)\n".utf8)
            }
        }
        try data.write(to: url)
    }

    /// 精细模型 OBJ（2026-12-15 第 6 项）：手写文本，不走 ModelIO（那个不带
    /// 顶点色）。v 行带 0-1 顶点色（MeshLab/Blender/CloudCompare 认；
    /// 不认的软件忽略多余三列，几何照开），vn 法线，f 用 v//vn。
    /// 颜色是照片多帧混合的顶点色，没有纹理图集/UV，如实写在文件头。
    /// 坐标保持 AR 世界 Y-up、米，不居中不贴地（和稠密 PLY 同坐标系可对照）。
    static func exportFineModelOBJ(_ model: FineModel) throws -> URL {
        guard !model.vertices.isEmpty, model.faces.count >= 3,
              model.colors.count == model.vertices.count,
              model.normals.count == model.vertices.count else {
            throw NSError(domain: "LiDARScan", code: 9,
                          userInfo: [NSLocalizedDescriptionKey: "精细模型数据不完整，请重新生成"])
        }
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("scan-fine-\(stamp).obj")
        var data = Data()
        data.reserveCapacity(model.vertices.count * 90 + model.faces.count * 8)
        data.append(contentsOf: ("# 扫一扫 Pro 精细模型: 稀疏 TSDF + surface nets, "
            + "照片多帧加权顶点色(无纹理图集/UV), AR 世界 Y-up 米, 未修漂移\n"
            + "# \(model.statsText)\n").utf8)
        for (i, v) in model.vertices.enumerated() {
            let c = model.colors[i]
            data.append(contentsOf: "v \(v.x) \(v.y) \(v.z) \(Float(c.x) / 255) \(Float(c.y) / 255) \(Float(c.z) / 255)\n".utf8)
        }
        for n in model.normals {
            data.append(contentsOf: "vn \(n.x) \(n.y) \(n.z)\n".utf8)
        }
        for f in stride(from: 0, to: model.faces.count, by: 3) {
            let a = model.faces[f] + 1, b = model.faces[f + 1] + 1, c = model.faces[f + 2] + 1
            data.append(contentsOf: "f \(a)//\(a) \(b)//\(b) \(c)//\(c)\n".utf8)
        }
        try data.write(to: url)
        return url
    }

    /// USDZ（P9）：改走 SceneKit 导出——把 ModelViewer 已有的 modelMesh
    /// （顶点色 float4）放进 SCNScene，调 scene.write(to: .usdz)。
    /// 手写的 ZIP 和 CRC32 已删（之前 ZIP 没有按 USDZ 规范做 64 字节对齐，
    /// AR Quick Look 很可能打不开）。两个渲染修正保留，在建几何之前做：
    /// ① 模型按包围盒居中贴地（中心 XZ 归零、底部 y=0），AR 里落在锚点正前方地面上；
    /// ② 按法线修正三角绕向（几何法线与顶点法线反向就翻转），保证外表面朝外、不被背面剔除。
    /// 注意：AR Quick Look 不读顶点色，导出记录里不要写“带颜色”。
    /// 材质必须单色深青：系统预览背景是白色且改不了，之前带颜色导出时
    /// diffuse 设白、顶点色又被忽略，白模型贴白背景看不见（2026-12-11 真机反馈）；
    /// 深青在白背景和 AR 实景里都拉得开对比，带法线保留 lambert 立体感。
    private static func writeUSDZ(vertices: [SIMD3<Float>], normals: [SIMD3<Float>],
                                  faces: [UInt32], colors: [SIMD3<UInt8>]?, to url: URL) throws {
        // 先滤跨空桥接面（同 OBJ，2026-12-24），再居中贴地
        let filtered = filteredMesh(vertices: vertices, normals: normals, faces: faces, colors: colors)
        let vertices = filtered.vertices
        let normals = filtered.normals
        let faces = filtered.faces
        guard !vertices.isEmpty, faces.count >= 3 else {
            throw NSError(domain: "LiDARScan", code: 5,
                          userInfo: [NSLocalizedDescriptionKey: "网格过滤后没有可导出的面，先扫一圈再导 USDZ"])
        }
        // ① 居中贴地
        var minP = vertices[0], maxP = vertices[0]
        for v in vertices {
            minP = SIMD3<Float>(Swift.min(minP.x, v.x), Swift.min(minP.y, v.y), Swift.min(minP.z, v.z))
            maxP = SIMD3<Float>(Swift.max(maxP.x, v.x), Swift.max(maxP.y, v.y), Swift.max(maxP.z, v.z))
        }
        let center = SIMD3<Float>((minP.x + maxP.x) / 2, minP.y, (minP.z + maxP.z) / 2)
        let centeredVertices = vertices.map { $0 - center }
        // ② 按法线修正绕向
        var fixedFaces = faces
        for f in 0..<(faces.count / 3) {
            let i0 = Int(faces[f * 3]), i1 = Int(faces[f * 3 + 1]), i2 = Int(faces[f * 3 + 2])
            guard i0 < centeredVertices.count, i1 < centeredVertices.count, i2 < centeredVertices.count else { continue }
            let v0 = centeredVertices[i0], v1 = centeredVertices[i1], v2 = centeredVertices[i2]
            let geoNormal = simd_cross(v1 - v0, v2 - v0)
            let n0 = i0 < normals.count ? normals[i0] : SIMD3<Float>(0, 1, 0)
            let n1 = i1 < normals.count ? normals[i1] : SIMD3<Float>(0, 1, 0)
            let n2 = i2 < normals.count ? normals[i2] : SIMD3<Float>(0, 1, 0)
            if simd_dot(geoNormal, n0 + n1 + n2) < 0 {
                fixedFaces[f * 3 + 1] = faces[f * 3 + 2]
                fixedFaces[f * 3 + 2] = faces[f * 3 + 1]
            }
        }
        let geometry = SCNGeometry.modelMesh(vertices: centeredVertices, faces: fixedFaces, colors: colors,
                                             normals: normals,
                                             solidColor: UIColor(displayP3Red: 0.02, green: 0.32, blue: 0.45, alpha: 1.0))
        let scene = SCNScene()
        scene.rootNode.addChildNode(SCNNode(geometry: geometry))
        let ok = scene.write(to: url, options: nil, delegate: nil, progressHandler: nil)
        guard ok else {
            throw NSError(domain: "LiDARScan", code: 5,
                          userInfo: [NSLocalizedDescriptionKey: "生成 USDZ 失败"])
        }
    }

    // MARK: - v2：轨迹导出（TUM / JSON，按设置页的导出格式）

    static func exportTrajectory(store: TrajectoryStore) throws -> URL {
        // T8：一次快照同时拿 samples + settings。分开读两遍的话，导出跑在后台、
        // 记录/设置在主线程变，可能拿到「新设置 + 旧轨迹」甚至读到正在改的数组。
        let snapshot = store.snapshot()
        let samples = snapshot.samples
        guard !samples.isEmpty else {
            throw NSError(domain: "LiDARScan", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "还没记到轨迹点，先打开「记录轨迹」走一圈"])
        }
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
        let dir = FileManager.default.temporaryDirectory
        switch snapshot.settings.exportFormat {
        case .tum:
            let url = dir.appendingPathComponent("trajectory-\(stamp).tum")
            try writeTUM(samples: samples, to: url)
            return url
        case .json:
            let url = dir.appendingPathComponent("trajectory-\(stamp).json")
            try writeTrajectoryJSON(samples: samples, to: url)
            return url
        }
    }

    /// 轨迹导出过滤（2026-12-24）：跟踪失效段位置飞出（实测单步
    /// 跳 13.79 米）会带偏第三方回放/配准。速度门限 3 米/秒（步行
    /// 爬楼远低于此）；被拒点不更新锚点，失效后真实位置若已走远，
    /// 连续 3 个互相自洽的点重新接纳为新段，不整段误杀。原始采样
    /// 不动，只过滤导出。JSON 同口径。
    private static func filteredTrajectory(_ samples: [TrajectorySample]) -> [TrajectorySample] {
        var kept: [TrajectorySample] = []
        var pending: [TrajectorySample] = []
        func plausible(from a: TrajectorySample, to b: TrajectorySample) -> Bool {
            let dt = max(b.timestamp - a.timestamp, 0.001)
            let d = b.position - a.position
            return simd_length(d) <= max(1.0, Float(3.0 * dt))
        }
        for s in samples {
            guard s.position.x.isFinite, s.position.y.isFinite, s.position.z.isFinite else { continue }
            if let last = kept.last, pending.isEmpty {
                if plausible(from: last, to: s) { kept.append(s) } else { pending = [s] }
            } else if let lastPending = pending.last {
                if plausible(from: lastPending, to: s) {
                    pending.append(s)
                    if pending.count >= 3 {
                        // 新段自洽：但若与旧锚点其实接得上（飞出后回来），
                        // pending 首点是飞出点，不能整段接纳——只在新段
                        // 末点与旧锚点仍不 plausible 时才认新段
                        if let last = kept.last, plausible(from: last, to: s) {
                            kept.append(s)
                        } else {
                            kept.append(contentsOf: pending)
                        }
                        pending = []
                    }
                } else if let last = kept.last, plausible(from: last, to: s) {
                    pending = []
                    kept.append(s)
                } else {
                    pending = [s]
                }
            } else {
                kept.append(s)
            }
        }
        return kept
    }

    /// TUM：每行 "timestamp tx ty tz qx qy qz qw"（evo / CloudCompare 可读）
    /// 注意：String(format:) 必须指定 en_US_POSIX，否则部分语言环境下小数点会写成逗号
    private static func writeTUM(samples: [TrajectorySample], to url: URL) throws {
        let locale = Locale(identifier: "en_US_POSIX")
        let samples = filteredTrajectory(samples)
        var text = ""
        text.reserveCapacity(samples.count * 64)
        for s in samples {
            let q = s.quaternion.vector
            text += String(format: "%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n", locale: locale,
                           s.timestamp, s.position.x, s.position.y, s.position.z,
                           q.x, q.y, q.z, q.w)
        }
        try text.write(to: url, atomically: true, encoding: .utf8)
    }

    /// JSON：同结构数组 [{timestamp, position:[x,y,z], quaternion:[x,y,z,w]}]
    private static func writeTrajectoryJSON(samples: [TrajectorySample], to url: URL) throws {
        let array: [[String: Any]] = filteredTrajectory(samples).map { s in
            let q = s.quaternion.vector
            return [
                "timestamp": s.timestamp,
                "position": [s.position.x, s.position.y, s.position.z],
                "quaternion": [q.x, q.y, q.z, q.w]
            ]
        }
        let data = try JSONSerialization.data(withJSONObject: array, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: url)
    }

    // MARK: - v2：照片比对导出包（叠加后的 PLY + 原照片 JPG + 位姿 JSON）

    static func exportMatchPackage(vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>], photo: PhotoSample) throws -> [URL] {
        guard !vertices.isEmpty else {
            throw NSError(domain: "LiDARScan", code: 3,
                          userInfo: [NSLocalizedDescriptionKey: "还没扫到点云，先去扫描页扫一圈"])
        }
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
        let dir = FileManager.default.temporaryDirectory
        let plyURL = dir.appendingPathComponent("match-\(stamp).ply")
        try writePLY(vertices: vertices, colors: colors, to: plyURL)
        let jpgURL = dir.appendingPathComponent("photo-\(stamp).jpg")
        try photo.imageData.write(to: jpgURL)
        let poseURL = dir.appendingPathComponent("photo-pose-\(stamp).json")
        try writePhotoPoseJSON(photo: photo, to: poseURL)
        return [plyURL, jpgURL, poseURL]
    }

    /// 照片位姿 JSON：拍照时的相机 4x4 矩阵 + 内参 3x3 + 照片尺寸 + 时间戳。
    /// 原有键名一字不变，只新增 hasDepth：这张照片拍照同帧有没有可用深度
    /// （没有深度时叠加包全部保留扫描色，收包的人看这个键就知道为什么没贴照片色）。
    /// 深度数组本身不进 JSON（几万个浮点，不是位姿文件该装的）。
    private static func writePhotoPoseJSON(photo: PhotoSample, to url: URL) throws {
        let dict: [String: Any] = [
            "timestamp": photo.timestamp,
            "cameraTransform": (0..<4).map { r in (0..<4).map { c in photo.transform[c][r] } },
            "intrinsics": (0..<3).map { r in (0..<3).map { c in photo.intrinsics[c][r] } },
            "imageWidth": Int(photo.imageSize.width),
            "imageHeight": Int(photo.imageSize.height),
            "hasDepth": photo.depth != nil
        ]
        let data = try JSONSerialization.data(withJSONObject: dict, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: url)
    }


    // MARK: - 平面尺寸清单（2026-12-22 借 blender-anything 先量后建）
    //
    // 手机端轻量版 lidar-to-cad：只做轴对齐平面拟合——三轴各按 5cm
    // 直方图找强峰（地面/天花/墙面多半落在峰上），峰位用峰带内点
    // 加权平均，附支持点数和该平面上的展开范围。斜墙/圆柱认不出，
    // 多房间多楼层时总长宽高是整团跨度不是一间房，清单里明说，
    // 不冒充整屋 CAD。漂移会把平面峰抹宽，峰越宽越不可信。
    static func exportRoomDimensions(meshStore: MeshStore) throws -> URL {
        meshStore.waitForPendingDepthProcessing()
        guard meshStore.hasDensePoints else {
            throw exportError(60, "还没稠密点云，先开始扫描走一圈再导尺寸清单")
        }
        let pts = meshStore.cleanedDenseSnapshot(maxPoints: 300_000).vertices
            .filter { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }
        guard pts.count >= 500 else {
            throw exportError(61, "点太少拟合不出平面，多扫一圈再导尺寸清单")
        }
        func percentile(_ values: [Float], _ p: Double) -> Float {
            let s = values.sorted()
            return s[min(s.count - 1, max(0, Int((p * Double(s.count - 1)).rounded())))]
        }
        func robustSpan(_ axis: (SIMD3<Float>) -> Float) -> (Float, Float) {
            let vs = pts.map(axis)
            return (percentile(vs, 0.005), percentile(vs, 0.995))
        }
        struct Plane { let pos: Float; let support: Int; let width: Float
                       let loA: Float; let hiA: Float; let loB: Float; let hiB: Float }
        func planes(axis: Int) -> [Plane] {
            let bin: Float = 0.05
            var hist: [Int: Int] = [:]
            for p in pts { hist[Int(floor(p[axis] / bin)), default: 0] += 1 }
            let minSupport = max(500, pts.count / 50)
            var chosen: [Plane] = []
            for (key, count) in hist.sorted(by: { $0.value > $1.value }) {
                guard count >= minSupport, chosen.count < 8 else { break }
                let centre = (Float(key) + 0.5) * bin
                guard chosen.allSatisfy({ abs($0.pos - centre) > 0.3 }) else { continue }
                let slab = pts.filter { abs($0[axis] - centre) <= 0.075 }
                guard slab.count >= minSupport else { continue }
                let pos = slab.reduce(Float(0)) { $0 + $1[axis] } / Float(slab.count)
                let others = [0, 1, 2].filter { $0 != axis }
                let a = slab.map { $0[others[0]] }, b = slab.map { $0[others[1]] }
                let width = (percentile(slab.map { $0[axis] }, 0.9)
                             - percentile(slab.map { $0[axis] }, 0.1))
                chosen.append(Plane(pos: pos, support: slab.count, width: width,
                                    loA: percentile(a, 0.01), hiA: percentile(a, 0.99),
                                    loB: percentile(b, 0.01), hiB: percentile(b, 0.99)))
            }
            return chosen.sorted { $0.pos < $1.pos }
        }
        let xSpan = robustSpan { $0.x }, ySpan = robustSpan { $0.y }, zSpan = robustSpan { $0.z }
        let yPlanes = planes(axis: 1), xPlanes = planes(axis: 0), zPlanes = planes(axis: 2)
        func f(_ v: Float) -> String { String(format: "%.2f", Double(v)) }
        var md = "# 平面尺寸清单\n\n"
        md += "生成：扫一扫 Pro 手机端轴对齐平面拟合（5cm 直方图找峰），点数 \(pts.count)（抽稀后）。\n"
        md += "口径：斜墙/圆柱认不出；多房间多楼层时总跨度不是一间房；漂移会把峰抹宽（峰宽列），宽峰尺寸只作参考。\n\n"
        md += "## 总跨度（0.5%–99.5% 稳健范围）\n\n"
        md += "- X：\(f(xSpan.0)) ~ \(f(xSpan.1)) 米，跨度 \(f(xSpan.1 - xSpan.0)) 米\n"
        md += "- Y（高）：\(f(ySpan.0)) ~ \(f(ySpan.1)) 米，跨度 \(f(ySpan.1 - ySpan.0)) 米\n"
        md += "- Z：\(f(zSpan.0)) ~ \(f(zSpan.1)) 米，跨度 \(f(zSpan.1 - zSpan.0)) 米\n\n"
        if let floor = yPlanes.first,
           let ceiling = yPlanes.last, ceiling.pos - floor.pos >= 1.8 {
            md += "## 房间长宽高（最外侧强平面估算）\n\n"
            md += "- 层高（地面峰 \(f(floor.pos)) → 天花峰 \(f(ceiling.pos))）：**\(f(ceiling.pos - floor.pos)) 米**\n"
            if let a = xPlanes.first, let b = xPlanes.last, b.pos - a.pos >= 1 {
                md += "- X 向墙距（\(f(a.pos)) → \(f(b.pos))）：**\(f(b.pos - a.pos)) 米**\n"
            }
            if let a = zPlanes.first, let b = zPlanes.last, b.pos - a.pos >= 1 {
                md += "- Z 向墙距（\(f(a.pos)) → \(f(b.pos))）：**\(f(b.pos - a.pos)) 米**\n"
            }
            md += "\n"
        }
        func table(_ title: String, _ list: [Plane], _ axisName: String,
                   _ aName: String, _ bName: String) {
            md += "## \(title)\n\n"
            if list.isEmpty { md += "没拟合出强平面。\n\n"; return }
            md += "| \(axisName) 位置(米) | 支持点 | 峰宽(米) | \(aName) 展开 | \(bName) 展开 |\n"
            md += "|---|---|---|---|---|\n"
            for p in list {
                md += "| \(f(p.pos)) | \(p.support) | \(f(p.width)) | \(f(p.loA))~\(f(p.hiA)) | \(f(p.loB))~\(f(p.hiB)) |\n"
            }
            md += "\n"
        }
        table("水平面（地面/天花/桌面）", yPlanes, "Y", "X", "Z")
        table("X 向竖直面（墙）", xPlanes, "X", "Y", "Z")
        table("Z 向竖直面（墙）", zPlanes, "Z", "X", "Y")
        md += "坐标：ARKit 世界轴，+Y 竖直向上，单位米；原点为会话原点。\n"
        let stamp = ISO8601DateFormatter().string(from: Date())
            .replacingOccurrences(of: ":", with: "")
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("room-dimensions-\(stamp).md")
        try md.write(to: url, atomically: true, encoding: .utf8)
        return url
    }

    // MARK: - CAD 数据包（2026-12-15，给电脑 lidar-to-cad 后处理）
    //
    // 手机不做一键整屋 CAD：lidar-to-cad 是电脑侧 Python/Agent 流程，
    // 整屋细节靠 Agent 逐项描 + 照片 + 卷尺核对。这里只把现有数据
    // 打成一个文件夹（照 COLMAP/数据集先例走系统文件夹分享，不引
    // 第三方 zip 库；存到「文件」或 AirDrop 都是整个文件夹）。
    // PLY 复用 writePLY 同一份写法（彩色、米、ARKit Y-up、含
    // scalar_distance 列），轨迹/融合照片/标注按现有数据可得给，
    // 没有就 manifest 里明说、不编。恢复只读档：有稠密点+轨迹就能导，
    // 无融合照片，如实标注。大点云内存口径同现有 PLY 导出（全量
    // 快照 + 一份文本 Data），调用方必须放后台队列并给忙碌提示。

    static func exportCADPackage(meshStore: MeshStore,
                                 trajectoryStore: TrajectoryStore) throws -> URL {
        meshStore.waitForPendingDepthProcessing()
        guard meshStore.hasDensePoints else {
            throw exportError(40, "还没稠密点云，先开始扫描走一圈再导 CAD 数据包")
        }
        let dense = meshStore.denseSnapshot()
        guard dense.colors.count == dense.vertices.count else {
            throw exportError(41, "稠密点云颜色数和点数对不上，请重扫后再导出")
        }
        var vertices: [SIMD3<Float>] = []
        var colors: [SIMD3<UInt8>] = []
        vertices.reserveCapacity(dense.vertices.count)
        colors.reserveCapacity(dense.vertices.count)
        for (i, v) in dense.vertices.enumerated()
        where v.x.isFinite && v.y.isFinite && v.z.isFinite {
            vertices.append(v)
            colors.append(dense.colors[i])
        }
        guard !vertices.isEmpty else {
            throw exportError(42, "稠密点云没有有效坐标，请重扫后再导出")
        }
        var minP = vertices[0], maxP = vertices[0]
        for v in vertices {
            minP = SIMD3<Float>(Swift.min(minP.x, v.x), Swift.min(minP.y, v.y), Swift.min(minP.z, v.z))
            maxP = SIMD3<Float>(Swift.max(maxP.x, v.x), Swift.max(maxP.y, v.y), Swift.max(maxP.z, v.z))
        }
        let samples = trajectoryStore.snapshot().samples
        let photos = meshStore.fusionSnapshot()
        let annotations = meshStore.annotationsSnapshot()
        let recovered = meshStore.recoveredReadOnly
        let isObject = meshStore.scanMode == .object
        let worldPoses: [(timestamp: TimeInterval, position: SIMD3<Float>)] =
            samples.compactMap { s in s.worldPosition.map { (s.timestamp, $0) } }
        let detection = ScanFloorDetection.detect(poses: worldPoses)

        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
        let output = FileManager.default.temporaryDirectory
            .appendingPathComponent("lidarscan-cad-\(stamp)-\(UUID().uuidString)", isDirectory: true)
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: output, withIntermediateDirectories: true)
            try writePLY(vertices: vertices, colors: colors,
                         to: output.appendingPathComponent("pointcloud.ply"))
            var files = ["pointcloud.ply", "manifest.json", "README.md",
                         "tape_measurements.md", "annotations.json"]
            if !samples.isEmpty {
                try writeTUM(samples: samples, to: output.appendingPathComponent("trajectory.tum"))
                let rows: [[String: Any]] = samples.map { s in
                    let q = s.quaternion.vector
                    return [
                        "timestamp": s.timestamp,
                        "relativePosition": [s.position.x, s.position.y, s.position.z],
                        "worldPosition": s.worldPosition.map { [$0.x, $0.y, $0.z] as Any } ?? NSNull(),
                        "quaternion": [q.x, q.y, q.z, q.w],
                        "orientationValid": s.orientationValid,
                    ]
                }
                try JSONSerialization.data(withJSONObject: rows,
                                           options: [.prettyPrinted, .sortedKeys])
                    .write(to: output.appendingPathComponent("trajectory.json"))
                files += ["trajectory.tum", "trajectory.json"]
            }
            if !photos.isEmpty {
                let photoDir = output.appendingPathComponent("photos", isDirectory: true)
                try fm.createDirectory(at: photoDir, withIntermediateDirectories: true)
                var rows: [[String: Any]] = []
                for (i, f) in photos.enumerated() {
                    let name = String(format: "keyframe-%03d.jpg", i + 1)
                    try f.imageJPEG.write(to: photoDir.appendingPathComponent(name))
                    rows.append([
                        "file": "photos/\(name)",
                        "timestamp": f.timestamp,
                        "imageWidth": f.imageWidth,
                        "imageHeight": f.imageHeight,
                        "cameraTransformRows": (0..<4).map { r in (0..<4).map { c in f.transform[c][r] } },
                        "depthIntrinsics": ["fx": f.fx, "fy": f.fy, "cx": f.cx, "cy": f.cy,
                                            "depthWidth": f.depthWidth, "depthHeight": f.depthHeight],
                    ])
                }
                try JSONSerialization.data(withJSONObject: rows,
                                           options: [.prettyPrinted, .sortedKeys])
                    .write(to: output.appendingPathComponent("photos.json"))
                files += ["photos/", "photos.json"]
            }
            let annotationRows: [[String: Any]] = annotations.map {
                ["text": $0.text,
                 "worldPosition": [$0.worldPosition.x, $0.worldPosition.y, $0.worldPosition.z]]
            }
            try JSONSerialization.data(withJSONObject: annotationRows,
                                       options: [.prettyPrinted, .sortedKeys])
                .write(to: output.appendingPathComponent("annotations.json"))

            let floors: [String: Any] = worldPoses.count >= 2
                ? ["recognised": detection.recognised,
                   "relativeFloorCount": detection.recognised ? detection.centres.count : 0,
                   "centresYMeters": detection.recognised ? detection.centres : [Float](),
                   "note": "centres are median phone heights of dwell plateaus; relative floors, not building floor numbers"]
                : ["recognised": false, "relativeFloorCount": 0, "centresYMeters": [Float](),
                   "note": "no world-coordinate trajectory, floors not detected"]
            let manifest: [String: Any] = [
                "format": "lidarscan-cad-package",
                "version": 1,
                "createdAt": ISO8601DateFormatter().string(from: Date()),
                "purpose": "input package for computer-side lidar-to-cad post-processing; not a finished CAD model",
                "units": "meters",
                "upAxis": "Y",
                "coordinateSystem": "ARKit world, right-handed, Y up; PLY is unconverted. For Z-up tools: X=x, Y=-z, Z=y",
                "pointCloud": [
                    "file": "pointcloud.ply", "pointCount": vertices.count,
                    "colored": true,
                    "boundsMin": [minP.x, minP.y, minP.z],
                    "boundsMax": [maxP.x, maxP.y, maxP.z],
                    "heightRangeYMeters": [minP.y, maxP.y],
                    "extraColumns": "scalar_distance = meters from AR world origin, not capture range",
                ],
                "scanMode": isObject ? "object" : "room",
                "recoveredReadOnly": recovered,
                "trajectory": ["sampleCount": samples.count,
                               "worldPositionCount": worldPoses.count,
                               "note": "trajectory.tum positions are relative to recording origin; trajectory.json worldPosition aligns with the PLY when present"],
                "photos": ["keyframeCount": photos.count,
                           "note": photos.isEmpty
                               ? "no fusion keyframes in this scan (e.g. recovered read-only); take wall photos separately"
                               : "sensor-orientation JPEGs, poses in photos.json; depth arrays not included"],
                "annotationCount": annotations.count,
                "floors": floors,
                "files": files,
            ]
            try JSONSerialization.data(withJSONObject: manifest,
                                       options: [.prettyPrinted, .sortedKeys])
                .write(to: output.appendingPathComponent("manifest.json"))
            try Data(cadREADME(pointCount: vertices.count, photoCount: photos.count,
                               sampleCount: samples.count, recovered: recovered).utf8)
                .write(to: output.appendingPathComponent("README.md"))
            try Data(cadTapeTemplate.utf8)
                .write(to: output.appendingPathComponent("tape_measurements.md"))
        } catch {
            try? fm.removeItem(at: output)
            throw error
        }
        return output
    }

    private static func cadREADME(pointCount: Int, photoCount: Int,
                                  sampleCount: Int, recovered: Bool) -> String {
        [
            "# 扫一扫 Pro CAD 数据包",
            "",
            "这是给电脑侧 lidar-to-cad 后处理的数据包，**不是手机一键生成的整屋 CAD**。",
            "整屋和细节要靠电脑上的 Agent 逐项描，并用墙面照片和卷尺数核对。",
            "",
            "## 包里有什么",
            "",
            "- pointcloud.ply：彩色稠密点云 \(pointCount) 点，单位米，ARKit 世界坐标 Y-up（Y 竖直向上），未换轴；多一列 scalar_distance（距 AR 原点的米数，不是采集距离），下游不认可忽略。",
            "- manifest.json：单位/轴向/点数/包围盒/高度范围/楼层识别（相对层）/文件清单。",
            "- trajectory.json / trajectory.tum：轨迹 \(sampleCount) 点。TUM 是相对记录起点的坐标；JSON 里 worldPosition 才和 PLY 同坐标系（旧数据可能为 null）。",
            "- photos/ + photos.json：融合关键帧照片 \(photoCount) 张（传感器方向，位姿在 JSON；不含深度数组）。",
            "- annotations.json：扫描标注（世界坐标）。",
            "- tape_measurements.md：卷尺数填写模板，先填再开工。",
            recovered ? "- 本包来自崩溃恢复只读档：只有稠密点和轨迹，没有融合照片和粗网格，墙面照片请另拍。" : "",
            "",
            "## 轴向",
            "",
            "PLY 是 Y-up。下游工具若要 Z-up：X = x，Y = -z，Z = y（米不变）。",
            "先看下游工具自己的说明再决定转不转，不要转两遍。",
            "",
            "## 建议流程",
            "",
            "1. 先拿一间矩形房试验，不要一上来整栋楼。",
            "2. 填 tape_measurements.md（至少 4-6 个卷尺数：长、宽、层高、门洞等）。",
            "3. 在电脑上把 pointcloud.ply 交给 lidar-to-cad 流程，照片和卷尺数一起给 Agent 核对。",
            "4. 精度以卷尺复核为准；点云有漂移，长走廊/多楼层顶部可能压缩，不要把点云当真值。",
            "",
        ].joined(separator: "\n")
    }

    private static let cadTapeTemplate = [
        "# 卷尺数（开工前填，单位米，量到厘米）",
        "",
        "房间/区域：",
        "日期：",
        "",
        "| 编号 | 量的是什么 | 起点 | 终点 | 卷尺数（米） | 备注 |",
        "|---|---|---|---|---|---|",
        "| 1 | 房间长 |  |  |  |  |",
        "| 2 | 房间宽 |  |  |  |  |",
        "| 3 | 层高（地面到天花） |  |  |  |  |",
        "| 4 | 门洞宽 |  |  |  |  |",
        "| 5 | 门洞高 |  |  |  |  |",
        "| 6 | 窗洞宽/高 |  |  |  |  |",
        "| 7 |  |  |  |  |  |",
        "| 8 |  |  |  |  |  |",
        "",
        "说明：至少 4-6 个数；起点终点写清是哪面墙/哪个角，照片里能找到。",
        "后处理做完拿这张表逐项复核，差多少如实记，不要只报平均数。",
        "",
    ].joined(separator: "\n")

    // MARK: - Z-up 点云格式（E57 / LAS / PCD / PTS，2026-12-13 原型逐字节翻译）
    //
    // 与 PLY/XYZ 的坐标口径不同：PLY/XYZ 是 ARKit 原世界坐标（Y-up）；
    // 这四种面向 BIM / 点云软件，统一转 Z-up 米制：X = x_arkit，
    // Y = -z_arkit，Z = y_arkit。转换只在 zUpCloud 一处做，各 writer
    // 收到的就已经是 Z-up，writer 内绝不再换轴。

    private static let exportPOSIXLocale = Locale(identifier: "en_US_POSIX")

    private static func exportError(_ code: Int, _ message: String) -> NSError {
        NSError(domain: "LiDARScan", code: code,
                userInfo: [NSLocalizedDescriptionKey: message])
    }

    /// %.17g：17 位有效数字，Double 写出再读回一字不差。必须固定
    /// en_US_POSIX，否则部分地区小数点会变逗号（E57 XML / COLMAP 共用）。
    private static func format17g(_ value: Double) -> String {
        String(format: "%.17g", locale: exportPOSIXLocale, value)
    }

    // 小端字节助手（显式移位写死，不靠内存布局；E57 的页 CRC 是唯一大端）
    private static func appendLE16(_ value: UInt16, to data: inout Data) {
        data.append(UInt8(value & 0xFF))
        data.append(UInt8((value >> 8) & 0xFF))
    }

    private static func appendLE32(_ value: UInt32, to data: inout Data) {
        for shift in stride(from: 0, through: 24, by: 8) {
            data.append(UInt8((value >> UInt32(shift)) & 0xFF))
        }
    }

    private static func appendLE64(_ value: UInt64, to data: inout Data) {
        for shift in stride(from: 0, through: 56, by: 8) {
            data.append(UInt8((value >> UInt64(shift)) & 0xFF))
        }
    }

    private static func appendBE32(_ value: UInt32, to data: inout Data) {
        for shift in stride(from: 24, through: 0, by: -8) {
            data.append(UInt8((value >> UInt32(shift)) & 0xFF))
        }
    }

    private static func storeLE16(_ value: UInt16, at offset: Int, in data: inout Data) {
        data[offset] = UInt8(value & 0xFF)
        data[offset + 1] = UInt8((value >> 8) & 0xFF)
    }

    private static func storeLE32(_ value: UInt32, at offset: Int, in data: inout Data) {
        for i in 0..<4 {
            data[offset + i] = UInt8((value >> UInt32(i * 8)) & 0xFF)
        }
    }

    private static func storeLE64(_ value: UInt64, at offset: Int, in data: inout Data) {
        for i in 0..<8 {
            data[offset + i] = UInt8((value >> UInt64(i * 8)) & 0xFF)
        }
    }

    /// 新点云格式的共同取数：优先稠密原始全量（denseSnapshot，不清理、
    /// 不抽稀），无稠密退回网格顶点（includeEnvironment: true，与 PLY
    /// 退回口径一致；带颜色时走 meshStore.colors(for:) 的扫描缓存色）。
    /// NaN/Inf 点连同对应颜色一起滤掉（LAS 的 Int32 转换对 NaN 会直接
    /// trap，E57 的 bounds 也会被毒掉）；滤完为空中文报错。
    /// 灰点比例只报 PLY 类，这里退回网格取色也不算（grayRatio 恒 nil）。
    private static func zUpCloud(meshStore: MeshStore, withColor: Bool) throws
        -> (points: [SIMD3<Float>], colors: [SIMD3<UInt8>]?) {
        let vertices: [SIMD3<Float>]
        let sourceColors: [SIMD3<UInt8>]?
        if meshStore.hasDensePoints {
            let dense = meshStore.denseSnapshot()
            vertices = dense.vertices
            sourceColors = withColor ? dense.colors : nil
        } else {
            let mesh = meshStore.mergedVerticesAndFaces(includeEnvironment: true)
            vertices = mesh.vertices
            sourceColors = withColor ? meshStore.colors(for: mesh.vertices) : nil
        }
        if let sourceColors = sourceColors, sourceColors.count != vertices.count {
            throw exportError(20, "点云颜色数和点数对不上，请重扫后再导出")
        }
        var points: [SIMD3<Float>] = []
        points.reserveCapacity(vertices.count)
        var colors: [SIMD3<UInt8>]? = sourceColors == nil ? nil : []
        colors?.reserveCapacity(vertices.count)
        for (i, v) in vertices.enumerated() {
            guard v.x.isFinite, v.y.isFinite, v.z.isFinite else { continue }
            // ARKit Y-up -> Z-up：X=x, Y=-z, Z=y（米）。与 PLY 不同，见本节头注释
            points.append(SIMD3<Float>(v.x, -v.z, v.y))
            if let sourceColors = sourceColors {
                colors?.append(sourceColors[i])
            }
        }
        guard !points.isEmpty else {
            throw exportError(21, "还没扫到可导出的点，先开始扫描走一圈")
        }
        return (points, colors)
    }

    /// E57 / LAS / PCD / PTS 的共同入口：取 Z-up 点云、按格式写文件。
    /// 灰点比例只报 PLY 类，这里恒返回 nil
    private static func exportZUp(format: ExportFormat, meshStore: MeshStore,
                                  withColor: Bool, stamp: String) throws -> (url: URL, grayRatio: Int?) {
        let cloud = try zUpCloud(meshStore: meshStore, withColor: withColor)
        let dir = FileManager.default.temporaryDirectory
        switch format {
        case .e57:
            let url = dir.appendingPathComponent("scan-\(stamp).e57")
            try writeE57(points: cloud.points, colors: cloud.colors, to: url)
            return (url, nil)
        case .las:
            let url = dir.appendingPathComponent("scan-\(stamp).las")
            try writeLAS(points: cloud.points, colors: cloud.colors, to: url)
            return (url, nil)
        case .pcd:
            let url = dir.appendingPathComponent("scan-\(stamp).pcd")
            try writePCD(points: cloud.points, colors: cloud.colors, to: url)
            return (url, nil)
        case .pts:
            let url = dir.appendingPathComponent("scan-\(stamp).pts")
            try writePTS(points: cloud.points, colors: cloud.colors, to: url)
            return (url, nil)
        case .ply, .plyCleaned, .plyDistanceColored, .xyz, .obj, .usdz:
            // 调用方只传上面四种，走不到这里；为 switch 穷尽保留
            throw exportError(24, "这个格式不走 Z-up 点云导出")
        }
    }

    // MARK: E57（ASTM E2807 v1.0 最小子集，原型 e57_proto.py）
    //
    // 一 scan、无图像/行列/时间戳；坐标 Float double 米制；
    // cartesianInvalidState（Integer 0..2）全 0；intensity Float
    // single = 距 AR 世界原点的米数（不是反射强度，description 与
    // intensityLimits 写明口径；isIntensityInvalid 可选、值恒有效
    // 就不写，pye57/libE57Format 自己写出的文件同样不带它）；
    // 可选颜色 Integer 0..255；单位 pose、cartesianBounds、
    // intensityLimits、colorLimits、GUID；无索引包、codecs 空、
    // 不用 ScaledInteger，所以不需要通用位打包器（0..255 正好 8 位，
    // Float 整字节，唯一子字节字段全 0）。
    // 逻辑流（只有数据）：[0,48) 文件头、[48,80) CompressedVector 段头、
    // 数据包背靠背、XML、0 填充到 1020 整数倍。物理文件 = 逻辑流切
    // 1020 字节块，每块后加 4 字节 CRC-32C（大端）成 1024 字节页。
    // 文件里存的偏移是物理偏移，长度是逻辑长度。

    /// CRC-32C（Castagnoli，反射多项式 0x82F63B78，init/xorout
    /// 0xFFFFFFFF；校验值 crc32c("123456789") = 0xE3069283）
    private static let crc32CTable: [UInt32] = {
        var table = [UInt32](repeating: 0, count: 256)
        for i in 0..<256 {
            var c = UInt32(i)
            for _ in 0..<8 {
                c = (c & 1) != 0 ? (c >> 1) ^ 0x82F63B78 : c >> 1
            }
            table[i] = c
        }
        return table
    }()

    private static func crc32C(_ data: Data) -> UInt32 {
        var c: UInt32 = 0xFFFFFFFF
        for b in data {
            c = crc32CTable[Int((c ^ UInt32(b)) & 0xFF)] ^ (c >> 8)
        }
        return c ^ 0xFFFFFFFF
    }

    private static func e57LogicalToPhysical(_ logical: Int) -> Int {
        (logical / 1020) * 1024 + (logical % 1020)
    }

    /// 一个数据包：buffers 是各字段的 bytestream（prototype 顺序）。
    /// u8 type=1、u8 flags=0、u16 包逻辑长-1、u16 流数、u16[] 各流字节数、
    /// 各流拼接、0..3 零字节填充到 4 的倍数。全部小端。
    private static func e57DataPacket(_ buffers: [Data]) -> Data {
        let headerLength = 6 + 2 * buffers.count
        let bodyLength = buffers.reduce(0) { $0 + $1.count }
        let total = ((headerLength + bodyLength + 3) / 4) * 4
        var packet = Data()
        packet.reserveCapacity(total)
        packet.append(1)
        packet.append(0)
        appendLE16(UInt16(total - 1), to: &packet)
        appendLE16(UInt16(buffers.count), to: &packet)
        for buffer in buffers {
            appendLE16(UInt16(buffer.count), to: &packet)
        }
        for buffer in buffers {
            packet.append(buffer)
        }
        if packet.count < total {
            packet.append(Data(count: total - packet.count))
        }
        return packet
    }

    private static func e57XML(pointCount: Int, hasColor: Bool,
                               mins: [Double], maxs: [Double],
                               intensityMinimum: Float, intensityMaximum: Float) -> Data {
        // prototype 的 Float 带 minimum/maximum = 实际 bounds，文本值是
        // 中点：省略文本默认 0，0 可能落在 bounds 外
        func protoFloat(_ name: String, _ lo: Double, _ hi: Double,
                        precision: String = "double") -> String {
            "          <\(name) type=\"Float\" precision=\"\(precision)\" minimum=\"\(Exporters.format17g(lo))\" maximum=\"\(Exporters.format17g(hi))\">\(Exporters.format17g((lo + hi) / 2))</\(name)>\n"
        }
        func guid() -> String { "{" + UUID().uuidString.lowercased() + "}" }
        var proto = protoFloat("cartesianX", mins[0], maxs[0])
        proto += protoFloat("cartesianY", mins[1], maxs[1])
        proto += protoFloat("cartesianZ", mins[2], maxs[2])
        proto += "          <cartesianInvalidState type=\"Integer\" minimum=\"0\" maximum=\"2\">0</cartesianInvalidState>\n"
        // intensity = 距原点米数。single 不是省事：2000 点/包下 double
        // 坐标 + double intensity + 颜色 = 70524 字节，撑爆数据包 u16
        // 长度-1 的 65536 上限；single 是 62524，正好装下（见 writeE57）。
        // minimum/maximum 取实际存的 Float 距离两端（升宽成 Double 写），
        // 保证把每条 bytestream 里的值都包住。字段顺序与 bytestream
        // 顺序必须一致：x y z / invalidState / intensity / r g b
        proto += protoFloat("intensity", Double(intensityMinimum),
                            Double(intensityMaximum), precision: "single")
        var colorLimits = ""
        if hasColor {
            for name in ["colorRed", "colorGreen", "colorBlue"] {
                proto += "          <\(name) type=\"Integer\" minimum=\"0\" maximum=\"255\">0</\(name)>\n"
            }
            colorLimits = "      <colorLimits type=\"Structure\">\n"
            colorLimits += "        <colorRedMinimum type=\"Integer\">0</colorRedMinimum>\n"
            colorLimits += "        <colorRedMaximum type=\"Integer\">255</colorRedMaximum>\n"
            colorLimits += "        <colorGreenMinimum type=\"Integer\">0</colorGreenMinimum>\n"
            colorLimits += "        <colorGreenMaximum type=\"Integer\">255</colorGreenMaximum>\n"
            colorLimits += "        <colorBlueMinimum type=\"Integer\">0</colorBlueMinimum>\n"
            colorLimits += "        <colorBlueMaximum type=\"Integer\">255</colorBlueMaximum>\n"
            colorLimits += "      </colorLimits>\n"
        }
        // GPS 时间：1980-01-06T00:00:00Z（unix 315964800）起算的秒，
        // GPS 比 UTC 快 18 秒（闰秒，2017 年以来未变）
        let gps = Date().timeIntervalSince1970 - 315964800.0 + 18.0
        // 全部固定字符串 + 数字 + GUID，无用户输入，无需 XML 转义；
        // scan name 固定 ASCII，避开 CDATA 与老读取器编码问题
        var xml = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        xml += "<e57Root type=\"Structure\" xmlns=\"http://www.astm.org/COMMIT/E57/2010-e57-v1.0\">\n"
        xml += "  <formatName type=\"String\"><![CDATA[ASTM E57 3D Imaging Data File]]></formatName>\n"
        xml += "  <guid type=\"String\"><![CDATA[\(guid())]]></guid>\n"
        xml += "  <versionMajor type=\"Integer\">1</versionMajor>\n"
        xml += "  <versionMinor type=\"Integer\">0</versionMinor>\n"
        xml += "  <e57LibraryVersion type=\"String\"><![CDATA[LiDARScan E57 writer 1.0]]></e57LibraryVersion>\n"
        xml += "  <creationDateTime type=\"Structure\">\n"
        xml += "    <dateTimeValue type=\"Float\">\(format17g(gps))</dateTimeValue>\n"
        xml += "    <isAtomicClockReferenced type=\"Integer\">0</isAtomicClockReferenced>\n"
        xml += "  </creationDateTime>\n"
        xml += "  <data3D type=\"Vector\" allowHeterogeneousChildren=\"1\">\n"
        xml += "    <vectorChild type=\"Structure\">\n"
        xml += "      <guid type=\"String\"><![CDATA[\(guid())]]></guid>\n"
        xml += "      <name type=\"String\"><![CDATA[LiDAR Scan]]></name>\n"
        // 口径写进文件：intensity 在这里不是反射强度。读取器多半按
        // intensityLimits 归一化显示，正好是距离色带；原值仍是米
        xml += "      <description type=\"String\"><![CDATA[intensity: meters from AR world origin (0,0,0); not reflectance, not capture range]]></description>\n"
        xml += "      <intensityLimits type=\"Structure\">\n"
        xml += "        <intensityMinimum type=\"Float\">\(format17g(Double(intensityMinimum)))</intensityMinimum>\n"
        xml += "        <intensityMaximum type=\"Float\">\(format17g(Double(intensityMaximum)))</intensityMaximum>\n"
        xml += "      </intensityLimits>\n"
        xml += colorLimits
        xml += "      <cartesianBounds type=\"Structure\">\n"
        xml += "        <xMinimum type=\"Float\">\(format17g(mins[0]))</xMinimum>\n"
        xml += "        <xMaximum type=\"Float\">\(format17g(maxs[0]))</xMaximum>\n"
        xml += "        <yMinimum type=\"Float\">\(format17g(mins[1]))</yMinimum>\n"
        xml += "        <yMaximum type=\"Float\">\(format17g(maxs[1]))</yMaximum>\n"
        xml += "        <zMinimum type=\"Float\">\(format17g(mins[2]))</zMinimum>\n"
        xml += "        <zMaximum type=\"Float\">\(format17g(maxs[2]))</zMaximum>\n"
        xml += "      </cartesianBounds>\n"
        xml += "      <pose type=\"Structure\">\n"
        xml += "        <rotation type=\"Structure\">\n"
        xml += "          <w type=\"Float\">1</w>\n"
        xml += "          <x type=\"Float\">0</x>\n"
        xml += "          <y type=\"Float\">0</y>\n"
        xml += "          <z type=\"Float\">0</z>\n"
        xml += "        </rotation>\n"
        xml += "        <translation type=\"Structure\">\n"
        xml += "          <x type=\"Float\">0</x>\n"
        xml += "          <y type=\"Float\">0</y>\n"
        xml += "          <z type=\"Float\">0</z>\n"
        xml += "        </translation>\n"
        xml += "      </pose>\n"
        // fileOffset = 段的物理偏移 48（在第 0 页内，逻辑 = 物理）
        xml += "      <points type=\"CompressedVector\" fileOffset=\"48\" recordCount=\"\(pointCount)\">\n"
        xml += "        <prototype type=\"Structure\">\n"
        xml += proto
        xml += "        </prototype>\n"
        xml += "        <codecs type=\"Vector\" allowHeterogeneousChildren=\"1\"/>\n"
        xml += "      </points>\n"
        xml += "    </vectorChild>\n"
        xml += "  </data3D>\n"
        xml += "  <images2D type=\"Vector\" allowHeterogeneousChildren=\"1\"/>\n"
        xml += "</e57Root>\n"
        return Data(xml.utf8)
    }

    /// E57：points 已是 Z-up 米制有限坐标（zUpCloud 保证非空）。
    /// 每包固定 2000 点：最坏（double 坐标 + single intensity + 颜色）
    /// 包头 22 + 3*16000 + 500 + 8000 + 3*2000 = 62522，填充到 4 的
    /// 倍数 62524，低于 u16 长度-1 的 65536 上限——intensity 若用
    /// double 就是 70524、直接撑爆，所以 intensity 只能 single
    /// （或改小每包点数；距离是 Float 坐标算的，single 不丢有效位）。
    /// 2000 必须是 4 的倍数：满包的 2 位 invalidState 流正好整字节
    /// （2000*2/8 = 500），没有位跨包携带；只有尾包可能用到 ceil。
    private static func writeE57(points: [SIMD3<Float>], colors: [SIMD3<UInt8>]?, to url: URL) throws {
        let n = points.count
        // 源数据是 Float，存 double 是精确升宽，bounds 按 Double 值算
        var mins = [Double(points[0].x), Double(points[0].y), Double(points[0].z)]
        var maxs = mins
        // intensity 的两端按实际存的 Float 距离算（prototype 的
        // minimum/maximum 与 intensityLimits 共用这一对）
        var intensityMinimum = distanceFromOrigin(points[0])
        var intensityMaximum = intensityMinimum
        for p in points {
            let v = [Double(p.x), Double(p.y), Double(p.z)]
            for i in 0..<3 {
                mins[i] = Swift.min(mins[i], v[i])
                maxs[i] = Swift.max(maxs[i], v[i])
            }
            let d = distanceFromOrigin(p)
            intensityMinimum = Swift.min(intensityMinimum, d)
            intensityMaximum = Swift.max(intensityMaximum, d)
        }
        // 数据包：字段主序（每字段一条 bytestream），不是点主序。
        // Float 是 IEEE-754 小端原样；颜色 0..255 位打包正好 8 位 =
        // 一值一原始字节；invalidState 0..2 是 2 位/值、全 0 = 零字节
        var packets = Data()
        packets.reserveCapacity(n * (colors == nil ? 29 : 32) + 1024)
        for start in stride(from: 0, to: n, by: 2000) {
            let end = Swift.min(start + 2000, n)
            var buffers: [Data] = []
            for axis in 0..<3 {
                var buffer = Data()
                buffer.reserveCapacity((end - start) * 8)
                for i in start..<end {
                    let p = points[i]
                    let value = axis == 0 ? p.x : (axis == 1 ? p.y : p.z)
                    appendLE64(Double(value).bitPattern, to: &buffer)
                }
                buffers.append(buffer)
            }
            buffers.append(Data(count: ((end - start) * 2 + 7) / 8))
            // intensity：Float single 小端原样（距原点米数），
            // 顺序与 prototype 一致（invalidState 之后、颜色之前）
            var intensityBuffer = Data()
            intensityBuffer.reserveCapacity((end - start) * 4)
            for i in start..<end {
                appendLE32(distanceFromOrigin(points[i]).bitPattern, to: &intensityBuffer)
            }
            buffers.append(intensityBuffer)
            if let colors = colors {
                for axis in 0..<3 {
                    var buffer = Data()
                    buffer.reserveCapacity(end - start)
                    for i in start..<end {
                        let c = colors[i]
                        buffer.append(axis == 0 ? c.x : (axis == 1 ? c.y : c.z))
                    }
                    buffers.append(buffer)
                }
            }
            packets.append(e57DataPacket(buffers))
        }
        // CompressedVector 段头（32 字节）：u8 sectionId=1、7 保留零字节、
        // u64 段逻辑长（头+包）、u64 首包物理偏移、u64 索引物理偏移=0
        let sectionLogicalLength = 32 + packets.count

        let xml = e57XML(pointCount: n, hasColor: colors != nil, mins: mins, maxs: maxs,
                         intensityMinimum: intensityMinimum,
                         intensityMaximum: intensityMaximum)
        let xmlLogicalStart = 48 + sectionLogicalLength
        let logicalTotal = xmlLogicalStart + xml.count
        let pages = (logicalTotal + 1020 - 1) / 1020
        // 文件头（48 字节小端）："ASTM-E57"、u32 major=1、u32 minor=0、
        // u64 文件物理长、u64 XML 物理偏移、u64 XML 逻辑长、u64 页大小
        var logical = Data()
        logical.reserveCapacity(pages * 1020)
        logical.append(contentsOf: "ASTM-E57".utf8)
        appendLE32(1, to: &logical)
        appendLE32(0, to: &logical)
        appendLE64(UInt64(pages * 1024), to: &logical)
        appendLE64(UInt64(e57LogicalToPhysical(xmlLogicalStart)), to: &logical)
        appendLE64(UInt64(xml.count), to: &logical)
        appendLE64(1024, to: &logical)
        logical.append(1)
        logical.append(Data(count: 7))
        appendLE64(UInt64(sectionLogicalLength), to: &logical)
        appendLE64(UInt64(e57LogicalToPhysical(48 + 32)), to: &logical)
        appendLE64(0, to: &logical)
        logical.append(packets)
        packets = Data()   // 90 万点约 24MB，拼进逻辑流后先放掉再拼物理文件
        logical.append(xml)
        if logical.count < pages * 1020 {
            logical.append(Data(count: pages * 1020 - logical.count))
        }
        var output = Data()
        output.reserveCapacity(pages * 1024)
        for page in 0..<pages {
            let payload = logical.subdata(in: (page * 1020)..<((page + 1) * 1020))
            output.append(payload)
            appendBE32(crc32C(payload), to: &output)   // CRC 大端，E57 唯一大端字段
        }
        try output.write(to: url)
    }

    // MARK: LAS 1.2 / PCD v0.7 / PTS（原型 las_pcd_pts_proto.py）
    //
    // 三者都不记录单位与坐标系（LAS 1.2 无 VLR 时亦然）：米制 Z-up、
    // 本地原点只能靠菜单说明。intensity 一律借放距 AR 世界原点的
    // 距离（LAS 毫米整数、PCD/PTS 米；不是反射强度，文件里没地方
    // 写口径，靠菜单/说明）；无法线/GPS 时间/分类，格式强制要的
    // 其余字段一律填 0，不编造。所有多字节数值小端。

    /// LAS 量化：除法不要改成 *10000，临界值可能差 1；.rounded() 是
    /// half away from zero。坐标已滤有限值，这里只再拦 Int32 范围
    /// （Int32(Double) 对溢出直接 trap，不是返回 0）
    private static func lasQuantize(_ value: Float) throws -> Int32 {
        let quantized = (Double(value) / 0.0001).rounded()
        guard quantized >= Double(Int32.min), quantized <= Double(Int32.max) else {
            throw exportError(22, "坐标超出 LAS 能表示的范围，无法导出 LAS")
        }
        return Int32(quantized)
    }

    /// LAS intensity 借放距离：UInt16 毫米（米*1000 四舍五入），
    /// 钳到 0...65535——即 65.535 米封顶，更远的飞点全是 65535
    /// （坐标本身不受影响；要真值看 PLY/E57/PCD 的米制浮点）。
    /// 先钳再转 UInt16：UInt16(Double) 对越界直接 trap
    private static func lasDistanceMillimeters(_ p: SIMD3<Float>) -> UInt16 {
        let millimeters = (Double(distanceFromOrigin(p)) * 1000).rounded()
        return UInt16(Swift.min(65535.0, Swift.max(0.0, millimeters)))
    }

    /// LAS char[32]：固定 ASCII 字符串（都 <=31 字符），余下保持 NUL
    private static func storeASCII32(_ text: String, at offset: Int, in data: inout Data) {
        for (i, b) in text.utf8.enumerated() where i < 31 {
            data[offset + i] = b
        }
    }

    /// LAS 1.2：带色 format 2（26 字节/点）、无色 format 0（20 字节/点），
    /// scale 0.0001（0.1mm）、offset 0、无 VLR（本地坐标无 CRS 可写，
    /// 写假 CRS 比不写更糟），Offset to point data = 227。
    private static func writeLAS(points: [SIMD3<Float>], colors: [SIMD3<UInt8>]?, to url: URL) throws {
        let n = points.count
        guard n <= Int(UInt32.max) else {
            throw exportError(23, "点数超出 LAS 1.2 能表示的范围")
        }
        let format: UInt8 = colors == nil ? 0 : 2
        let recordLength = colors == nil ? 20 : 26
        // 第一遍只算量化后 Int32 的 min/max（不存中间数组）。包围盒按
        // 量化后实际存的坐标算（整数*scale），不按原始浮点算，否则头与
        // 点数据差至多 0.05mm，严格校验器会报 bounds 不一致
        var quantizedMins: [Int32] = [try lasQuantize(points[0].x),
                                      try lasQuantize(points[0].y),
                                      try lasQuantize(points[0].z)]
        var quantizedMaxs = quantizedMins
        for p in points {
            let q = [try lasQuantize(p.x), try lasQuantize(p.y), try lasQuantize(p.z)]
            for i in 0..<3 {
                quantizedMins[i] = Swift.min(quantizedMins[i], q[i])
                quantizedMaxs[i] = Swift.max(quantizedMaxs[i], q[i])
            }
        }
        let mins = quantizedMins.map { Double($0) * 0.0001 }
        let maxs = quantizedMaxs.map { Double($0) * 0.0001 }
        // 日期只有 day-of-year + year，两者取自同一个 UTC 日历
        var calendar = Calendar(identifier: .gregorian)
        if let utc = TimeZone(secondsFromGMT: 0) {
            calendar.timeZone = utc
        }
        let now = Date()
        let dayOfYear = calendar.ordinality(of: .day, in: .year, for: now) ?? 1
        let year = calendar.component(.year, from: now)

        // 公共头 227 字节逐偏移填，未写处保持 0
        var header = Data(count: 227)
        for (i, b) in "LASF".utf8.enumerated() { header[i] = b }   // 0 签名
        // 4 File Source ID=0、6 Global Encoding=0（无 GPS 时间）、
        // 8..23 Project ID GUID 全 0
        header[24] = 1                                              // Version Major
        header[25] = 2                                              // Version Minor
        storeASCII32("iPhone LiDAR", at: 26, in: &header)           // System Identifier
        storeASCII32("LiDARScan iOS", at: 58, in: &header)          // Generating Software
        storeLE16(UInt16(dayOfYear), at: 90, in: &header)           // Creation Day of Year
        storeLE16(UInt16(year), at: 92, in: &header)                // Creation Year
        storeLE16(227, at: 94, in: &header)                         // Header Size
        storeLE32(227, at: 96, in: &header)                         // Offset to point data
        storeLE32(0, at: 100, in: &header)                          // Number of VLRs
        header[104] = format                                        // 高位不置（LAZ 压缩标记）
        storeLE16(UInt16(recordLength), at: 105, in: &header)
        storeLE32(UInt32(n), at: 107, in: &header)                  // 点数
        storeLE32(UInt32(n), at: 111, in: &header)                  // Points by return [n,0,0,0,0]
        for i in 0..<3 {
            storeLE64((0.0001 as Double).bitPattern, at: 131 + i * 8, in: &header)   // scale
            storeLE64((0.0 as Double).bitPattern, at: 155 + i * 8, in: &header)      // offset
        }
        // 179 起 6 个 Double：Max 在前、逐轴交错，最容易写错
        storeLE64(maxs[0].bitPattern, at: 179, in: &header)
        storeLE64(mins[0].bitPattern, at: 187, in: &header)
        storeLE64(maxs[1].bitPattern, at: 195, in: &header)
        storeLE64(mins[1].bitPattern, at: 203, in: &header)
        storeLE64(maxs[2].bitPattern, at: 211, in: &header)
        storeLE64(mins[2].bitPattern, at: 219, in: &header)

        var data = Data()
        data.reserveCapacity(227 + n * recordLength)
        data.append(header)
        // 第二遍重新量化逐点写。format 0（20 字节）：Int32 X/Y/Z、
        // UInt16 Intensity=距原点毫米数（钳 65535，见
        // lasDistanceMillimeters）、位段 0x09（Return Number=1、Number of
        // Returns=1；Return 不能为 0，且与头里 Points by return 对得上）、
        // Classification=0、Scan Angle=0、User Data=0、UInt16 Source ID=0。
        // format 2 再加 UInt16 R/G/B：8bit->16bit 用 *257（255->65535）
        for (i, p) in points.enumerated() {
            appendLE32(UInt32(bitPattern: try lasQuantize(p.x)), to: &data)
            appendLE32(UInt32(bitPattern: try lasQuantize(p.y)), to: &data)
            appendLE32(UInt32(bitPattern: try lasQuantize(p.z)), to: &data)
            appendLE16(lasDistanceMillimeters(p), to: &data)
            data.append(0x09)
            data.append(0)
            data.append(0)
            data.append(0)
            appendLE16(0, to: &data)
            if let colors = colors {
                let c = colors[i]
                appendLE16(UInt16(c.x) * 257, to: &data)
                appendLE16(UInt16(c.y) * 257, to: &data)
                appendLE16(UInt16(c.z) * 257, to: &data)
            }
        }
        try data.write(to: url)
    }

    /// PCD v0.7 binary：x y z intensity（intensity 为 Float 米制
    /// 距原点距离，带不带颜色都写），带色再加打包 rgb（TYPE F，
    /// 0x00RRGGBB）。头 11 行 ASCII、LF 结尾、无行尾空格/BOM，DATA binary 的
    /// LF 之后立即是第一条记录。WIDTH=n、HEIGHT=1 = 无组织点云；
    /// VIEWPOINT 单位位姿。rgb 必须按 UInt32 位模式直写，绝不经 Float
    /// 中转（该位模式多为非规格化数，有被冲刷成 0 的风险）
    private static func writePCD(points: [SIMD3<Float>], colors: [SIMD3<UInt8>]?, to url: URL) throws {
        let n = points.count
        let fields = colors == nil ? "x y z scalar_distance" : "x y z scalar_distance rgb"
        let size = colors == nil ? "4 4 4 4" : "4 4 4 4 4"
        let typeLine = colors == nil ? "F F F F" : "F F F F F"
        let count = colors == nil ? "1 1 1 1" : "1 1 1 1 1"
        var data = Data()
        data.reserveCapacity(256 + n * (colors == nil ? 16 : 20))
        // 头逐行拆开写：长字符串 + 链会让 Swift 类型检查超时（2026-12-13 实测）
        let headerLines: [String] = [
            "# .PCD v0.7 - Point Cloud Data file format\n",
            "# scalar_distance: meters from AR world origin (0,0,0); not reflectance\n",
            "VERSION 0.7\n",
            "FIELDS \(fields)\n",
            "SIZE \(size)\n",
            "TYPE \(typeLine)\n",
            "COUNT \(count)\n",
            "WIDTH \(n)\n",
            "HEIGHT 1\n",
            "VIEWPOINT 0 0 0 1 0 0 0\n",
            "POINTS \(n)\n",
            "DATA binary\n",
        ]
        for line in headerLines { data.append(contentsOf: line.utf8) }
        for (i, p) in points.enumerated() {
            appendLE32(p.x.bitPattern, to: &data)
            appendLE32(p.y.bitPattern, to: &data)
            appendLE32(p.z.bitPattern, to: &data)
            appendLE32(distanceFromOrigin(p).bitPattern, to: &data)
            if let colors = colors {
                let c = colors[i]
                appendLE32((UInt32(c.x) << 16) | (UInt32(c.y) << 8) | UInt32(c.z), to: &data)
            }
        }
        try data.write(to: url)
    }

    /// PTS（Leica Cyclone 口径，读取器按列数识别）：首行点数，带色 7 列
    /// x y z intensity r g b、无色 4 列 x y z intensity（绝不写 6 列）。
    /// intensity 列写距原点米数（与坐标同为 %.4f，即 0.1mm；
    /// Leica 原生强度是 -2048...2047 的整数口径，借放米制小数后
    /// CloudCompare/PDAL 按浮点标量读没问题，Cyclone 里会当强度
    /// 显示、数值本身仍是米）。%.4f 固定 en_US_POSIX，
    /// -0.0000 归一成 0.0000；空格分隔、LF 结尾、末行也带 LF
    private static func writePTS(points: [SIMD3<Float>], colors: [SIMD3<UInt8>]?, to url: URL) throws {
        func fmt4(_ value: Float) -> String {
            let text = String(format: "%.4f", locale: Exporters.exportPOSIXLocale, Double(value))
            return text == "-0.0000" ? "0.0000" : text
        }
        var data = Data()
        data.reserveCapacity(points.count * (colors == nil ? 36 : 48) + 16)
        data.append(contentsOf: "\(points.count)\n".utf8)
        for (i, p) in points.enumerated() {
            let d = fmt4(distanceFromOrigin(p))
            if let colors = colors {
                let c = colors[i]
                data.append(contentsOf: "\(fmt4(p.x)) \(fmt4(p.y)) \(fmt4(p.z)) \(d) \(c.x) \(c.y) \(c.z)\n".utf8)
            } else {
                data.append(contentsOf: "\(fmt4(p.x)) \(fmt4(p.y)) \(fmt4(p.z)) \(d)\n".utf8)
            }
        }
        try data.write(to: url)
    }

    // MARK: - COLMAP 文本模型（原型 colmap_proto.py，2026-12-13 验证）
    //
    // 数据集帧（传感器原图 + ARKit 内参/位姿）+ 稠密点抽稀，输出
    // images/ + sparse/0/{cameras,images,points3D}.txt + README.txt。
    // 世界坐标不转：保留 ARKit Y-up、米，和 PLY 一致（COLMAP 不规定
    // 世界轴向）。相机转换：ARKit x 右 y 上 z 向后，COLMAP X 右 Y 下
    // Z 朝前，同一点只差 y、z 符号，F = diag(1,-1,-1)（绕 x 轴 180 度
    // 真旋转）。R_cw = F * R_wa^T，t = -R_cw * C，内参数值原样
    // （ARKit 投影公式代入 X=x, Y=-y, Z=-z 正是 COLMAP PINHOLE，
    // cx/cy 不翻、不加减 0.5）。自检锚点：原点单位姿态 ->
    // q = (0,1,0,0)、t = (0,0,0)；写出 (1,0,0,0) 就是漏了 F。

    /// manifest.json 的解码结构（字段与 MeshStore 的 DatasetManifest /
    /// DatasetFrameRecord 一字对齐；那两份是 private Encodable，这里
    /// 单独定义 Decodable，不动 MeshStore）
    private struct COLMAPDatasetManifest: Decodable {
        let format: String
        let version: Int
        let createdAt: String
        let scanMode: String
        let frames: [COLMAPDatasetFrame]
    }

    private struct COLMAPDatasetFrame: Decodable {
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

    /// 相机去重键：(宽,高,fx,fy,cx,cy) 一字不差才共用 CAMERA_ID，
    /// 不做近似合并（合并 = 静默改内参）
    private struct COLMAPCameraKey: Hashable {
        let width: Int
        let height: Int
        let fx: Double
        let fy: Double
        let cx: Double
        let cy: Double
    }

    private static func colmapMatMul(_ a: [[Double]], _ b: [[Double]]) -> [[Double]] {
        (0..<3).map { r in
            (0..<3).map { c in (0..<3).reduce(0.0) { $0 + a[r][$1] * b[$1][c] } }
        }
    }

    private static func colmapMatVec(_ a: [[Double]], _ v: [Double]) -> [Double] {
        (0..<3).map { r in (0..<3).reduce(0.0) { $0 + a[r][$1] * v[$1] } }
    }

    private static func colmapTranspose(_ a: [[Double]]) -> [[Double]] {
        (0..<3).map { r in (0..<3).map { c in a[c][r] } }
    }

    private static func colmapDet3(_ a: [[Double]]) -> Double {
        return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
            a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
            a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    }

    /// 3x3 旋转矩阵（row-major）-> Hamilton 四元数 [qw,qx,qy,qz]。
    /// 分支法（Shepperd）：挑对角线上最大的那条路算，180 度旋转也稳；
    /// 最后归一化，qw<0 时整体取负（q 与 -q 同一旋转，定符号为可复现）
    private static func colmapQuaternion(from r: [[Double]]) throws -> [Double] {
        var qw: Double, qx: Double, qy: Double, qz: Double
        let trace = r[0][0] + r[1][1] + r[2][2]
        if trace > 0 {
            let s = (trace + 1.0).squareRoot() * 2.0
            qw = 0.25 * s
            qx = (r[2][1] - r[1][2]) / s
            qy = (r[0][2] - r[2][0]) / s
            qz = (r[1][0] - r[0][1]) / s
        } else if r[0][0] > r[1][1], r[0][0] > r[2][2] {
            let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).squareRoot() * 2.0
            qw = (r[2][1] - r[1][2]) / s
            qx = 0.25 * s
            qy = (r[0][1] + r[1][0]) / s
            qz = (r[0][2] + r[2][0]) / s
        } else if r[1][1] > r[2][2] {
            let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).squareRoot() * 2.0
            qw = (r[0][2] - r[2][0]) / s
            qx = (r[0][1] + r[1][0]) / s
            qy = 0.25 * s
            qz = (r[1][2] + r[2][1]) / s
        } else {
            let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).squareRoot() * 2.0
            qw = (r[1][0] - r[0][1]) / s
            qx = (r[0][2] + r[2][0]) / s
            qy = (r[1][2] + r[2][1]) / s
            qz = 0.25 * s
        }
        let norm = (qw * qw + qx * qx + qy * qy + qz * qz).squareRoot()
        guard norm.isFinite, norm > 0 else {
            throw exportError(30, "数据集位姿四元数归一化失败（旋转矩阵不是有限数）")
        }
        var q = [qw / norm, qx / norm, qy / norm, qz / norm]
        if q[0] < 0 {
            q = q.map { -$0 }
        }
        return q
    }

    /// manifest 的 4x4 row-major cameraTransform -> (q, t)，
    /// 满足 p_colmap = R_cw * X_world + t。不用 4x4 求逆：刚体逆就是
    /// 转置旋转 + -R^T*C。正交性只做宽松体检（容差 1e-3，真机 Float
    /// 误差约 1e-7；只拦缩放/镜像/读串位，别用 1e-9 卡真机数据）
    private static func colmapPose(from m: [[Double]], frameIndex: Int) throws
        -> (q: [Double], t: [Double]) {
        guard m.count == 4, m.allSatisfy({ $0.count == 4 }) else {
            throw exportError(31, "数据集第 \(frameIndex) 帧位姿不是 4x4 矩阵")
        }
        guard m.flatMap({ $0 }).allSatisfy({ $0.isFinite }) else {
            throw exportError(31, "数据集第 \(frameIndex) 帧位姿有非有限数")
        }
        guard Swift.max(abs(m[3][0]), abs(m[3][1]), abs(m[3][2]), abs(m[3][3] - 1.0)) <= 1e-6 else {
            throw exportError(31, "数据集第 \(frameIndex) 帧位姿底行不是 [0,0,0,1]")
        }
        let rWA = (0..<3).map { r in Array(m[r][0..<3]) }
        let center = [m[0][3], m[1][3], m[2][3]]
        let gram = colmapMatMul(rWA, colmapTranspose(rWA))
        var orthoError = 0.0
        for r in 0..<3 {
            for c in 0..<3 {
                orthoError = Swift.max(orthoError, abs(gram[r][c] - (r == c ? 1.0 : 0.0)))
            }
        }
        guard orthoError <= 1e-3, abs(colmapDet3(rWA) - 1.0) <= 1e-3 else {
            throw exportError(31, "数据集第 \(frameIndex) 帧位姿旋转部分不正交，无法导出 COLMAP")
        }
        let f: [[Double]] = [[1, 0, 0], [0, -1, 0], [0, 0, -1]]
        let rCW = colmapMatMul(f, colmapTranspose(rWA))
        let t = colmapMatVec(rCW, center).map { -$0 }
        return (try colmapQuaternion(from: rCW), t)
    }

    /// COLMAP 文本数值：%.17g en_US_POSIX，-0 归一成 0
    private static func colmapFormat(_ value: Double) -> String {
        format17g(value == 0 ? 0.0 : value)
    }

    static func exportCOLMAP(meshStore: MeshStore) throws -> URL {
        let datasetURL = try meshStore.datasetExportURL()
        let manifest: COLMAPDatasetManifest
        do {
            let manifestData = try Data(contentsOf: datasetURL.appendingPathComponent("manifest.json"))
            manifest = try JSONDecoder().decode(COLMAPDatasetManifest.self, from: manifestData)
        } catch {
            throw exportError(32, "数据集 manifest.json 读不出来：\(error.localizedDescription)")
        }
        let frames = manifest.frames.sorted { $0.index < $1.index }
        guard !frames.isEmpty else {
            throw exportError(33, "数据集还没有帧：先打开「记录数据集（含照片）」再扫描")
        }

        // 先全量校验相机/位姿/图片名再碰磁盘，坏帧不留半成品目录。
        // IMAGE_ID 从 1 起连续（不直接用 manifest index，防跳号/重号）；
        // NAME 只写文件名（相对 images/ 的口径）
        var cameraIDs: [COLMAPCameraKey: Int] = [:]
        var cameraRows: [(id: Int, key: COLMAPCameraKey)] = []
        var imageRows: [(id: Int, q: [Double], t: [Double], cameraID: Int,
                         name: String, source: URL)] = []
        var seenNames: Set<String> = []
        for (i, frame) in frames.enumerated() {
            let k = frame.intrinsics
            guard k.count == 3, k.allSatisfy({ $0.count == 3 }) else {
                throw exportError(34, "数据集第 \(frame.index) 帧内参不是 3x3 矩阵")
            }
            let fx = k[0][0], fy = k[1][1], cx = k[0][2], cy = k[1][2]
            guard frame.imageWidth > 0, frame.imageHeight > 0, fx > 0, fy > 0,
                  fx.isFinite, fy.isFinite, cx.isFinite, cy.isFinite else {
                throw exportError(34, "数据集第 \(frame.index) 帧内参或尺寸无效")
            }
            // PINHOLE 没有 skew 参数；ARKit 实际给 0，真出现非 0 要先知道，
            // 不能静默丢掉还装没事
            guard abs(k[0][1]) <= 1e-6 else {
                throw exportError(34, "数据集第 \(frame.index) 帧内参 skew 非 0，PINHOLE 表达不了")
            }
            let key = COLMAPCameraKey(width: frame.imageWidth, height: frame.imageHeight,
                                      fx: fx, fy: fy, cx: cx, cy: cy)
            // 内参逐帧微抖（对焦呼吸）曾致每图一相机（987 个）。
            // 容差聚类：同尺寸且 fx/fy/cx/cy 各差 <=2 像素共用相机，
            // 代表值取首帧，引入误差 <=2 像素（<0.15%），README 明示；
            // 超容差仍新开相机，不静默大改内参（2026-12-24）。
            let cameraID: Int
            if let existing = cameraRows.first(where: {
                $0.key.width == key.width && $0.key.height == key.height
                    && abs($0.key.fx - key.fx) <= 2.0 && abs($0.key.fy - key.fy) <= 2.0
                    && abs($0.key.cx - key.cx) <= 2.0 && abs($0.key.cy - key.cy) <= 2.0
            }) {
                cameraID = existing.id
            } else {
                cameraID = cameraRows.count + 1
                cameraIDs[key] = cameraID
                cameraRows.append((cameraID, key))
            }
            let pose = try colmapPose(from: frame.cameraTransform, frameIndex: frame.index)
            guard !frame.image.hasPrefix("/"),
                  !frame.image.split(separator: "/").contains("..") else {
                throw exportError(35, "数据集第 \(frame.index) 帧图片路径不合法")
            }
            let name = frame.image.split(separator: "/").last.map { String($0) } ?? ""
            guard !name.isEmpty, !seenNames.contains(name), !name.contains(" ") else {
                throw exportError(35, "数据集图片名重复、为空或含空格：\(name)")
            }
            seenNames.insert(name)
            let source = datasetURL.appendingPathComponent(frame.image)
            guard FileManager.default.fileExists(atPath: source.path) else {
                throw exportError(35, "数据集缺图片 \(name)，请清空重扫后重新记录")
            }
            imageRows.append((i + 1, pose.q, pose.t, cameraID, name, source))
        }

        // 点：稠密快照（世界 Y-up 米 + 同帧色），NaN/Inf 连色滤掉；
        // 无稠密时为空，points3D.txt 只有注释头，README 里说明
        var points: [SIMD3<Float>] = []
        var pointColors: [SIMD3<UInt8>] = []
        if meshStore.hasDensePoints {
            let dense = meshStore.denseSnapshot()
            guard dense.colors.count == dense.vertices.count else {
                throw exportError(36, "稠密点云颜色数和点数对不上，请重扫后再导出")
            }
            points.reserveCapacity(dense.vertices.count)
            pointColors.reserveCapacity(dense.vertices.count)
            for (i, v) in dense.vertices.enumerated() {
                guard v.x.isFinite, v.y.isFinite, v.z.isFinite else { continue }
                points.append(v)
                pointColors.append(dense.colors[i])
            }
        }
        // 确定性系统抽稀到至多 50000：floor(i*n/50000)，不用随机、
        // 同输入同输出；n>50000 时恰好 50000 个、严格递增不重复
        let indices: [Int] = points.count <= 50000
            ? Array(0..<points.count)
            : (0..<50000).map { $0 * points.count / 50000 }

        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "")
        let output = FileManager.default.temporaryDirectory
            .appendingPathComponent("lidarscan-colmap-\(stamp)-\(UUID().uuidString)", isDirectory: true)
        let fm = FileManager.default
        do {
            let imagesDirectory = output.appendingPathComponent("images", isDirectory: true)
            let sparseDirectory = output.appendingPathComponent("sparse/0", isDirectory: true)
            try fm.createDirectory(at: imagesDirectory, withIntermediateDirectories: true)
            try fm.createDirectory(at: sparseDirectory, withIntermediateDirectories: true)
            for row in imageRows {
                try fm.copyItem(at: row.source,
                                to: imagesDirectory.appendingPathComponent(row.name))
            }

            var cameras = "# Camera list with one line of data per camera:\n"
            cameras += "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
            cameras += "# Number of cameras: \(cameraRows.count)\n"
            for row in cameraRows {
                cameras += "\(row.id) PINHOLE \(row.key.width) \(row.key.height) " +
                    "\(colmapFormat(row.key.fx)) \(colmapFormat(row.key.fy)) " +
                    "\(colmapFormat(row.key.cx)) \(colmapFormat(row.key.cy))\n"
            }
            try Data(cameras.utf8).write(to: sparseDirectory.appendingPathComponent("cameras.txt"))

            var images = Data()
            images.append(contentsOf: ("# Image list with two lines of data per image:\n"
                + "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
                + "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
                + "# Number of images: \(imageRows.count), mean observations per image: 0\n").utf8)
            for row in imageRows {
                images.append(contentsOf: ("\(row.id) \(colmapFormat(row.q[0])) \(colmapFormat(row.q[1])) "
                    + "\(colmapFormat(row.q[2])) \(colmapFormat(row.q[3])) "
                    + "\(colmapFormat(row.t[0])) \(colmapFormat(row.t[1])) \(colmapFormat(row.t[2])) "
                    + "\(row.cameraID) \(row.name)\n").utf8)
                images.append(contentsOf: "\n".utf8)   // 第二行：无 2D 特征点，整行空
            }
            try images.write(to: sparseDirectory.appendingPathComponent("images.txt"))

            var pointsData = Data()
            pointsData.reserveCapacity(indices.count * 64 + 256)
            pointsData.append(contentsOf: ("# 3D point list with one line of data per point:\n"
                + "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
                + "# Number of points: \(indices.count), mean track length: 0\n").utf8)
            for (offset, index) in indices.enumerated() {
                let p = points[index]
                let c = pointColors[index]
                // ERROR=0 是占位（没做光束平差），TRACK 为空 = 行到 ERROR 结束
                pointsData.append(contentsOf: "\(offset + 1) \(colmapFormat(Double(p.x))) \(colmapFormat(Double(p.y))) \(colmapFormat(Double(p.z))) \(c.x) \(c.y) \(c.z) 0\n".utf8)
            }
            try pointsData.write(to: sparseDirectory.appendingPathComponent("points3D.txt"))

            var readme = colmapREADME
            if points.isEmpty {
                readme += "\nNote: this export has no dense LiDAR points (none were scanned),\n"
                readme += "so points3D.txt contains only its comment header. Cameras and\n"
                readme += "image poses are still complete.\n"
            }
            try Data(readme.utf8).write(to: output.appendingPathComponent("README.txt"))
        } catch {
            try? fm.removeItem(at: output)
            throw error
        }
        return output
    }

    /// README 全文照原型（英文，给下游工具使用者）：世界 Y-up 米制与
    /// PLY 一致、COLMAP 相机约定、无畸变系数、点是 LiDAR 抽稀而非
    /// SfM 特征（空 track、ERROR=0 占位）、传感器方向不可旋转
    private static let colmapREADME = [
        "COLMAP text model exported by LiDARScan (iPhone LiDAR + ARKit)",
        "==============================================================",
        "",
        "Layout",
        "  images/            original sensor-orientation JPEGs, full resolution",
        "  sparse/0/          cameras.txt / images.txt / points3D.txt (text model)",
        "",
        "Coordinates",
        "  World: ARKit world space, Y up, metres, right-handed.",
        "         Same world coordinates as the PLY export of this scan;",
        "         no axis conversion was applied to the world frame.",
        "  Camera: COLMAP convention (X right, Y down, Z forward).",
        "          images.txt poses are world -> camera, quaternion (QW,QX,QY,QZ)",
        "          in Hamilton convention plus translation (TX,TY,TZ).",
        "  Scale is metric (ARKit/LiDAR), not up-to-scale SfM.",
        "",
        "Cameras",
        "  PINHOLE with the ARKit capturedImage intrinsics (fx fy cx cy). Frames whose",
        "  intrinsics differ by at most 2 px share one camera (representative = first",
        "  frame of the cluster), so values may differ from a frame's raw intrinsics",
        "  by up to 2 px; refine intrinsics downstream if that matters.",
        "  No distortion coefficients: ARKit does not provide them, so this model",
        "  assumes a pure pinhole. Whatever correction Apple may or may not apply",
        "  internally is undocumented; expect possible small residual lens",
        "  distortion, mostly towards the image borders. If your pipeline can",
        "  refine intrinsics or add a radial term, let it.",
        "",
        "Points",
        "  points3D.txt is the dense LiDAR point cloud downsampled to at most",
        "  50000 points. These are measured LiDAR points, not triangulated SfM",
        "  features: tracks are empty, images.txt has no 2D observations",
        "  (second line of each image is empty), and ERROR is 0 as a placeholder,",
        "  not a measured reprojection error. Use them as initialization /",
        "  geometry, not as feature observations. Tools that filter points by",
        "  track length (e.g. COLMAP bundle adjustment / point filtering) will",
        "  drop them; the full-resolution cloud is in the PLY export.",
        "",
        "Images",
        "  Sensor orientation (landscape), matching the intrinsics. Do not rotate",
        "  the JPEGs without also converting intrinsics and poses.",
    ].joined(separator: "\n") + "\n"
}

// MARK: - 保存扫描（存储层）
//
// 每份存档是 Documents/SavedScans/<UUID>/ 下的一个独立目录，存这几样：
//   manifest.json    存档信息（下面的 SavedScanManifest）
//   points.bin       稠密点云全量（原 AR 世界坐标 + 逐点真实 RGB，紧凑二进制）
//   worldmap.data    ARWorldMap（NSKeyedArchiver 安全编码；重开时靠它做 AR 重定位。
//                    2026-12-15 起抓不到/存不下地图时没有这个文件，manifest
//                    明确标 hasWorldMap=false：点云照样入档，只是不能 AR 原位）
//   trajectory.json  轨迹采样（没记轨迹时是空数组 []，文件照样在）
//   thumbnail.jpg    缩略图（调用方给了才有）
//   annotations.json 文字标注（新档一律写，没标注也是空数组；旧档没有这个
//                    文件 = 无标注。格式 {version:1, annotations:[{id, text,
//                    x, y, z}]}，坐标是原 AR 世界坐标。标注坏了只降级为
//                    空标注 + 中文警告，绝不拖垮点云/世界地图，list 也不查它）
//   fusion/          RGB-D 融合关键帧（有帧才建，见下面融合格式说明）
// 不存粗网格（顶点/法线/面）、不存数据集。所以存档能重开做点云 AR 原位对照、
// 能导 PLY、有融合帧时能在手机上看融合模型，但恢复不出 OBJ/USDZ 网格，
// 也不导出假贴图 OBJ/USDZ——界面文案别许诺过头。口径：原始点云是激光雷达
// 实测；融合模型是激光雷达深度几何 + 同帧摄像头照片贴图，照片只给纹理。
//
// manifest 仍是 version 1：融合和定位地图都只加可选字段。旧档没有
// hasWorldMap = 当年必有地图，缺文件仍按损坏报；新档一律写 true/false。
// 融合字段 fusionFrameCount 同理，旧档没有这个
// 字段，Codable 解成 nil（= 旧存档、无融合数据）；新档一律写实际帧数
// （0 = 新档但没采到关键帧），旧档不升版本、不变坏档。
//
// fusion/ 格式（最多 64 帧，整个 fusion/ 目录 <= 128 MiB，与采集硬上限一致；
// 正常采集不会超，超了保存直接中文报错，不静默截断/丢帧）：
//   fusion.json           {version:1, frames:[每帧元数据]}。元数据含时间戳、
//                         照片/深度尺寸、深度图坐标系内参 fx/fy/cx/cy、
//                         相机位姿 transform（16 个 Float，按列展开：
//                         columns.0 的 x/y/z/w、columns.1 …）、模式、
//                         照片字节数。JSON 里不存文件名/路径。
//   frame-XX.jpg          第 XX 帧同帧照片 JPEG（XX 两位帧序号，00 起）
//   frame-XX.depth.f32    深度，逐像素小端 Float32，行优先，长度 = 宽*高*4
//   frame-XX.confidence.u8 置信度，逐像素 UInt8（ARKit 0/1/2），长度 = 宽*高
// 文件名一律按帧序号确定性拼，绝不取 JSON 里的字符串当路径，路径穿越无从
// 发生；读时还验目录/文件不是符号链接。sceneDepth 的无效像素（0、NaN、
// 非有限、<=0 或 >100 米的离谱值）保存时统一规范化成 0，不因正常无效像素
// 让整档失败；磁盘上的深度因此只可能是 0 或 (0, 100] 的有限数，回读按此
// 严格验。融合数据损坏时 load 不整体失败：点云+世界地图完好照样开 AR/导
// PLY，fusionFrames 给空数组、fusionWarning 中文说明；但新保存的回读校验
// 严格比对，融合写坏绝不假装成功。
//
// points.bin 字节布局（全部小端；改布局必须升 pointsVersion）：
//   0..<8    magic，ASCII "LSPOINTS"
//   8..<12   版本 UInt32（当前 1）
//   12..<16  每点字节数 UInt32（当前 15）
//   16..<24  点数 UInt64
//   24 起    每点 15 字节：Float32 x、Float32 y、Float32 z、UInt8 r、g、b
// 读时严格校验 magic/版本/每点字节数/文件总长度/manifest 点数/坐标有限，
// 任何一条对不上就中文报错说清哪坏了，绝不把坏档当好档读出一半点。

/// 一条文字标注：钉在 AR 世界坐标某个点上的一句话（AR 对照里加/改/删）。
/// 坐标拆成 x/y/z 三个 Float 存（SIMD3 本身不走 Codable），对外只认
/// worldPosition。坐标口径和点云一致：原 AR 世界坐标，不做任何变换，
/// 存档重定位成功后标注自然回到原位；清空重扫后旧坐标系的标注无意义，
/// MeshStore.reset() 会一并清掉当前标注。
struct ScanAnnotation: Codable, Identifiable, Equatable {
    /// 一份扫描最多几条标注
    static let maxCount = 100
    /// 一条标注文字最多几个字（trim 后按 Character 数，中英文同口径）
    static let maxTextLength = 80
    /// 坐标合理范围（米，每轴绝对值）：AR 世界坐标离原点上千米只可能是
    /// 坏数据；保存/写回遇到直接中文报错，读档遇到整份标注降级为空
    static let maxCoordinateMagnitude: Float = 1000

    let id: UUID
    var text: String
    private var x: Float
    private var y: Float
    private var z: Float

    var worldPosition: SIMD3<Float> {
        get { SIMD3<Float>(x, y, z) }
        set { x = newValue.x; y = newValue.y; z = newValue.z }
    }

    init(id: UUID = UUID(), text: String, worldPosition: SIMD3<Float>) {
        self.id = id
        self.text = text
        self.x = worldPosition.x
        self.y = worldPosition.y
        self.z = worldPosition.z
    }

    /// 单条标注的合法性（数量上限/id 不重复是整组的事，在存档层查）。
    /// 合法返回 nil，不合法返回中文原因；存档层拿它拼报错，MeshStore
    /// 拿它做防御性过滤，两边同一口径。文字只判 trim 后非空且不超长，
    /// 原文不改（合法数据不被静默改动）。
    var validationProblem: String? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return "文字是空的" }
        if trimmed.count > Self.maxTextLength {
            return "文字有 \(trimmed.count) 个字，超过最多 \(Self.maxTextLength) 个字"
        }
        guard x.isFinite, y.isFinite, z.isFinite else { return "坐标不是有限数" }
        guard abs(x) <= Self.maxCoordinateMagnitude,
              abs(y) <= Self.maxCoordinateMagnitude,
              abs(z) <= Self.maxCoordinateMagnitude else {
            return "坐标离原点太远（每轴最多 \(Int(Self.maxCoordinateMagnitude)) 米），不合理"
        }
        return nil
    }
}

struct SavedScanManifest: Codable {
    let version: Int
    let id: String
    let createdAt: Date
    let mode: String          // "room" / "object"
    let pointCount: Int
    let focus: [Float]?
    let boundsMin: [Float]
    let boundsMax: [Float]
    let worldMappingStatus: String
    let trajectorySampleCount: Int
    let hasThumbnail: Bool
    /// RGB-D 融合关键帧数。nil = 融合功能之前的旧存档（manifest 里没这个
    /// 字段，可选字段保证旧档照常解码）；新档一律写实际帧数，0 = 没采到帧。
    let fusionFrameCount: Int?
    /// 有没有定位地图。nil = 2026-12-15 降级保存之前的旧存档（当年保存
    /// 成功必有地图，缺文件 = 损坏）；false = 新档明确无地图（抓取失败/
    /// 超时/无特征点/编码失败），点云/轨迹/融合/标注照样在，不能 AR 原位。
    let hasWorldMap: Bool?
    /// 无地图的原因（hasWorldMap=false 时写；有地图和旧档为 nil）
    let worldMapFailureReason: String?
    /// 保存时已发生的重定位原点跳变校正次数（MeshStore.jumpCorrections）。
    /// nil = 此字段之前的旧档（没记，不许猜 0）；新档一律写实际次数。
    /// 2026-12-18 办公室重扫容器里查不到校正计数，只能靠轨迹反推，故落盘。
    let jumpCorrectionCount: Int?

    /// 这份档是不是本该有定位地图（旧档和新档 true）；明确降级档为假
    var expectsWorldMap: Bool { hasWorldMap ?? true }
}

struct SavedScanSummary: Identifiable {
    let id: String
    let directory: URL
    let manifest: SavedScanManifest?
    let sizeBytes: Int64
    /// 完整性问题的人话说明（坏档原因或警告）；有它不等于不能开 AR，
    /// 能不能开只看 canOpenAR。
    let errorText: String?
    /// 存储层算好的「能不能打开 AR 对照」：manifest 读得出 + 点云文件头/
    /// 长度校验过 + 世界地图文件在且非空。缺轨迹、缺缩略图都不拦
    /// （load 对轨迹只降级、不抛错）；界面禁用按钮只认这个字段，别自己再推。
    /// 注意这只是 list 的轻量校验，点云全量/世界地图解码仍在 load 时
    /// 严格校验，解不出来 load 会中文报错。
    let canOpenAR: Bool
    /// 能不能打开只读 3D（稠密点云，融合帧在时可切融合）：只认 manifest
    /// + 点云轻量校验，不认定位地图——无地图降级档靠它看模型。旧档地图
    /// 损坏时按钮可点、load 仍会中文报错（点云可导 PLY 救出来）。
    let canOpenModel: Bool

    /// 明确的无定位地图降级档（旧档缺地图不算，那是损坏）
    var isDegradedNoWorldMap: Bool { manifest?.hasWorldMap == false }

    /// manifest 说有缩略图、且文件真的在，才给 URL；缺图不算坏档（点云照样能开），
    /// 界面拿到 nil 显示占位就行。
    var thumbnailURL: URL? {
        guard manifest?.hasThumbnail == true else { return nil }
        let url = directory.appendingPathComponent("thumbnail.jpg")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }
}

struct LoadedSavedScan {
    let summary: SavedScanSummary
    let vertices: [SIMD3<Float>]
    let colors: [SIMD3<UInt8>]
    /// 定位地图；明确降级档（manifest.hasWorldMap=false）为 nil，
    /// 这种档绝不能进 AR 原位（界面禁用 + AR 页防御双保险）
    let worldMap: ARWorldMap?
    /// RGB-D 融合关键帧（全量校验通过才有）。旧档/没采到帧/融合数据损坏
    /// 时为空数组，原因看 fusionWarning；点云与世界地图不受融合坏档影响。
    let fusionFrames: [FusionKeyframe]
    /// 没有可用融合帧时的中文说明（旧存档 / 0 帧 / 融合数据损坏）；有帧时 nil。
    let fusionWarning: String?
    /// 文字标注（全量校验通过才有）。旧档没这个文件、或标注数据损坏时
    /// 为空数组，损坏原因看 annotationWarning；点云与世界地图不受影响。
    var annotations: [ScanAnnotation] = []
    /// 标注数据损坏时的中文说明（标注已忽略）；旧档无标注/标注完好时 nil。
    var annotationWarning: String? = nil
    /// 存档轨迹（2026-12-13 第一批前置，展示模式用）。旧档照样读得出，
    /// 只是每点 worldPosition 为 nil（起点平移没存过、不能猜）；
    /// 缺文件/损坏/条数对不上时为空数组，原因看 trajectoryWarning，
    /// 点云、融合、标注和 AR 对照不受影响。带默认值，旧构造点不用改。
    var trajectory: [TrajectorySample] = []
    /// 轨迹缺失/损坏时的中文说明（轨迹已忽略）；轨迹完好（含旧档无
    /// 世界坐标、空轨迹）时 nil。
    var trajectoryWarning: String? = nil
}

enum SavedScanStore {
    private static let manifestVersion = 1
    private static let pointsMagic = "LSPOINTS"
    private static let pointsVersion: UInt32 = 1
    private static let pointsHeaderSize = 24
    private static let pointsBytesPerPoint = 15
    private static let manifestFileName = "manifest.json"
    private static let pointsFileName = "points.bin"
    private static let worldMapFileName = "worldmap.data"
    private static let trajectoryFileName = "trajectory.json"
    private static let thumbnailFileName = "thumbnail.jpg"
    private static let annotationsFileName = "annotations.json"
    private static let annotationsVersion = 1
    /// 标注文件大小上限：100 条 × 80 字正常只有几十 KB，1 MiB 还超的
    /// 只可能是坏档/塞了别的东西，读都不读进内存
    private static let annotationsMaxBytes: Int64 = 1024 * 1024
    private static let fusionDirectoryName = "fusion"
    private static let fusionIndexFileName = "fusion.json"
    private static let fusionVersion = 1
    /// 与采集侧一致的硬上限：最多 64 帧，整个 fusion/ 目录 <= 128 MiB。
    /// 超限保存直接报错（不静默截断/丢帧），读到超限的档按融合损坏处理。
    private static let fusionMaxFrames = 64
    private static let fusionMaxBytes: Int64 = 128 * 1024 * 1024
    /// 深度有效范围上限（米）：sceneDepth 正常值远小于此，>100 按无效像素
    /// 规范化成 0（和 0/NaN/非有限/<=0 同口径），不让离谱像素拖垮整档。
    private static let fusionMaxDepth: Float = 100

    /// annotations.json：{version:1, annotations:[{id, text, x, y, z}]}
    private struct AnnotationIndex: Codable {
        let version: Int
        let annotations: [ScanAnnotation]
    }

    /// fusion.json：只装元数据，不装文件名/路径（文件名按帧序号确定性拼）。
    private struct FusionIndex: Codable {
        let version: Int
        let frames: [FusionRecord]
    }

    private struct FusionRecord: Codable {
        let timestamp: Double
        let imageWidth: Int
        let imageHeight: Int
        let imageByteCount: Int
        let depthWidth: Int
        let depthHeight: Int
        let fx: Float
        let fy: Float
        let cx: Float
        let cy: Float
        /// 相机位姿 16 个 Float，按列展开（columns.0 的 x/y/z/w、columns.1 …）
        let transform: [Float]
        let mode: String          // "room" / "object"
    }

    /// trajectory.json 里的一条：timestamp 是 ARFrame 的时间戳（秒），
    /// position [x,y,z]、quaternion [x,y,z,w]。轨迹原样存调用方给的采样，
    /// 不做坐标变换——position 的口径是「减掉记录起点平移、保留 ARKit
    /// 世界轴」，和 points.bin 的原世界坐标差一个起点平移。
    /// 2026-12-13 起多存两个可选字段：worldPosition 是没减起点的 AR 世界
    /// 坐标（和点云同坐标系，展示模式画轨迹/飞行靠它），orientationValid
    /// 说四元数能不能当真朝向。旧档没这两个字段解成 nil、不变坏档；新档
    /// 世界坐标为 nil 时字段省略，orientationValid 一律写。TUM/JSON 轨迹
    /// 导出不走这里，格式不变。退回旧版 App 读新档时，Codable 忽略多余字段。
    private struct TrajectoryRecord: Codable {
        let timestamp: TimeInterval
        let position: [Float]
        let quaternion: [Float]
        let worldPosition: [Float]?
        let orientationValid: Bool?
    }

    private static func storeError(_ code: Int, _ message: String, underlying: Error? = nil) -> NSError {
        var info: [String: Any] = [NSLocalizedDescriptionKey: message]
        if let underlying = underlying { info[NSUnderlyingErrorKey] = underlying }
        return NSError(domain: "LiDARScan", code: code, userInfo: info)
    }

    private static func isFinite(_ v: SIMD3<Float>) -> Bool {
        v.x.isFinite && v.y.isFinite && v.z.isFinite
    }

    private static func rootDirectory() -> URL? {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?
            .appendingPathComponent("SavedScans", isDirectory: true)
    }

    /// 只认 SavedScans 的直接子目录、且目录名和 summary.id 对得上。
    /// load/exportPLY/delete 都先过这一关，delete 就不可能删到目录外边去。
    private static func validatedDirectory(_ summary: SavedScanSummary) throws -> URL {
        guard let root = rootDirectory() else {
            throw storeError(100, "找不到 App 的文稿目录，没法访问保存的扫描")
        }
        let rootURL = root.standardizedFileURL
        let directory = summary.directory.standardizedFileURL
        guard directory.deletingLastPathComponent().path == rootURL.path,
              directory.lastPathComponent == summary.id,
              !summary.id.isEmpty,
              !summary.id.hasPrefix(".") else {
            throw storeError(101, "这份存档的路径不合法，已拒绝操作")
        }
        return directory
    }

    // MARK: 保存

    /// 先写同目录下的隐藏临时目录（.tmp-<UUID>，list 不显示），全部写完并
    /// 回读校验通过后才 moveItem 改名成正式目录（同卷改名是原子的）；
    /// 中途任何一步失败都清掉临时目录再抛错，不留半成品冒充成功。
    /// 注意：回读校验会把点云再解一遍，调用方请放后台队列，别在主线程调。
    static func save(vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>], worldMap: ARWorldMap?, mode: ScanMode, focus: SIMD3<Float>?, worldMappingStatus: String, trajectory: [TrajectorySample], thumbnailJPEG: Data?, fusionFrames: [FusionKeyframe] = [], annotations: [ScanAnnotation] = [], worldMapFailureReason: String? = nil, jumpCorrectionCount: Int? = nil) throws -> SavedScanSummary {
        guard !vertices.isEmpty else {
            throw storeError(102, "还没扫到稠密点云，先开始扫描走一圈再保存")
        }
        guard colors.count == vertices.count else {
            throw storeError(103, "点云颜色数和点数对不上（点 \(vertices.count) 个、颜色 \(colors.count) 个），已拒绝保存，请重扫后再试")
        }
        guard vertices.count <= (Int.max - pointsHeaderSize) / pointsBytesPerPoint else {
            throw storeError(104, "点云太大了，存不下")
        }
        var minP = vertices[0], maxP = vertices[0]
        for v in vertices {
            guard isFinite(v) else {
                throw storeError(105, "点云里有坐标不是有限数，已拒绝保存，请重扫后再试")
            }
            minP = SIMD3<Float>(Swift.min(minP.x, v.x), Swift.min(minP.y, v.y), Swift.min(minP.z, v.z))
            maxP = SIMD3<Float>(Swift.max(maxP.x, v.x), Swift.max(maxP.y, v.y), Swift.max(maxP.z, v.z))
        }
        if let focus = focus, !isFinite(focus) {
            throw storeError(106, "物件焦点坐标不是有限数，已拒绝保存")
        }
        for s in trajectory {
            let q = s.quaternion.vector
            guard s.timestamp.isFinite, isFinite(s.position),
                  q.x.isFinite, q.y.isFinite, q.z.isFinite, q.w.isFinite,
                  s.worldPosition.map({ isFinite($0) }) ?? true else {
                throw storeError(107, "轨迹里有不是有限数的采样，已拒绝保存")
            }
        }
        // 融合帧先全量校验+规范化（无效深度像素变 0）再碰磁盘：帧数/尺寸/
        // 数组长度/内参/位姿/置信度/JPEG 可解码/64 MiB 上限，任一异常整份
        // 拒绝保存并中文说清，不静默丢帧、不存一份以后打不开的融合数据
        let preparedFusion = try prepareFusionForSave(fusionFrames)
        // 标注同样先全量校验再碰磁盘：超限/坏坐标/重复 id/空或超长文字
        // 整份拒绝保存并中文说清，不静默丢条、不存一份读回来就降级的档
        let annotationsData = try encodeAnnotations(annotations)
        guard let root = rootDirectory() else {
            throw storeError(100, "找不到 App 的文稿目录，没法保存扫描")
        }
        let fm = FileManager.default
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        let id = UUID().uuidString
        let temporary = root.appendingPathComponent(".tmp-\(id)", isDirectory: true)
        let destination = root.appendingPathComponent(id, isDirectory: true)
        guard !fm.fileExists(atPath: destination.path), !fm.fileExists(atPath: temporary.path) else {
            throw storeError(108, "存档编号撞上了，请再保存一次")
        }
        // 空 Data 当没给缩略图，免得 manifest 说有图、文件却是 0 字节
        let thumbnail: Data? = (thumbnailJPEG?.isEmpty == false) ? thumbnailJPEG : nil
        // 定位地图不是保存的必备条件（2026-12-15 真机：7 层楼地图有限，
        // 抓图失败整份手动存档没写）。没抓到、或抓到了却编码失败，都降级
        // 为明确无地图档并记下原因，点云/轨迹/融合/标注照样全量写+回读
        // 校验；只有数据本身写坏才整份失败。编码先于 manifest，manifest
        // 记的才是最终实情，调用方按返回的 manifest 报结果。
        var worldMapData: Data?
        var mapFailureReason: String?
        if let worldMap {
            do {
                worldMapData = try NSKeyedArchiver.archivedData(withRootObject: worldMap, requiringSecureCoding: true)
            } catch {
                mapFailureReason = "定位地图编码失败：\(error.localizedDescription)"
            }
        } else {
            let reason = worldMapFailureReason?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            mapFailureReason = reason.isEmpty ? "定位地图抓取失败" : reason
        }
        let manifest = SavedScanManifest(
            version: manifestVersion,
            id: id,
            createdAt: Date(),
            mode: mode == .room ? "room" : "object",
            pointCount: vertices.count,
            focus: focus.map { [$0.x, $0.y, $0.z] },
            boundsMin: [minP.x, minP.y, minP.z],
            boundsMax: [maxP.x, maxP.y, maxP.z],
            worldMappingStatus: worldMappingStatus,
            trajectorySampleCount: trajectory.count,
            hasThumbnail: thumbnail != nil,
            fusionFrameCount: preparedFusion.frames.count,
            hasWorldMap: worldMapData != nil,
            worldMapFailureReason: worldMapData == nil ? mapFailureReason : nil,
            jumpCorrectionCount: jumpCorrectionCount)
        do {
            try fm.createDirectory(at: temporary, withIntermediateDirectories: false)
            try encodePoints(vertices: vertices, colors: colors)
                .write(to: temporary.appendingPathComponent(pointsFileName))
            if let worldMapData {
                try worldMapData.write(to: temporary.appendingPathComponent(worldMapFileName))
            }
            // 空轨迹也写文件（空数组 []），口径统一：缺这个文件 = 存档不完整
            let records = trajectory.map { s -> TrajectoryRecord in
                let q = s.quaternion.vector
                return TrajectoryRecord(timestamp: s.timestamp,
                                        position: [s.position.x, s.position.y, s.position.z],
                                        quaternion: [q.x, q.y, q.z, q.w],
                                        worldPosition: s.worldPosition.map { [$0.x, $0.y, $0.z] },
                                        orientationValid: s.orientationValid)
            }
            let trajectoryEncoder = JSONEncoder()
            trajectoryEncoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try trajectoryEncoder.encode(records)
                .write(to: temporary.appendingPathComponent(trajectoryFileName))
            if let thumbnail = thumbnail {
                try thumbnail.write(to: temporary.appendingPathComponent(thumbnailFileName))
            }
            // 标注一律写（没标注也是空数组）：缺这个文件专指标注功能之前的旧档
            try annotationsData.write(to: temporary.appendingPathComponent(annotationsFileName))
            // 有帧才建 fusion/；0 帧不建空目录，靠 manifest 的 0 和旧档 nil 区分
            if !preparedFusion.frames.isEmpty {
                try writeFusion(preparedFusion, in: temporary)
            }
            try manifestEncoder().encode(manifest)
                .write(to: temporary.appendingPathComponent(manifestFileName))

            // 写完回读校验：manifest 能解、点云全量能解且点数对得上、
            // 世界地图能安全解开、轨迹条数对得上，全过才改名转正
            let written = try readManifest(in: temporary, expectedID: id)
            guard written.pointCount == vertices.count,
                  written.trajectorySampleCount == trajectory.count,
                  written.fusionFrameCount == preparedFusion.frames.count,
                  written.hasWorldMap == (worldMapData != nil) else {
                throw storeError(110, "保存后校验发现存档信息和实际数据对不上，这份存档已作废")
            }
            _ = try readPoints(in: temporary, manifest: written)
            // 有地图必须能安全解开；降级档必须真没有地图文件，口径不许含糊
            if worldMapData != nil {
                _ = try readWorldMap(in: temporary)
            } else {
                guard !fm.fileExists(atPath: temporary.appendingPathComponent(worldMapFileName).path) else {
                    throw storeError(110, "保存后校验发现无定位地图存档却写了地图文件，这份存档已作废")
                }
            }
            let writtenTrajectory = try readTrajectory(in: temporary)
            // 条数之外再核新字段没写丢（世界坐标有没有、朝向有效性逐条对；
            // 不比浮点全等，免得 JSON 表示差异误杀一份好档）
            guard writtenTrajectory.count == trajectory.count,
                  zip(writtenTrajectory, trajectory).allSatisfy({ pair in
                      (pair.0.worldPosition == nil) == (pair.1.worldPosition == nil)
                          && pair.0.orientationValid == pair.1.orientationValid
                  }) else {
                throw storeError(110, "保存后校验发现轨迹和写入的对不上，这份存档已作废")
            }
            if thumbnail != nil,
               !fm.fileExists(atPath: temporary.appendingPathComponent(thumbnailFileName).path) {
                throw storeError(110, "保存后校验发现缩略图没写进去，这份存档已作废")
            }
            // 标注回读走严格路径（不是 load 的坏档降级）并逐条比对，
            // 写坏/写丢绝不假装成功
            guard try readAnnotations(in: temporary) == annotations else {
                throw storeError(110, "保存后校验发现标注和写入的不一致，这份存档已作废")
            }
            // 融合回读走严格路径（不是 load 的坏档降级）：全量解出并与写入的
            // 规范化帧逐项比对，写坏/写丢绝不假装成功；0 帧则不该有 fusion/
            if preparedFusion.frames.isEmpty {
                guard !fm.fileExists(atPath: temporary.appendingPathComponent(fusionDirectoryName).path) else {
                    throw storeError(110, "保存后校验发现没有融合帧却写了融合目录，这份存档已作废")
                }
            } else {
                let writtenFusion = try readFusion(in: temporary, expectedCount: preparedFusion.frames.count)
                guard fusionFramesEqual(writtenFusion, preparedFusion.frames) else {
                    throw storeError(110, "保存后校验发现融合数据和写入的不一致，这份存档已作废")
                }
            }
            try fm.moveItem(at: temporary, to: destination)
        } catch {
            try? fm.removeItem(at: temporary)
            throw error
        }
        // 新存的档必须完整无警告（轨迹/缩略图刚写完都该在），这里仍按
        // errorText 严格判；canOpenAR 的宽容口径只给磁盘上已有的旧档
        let summary = makeSummary(directory: destination)
        if let errorText = summary.errorText {
            try? fm.removeItem(at: destination)
            throw storeError(110, "保存校验没通过，已清掉这份存档：\(errorText)")
        }
        return summary
    }

    // MARK: 列表 / 读取 / 删除 / 导 PLY

    /// 新到旧；不能开 AR 的排在能开的后面（内部按 manifest 日期、没有就按目录
    /// 修改时间）。单条坏只写该条 errorText，列表本身不抛错。
    /// 轻量校验：只读 manifest + points.bin 的 24 字节头 + fusion.json 元数据
    /// + 各文件在不在/大小，不把大点云、融合深度/照片读进内存；坐标有限、
    /// 深度/JPEG 这类全量校验留给 load。大小统计是整目录，含融合数据；
    /// 删除删整目录，融合自然一起删。
    static func list() -> [SavedScanSummary] {
        guard let root = rootDirectory(),
              let entries = try? FileManager.default.contentsOfDirectory(
                at: root,
                includingPropertiesForKeys: [.isDirectoryKey, .contentModificationDateKey],
                options: [.skipsHiddenFiles]) else {
            return []
        }
        var rows: [(summary: SavedScanSummary, sortDate: Date)] = []
        for entry in entries {
            let values = try? entry.resourceValues(forKeys: [.isDirectoryKey, .contentModificationDateKey])
            guard values?.isDirectory == true else { continue }
            let summary = makeSummary(directory: entry)
            rows.append((summary, summary.manifest?.createdAt ?? values?.contentModificationDate ?? .distantPast))
        }
        rows.sort { a, b in
            // 能开 AR 的最前，无地图但能看 3D 的其次，真坏档最后
            func rank(_ summary: SavedScanSummary) -> Int {
                summary.canOpenAR ? 0 : (summary.canOpenModel ? 1 : 2)
            }
            let aRank = rank(a.summary)
            let bRank = rank(b.summary)
            if aRank != bRank { return aRank < bRank }
            if a.sortDate != b.sortDate { return a.sortDate > b.sortDate }
            return a.summary.id < b.summary.id
        }
        return rows.map { $0.summary }
    }

    /// 全量读点云并校验 + 安全解 ARWorldMap。轨迹/缩略图缺了不拦着开 AR：
    /// 轨迹缺失/损坏/条数对不上返回空轨迹 + 中文 trajectoryWarning，旧档
    /// 无世界坐标照常返回采样（worldPosition 为 nil），只降级展示轨迹和飞行。
    /// 融合数据同样不拦：旧档/0 帧/融合损坏都返回空帧 + 中文 fusionWarning，
    /// 点云与世界地图完好就照样开 AR；只有点云/世界地图本身坏才抛错。
    /// 标注同口径：旧档没文件 = 空标注无警告，标注损坏 = 空标注 + 中文
    /// annotationWarning，绝不拖垮点云/AR。
    /// manifest 现场重读，不信 summary 里可能过期的那份。
    static func load(_ summary: SavedScanSummary) throws -> LoadedSavedScan {
        let directory = try validatedDirectory(summary)
        let manifest = try readManifest(in: directory, expectedID: summary.id)
        let points = try readPoints(in: directory, manifest: manifest)
        // 明确降级档没有地图，点云照样读；旧档/标有地图的缺失或损坏仍抛错
        let worldMap: ARWorldMap? = manifest.expectsWorldMap
            ? try readWorldMap(in: directory) : nil
        let fusion = loadFusion(in: directory, manifest: manifest)
        let annotationResult = loadAnnotations(in: directory)
        let trajectoryResult = loadTrajectory(in: directory, manifest: manifest)
        return LoadedSavedScan(summary: makeSummary(directory: directory),
                               vertices: points.vertices,
                               colors: points.colors,
                               worldMap: worldMap,
                               fusionFrames: fusion.frames,
                               fusionWarning: fusion.warning,
                               annotations: annotationResult.annotations,
                               annotationWarning: annotationResult.warning,
                               trajectory: trajectoryResult.samples,
                               trajectoryWarning: trajectoryResult.warning)
    }

    /// 把标注写回一份已有存档（AR 对照里加/改/删标注后调用；空数组合法，
    /// = 删光标注）。先全量校验（非法中文报错、不静默丢条），再写同目录
    /// 临时文件并回读比对，全过才替换正式文件、替换后再回读一次——
    /// 中途任何一步失败，原标注文件都原样还在。路径只认 validatedDirectory
    /// 验过的存档目录，且目录本身不能是符号链接、manifest 必须读得出来，
    /// 写不进存档目录以外、也写不进一份来历不明的目录。
    static func writeAnnotations(_ annotations: [ScanAnnotation], for summary: SavedScanSummary) throws {
        let data = try encodeAnnotations(annotations)
        let directory = try validatedDirectory(summary)
        guard let values = try? directory.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey]),
              values.isDirectory == true, values.isSymbolicLink != true else {
            throw storeError(143, "这份存档已经不在了，标注没写进去")
        }
        _ = try readManifest(in: directory, expectedID: summary.id)
        let fm = FileManager.default
        let destination = directory.appendingPathComponent(annotationsFileName)
        // 目标位置若是个真目录（坏档），替换会出事，直接中文报错
        if let existing = try? destination.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey]),
           existing.isDirectory == true, existing.isSymbolicLink != true {
            throw storeError(143, "存档里的标注位置是个目录，存档已损坏，标注没写进去")
        }
        let temporary = directory.appendingPathComponent(".annotations-\(UUID().uuidString).tmp")
        defer { try? fm.removeItem(at: temporary) }
        do {
            try data.write(to: temporary, options: [.withoutOverwriting])
            guard try readAnnotationsFile(at: temporary) == annotations else {
                throw storeError(143, "标注写完校验发现和要写的不一致，原标注没动")
            }
            if fm.fileExists(atPath: destination.path) {
                _ = try fm.replaceItemAt(destination, withItemAt: temporary)
            } else {
                try fm.moveItem(at: temporary, to: destination)
            }
        } catch let error as NSError where error.domain == "LiDARScan" {
            throw error
        } catch {
            throw storeError(143, "写标注失败：\(error.localizedDescription)", underlying: error)
        }
        guard try readAnnotations(in: directory) == annotations else {
            throw storeError(143, "标注写回后校验发现和要写的不一致，请重新打开存档核对")
        }
    }

    static func delete(_ summary: SavedScanSummary) throws {
        let directory = try validatedDirectory(summary)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: directory.path, isDirectory: &isDirectory),
              isDirectory.boolValue else {
            throw storeError(111, "这份存档已经不在了")
        }
        do {
            try FileManager.default.removeItem(at: directory)
        } catch {
            throw storeError(112, "删除存档失败：\(error.localizedDescription)", underlying: error)
        }
    }

    /// 只需要点云：世界地图坏了也照样能导 PLY（数据先救出来），
    /// 但点云本身坏（截断/点数对不上/坐标非有限）照样报错，不导坏文件。
    /// 写临时目录、文件名带 UUID 不撞车；PLY 写法复用本文件 Exporters.writePLY。
    static func exportPLY(_ summary: SavedScanSummary) throws -> URL {
        let directory = try validatedDirectory(summary)
        let manifest = try readManifest(in: directory, expectedID: summary.id)
        let points = try readPoints(in: directory, manifest: manifest)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("saved-scan-\(summary.id)-\(UUID().uuidString).ply")
        try Exporters.writePLY(vertices: points.vertices, colors: points.colors, to: url)
        return url
    }

    // MARK: 摘要与轻量校验

    private static func makeSummary(directory: URL) -> SavedScanSummary {
        let id = directory.lastPathComponent
        var manifest: SavedScanManifest?
        var problems: [String] = []
        do {
            manifest = try readManifest(in: directory, expectedID: id)
        } catch {
            problems.append(error.localizedDescription)
        }
        var pointsOK = false
        var worldMapOK = false
        if let manifest = manifest {
            do {
                try checkPointsFileHeader(in: directory, manifest: manifest)
                pointsOK = true
            } catch {
                problems.append(error.localizedDescription)
            }
            let worldMapURL = directory.appendingPathComponent(worldMapFileName)
            if manifest.hasWorldMap == false {
                // 明确降级档：无地图是正常态，不进 errorText（否则 save 的
                // 新档严格校验会把刚写好的降级档删掉）；界面单独标无地图。
                // 目录里却躺着地图文件是口径矛盾，警告且绝不放进 AR。
                if FileManager.default.fileExists(atPath: worldMapURL.path) {
                    problems.append("存档信息说无定位地图，但目录里有地图文件，已忽略，不能 AR 原位")
                }
            } else if !FileManager.default.fileExists(atPath: worldMapURL.path) {
                problems.append("缺 AR 世界地图文件（\(worldMapFileName)），没法重开 AR 对照")
            } else if (fileSize(worldMapURL) ?? 0) == 0 {
                // 大小读不到也按空处理：宁可标坏，不把验不了的档放进 AR
                problems.append("AR 世界地图文件是空的或读不到，没法重开 AR 对照")
            } else {
                worldMapOK = true
            }
            // 缺轨迹只是警告：点云+世界地图完好就能开 AR（load 时轨迹降级为空）。
            // 缺缩略图连警告都不算（thumbnailURL 给 nil、界面显示占位）。
            if !FileManager.default.fileExists(atPath: directory.appendingPathComponent(trajectoryFileName).path) {
                problems.append("缺轨迹文件（\(trajectoryFileName)），点云仍可打开")
            }
            // 标注在 list 里故意不查：坏标注不进 errorText、更不影响
            // canOpenAR（load 时降级为空标注 + annotationWarning）；这样
            // save 之后按 errorText 严格校验新档也不会被标注误伤。
            // 融合轻量校验只进警告、永不影响 canOpenAR：旧档（nil）无融合
            // 目录是正常态不警告；帧数异常/索引或文件大小对不上才警告，
            // 点云+世界地图完好照样开 AR、导 PLY。全量校验在 load。
            let fusionExists = FileManager.default.fileExists(
                atPath: directory.appendingPathComponent(fusionDirectoryName).path)
            switch manifest.fusionFrameCount {
            case nil:
                if fusionExists {
                    problems.append("旧存档目录里有多余的融合数据，已忽略")
                }
            case .some(0):
                if fusionExists {
                    problems.append("存档信息说没有融合帧，但目录里有融合数据，已忽略")
                }
            case .some(let count) where count > 0 && count <= fusionMaxFrames:
                do {
                    _ = try validatedFusionIndex(in: directory, expectedCount: count)
                } catch {
                    problems.append("融合数据已损坏：\(error.localizedDescription)")
                }
            case .some(let count):
                problems.append("存档信息里的融合帧数（\(count)）不合理，融合模型打不开")
            }
        }
        return SavedScanSummary(id: id,
                                directory: directory,
                                manifest: manifest,
                                sizeBytes: directorySize(directory),
                                errorText: problems.isEmpty ? nil : problems.joined(separator: "；"),
                                canOpenAR: manifest != nil && pointsOK && worldMapOK,
                                canOpenModel: manifest != nil && pointsOK)
    }

    private static func fileSize(_ url: URL) -> Int64? {
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attributes[.size] as? NSNumber else { return nil }
        return size.int64Value
    }

    private static func directorySize(_ directory: URL) -> Int64 {
        var total: Int64 = 0
        guard let enumerator = FileManager.default.enumerator(
            at: directory, includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey]) else {
            return 0
        }
        for case let url as URL in enumerator {
            guard let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  values.isRegularFile == true else { continue }
            total += Int64(values.fileSize ?? 0)
        }
        return total
    }

    /// list 用的轻量点云校验：文件在不在、只读 24 字节头、头里点数和
    /// manifest 对不对、文件总长度和点数算出来的一不一样。
    private static func checkPointsFileHeader(in directory: URL, manifest: SavedScanManifest) throws {
        let url = directory.appendingPathComponent(pointsFileName)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw storeError(113, "缺点云文件（\(pointsFileName)）")
        }
        guard let actualSize = fileSize(url) else {
            throw storeError(113, "读不到点云文件的大小，存档可能已损坏")
        }
        let handle: FileHandle
        do {
            handle = try FileHandle(forReadingFrom: url)
        } catch {
            throw storeError(113, "打不开点云文件：\(error.localizedDescription)", underlying: error)
        }
        defer { try? handle.close() }
        let header: Data
        do {
            header = try handle.read(upToCount: pointsHeaderSize) ?? Data()
        } catch {
            throw storeError(113, "读点云文件头失败：\(error.localizedDescription)", underlying: error)
        }
        let headerCount = try parsePointsHeader(header)
        guard headerCount == manifest.pointCount else {
            throw storeError(114, "点数对不上：存档信息里是 \(manifest.pointCount) 个点，点云文件头里是 \(headerCount) 个，存档已损坏")
        }
        guard let expectedSize = expectedPointsFileSize(pointCount: headerCount),
              actualSize == expectedSize else {
            throw storeError(115, "点云文件长度不对：\(headerCount) 个点应该是 \(expectedPointsFileSize(pointCount: headerCount) ?? -1) 字节，实际 \(actualSize) 字节，存档已损坏（可能没写完或被截断）")
        }
    }

    // MARK: points.bin 编解码

    private static func expectedPointsFileSize(pointCount: Int) -> Int64? {
        let (bytes, overflow) = Int64(pointCount).multipliedReportingOverflow(by: Int64(pointsBytesPerPoint))
        guard !overflow else { return nil }
        let (total, addOverflow) = bytes.addingReportingOverflow(Int64(pointsHeaderSize))
        return addOverflow ? nil : total
    }

    /// 一次性分配整块 Data 再逐点往固定偏移写，不逐点 append（几十万点也不反复扩容）。
    private static func encodePoints(vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>]) -> Data {
        var data = Data(count: pointsHeaderSize + vertices.count * pointsBytesPerPoint)
        data.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            guard let base = raw.baseAddress else { return }
            for (offset, byte) in pointsMagic.utf8.enumerated() {
                base.storeBytes(of: byte, toByteOffset: offset, as: UInt8.self)
            }
            base.storeBytes(of: pointsVersion.littleEndian, toByteOffset: 8, as: UInt32.self)
            base.storeBytes(of: UInt32(pointsBytesPerPoint).littleEndian, toByteOffset: 12, as: UInt32.self)
            base.storeBytes(of: UInt64(vertices.count).littleEndian, toByteOffset: 16, as: UInt64.self)
            for (index, vertex) in vertices.enumerated() {
                let offset = pointsHeaderSize + index * pointsBytesPerPoint
                base.storeBytes(of: vertex.x.bitPattern.littleEndian, toByteOffset: offset, as: UInt32.self)
                base.storeBytes(of: vertex.y.bitPattern.littleEndian, toByteOffset: offset + 4, as: UInt32.self)
                base.storeBytes(of: vertex.z.bitPattern.littleEndian, toByteOffset: offset + 8, as: UInt32.self)
                let color = colors[index]
                base.storeBytes(of: color.x, toByteOffset: offset + 12, as: UInt8.self)
                base.storeBytes(of: color.y, toByteOffset: offset + 13, as: UInt8.self)
                base.storeBytes(of: color.z, toByteOffset: offset + 14, as: UInt8.self)
            }
        }
        return data
    }

    /// 校验文件头并返回头里的点数。data 可以只有头（list 轻量校验）也可以是全文件。
    private static func parsePointsHeader(_ data: Data) throws -> Int {
        guard data.count >= pointsHeaderSize else {
            throw storeError(116, "点云文件太短，连 \(pointsHeaderSize) 字节文件头都不够（实际 \(data.count) 字节），存档已损坏")
        }
        guard data.prefix(pointsMagic.utf8.count) == Data(pointsMagic.utf8) else {
            throw storeError(117, "点云文件头标记不对（不是这个 App 存的 points.bin），存档已损坏")
        }
        let fields = data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> (version: UInt32, bytesPerPoint: UInt32, pointCount: UInt64) in
            guard let base = raw.baseAddress else { return (0, 0, 0) }
            return (UInt32(littleEndian: base.loadUnaligned(fromByteOffset: 8, as: UInt32.self)),
                    UInt32(littleEndian: base.loadUnaligned(fromByteOffset: 12, as: UInt32.self)),
                    UInt64(littleEndian: base.loadUnaligned(fromByteOffset: 16, as: UInt64.self)))
        }
        guard fields.version == pointsVersion else {
            throw storeError(118, "点云文件版本是 \(fields.version)，这个 App 只认 \(pointsVersion)，读不了这份存档")
        }
        guard fields.bytesPerPoint == UInt32(pointsBytesPerPoint) else {
            throw storeError(118, "点云文件每点 \(fields.bytesPerPoint) 字节，和版本 \(pointsVersion) 的 \(pointsBytesPerPoint) 字节对不上，存档已损坏")
        }
        guard fields.pointCount > 0,
              fields.pointCount <= UInt64((Int.max - pointsHeaderSize) / pointsBytesPerPoint) else {
            throw storeError(119, "点云文件头里的点数（\(fields.pointCount)）不合理，存档已损坏")
        }
        return Int(fields.pointCount)
    }

    private static func readPoints(in directory: URL, manifest: SavedScanManifest) throws -> (vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>]) {
        let url = directory.appendingPathComponent(pointsFileName)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw storeError(113, "缺点云文件（\(pointsFileName)）")
        }
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw storeError(113, "读点云文件失败：\(error.localizedDescription)", underlying: error)
        }
        return try decodePoints(data, expectedPointCount: manifest.pointCount)
    }

    private static func decodePoints(_ data: Data, expectedPointCount: Int) throws -> (vertices: [SIMD3<Float>], colors: [SIMD3<UInt8>]) {
        let count = try parsePointsHeader(data)
        guard count == expectedPointCount else {
            throw storeError(114, "点数对不上：存档信息里是 \(expectedPointCount) 个点，点云文件头里是 \(count) 个，存档已损坏")
        }
        guard let expectedSize = expectedPointsFileSize(pointCount: count),
              Int64(data.count) == expectedSize else {
            throw storeError(115, "点云文件长度不对：\(count) 个点应该是 \(expectedPointsFileSize(pointCount: count) ?? -1) 字节，实际 \(data.count) 字节，存档已损坏（可能没写完或被截断）")
        }
        var vertices: [SIMD3<Float>] = []
        var colors: [SIMD3<UInt8>] = []
        vertices.reserveCapacity(count)
        colors.reserveCapacity(count)
        try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let base = raw.baseAddress else {
                throw storeError(116, "点云文件是空的，存档已损坏")
            }
            for index in 0..<count {
                let offset = pointsHeaderSize + index * pointsBytesPerPoint
                let vertex = SIMD3<Float>(
                    Float(bitPattern: UInt32(littleEndian: base.loadUnaligned(fromByteOffset: offset, as: UInt32.self))),
                    Float(bitPattern: UInt32(littleEndian: base.loadUnaligned(fromByteOffset: offset + 4, as: UInt32.self))),
                    Float(bitPattern: UInt32(littleEndian: base.loadUnaligned(fromByteOffset: offset + 8, as: UInt32.self))))
                guard isFinite(vertex) else {
                    throw storeError(120, "点云第 \(index + 1) 个点的坐标不是有限数，存档已损坏")
                }
                vertices.append(vertex)
                colors.append(SIMD3<UInt8>(
                    base.loadUnaligned(fromByteOffset: offset + 12, as: UInt8.self),
                    base.loadUnaligned(fromByteOffset: offset + 13, as: UInt8.self),
                    base.loadUnaligned(fromByteOffset: offset + 14, as: UInt8.self)))
            }
        }
        return (vertices, colors)
    }

    // MARK: manifest / 世界地图 / 轨迹

    /// 日期一律 ISO8601（秒级精度，列表排序够用），编解码两边同一口径。
    private static func manifestEncoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return encoder
    }

    private static func manifestDecoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return decoder
    }

    private static func readManifest(in directory: URL, expectedID: String) throws -> SavedScanManifest {
        let url = directory.appendingPathComponent(manifestFileName)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw storeError(121, "缺存档信息文件（\(manifestFileName)）")
        }
        let manifest: SavedScanManifest
        do {
            manifest = try manifestDecoder().decode(SavedScanManifest.self, from: try Data(contentsOf: url))
        } catch {
            throw storeError(122, "存档信息（\(manifestFileName)）读不出来，可能已损坏：\(error.localizedDescription)", underlying: error)
        }
        guard manifest.version == manifestVersion else {
            throw storeError(123, "存档信息版本是 \(manifest.version)，这个 App 只认 \(manifestVersion)，读不了这份存档")
        }
        guard manifest.id == expectedID else {
            throw storeError(124, "存档信息里的编号和目录名对不上，存档已损坏")
        }
        guard manifest.mode == "room" || manifest.mode == "object" else {
            throw storeError(124, "存档信息里的扫描模式（\(manifest.mode)）不认识，存档已损坏")
        }
        guard manifest.pointCount > 0 else {
            throw storeError(124, "存档信息里的点数是 \(manifest.pointCount)，存档已损坏")
        }
        guard manifest.boundsMin.count == 3, manifest.boundsMax.count == 3,
              manifest.boundsMin.allSatisfy({ $0.isFinite }),
              manifest.boundsMax.allSatisfy({ $0.isFinite }),
              (0..<3).allSatisfy({ manifest.boundsMin[$0] <= manifest.boundsMax[$0] }) else {
            throw storeError(124, "存档信息里的点云范围不合理，存档已损坏")
        }
        if let focus = manifest.focus {
            guard focus.count == 3, focus.allSatisfy({ $0.isFinite }) else {
                throw storeError(124, "存档信息里的物件焦点不合理，存档已损坏")
            }
        }
        guard manifest.trajectorySampleCount >= 0 else {
            throw storeError(124, "存档信息里的轨迹条数是负数，存档已损坏")
        }
        guard manifest.jumpCorrectionCount.map({ $0 >= 0 }) ?? true else {
            throw storeError(124, "存档信息里的跳变校正次数是负数，存档已损坏")
        }
        return manifest
    }

    private static func readWorldMap(in directory: URL) throws -> ARWorldMap {
        let url = directory.appendingPathComponent(worldMapFileName)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw storeError(125, "缺 AR 世界地图文件（\(worldMapFileName)），没法重开 AR 对照")
        }
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw storeError(125, "读 AR 世界地图失败：\(error.localizedDescription)", underlying: error)
        }
        guard !data.isEmpty else {
            throw storeError(125, "AR 世界地图文件是空的，没法重开 AR 对照")
        }
        let unarchiver: NSKeyedUnarchiver
        do {
            unarchiver = try NSKeyedUnarchiver(forReadingFrom: data)
        } catch {
            throw storeError(126, "AR 世界地图读不出来，存档可能已损坏：\(error.localizedDescription)", underlying: error)
        }
        unarchiver.requiresSecureCoding = true
        // 坏档走 error 返回，别让 NSKeyedUnarchiver 默认抛 ObjC 异常把 App 带崩
        unarchiver.decodingFailurePolicy = .setErrorAndReturn
        let decoded = unarchiver.decodeObject(of: ARWorldMap.self, forKey: NSKeyedArchiveRootObjectKey)
        let decodeError = unarchiver.error
        unarchiver.finishDecoding()
        guard let worldMap = decoded else {
            let detail = decodeError.map { "：\($0.localizedDescription)" } ?? ""
            throw storeError(126, "AR 世界地图解不出来，存档可能已损坏或不是这个 App 存的\(detail)", underlying: decodeError)
        }
        return worldMap
    }

    private static func readTrajectory(in directory: URL) throws -> [TrajectoryRecord] {
        let url = directory.appendingPathComponent(trajectoryFileName)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw storeError(127, "缺轨迹文件（\(trajectoryFileName)）")
        }
        let records: [TrajectoryRecord]
        do {
            records = try JSONDecoder().decode([TrajectoryRecord].self, from: try Data(contentsOf: url))
        } catch {
            throw storeError(128, "轨迹文件读不出来，可能已损坏：\(error.localizedDescription)", underlying: error)
        }
        for record in records {
            guard record.timestamp.isFinite,
                  record.position.count == 3, record.position.allSatisfy({ $0.isFinite }),
                  record.quaternion.count == 4, record.quaternion.allSatisfy({ $0.isFinite }),
                  record.worldPosition.map({ $0.count == 3 && $0.allSatisfy({ $0.isFinite }) }) ?? true
            else {
                throw storeError(128, "轨迹文件里有不合理的采样，存档已损坏")
            }
        }
        return records
    }

    /// load 用的降级层（照标注/融合口径）：缺文件、坏 JSON、坏采样、条数
    /// 和 manifest 对不上，整条轨迹降级为空 + 中文警告，不抛错、不挑着读
    /// 一半，点云/融合/标注/AR 照常。旧档没世界坐标字段不是损坏：采样照
    /// 返回、worldPosition 为 nil、无警告，展示时只降级轨迹和飞行。
    /// orientationValid 字段缺失（旧档）按无效处理——那时分不清四元数是
    /// 真朝向还是关了记录朝向的恒等值，不许当真朝向飞；四元数长度明显
    /// 不像单位四元数的同样标无效。
    private static func loadTrajectory(in directory: URL,
                                       manifest: SavedScanManifest) -> (samples: [TrajectorySample], warning: String?) {
        do {
            let records = try readTrajectory(in: directory)
            guard records.count == manifest.trajectorySampleCount else {
                return ([], "轨迹条数（\(records.count)）和存档信息（\(manifest.trajectorySampleCount)）对不上，已忽略轨迹。原始点云仍可使用")
            }
            let samples = records.map { record -> TrajectorySample in
                let q = record.quaternion
                let length = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).squareRoot()
                return TrajectorySample(
                    timestamp: record.timestamp,
                    position: SIMD3<Float>(record.position[0], record.position[1], record.position[2]),
                    quaternion: simd_quatf(ix: q[0], iy: q[1], iz: q[2], r: q[3]),
                    worldPosition: record.worldPosition.map { SIMD3<Float>($0[0], $0[1], $0[2]) },
                    orientationValid: (record.orientationValid ?? false)
                        && length > 0.9 && length < 1.1)
            }
            return (samples, nil)
        } catch {
            return ([], "轨迹数据已忽略：\(error.localizedDescription)。原始点云仍可使用")
        }
    }

    // MARK: 文字标注（annotations.json，格式见文件头存档说明）

    /// 整组标注校验（保存/写回/严格读取同一口径）：数量上限、id 不重复、
    /// 逐条文字与坐标。任一不合法中文报错说清第几条哪不对，不静默丢条。
    private static func validateAnnotations(_ annotations: [ScanAnnotation]) throws {
        guard annotations.count <= ScanAnnotation.maxCount else {
            throw storeError(140, "标注有 \(annotations.count) 条，超过最多 \(ScanAnnotation.maxCount) 条的上限")
        }
        var seen: Set<UUID> = []
        for (index, annotation) in annotations.enumerated() {
            if let problem = annotation.validationProblem {
                throw storeError(140, "第 \(index + 1) 条标注\(problem)")
            }
            guard seen.insert(annotation.id).inserted else {
                throw storeError(140, "第 \(index + 1) 条标注的编号和前面的重复了")
            }
        }
    }

    /// 校验通过才编码；保存与写回都走这里，非法标注根本落不了盘。
    private static func encodeAnnotations(_ annotations: [ScanAnnotation]) throws -> Data {
        try validateAnnotations(annotations)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        do {
            return try encoder.encode(AnnotationIndex(version: annotationsVersion,
                                                      annotations: annotations))
        } catch {
            throw storeError(140, "标注编码失败：\(error.localizedDescription)", underlying: error)
        }
    }

    /// 严格读一个标注文件：普通文件（非符号链接）、大小在上限内、JSON
    /// 能解、版本对、整组校验过，任何一条不对就中文报错。
    private static func readAnnotationsFile(at url: URL) throws -> [ScanAnnotation] {
        guard let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey]),
              values.isRegularFile == true, values.isSymbolicLink != true else {
            throw storeError(141, "标注文件（\(annotationsFileName)）不在或不是普通文件")
        }
        guard let size = fileSize(url), size <= annotationsMaxBytes else {
            throw storeError(141, "标注文件太大或读不到大小，存档可能已损坏")
        }
        let index: AnnotationIndex
        do {
            index = try JSONDecoder().decode(AnnotationIndex.self, from: try Data(contentsOf: url))
        } catch {
            throw storeError(141, "标注文件（\(annotationsFileName)）读不出来，可能已损坏：\(error.localizedDescription)", underlying: error)
        }
        guard index.version == annotationsVersion else {
            throw storeError(142, "标注文件版本是 \(index.version)，这个 App 只认 \(annotationsVersion)")
        }
        try validateAnnotations(index.annotations)
        return index.annotations
    }

    private static func readAnnotations(in directory: URL) throws -> [ScanAnnotation] {
        try readAnnotationsFile(at: directory.appendingPathComponent(annotationsFileName))
    }

    /// load 用的降级层：没文件 = 标注功能之前的旧档，空标注、无警告；
    /// 文件在但任何一处坏（坏 JSON/版本不对/超限/坏坐标/重复 id/空或
    /// 超长文字）整份标注降级为空 + 中文警告，不抛错、不挑着读一半。
    private static func loadAnnotations(in directory: URL) -> (annotations: [ScanAnnotation], warning: String?) {
        let url = directory.appendingPathComponent(annotationsFileName)
        guard FileManager.default.fileExists(atPath: url.path) else { return ([], nil) }
        do {
            return (try readAnnotationsFile(at: url), nil)
        } catch {
            return ([], "标注数据已损坏，已忽略标注：\(error.localizedDescription)。原始点云仍可使用")
        }
    }

    // MARK: RGB-D 融合关键帧（格式见文件头存档说明）

    private struct PreparedFusion {
        let frames: [FusionKeyframe]
        let indexData: Data
    }

    private static func fusionTransformArray(_ m: simd_float4x4) -> [Float] {
        [m.columns.0, m.columns.1, m.columns.2, m.columns.3].flatMap { [$0.x, $0.y, $0.z, $0.w] }
    }

    private static func fusionTransform(_ a: [Float]) -> simd_float4x4 {
        simd_float4x4(columns: (SIMD4<Float>(a[0], a[1], a[2], a[3]),
                                SIMD4<Float>(a[4], a[5], a[6], a[7]),
                                SIMD4<Float>(a[8], a[9], a[10], a[11]),
                                SIMD4<Float>(a[12], a[13], a[14], a[15])))
    }

    /// 一帧元数据的共同校验（保存与读取同一口径），返回深度像素数。
    private static func validateFusionRecord(_ r: FusionRecord, frameNumber: Int) throws -> Int {
        func bad(_ what: String) -> NSError {
            storeError(131, "融合第 \(frameNumber) 帧\(what)")
        }
        guard r.timestamp.isFinite, r.timestamp >= 0 else { throw bad("的时间戳不合理") }
        // 采集侧长边 <=1280，两边自然都 <=1280；更大的只可能是坏档/解压炸弹
        guard (1...1280).contains(r.imageWidth), (1...1280).contains(r.imageHeight) else {
            throw bad("的照片尺寸（\(r.imageWidth)×\(r.imageHeight)）不合理")
        }
        guard (1...4096).contains(r.depthWidth), (1...4096).contains(r.depthHeight) else {
            throw bad("的深度尺寸（\(r.depthWidth)×\(r.depthHeight)）不合理")
        }
        guard r.imageByteCount > 0, Int64(r.imageByteCount) <= fusionMaxBytes else {
            throw bad("的照片字节数（\(r.imageByteCount)）不合理")
        }
        let pixels = r.depthWidth * r.depthHeight
        guard Int64(pixels) * 5 <= fusionMaxBytes else { throw bad("的深度数据超过融合上限") }
        guard r.fx.isFinite, r.fy.isFinite, r.cx.isFinite, r.cy.isFinite,
              r.fx > 0, r.fy > 0, r.fx <= 100_000, r.fy <= 100_000,
              r.cx >= 0, r.cx <= Float(r.depthWidth),
              r.cy >= 0, r.cy <= Float(r.depthHeight) else {
            throw bad("的深度内参不合理")
        }
        let a = r.transform
        guard a.count == 16, a.allSatisfy({ $0.isFinite }) else { throw bad("的相机位姿不是 16 个有限数") }
        // 仿射底行 (0,0,0,1) + 旋转三列近似单位长，挡住写坏/串位的矩阵
        guard abs(a[3]) < 0.001, abs(a[7]) < 0.001, abs(a[11]) < 0.001, abs(a[15] - 1) < 0.001,
              (0..<3).allSatisfy({ c in
                  let length = (a[c * 4] * a[c * 4] + a[c * 4 + 1] * a[c * 4 + 1]
                                + a[c * 4 + 2] * a[c * 4 + 2]).squareRoot()
                  return length > 0.9 && length < 1.1
              }) else {
            throw bad("的相机位姿不是合理的刚体变换")
        }
        guard r.mode == "room" || r.mode == "object" else { throw bad("的扫描模式（\(r.mode)）不认识") }
        return pixels
    }

    /// JPEG 必须非空、真的是 JPEG、能完整解码且像素尺寸与元数据一致。
    private static func validateFusionJPEG(_ data: Data, width: Int, height: Int, frameNumber: Int) throws {
        // ImageIO 对截断 JPEG 常能解出半张图，先认 SOI/EOI 标记挡住截断
        guard data.count >= 4, data.prefix(2) == Data([0xFF, 0xD8]),
              data.suffix(2) == Data([0xFF, 0xD9]),
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              CGImageSourceGetCount(source) == 1,
              let type = CGImageSourceGetType(source), type as String == "public.jpeg",
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw storeError(132, "融合第 \(frameNumber) 帧的照片不是可解码的 JPEG")
        }
        guard image.width == width, image.height == height else {
            throw storeError(132, "融合第 \(frameNumber) 帧照片实际 \(image.width)×\(image.height)，和记录的 \(width)×\(height) 对不上")
        }
    }

    /// 保存前全量校验 + 深度无效像素规范化为 0。异常整份拒绝、不丢帧。
    private static func prepareFusionForSave(_ frames: [FusionKeyframe]) throws -> PreparedFusion {
        guard frames.count <= fusionMaxFrames else {
            throw storeError(130, "融合关键帧有 \(frames.count) 帧，超过最多 \(fusionMaxFrames) 帧的上限，已拒绝保存")
        }
        guard !frames.isEmpty else { return PreparedFusion(frames: [], indexData: Data()) }
        var normalized: [FusionKeyframe] = []
        var records: [FusionRecord] = []
        var payloadBytes: Int64 = 0
        for (index, f) in frames.enumerated() {
            let number = index + 1
            let record = FusionRecord(
                timestamp: f.timestamp, imageWidth: f.imageWidth, imageHeight: f.imageHeight,
                imageByteCount: f.imageJPEG.count, depthWidth: f.depthWidth, depthHeight: f.depthHeight,
                fx: f.fx, fy: f.fy, cx: f.cx, cy: f.cy,
                transform: fusionTransformArray(f.transform),
                mode: f.mode == .room ? "room" : "object")
            let pixels = try validateFusionRecord(record, frameNumber: number)
            guard f.depths.count == pixels, f.confidences.count == pixels else {
                throw storeError(131, "融合第 \(number) 帧深度/置信度长度（\(f.depths.count)/\(f.confidences.count)）和深度尺寸的 \(pixels) 个像素对不上，已拒绝保存")
            }
            guard f.confidences.allSatisfy({ $0 <= 2 }) else {
                throw storeError(131, "融合第 \(number) 帧置信度有 0/1/2 以外的值，已拒绝保存")
            }
            try validateFusionJPEG(f.imageJPEG, width: f.imageWidth, height: f.imageHeight, frameNumber: number)
            // sceneDepth 正常就有无效像素：0/NaN/非有限/<=0/>100 米统一存 0
            let depths = f.depths.map { d -> Float in
                (d.isFinite && d > 0 && d <= fusionMaxDepth) ? d : 0
            }
            normalized.append(FusionKeyframe(
                timestamp: f.timestamp, imageJPEG: f.imageJPEG,
                imageWidth: f.imageWidth, imageHeight: f.imageHeight,
                depthWidth: f.depthWidth, depthHeight: f.depthHeight,
                depths: depths, confidences: f.confidences,
                fx: f.fx, fy: f.fy, cx: f.cx, cy: f.cy,
                transform: f.transform, mode: f.mode))
            records.append(record)
            payloadBytes += Int64(f.imageJPEG.count) + Int64(pixels) * 5
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let indexData = try encoder.encode(FusionIndex(version: fusionVersion, frames: records))
        guard payloadBytes + Int64(indexData.count) <= fusionMaxBytes else {
            throw storeError(130, "融合数据共 \(payloadBytes + Int64(indexData.count)) 字节，超过 64 MB 上限，已拒绝保存（不静默丢帧）")
        }
        // 不赌 JSON 里 Float/Double 的十进制往返逐位相等：把刚编码的索引
        // 解回来，规范化帧的元数据一律换成解码后的值。保存回读读的是同一份
        // 字节、走同一个解码器，严格比对就不会被浮点文本表示误杀；载荷
        // （JPEG/深度/置信度）仍是二进制逐字节比对。
        let decoded: FusionIndex
        do {
            decoded = try JSONDecoder().decode(FusionIndex.self, from: indexData)
        } catch {
            throw storeError(130, "融合索引编码后解不回来，已拒绝保存：\(error.localizedDescription)", underlying: error)
        }
        guard decoded.version == fusionVersion, decoded.frames.count == normalized.count else {
            throw storeError(130, "融合索引编码后帧数对不上，已拒绝保存")
        }
        let roundTripped = zip(normalized, decoded.frames).map { f, r in
            FusionKeyframe(
                timestamp: r.timestamp, imageJPEG: f.imageJPEG,
                imageWidth: r.imageWidth, imageHeight: r.imageHeight,
                depthWidth: r.depthWidth, depthHeight: r.depthHeight,
                depths: f.depths, confidences: f.confidences,
                fx: r.fx, fy: r.fy, cx: r.cx, cy: r.cy,
                transform: fusionTransform(r.transform),
                mode: r.mode == "room" ? .room : .object)
        }
        return PreparedFusion(frames: roundTripped, indexData: indexData)
    }

    private static func fusionFileNames(_ index: Int) -> (image: String, depth: String, confidence: String) {
        let stem = String(format: "frame-%02d", index)
        return ("\(stem).jpg", "\(stem).depth.f32", "\(stem).confidence.u8")
    }

    private static func writeFusion(_ prepared: PreparedFusion, in directory: URL) throws {
        let fusion = directory.appendingPathComponent(fusionDirectoryName, isDirectory: true)
        try FileManager.default.createDirectory(at: fusion, withIntermediateDirectories: false)
        for (index, f) in prepared.frames.enumerated() {
            let names = fusionFileNames(index)
            try f.imageJPEG.write(to: fusion.appendingPathComponent(names.image))
            var depthData = Data(count: f.depths.count * 4)
            depthData.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
                guard let base = raw.baseAddress else { return }
                for (i, d) in f.depths.enumerated() {
                    base.storeBytes(of: d.bitPattern.littleEndian, toByteOffset: i * 4, as: UInt32.self)
                }
            }
            try depthData.write(to: fusion.appendingPathComponent(names.depth))
            try Data(f.confidences).write(to: fusion.appendingPathComponent(names.confidence))
        }
        try prepared.indexData.write(to: fusion.appendingPathComponent(fusionIndexFileName))
    }

    /// 路径安全：只认确定性拼出的名字，且目录/文件本身不能是符号链接。
    private static func requireFusionItem(_ url: URL, directory: Bool, what: String) throws {
        guard let values = try? url.resourceValues(
                forKeys: [.isDirectoryKey, .isRegularFileKey, .isSymbolicLinkKey]),
              values.isSymbolicLink != true,
              directory ? values.isDirectory == true : values.isRegularFile == true else {
            throw storeError(133, "缺\(what)或它不是普通\(directory ? "目录" : "文件")")
        }
    }

    /// 轻量层：读 fusion.json、验元数据与每个文件的存在/精确大小/总上限，
    /// 不读深度与照片内容。list 与严格读取共用。
    private static func validatedFusionIndex(in directory: URL, expectedCount: Int) throws -> (fusion: URL, records: [FusionRecord]) {
        let fusion = directory.appendingPathComponent(fusionDirectoryName, isDirectory: true)
        try requireFusionItem(fusion, directory: true, what: "融合目录（\(fusionDirectoryName)/）")
        guard directorySize(fusion) <= fusionMaxBytes else {
            throw storeError(133, "融合数据超过 64 MB 上限")
        }
        let indexURL = fusion.appendingPathComponent(fusionIndexFileName)
        try requireFusionItem(indexURL, directory: false, what: "融合索引（\(fusionIndexFileName)）")
        guard let indexSize = fileSize(indexURL), indexSize > 0, indexSize <= 1024 * 1024 else {
            throw storeError(133, "融合索引大小不合理")
        }
        let index: FusionIndex
        do {
            index = try JSONDecoder().decode(FusionIndex.self, from: try Data(contentsOf: indexURL))
        } catch {
            throw storeError(133, "融合索引读不出来：\(error.localizedDescription)", underlying: error)
        }
        guard index.version == fusionVersion else {
            throw storeError(133, "融合数据版本是 \(index.version)，这个 App 只认 \(fusionVersion)")
        }
        guard index.frames.count == expectedCount else {
            throw storeError(133, "融合帧数对不上：存档信息里 \(expectedCount) 帧，融合索引里 \(index.frames.count) 帧")
        }
        var total = indexSize
        for (i, r) in index.frames.enumerated() {
            let pixels = try validateFusionRecord(r, frameNumber: i + 1)
            let names = fusionFileNames(i)
            for (name, expected) in [(names.image, Int64(r.imageByteCount)),
                                     (names.depth, Int64(pixels) * 4),
                                     (names.confidence, Int64(pixels))] {
                let url = fusion.appendingPathComponent(name)
                try requireFusionItem(url, directory: false, what: "融合文件（\(name)）")
                guard fileSize(url) == expected else {
                    throw storeError(133, "融合文件 \(name) 长度不对：应该是 \(expected) 字节，实际 \(fileSize(url) ?? -1) 字节")
                }
                total += expected
            }
        }
        guard total <= fusionMaxBytes else { throw storeError(133, "融合数据超过 64 MB 上限") }
        return (fusion, index.frames)
    }

    /// 严格全量读取（load 的降级在 loadFusion 包一层；保存回读直接用它）。
    private static func readFusion(in directory: URL, expectedCount: Int) throws -> [FusionKeyframe] {
        let (fusion, records) = try validatedFusionIndex(in: directory, expectedCount: expectedCount)
        var frames: [FusionKeyframe] = []
        for (i, r) in records.enumerated() {
            let number = i + 1
            let pixels = r.depthWidth * r.depthHeight
            let names = fusionFileNames(i)
            let jpeg = try Data(contentsOf: fusion.appendingPathComponent(names.image))
            let depthData = try Data(contentsOf: fusion.appendingPathComponent(names.depth))
            let confidenceData = try Data(contentsOf: fusion.appendingPathComponent(names.confidence))
            guard jpeg.count == r.imageByteCount, depthData.count == pixels * 4,
                  confidenceData.count == pixels else {
                throw storeError(133, "融合第 \(number) 帧文件长度在读取时变了")
            }
            try validateFusionJPEG(jpeg, width: r.imageWidth, height: r.imageHeight, frameNumber: number)
            var depths: [Float] = []
            depths.reserveCapacity(pixels)
            try depthData.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                guard let base = raw.baseAddress else {
                    throw storeError(133, "融合第 \(number) 帧深度文件是空的")
                }
                for p in 0..<pixels {
                    let d = Float(bitPattern: UInt32(littleEndian:
                        base.loadUnaligned(fromByteOffset: p * 4, as: UInt32.self)))
                    // 磁盘口径：0 = 无效像素，其余必须是 (0, 100] 有限数
                    guard d.isFinite, d >= 0, d <= fusionMaxDepth else {
                        throw storeError(133, "融合第 \(number) 帧深度里有未规范化的无效值")
                    }
                    depths.append(d)
                }
            }
            let confidences = [UInt8](confidenceData)
            guard confidences.allSatisfy({ $0 <= 2 }) else {
                throw storeError(133, "融合第 \(number) 帧置信度有 0/1/2 以外的值")
            }
            frames.append(FusionKeyframe(
                timestamp: r.timestamp, imageJPEG: jpeg,
                imageWidth: r.imageWidth, imageHeight: r.imageHeight,
                depthWidth: r.depthWidth, depthHeight: r.depthHeight,
                depths: depths, confidences: confidences,
                fx: r.fx, fy: r.fy, cx: r.cx, cy: r.cy,
                transform: fusionTransform(r.transform),
                mode: r.mode == "room" ? .room : .object))
        }
        return frames
    }

    private static func fusionFramesEqual(_ a: [FusionKeyframe], _ b: [FusionKeyframe]) -> Bool {
        guard a.count == b.count else { return false }
        return zip(a, b).allSatisfy { x, y in
            x.timestamp == y.timestamp && x.imageJPEG == y.imageJPEG
                && x.imageWidth == y.imageWidth && x.imageHeight == y.imageHeight
                && x.depthWidth == y.depthWidth && x.depthHeight == y.depthHeight
                && x.depths == y.depths && x.confidences == y.confidences
                && x.fx == y.fx && x.fy == y.fy && x.cx == y.cx && x.cy == y.cy
                && fusionTransformArray(x.transform) == fusionTransformArray(y.transform)
                && x.mode == y.mode
        }
    }

    /// load 用的降级层：融合任何问题都只给空帧 + 中文警告，不抛错。
    /// 注意 readManifest 故意不验 fusionFrameCount 范围，帧数异常也走这里，
    /// 免得融合一处坏就把完好的点云/世界地图一起判成坏档。
    private static func loadFusion(in directory: URL, manifest: SavedScanManifest) -> (frames: [FusionKeyframe], warning: String?) {
        switch manifest.fusionFrameCount {
        case nil:
            return ([], "这是旧存档，没有融合数据；原始点云仍可使用")
        case .some(0):
            return ([], "这份存档没有采到融合关键帧；原始点云仍可使用")
        case .some(let count) where count > 0 && count <= fusionMaxFrames:
            do {
                return (try readFusion(in: directory, expectedCount: count), nil)
            } catch {
                return ([], "融合数据已损坏：\(error.localizedDescription)。原始点云仍可使用")
            }
        case .some(let count):
            return ([], "存档信息里的融合帧数（\(count)）不合理，融合模型打不开；原始点云仍可使用")
        }
    }
}

// MARK: - 自动保存 / 崩溃恢复（2026-12-14）
//
// 2026-12-14 用户扫 6 层（稠密 257,859 点）后 App 在后台被系统杀掉，
// 没点过「保存扫描」就什么都没留下。这里的口径：扫描中有数据约每
// 20 秒自动落盘一次、切后台/失活尽快再存、停止扫描后再存，进程被杀
// 最多丢约 20 秒；重开发现未完成自动档就提示恢复/丢弃。
//
// 存什么：稠密点云全量（体素键 + 坐标 + 真实颜色 + 样本/支持/矛盾
// 计数）、轨迹、标注、模式/体素/焦点/时间。不存粗网格、融合关键帧、
// ARWorldMap（理由见 MeshStore 自动保存一节：体积、内存压力、取世界
// 地图会关采集闸门）。所以恢复是只读的：3D 稠密查看、点云各格式
// 导出、轨迹回放/导出能用；接着同坐标扫、AR 原位、照片比对、
// OBJ/USDZ、融合、转「我的扫描」手动存档都不能，界面如实说明。
//
// 磁盘布局 Documents/AutoSave/{slot-a,slot-b}/，双槽轮换：
//   points.bin       见下二进制布局
//   trajectory.bin   轨迹采样（紧凑二进制；「每帧」采样长扫描有几万条，
//                    JSON 每 20 秒全量重写太重）
//   manifest.json    元数据 + 两个文件的字节数与 FNV-1a 64 校验和，
//                    最后写（manifest 在且校验过 = 这一槽写完了）
// 写新档先在同目录隐藏临时目录 .tmp-<UUID> 全部写完并 synchronize，
// 再换到「不是最新」的那一槽（旧槽先改名 .old-<UUID>、临时目录改名
// 就位、再删旧的；同卷改名是原子的）。任何时刻被杀：最新那一槽
// 原样还在，半写的只会是临时目录或已被换下的旧槽。选槽看 manifest
// 的 sequence（单调递增，不靠时钟）；读时两槽都验长度+校验和+文件头，
// 新槽坏了自动退到旧槽，绝不把半写档当好档。
//
// points.bin 字节布局（全部小端；改布局必须升 version）：
//   0..<8    magic，ASCII "LSAUTO01"
//   8..<12   版本 UInt32（当前 1）
//   12..<16  每点字节数 UInt32（当前 32）
//   16..<24  点数 UInt64
//   24 起    每点 32 字节：Int32 键x/y/z、Float32 x/y/z、
//            UInt8 r/g/b、UInt8 samples、UInt16 support、UInt16 contradiction
// 存体素键而不靠坐标重算：平均过的坐标可能压在格子边上，重算键有
// 撞键丢点的风险；32 字节/点，257,859 点约 7.9 MiB、90 万点上限
// 约 27.5 MiB 一槽。出生时间不存（systemUptime 域，重启后无意义），
// 恢复时统一记成「10 秒前」，飞点清理的 2 秒宽限不误伤、也不闪新点高亮。
// trajectory.bin 同为 24 字节头（magic "LSTRAJ01"、版本 1、每条 56、
// 条数 UInt64；0 条也写头），每条：Float64 时间戳、Float32 相对位置
// x/y/z、Float32 四元数 x/y/z/w、Float32 世界坐标 x/y/z（没有就全 0）、
// UInt8 标志（1=有世界坐标，2=朝向有效）、7 字节 0 填充。

/// 启动检测到的一份可恢复自动档（已验长度+校验和+文件头，没全量解点）
struct AutoSaveCandidate {
    let slot: String
    let sequence: Int64
    let savedAt: Date
    let pointCount: Int
    let mode: ScanMode
    let trajectorySampleCount: Int
}

struct AutoSaveInspection {
    let candidate: AutoSaveCandidate?
    /// 磁盘上有自动档痕迹但至少一槽验不过（界面在无可恢复档时如实报）
    let hasCorruptData: Bool
}

/// 全量读出并校验过的自动档，可直接注回 MeshStore / TrajectoryStore
struct LoadedAutoSave {
    let candidate: AutoSaveCandidate
    let points: [SIMD3<Int32>: MeshStore.DensePoint]
    let voxel: Float
    let focus: SIMD3<Float>?
    let annotations: [ScanAnnotation]
    let trajectory: [TrajectorySample]
    /// 轨迹坏了只降级为空 + 这句警告，点云照样恢复
    let trajectoryWarning: String?
}

enum AutoSaveStore {
    private static let manifestVersion = 1
    private static let pointsMagic = "LSAUTO01"
    private static let pointsVersion: UInt32 = 1
    private static let pointsHeaderSize = 24
    private static let pointsBytesPerPoint = 32
    private static let trajectoryMagic = "LSTRAJ01"
    private static let trajectoryBytesPerSample = 56
    private static let slotNames = ["slot-a", "slot-b"]
    /// 坏档防御：正常稠密上限 90 万，manifest 写几千万只可能是坏数据
    private static let maxPointCount = 5_000_000
    private static let maxTrajectoryCount = 5_000_000

    private struct Manifest: Codable {
        let version: Int
        let sequence: Int64
        let savedAtEpoch: Double
        let mode: String            // "room" / "object"
        let pointCount: Int
        let voxel: Float
        let focus: [Float]?
        let trajectorySampleCount: Int
        let pointsByteCount: Int
        let pointsChecksum: String
        let trajectoryByteCount: Int
        let trajectoryChecksum: String
        let annotations: [ScanAnnotation]
    }

    private static func storeError(_ code: Int, _ message: String) -> NSError {
        NSError(domain: "LiDARScan", code: code,
                userInfo: [NSLocalizedDescriptionKey: message])
    }

    private static func rootDirectory() -> URL? {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first?
            .appendingPathComponent("AutoSave", isDirectory: true)
    }

    /// FNV-1a 64（查半写/截断/翻位够用，不是加密校验），16 位小写十六进制
    private static func checksum(_ data: Data) -> String {
        var hash: UInt64 = 14695981039346656037
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            for byte in raw.bindMemory(to: UInt8.self) {
                hash ^= UInt64(byte)
                hash &*= 1099511628211
            }
        }
        return String(format: "%016llx", hash)
    }

    // MARK: 写

    struct WriteResult {
        let savedAt: Date
        let pointCount: Int
        let slot: String
        let sequence: Int64
    }

    /// 写一轮自动档到非最新槽。调用方保证在后台串行队列（编码几十万点
    /// + 写盘，绝不能在主线程）。非有限坐标的点/轨迹采样逐条丢掉而不是
    /// 整档拒绝：自动档的任务是保住绝大部分，手动存档的严格口径不变。
    static func write(snapshot: MeshStore.DenseAutosaveSnapshot,
                      trajectory: [TrajectorySample],
                      savedAt: Date = Date()) throws -> WriteResult {
        guard let root = rootDirectory() else {
            throw storeError(200, "找不到 App 的文稿目录，没法自动保存")
        }
        let (pointsData, pointCount) = encodePoints(snapshot.points)
        guard pointCount > 0 else {
            throw storeError(201, "稠密点云没有可自动保存的点")
        }
        let (trajectoryData, trajectoryCount) = encodeTrajectory(trajectory)
        let fm = FileManager.default
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        // 上次被杀留下的半成品临时/换下目录先清（只认自己的前缀）
        for name in (try? fm.contentsOfDirectory(atPath: root.path)) ?? []
        where name.hasPrefix(".tmp-") || name.hasPrefix(".old-") {
            try? fm.removeItem(at: root.appendingPathComponent(name))
        }
        // 选槽：缺/坏 manifest 的槽优先用；都好就用 sequence 小的，
        // 最新那一槽全程不动。只读 manifest 不读点文件，每 20 秒不白读十几 MB。
        let manifests = slotNames.map {
            readManifest(in: root.appendingPathComponent($0, isDirectory: true))
        }
        let targetIndex: Int
        if manifests[0] == nil {
            targetIndex = 0
        } else if manifests[1] == nil {
            targetIndex = 1
        } else {
            targetIndex = manifests[0]!.sequence <= manifests[1]!.sequence ? 0 : 1
        }
        let sequence = (manifests.compactMap { $0?.sequence }.max() ?? 0) + 1
        let manifest = Manifest(
            version: manifestVersion,
            sequence: sequence,
            savedAtEpoch: savedAt.timeIntervalSince1970,
            mode: snapshot.mode == .room ? "room" : "object",
            pointCount: pointCount,
            voxel: snapshot.voxel,
            focus: snapshot.focus.flatMap {
                $0.x.isFinite && $0.y.isFinite && $0.z.isFinite
                    ? [$0.x, $0.y, $0.z] : nil
            },
            trajectorySampleCount: trajectoryCount,
            pointsByteCount: pointsData.count,
            pointsChecksum: checksum(pointsData),
            trajectoryByteCount: trajectoryData.count,
            trajectoryChecksum: checksum(trajectoryData),
            annotations: snapshot.annotations)
        let manifestEncoder = JSONEncoder()
        manifestEncoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let manifestData = try manifestEncoder.encode(manifest)

        let temporary = root.appendingPathComponent(".tmp-\(UUID().uuidString)",
                                                    isDirectory: true)
        let target = root.appendingPathComponent(slotNames[targetIndex], isDirectory: true)
        do {
            try fm.createDirectory(at: temporary, withIntermediateDirectories: false)
            try writeAndSync(pointsData, to: temporary.appendingPathComponent("points.bin"))
            try writeAndSync(trajectoryData,
                             to: temporary.appendingPathComponent("trajectory.bin"))
            // manifest 最后写：它在且校验和对得上，才算这一槽写完整
            try writeAndSync(manifestData,
                             to: temporary.appendingPathComponent("manifest.json"))
            var replaced: URL?
            if fm.fileExists(atPath: target.path) {
                let old = root.appendingPathComponent(".old-\(UUID().uuidString)",
                                                      isDirectory: true)
                try fm.moveItem(at: target, to: old)
                replaced = old
            }
            do {
                try fm.moveItem(at: temporary, to: target)
            } catch {
                // 新档没就位就把旧槽放回去，不留一个空槽
                if let replaced { try? fm.moveItem(at: replaced, to: target) }
                throw error
            }
            if let replaced { try? fm.removeItem(at: replaced) }
        } catch {
            try? fm.removeItem(at: temporary)
            throw error
        }
        return WriteResult(savedAt: savedAt, pointCount: pointCount,
                           slot: slotNames[targetIndex], sequence: sequence)
    }

    /// 只写不 fsync（2026-12-21）：进程被杀时系统页缓存本来就在，自动档
    /// 照样可恢复；fsync 每轮强制落盘是扫描卡顿来源之一，整机断电丢
    /// 最后一轮自动档的代价可接受（双槽还有上一轮）。
    private static func writeAndSync(_ data: Data, to url: URL) throws {
        try data.write(to: url)
    }

    private static func encodePoints(
        _ points: [SIMD3<Int32>: MeshStore.DensePoint]) -> (data: Data, count: Int) {
        // 先数再写、两遍遍历：filter 会再复制一份几十万点的字典，
        // 内存压力下自动保存不该这么花
        func isValid(_ point: MeshStore.DensePoint) -> Bool {
            point.position.x.isFinite && point.position.y.isFinite
                && point.position.z.isFinite
        }
        let validCount = points.values.reduce(0) { $0 + (isValid($1) ? 1 : 0) }
        var data = Data(count: pointsHeaderSize + validCount * pointsBytesPerPoint)
        data.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            guard let base = raw.baseAddress else { return }
            for (offset, byte) in pointsMagic.utf8.enumerated() {
                base.storeBytes(of: byte, toByteOffset: offset, as: UInt8.self)
            }
            base.storeBytes(of: pointsVersion.littleEndian, toByteOffset: 8, as: UInt32.self)
            base.storeBytes(of: UInt32(pointsBytesPerPoint).littleEndian,
                            toByteOffset: 12, as: UInt32.self)
            base.storeBytes(of: UInt64(validCount).littleEndian,
                            toByteOffset: 16, as: UInt64.self)
            var index = 0
            for (key, point) in points where isValid(point) {
                let offset = pointsHeaderSize + index * pointsBytesPerPoint
                base.storeBytes(of: key.x.littleEndian, toByteOffset: offset, as: Int32.self)
                base.storeBytes(of: key.y.littleEndian, toByteOffset: offset + 4, as: Int32.self)
                base.storeBytes(of: key.z.littleEndian, toByteOffset: offset + 8, as: Int32.self)
                base.storeBytes(of: point.position.x.bitPattern.littleEndian,
                                toByteOffset: offset + 12, as: UInt32.self)
                base.storeBytes(of: point.position.y.bitPattern.littleEndian,
                                toByteOffset: offset + 16, as: UInt32.self)
                base.storeBytes(of: point.position.z.bitPattern.littleEndian,
                                toByteOffset: offset + 20, as: UInt32.self)
                base.storeBytes(of: point.color.x, toByteOffset: offset + 24, as: UInt8.self)
                base.storeBytes(of: point.color.y, toByteOffset: offset + 25, as: UInt8.self)
                base.storeBytes(of: point.color.z, toByteOffset: offset + 26, as: UInt8.self)
                base.storeBytes(of: point.samples, toByteOffset: offset + 27, as: UInt8.self)
                base.storeBytes(of: point.supportCount.littleEndian,
                                toByteOffset: offset + 28, as: UInt16.self)
                base.storeBytes(of: point.contradictionCount.littleEndian,
                                toByteOffset: offset + 30, as: UInt16.self)
                index += 1
            }
        }
        return (data, validCount)
    }

    /// 轨迹紧凑二进制（布局见本节头）。坏采样逐条丢，0 条也写文件头，
    /// 口径统一：缺文件 = 损坏，不和「没记轨迹」混。
    private static func encodeTrajectory(
        _ samples: [TrajectorySample]) -> (data: Data, count: Int) {
        func isValid(_ sample: TrajectorySample) -> Bool {
            let q = sample.quaternion.vector
            return sample.timestamp.isFinite
                && sample.position.x.isFinite && sample.position.y.isFinite
                && sample.position.z.isFinite
                && q.x.isFinite && q.y.isFinite && q.z.isFinite && q.w.isFinite
                && (sample.worldPosition.map {
                    $0.x.isFinite && $0.y.isFinite && $0.z.isFinite
                } ?? true)
        }
        let validCount = samples.reduce(0) { $0 + (isValid($1) ? 1 : 0) }
        var data = Data(count: pointsHeaderSize + validCount * trajectoryBytesPerSample)
        data.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            guard let base = raw.baseAddress else { return }
            for (offset, byte) in trajectoryMagic.utf8.enumerated() {
                base.storeBytes(of: byte, toByteOffset: offset, as: UInt8.self)
            }
            base.storeBytes(of: pointsVersion.littleEndian, toByteOffset: 8, as: UInt32.self)
            base.storeBytes(of: UInt32(trajectoryBytesPerSample).littleEndian,
                            toByteOffset: 12, as: UInt32.self)
            base.storeBytes(of: UInt64(validCount).littleEndian,
                            toByteOffset: 16, as: UInt64.self)
            var index = 0
            for sample in samples where isValid(sample) {
                let offset = pointsHeaderSize + index * trajectoryBytesPerSample
                let q = sample.quaternion.vector
                let world = sample.worldPosition ?? SIMD3<Float>(0, 0, 0)
                base.storeBytes(of: sample.timestamp.bitPattern.littleEndian,
                                toByteOffset: offset, as: UInt64.self)
                let floats: [Float] = [sample.position.x, sample.position.y, sample.position.z,
                                       q.x, q.y, q.z, q.w, world.x, world.y, world.z]
                for (i, value) in floats.enumerated() {
                    base.storeBytes(of: value.bitPattern.littleEndian,
                                    toByteOffset: offset + 8 + i * 4, as: UInt32.self)
                }
                let flags: UInt8 = (sample.worldPosition == nil ? 0 : 1)
                    | (sample.orientationValid ? 2 : 0)
                base.storeBytes(of: flags, toByteOffset: offset + 48, as: UInt8.self)
                index += 1
            }
        }
        return (data, validCount)
    }

    // MARK: 读 / 检测 / 清理

    /// manifest 解得出且字段合理才算有；任何问题一律 nil（坏槽不抛错，
    /// 选槽/回退都靠它）。标注条数不在这里卡：注入时走 MeshStore 的
    /// 防御性过滤，标注多几条不该拖垮整份点云。
    private static func readManifest(in directory: URL) -> Manifest? {
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("manifest.json")),
              let manifest = try? JSONDecoder().decode(Manifest.self, from: data),
              manifest.version == manifestVersion,
              manifest.sequence > 0,
              manifest.savedAtEpoch.isFinite, manifest.savedAtEpoch > 0,
              manifest.mode == "room" || manifest.mode == "object",
              manifest.pointCount > 0, manifest.pointCount <= maxPointCount,
              manifest.voxel.isFinite, manifest.voxel >= 0.001, manifest.voxel <= 1.0,
              manifest.trajectorySampleCount >= 0,
              manifest.trajectorySampleCount <= maxTrajectoryCount,
              manifest.focus.map({ $0.count == 3 && $0.allSatisfy({ $0.isFinite }) }) ?? true
        else { return nil }
        return manifest
    }

    /// 文件头校验（magic/版本/每点字节数），返回头里的点数；不对 nil
    private static func headerPointCount(_ data: Data) -> Int? {
        guard data.count >= pointsHeaderSize,
              data.prefix(pointsMagic.utf8.count) == Data(pointsMagic.utf8) else { return nil }
        let fields = data.withUnsafeBytes {
            (raw: UnsafeRawBufferPointer) -> (version: UInt32, bytes: UInt32, count: UInt64) in
            guard let base = raw.baseAddress else { return (0, 0, 0) }
            return (UInt32(littleEndian: base.loadUnaligned(fromByteOffset: 8, as: UInt32.self)),
                    UInt32(littleEndian: base.loadUnaligned(fromByteOffset: 12, as: UInt32.self)),
                    UInt64(littleEndian: base.loadUnaligned(fromByteOffset: 16, as: UInt64.self)))
        }
        guard fields.version == pointsVersion,
              fields.bytes == UInt32(pointsBytesPerPoint),
              fields.count > 0, fields.count <= UInt64(maxPointCount) else { return nil }
        return Int(fields.count)
    }

    /// 一槽算不算可恢复：manifest 合理 + points.bin 长度/校验和/文件头
    /// 全部对得上。轨迹不在这里卡（坏了降级，点云照样救）。
    private static func verifiedSlot(root: URL, slot: String)
        -> (manifest: Manifest, pointsData: Data)? {
        let directory = root.appendingPathComponent(slot, isDirectory: true)
        guard let manifest = readManifest(in: directory),
              let data = try? Data(contentsOf: directory.appendingPathComponent("points.bin")),
              data.count == manifest.pointsByteCount,
              data.count == pointsHeaderSize + manifest.pointCount * pointsBytesPerPoint,
              checksum(data) == manifest.pointsChecksum,
              headerPointCount(data) == manifest.pointCount else { return nil }
        return (manifest, data)
    }

    private static func candidate(slot: String, manifest: Manifest) -> AutoSaveCandidate {
        AutoSaveCandidate(slot: slot, sequence: manifest.sequence,
                          savedAt: Date(timeIntervalSince1970: manifest.savedAtEpoch),
                          pointCount: manifest.pointCount,
                          mode: manifest.mode == "room" ? .room : .object,
                          trajectorySampleCount: manifest.trajectorySampleCount)
    }

    /// 启动检测：两槽都全量验校验和（各几 MB，后台跑），取 sequence
    /// 最大的好槽；点不解码、不留在内存，用户点恢复才 loadBest。
    static func inspect() -> AutoSaveInspection {
        guard let root = rootDirectory() else {
            return AutoSaveInspection(candidate: nil, hasCorruptData: false)
        }
        var existing = 0
        var verified: [(slot: String, manifest: Manifest)] = []
        for slot in slotNames {
            let directory = root.appendingPathComponent(slot, isDirectory: true)
            guard FileManager.default.fileExists(atPath: directory.path) else { continue }
            existing += 1
            if let good = verifiedSlot(root: root, slot: slot) {
                verified.append((slot, good.manifest))
            }
        }
        let best = verified.max { $0.manifest.sequence < $1.manifest.sequence }
        return AutoSaveInspection(
            candidate: best.map { candidate(slot: $0.slot, manifest: $0.manifest) },
            hasCorruptData: existing > verified.count)
    }

    /// 全量读最新好槽；解点时发现坏坐标/撞键（校验和过了也再核一层）
    /// 就退到另一槽，两槽都不行才中文报错。
    static func loadBest() throws -> LoadedAutoSave {
        guard let root = rootDirectory() else {
            throw storeError(200, "找不到 App 的文稿目录，没法读取自动档")
        }
        let verified = slotNames.compactMap { slot in
            verifiedSlot(root: root, slot: slot).map { (slot: slot, manifest: $0.manifest,
                                                         pointsData: $0.pointsData) }
        }.sorted { $0.manifest.sequence > $1.manifest.sequence }
        guard !verified.isEmpty else {
            throw storeError(202, "自动档已损坏（两份都验不过），恢复不了")
        }
        var lastError: Error?
        for entry in verified {
            do {
                let points = try decodePoints(entry.pointsData,
                                              expectedCount: entry.manifest.pointCount)
                let directory = root.appendingPathComponent(entry.slot, isDirectory: true)
                let (trajectory, warning) = loadTrajectory(in: directory,
                                                           manifest: entry.manifest)
                return LoadedAutoSave(
                    candidate: candidate(slot: entry.slot, manifest: entry.manifest),
                    points: points,
                    voxel: entry.manifest.voxel,
                    focus: entry.manifest.focus.map { SIMD3<Float>($0[0], $0[1], $0[2]) },
                    annotations: entry.manifest.annotations,
                    trajectory: trajectory,
                    trajectoryWarning: warning)
            } catch {
                lastError = error
            }
        }
        throw lastError ?? storeError(202, "自动档已损坏，恢复不了")
    }

    private static func decodePoints(_ data: Data, expectedCount: Int) throws
        -> [SIMD3<Int32>: MeshStore.DensePoint] {
        guard headerPointCount(data) == expectedCount,
              data.count == pointsHeaderSize + expectedCount * pointsBytesPerPoint else {
            throw storeError(203, "自动档点云文件头或长度对不上，已损坏")
        }
        // 出生时间没存（重启后 uptime 域无意义）：统一记 10 秒前，
        // 飞点清理的 2 秒宽限已过、新点高亮也不会闪
        let birth = ProcessInfo.processInfo.systemUptime - 10
        var points: [SIMD3<Int32>: MeshStore.DensePoint] = [:]
        points.reserveCapacity(expectedCount)
        try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let base = raw.baseAddress else {
                throw storeError(203, "自动档点云文件是空的，已损坏")
            }
            for index in 0..<expectedCount {
                let offset = pointsHeaderSize + index * pointsBytesPerPoint
                let key = SIMD3<Int32>(
                    Int32(littleEndian: base.loadUnaligned(fromByteOffset: offset, as: Int32.self)),
                    Int32(littleEndian: base.loadUnaligned(fromByteOffset: offset + 4, as: Int32.self)),
                    Int32(littleEndian: base.loadUnaligned(fromByteOffset: offset + 8, as: Int32.self)))
                let position = SIMD3<Float>(
                    Float(bitPattern: UInt32(littleEndian: base.loadUnaligned(fromByteOffset: offset + 12, as: UInt32.self))),
                    Float(bitPattern: UInt32(littleEndian: base.loadUnaligned(fromByteOffset: offset + 16, as: UInt32.self))),
                    Float(bitPattern: UInt32(littleEndian: base.loadUnaligned(fromByteOffset: offset + 20, as: UInt32.self))))
                guard position.x.isFinite, position.y.isFinite, position.z.isFinite else {
                    throw storeError(203, "自动档第 \(index + 1) 个点的坐标不是有限数，已损坏")
                }
                guard points[key] == nil else {
                    throw storeError(203, "自动档里有重复的体素键，已损坏")
                }
                points[key] = MeshStore.DensePoint(
                    position: position,
                    color: SIMD3<UInt8>(
                        base.loadUnaligned(fromByteOffset: offset + 24, as: UInt8.self),
                        base.loadUnaligned(fromByteOffset: offset + 25, as: UInt8.self),
                        base.loadUnaligned(fromByteOffset: offset + 26, as: UInt8.self)),
                    samples: base.loadUnaligned(fromByteOffset: offset + 27, as: UInt8.self),
                    birthTime: birth,
                    supportCount: UInt16(littleEndian: base.loadUnaligned(fromByteOffset: offset + 28, as: UInt16.self)),
                    contradictionCount: UInt16(littleEndian: base.loadUnaligned(fromByteOffset: offset + 30, as: UInt16.self)))
            }
        }
        return points
    }

    /// 轨迹降级层：缺文件/长度或校验和不对/坏文件头/坏采样/条数对不上，
    /// 整条轨迹为空 + 中文警告，点云不受影响（口径同手动存档）
    private static func loadTrajectory(in directory: URL, manifest: Manifest)
        -> (samples: [TrajectorySample], warning: String?) {
        let degraded: (samples: [TrajectorySample], warning: String?) =
            (samples: [], warning: "自动档的轨迹已损坏，已忽略轨迹；点云照常恢复")
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("trajectory.bin")),
              data.count == manifest.trajectoryByteCount,
              data.count == pointsHeaderSize
                  + manifest.trajectorySampleCount * trajectoryBytesPerSample,
              checksum(data) == manifest.trajectoryChecksum,
              data.prefix(trajectoryMagic.utf8.count) == Data(trajectoryMagic.utf8)
        else { return degraded }
        var samples: [TrajectorySample] = []
        samples.reserveCapacity(manifest.trajectorySampleCount)
        let ok = data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Bool in
            guard let base = raw.baseAddress,
                  UInt32(littleEndian: base.loadUnaligned(fromByteOffset: 8, as: UInt32.self))
                      == pointsVersion,
                  UInt32(littleEndian: base.loadUnaligned(fromByteOffset: 12, as: UInt32.self))
                      == UInt32(trajectoryBytesPerSample),
                  UInt64(littleEndian: base.loadUnaligned(fromByteOffset: 16, as: UInt64.self))
                      == UInt64(manifest.trajectorySampleCount) else { return false }
            for index in 0..<manifest.trajectorySampleCount {
                let offset = pointsHeaderSize + index * trajectoryBytesPerSample
                let timestamp = Double(bitPattern: UInt64(littleEndian:
                    base.loadUnaligned(fromByteOffset: offset, as: UInt64.self)))
                var floats: [Float] = []
                for i in 0..<10 {
                    floats.append(Float(bitPattern: UInt32(littleEndian:
                        base.loadUnaligned(fromByteOffset: offset + 8 + i * 4, as: UInt32.self))))
                }
                let flags = base.loadUnaligned(fromByteOffset: offset + 48, as: UInt8.self)
                guard timestamp.isFinite, floats.allSatisfy({ $0.isFinite }),
                      flags & ~UInt8(3) == 0 else { return false }
                let q = [floats[3], floats[4], floats[5], floats[6]]
                let length = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).squareRoot()
                samples.append(TrajectorySample(
                    timestamp: timestamp,
                    position: SIMD3<Float>(floats[0], floats[1], floats[2]),
                    quaternion: simd_quatf(ix: q[0], iy: q[1], iz: q[2], r: q[3]),
                    worldPosition: flags & 1 != 0
                        ? SIMD3<Float>(floats[7], floats[8], floats[9]) : nil,
                    orientationValid: flags & 2 != 0 && length > 0.9 && length < 1.1))
            }
            return true
        }
        return ok ? (samples, nil) : degraded
    }
    /// 清掉整份自动档（两槽 + 半成品）。目录本来就不在也算成功。
    static func clear() throws {
        guard let root = rootDirectory() else { return }
        guard FileManager.default.fileExists(atPath: root.path) else { return }
        try FileManager.default.removeItem(at: root)
    }
}

/// 自动保存调度：后台串行队列一条，同一时刻最多一轮在写；写着又来
/// 请求（比如切后台撞上定时轮）只记「写完再看一眼」，数据真变了才
/// 补一轮，不叠写、不排长队。数据没变（代数/稠密版本/轨迹/标注
/// 指纹对得上）不写。绝不取 ARWorldMap、不关采集闸门；已保存扫描
/// AR 页占用或手动保存取图期间整轮跳过，旧档坐标系进不了自动档。
/// 失败不崩、状态行红字明说，下一轮到点再试。
final class ScanAutoSaver: ObservableObject {
    @Published private(set) var statusText = "自动保存：还没有"
    @Published private(set) var lastSaveFailed = false

    private let queue = DispatchQueue(label: "com.lidarscan.autosave", qos: .utility)
    private let lock = NSLock()
    private weak var meshStore: MeshStore?
    private weak var trajectoryStore: TrajectoryStore?
    private var busy = false
    private var pending = false
    private var pendingCompletions: [() -> Void] = []
    /// 上次成功落盘（或手动保存后确认不用再存）的数据指纹
    private var lastHandled: Fingerprint?
    private var lastAttemptAt: Date?
    private var lastAttemptGeneration: Int?

    private struct Fingerprint: Equatable {
        let generation: Int
        let revision: Int
        let trajectoryCount: Int
        let trajectoryLast: TimeInterval?
        let annotations: [ScanAnnotation]
    }

    /// 18 秒 + 2 秒探针粒度：快照间隔落在约 18-20 秒，被杀最多丢约 20 秒
    static let interval: TimeInterval = 18

    private static let timeFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "HH:mm:ss"
        return formatter
    }()

    static func timeText(_ date: Date) -> String { timeFormatter.string(from: date) }

    func configure(meshStore: MeshStore, trajectoryStore: TrajectoryStore) {
        lock.lock()
        self.meshStore = meshStore
        self.trajectoryStore = trajectoryStore
        lock.unlock()
    }

    func showStatus(_ text: String, failed: Bool = false) {
        DispatchQueue.main.async {
            self.statusText = text
            self.lastSaveFailed = failed
        }
    }

    private func stores() -> (MeshStore, TrajectoryStore)? {
        lock.lock(); defer { lock.unlock() }
        guard let meshStore, let trajectoryStore else { return nil }
        return (meshStore, trajectoryStore)
    }

    /// 界面定时器每 2 秒调一次（主线程，只做便宜探针）：有数据、变了、
    /// 且到点（本轮扫描还没存过就立刻存，之后距上次尝试 18 秒）
    /// 才发起。不限「正在扫描」——照片比对实时扫描、停扫后改标注
    /// 同样覆盖，没变就一分钱不花。
    func tick() {
        guard let (mesh, trajectory) = stores(),
              !SharedARSession.shared.isSavedScanSessionActive,
              !SharedARSession.shared.isWorldMapCaptureInProgress else { return }
        let probe = mesh.autosaveProbe()
        guard probe.pointCount > 0, !probe.recovered else { return }
        let trajectoryProbe = trajectory.autosaveProbe()
        let fingerprint = Fingerprint(generation: probe.generation,
                                      revision: probe.revision,
                                      trajectoryCount: trajectoryProbe.count,
                                      trajectoryLast: trajectoryProbe.lastTimestamp,
                                      annotations: probe.annotations)
        lock.lock()
        let changed = fingerprint != lastHandled
        // 点越多一轮编码/写盘越重（132 万点约 20MB）：80 万点以上降频到
        // 45 秒，减轻扫描卡顿；崩溃最多多丢约 25 秒，保命能力保留。
        let effectiveInterval = probe.pointCount > 800_000 ? 45.0 : Self.interval
        let due = lastAttemptGeneration != probe.generation
            || (lastAttemptAt.map { Date().timeIntervalSince($0) >= effectiveInterval } ?? true)
        lock.unlock()
        if changed && due { requestSave() }
    }

    /// 立刻请求一轮（停止扫描/切后台/失活）。写着就合并成「写完再看
    /// 一眼」；completion 在对应那轮结束（或确认没变化不用写）后回主线程。
    func requestSave(completion: (() -> Void)? = nil) {
        lock.lock()
        if busy {
            pending = true
            if let completion { pendingCompletions.append(completion) }
            lock.unlock()
            return
        }
        busy = true
        lock.unlock()
        queue.async { [weak self] in
            self?.runSaveLoop(completions: completion.map { [$0] } ?? [])
        }
    }

    private func runSaveLoop(completions initial: [() -> Void]) {
        var completions = initial
        while true {
            performSave()
            let done = completions
            DispatchQueue.main.async { done.forEach { $0() } }
            lock.lock()
            if pending {
                pending = false
                completions = pendingCompletions
                pendingCompletions = []
                lock.unlock()
                continue
            }
            busy = false
            lock.unlock()
            return
        }
    }

    /// 一轮真保存（只在自动保存队列跑）：先等在途深度处理合并完
    /// （只堵本队列，扫描照常收帧），再取一致快照；指纹没变不写。
    private func performSave() {
        guard let (mesh, trajectory) = stores(),
              !SharedARSession.shared.isSavedScanSessionActive,
              !SharedARSession.shared.isWorldMapCaptureInProgress else { return }
        mesh.waitForPendingDepthProcessing()
        guard let snapshot = mesh.denseAutosaveSnapshot() else { return }
        let samples = trajectory.snapshot().samples
        let fingerprint = Fingerprint(generation: snapshot.generation,
                                      revision: snapshot.revision,
                                      trajectoryCount: samples.count,
                                      trajectoryLast: samples.last?.timestamp,
                                      annotations: snapshot.annotations)
        lock.lock()
        if fingerprint == lastHandled { lock.unlock(); return }
        lastAttemptAt = Date()
        lastAttemptGeneration = snapshot.generation
        lock.unlock()
        do {
            let result = try AutoSaveStore.write(snapshot: snapshot, trajectory: samples)
            // 写盘期间数据被清空/换了一轮：清空那条清理已排在本队列
            // 后面会把这份删掉，这里不报成功、不记指纹
            guard mesh.currentGeneration == snapshot.generation else { return }
            lock.lock()
            lastHandled = fingerprint
            lock.unlock()
            showStatus("已自动保存 \(Self.timeText(result.savedAt)) · \(result.pointCount) 点（进程被杀最多丢约 20 秒）")
        } catch {
            showStatus("自动保存失败：\(error.localizedDescription)。扫描数据还在内存里，下一轮会再试；重要扫描请尽快点「保存扫描」",
                       failed: true)
        }
    }

    /// 用户主动清空（清空重扫/教练重新开始/打开存档前清空/丢弃恢复）：
    /// 排在串行队列里删，在途那轮写完也会被这条删掉，不会复活。
    func clearAutoSave(status: String = "自动保存：已清空") {
        queue.async { [weak self] in
            guard let self else { return }
            do {
                try AutoSaveStore.clear()
                self.lock.lock()
                self.lastHandled = nil
                self.lastAttemptAt = nil
                self.lastAttemptGeneration = nil
                self.lock.unlock()
                self.showStatus(status)
            } catch {
                self.showStatus("自动档没清掉：\(error.localizedDescription)", failed: true)
            }
        }
    }

    /// 手动保存成功后：清自动档，并把当前指纹记成已处理——数据没再变
    /// 就不许定时器把同一份又写回自动档；用户接着扫、数据一变，
    /// 自动保存照常恢复。
    func clearAfterManualSave() {
        queue.async { [weak self] in
            guard let self else { return }
            do {
                try AutoSaveStore.clear()
                var handled: Fingerprint?
                if let (mesh, trajectory) = self.stores() {
                    let probe = mesh.autosaveProbe()
                    let trajectoryProbe = trajectory.autosaveProbe()
                    handled = Fingerprint(generation: probe.generation,
                                          revision: probe.revision,
                                          trajectoryCount: trajectoryProbe.count,
                                          trajectoryLast: trajectoryProbe.lastTimestamp,
                                          annotations: probe.annotations)
                }
                self.lock.lock()
                self.lastHandled = handled
                self.lock.unlock()
                self.showStatus("自动保存：已手动保存，自动档已清；接着扫会再自动存")
            } catch {
                self.showStatus("手动保存成功，但自动档没清掉：\(error.localizedDescription)",
                                failed: true)
            }
        }
    }
}
