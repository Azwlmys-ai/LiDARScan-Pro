import Foundation
import SwiftUI
import UIKit

/// 用户设置的本机持久化（只存开关/选项/滑杆，绝不存扫描数据、照片或定位）。
/// 覆盖安装保留 App 容器时 UserDefaults 还在；杀 App 重开也从这里恢复。
/// 无键（旧版本升级/首次安装）一律回当前默认；类型不对、未知枚举、
/// 不在允许集合里的数值也安全回退，坏偏好不能把界面带进空白状态。
/// 每次写入后 synchronize，设置一改就落盘，不等系统慢慢刷。
enum AppPreferences {
    private static let defaults = UserDefaults.standard

    private enum Key {
        static let scanMode = "settings.v1.scanMode"
        static let pointCloud = "settings.v1.pointCloud"
        static let exportColor = "settings.v1.exportColor"
        static let trajectoryRecording = "settings.v1.trajectoryRecording"
        static let datasetRecording = "settings.v1.datasetRecording"
        static let objectRecognition = "settings.v1.objectRecognition"
        static let floorProgress = "settings.v1.floorProgress"
        static let miniMap = "settings.v1.miniMap"
        static let blueGrid = "settings.v1.blueGrid"
        static let demoSplit = "settings.v1.demoSplit"
        static let confidenceColoring = "settings.v1.confidenceColoring"
        static let depthFill = "settings.v1.depthFill"
        static let calibrationKind = "settings.v1.calibrationKind"
        static let calibrationValue = "settings.v1.calibrationValue"
        static let trajectorySampleInterval = "settings.v1.trajectorySampleInterval"
        static let trajectoryRecordOrientation = "settings.v1.trajectoryRecordOrientation"
        static let trajectoryExportFormat = "settings.v1.trajectoryExportFormat"
        static let photoOverlay = "settings.v1.photoOverlay"
        static let arShowPoints = "settings.v1.arShowPoints"
        static let arOpacity = "settings.v1.arOpacity"
        static let arDisplayMode = "settings.v1.arDisplayMode"
        static let arSceneDim = "settings.v1.arSceneDim"
        static let arDifferenceVisible = "settings.v1.arDifferenceVisible"
        static let currentModelDisplayMode = "settings.v1.currentModelDisplayMode"
        static let currentModelCropRadius = "settings.v1.currentModelCropRadius"
        static let currentModelInsideView = "settings.v1.currentModelInsideView"
        static let savedModelDisplayMode = "settings.v1.savedModelDisplayMode"
        static let savedModelCropRadius = "settings.v1.savedModelCropRadius"
        static let savedModelInsideView = "settings.v1.savedModelInsideView"
    }

    private static func bool(_ key: String, default defaultValue: Bool) -> Bool {
        // 只认真正的 Bool：UserDefaults 里若被写进数字/字符串，按坏值回默认
        guard let number = defaults.object(forKey: key) as? NSNumber,
              CFGetTypeID(number) == CFBooleanGetTypeID() else { return defaultValue }
        return number.boolValue
    }

    private static func number(_ key: String) -> Double? {
        guard let number = defaults.object(forKey: key) as? NSNumber,
              CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
        let value = number.doubleValue
        return value.isFinite ? value : nil
    }

    private static func optionalInt(_ key: String, allowed: Set<Int>) -> Int? {
        guard let value = number(key), value.rounded() == value,
              (-1000.0...1000.0).contains(value) else { return nil }
        let intValue = Int(value)
        return allowed.contains(intValue) ? intValue : nil
    }

    private static func optionalCropRadius(_ key: String) -> Float? {
        guard let value = number(key), [0.0, 0.5, 1.0, 2.0].contains(value) else { return nil }
        return Float(value)
    }

    private static func set(_ value: Any, _ key: String) {
        defaults.set(value, forKey: key)
        defaults.synchronize()
    }

    // MARK: - 扫描页

    static var scanMode: ScanMode {
        get { defaults.string(forKey: Key.scanMode) == "object" ? .object : .room }
        set { set(newValue == .object ? "object" : "room", Key.scanMode) }
    }
    static var pointCloud: Bool {
        get { bool(Key.pointCloud, default: false) }
        set { set(newValue, Key.pointCloud) }
    }
    static var exportColor: Bool {
        get { bool(Key.exportColor, default: true) }
        set { set(newValue, Key.exportColor) }
    }
    /// 轨迹/数据集存的是「用户偏好」：实际采集还受真扫描、存档占用、
    /// 数据集限额等闸门管，见 TrajectoryStore / MeshStore。
    static var trajectoryRecording: Bool {
        get { bool(Key.trajectoryRecording, default: false) }
        set { set(newValue, Key.trajectoryRecording) }
    }
    static var datasetRecording: Bool {
        get { bool(Key.datasetRecording, default: false) }
        set { set(newValue, Key.datasetRecording) }
    }
    /// YOLO 试识别开关（默认关；只存开关，模型首次真扫描才懒加载）
    static var objectRecognition: Bool {
        get { bool(Key.objectRecognition, default: false) }
        set { set(newValue, Key.objectRecognition) }
    }

    /// 楼层进度 / 小地图 / 蓝格补扫提示（2026-12-15，默认开，可关）
    static var floorProgress: Bool {
        get { bool(Key.floorProgress, default: true) }
        set { set(newValue, Key.floorProgress) }
    }
    static var miniMap: Bool {
        get { bool(Key.miniMap, default: true) }
        set { set(newValue, Key.miniMap) }
    }
    static var blueGrid: Bool {
        get { bool(Key.blueGrid, default: true) }
        set { set(newValue, Key.blueGrid) }
    }
    /// 演示分屏（2026-12-17 宣传片）：默认关，打开才多算全楼格表
    static var demoSplit: Bool {
        get { bool(Key.demoSplit, default: false) }
        set { set(newValue, Key.demoSplit) }
    }
    /// 可信度着色（2026-12-22 借 blender-anything 实测/估算/猜测标注）：
    /// 默认关，3D 稠密档按支持数/矛盾数/跟踪失效时段三档着色
    static var confidenceColoring: Bool {
        get { bool(Key.confidenceColoring, default: false) }
        set { set(newValue, Key.confidenceColoring) }
    }
    /// Depth Pro 2 补洞（2026-12-24）：默认关，入口在设置页；只存开关。
    /// 补出的是估算层，单独存/单独显示/单独导出，不进尺寸真值链。
    static var depthFill: Bool {
        get { bool(Key.depthFill, default: false) }
        set { set(newValue, Key.depthFill) }
    }
    /// 已知尺寸校准（2026-12-22）：kind 0 无 / 1 真层高 / 2 真墙长，
    /// value 米。只存用户量好的一个数，不存扫描数据
    static var calibration: (kind: Int, value: Double) {
        get {
            let kind = optionalInt(Key.calibrationKind, allowed: [0, 1, 2]) ?? 0
            let value = number(Key.calibrationValue) ?? 0
            return (kind, (0.5...30).contains(value) ? value : 0)
        }
        set {
            set([0, 1, 2].contains(newValue.kind) ? newValue.kind : 0, Key.calibrationKind)
            set((0.5...30).contains(newValue.value) ? newValue.value : 0, Key.calibrationValue)
        }
    }

    // MARK: - 设置页（轨迹）

    static var trajectorySettings: TrajectorySettings {
        get {
            var settings = TrajectorySettings()
            switch defaults.string(forKey: Key.trajectorySampleInterval) {
            case "everyFrame": settings.sampleInterval = .everyFrame
            case "tenth": settings.sampleInterval = .tenth
            case "half": settings.sampleInterval = .half
            case "one": settings.sampleInterval = .one
            default: break // 无键/未知：保持现有默认 0.5 秒
            }
            settings.recordOrientation = bool(Key.trajectoryRecordOrientation, default: true)
            switch defaults.string(forKey: Key.trajectoryExportFormat) {
            case "tum": settings.exportFormat = .tum
            case "json": settings.exportFormat = .json
            default: break // 无键/未知：保持现有默认 TUM
            }
            return settings
        }
        set {
            let interval: String
            switch newValue.sampleInterval {
            case .everyFrame: interval = "everyFrame"
            case .tenth: interval = "tenth"
            case .half: interval = "half"
            case .one: interval = "one"
            }
            defaults.set(interval, forKey: Key.trajectorySampleInterval)
            defaults.set(newValue.recordOrientation, forKey: Key.trajectoryRecordOrientation)
            defaults.set(newValue.exportFormat == .json ? "json" : "tum",
                         forKey: Key.trajectoryExportFormat)
            defaults.synchronize()
        }
    }

    // MARK: - 照片比对 / AR

    static var photoOverlay: Bool {
        get { bool(Key.photoOverlay, default: false) }
        set { set(newValue, Key.photoOverlay) }
    }
    /// AR 原位与已保存 AR 共用同一份显示偏好
    static var arShowPoints: Bool {
        get { bool(Key.arShowPoints, default: true) }
        set { set(newValue, Key.arShowPoints) }
    }
    static var arOpacity: Double {
        get {
            guard let value = number(Key.arOpacity) else { return 0.9 }
            return min(1.0, max(0.2, value))
        }
        set { set(min(1.0, max(0.2, newValue.isFinite ? newValue : 0.9)), Key.arOpacity) }
    }
    /// AR 显示档：0 关模型 / 1 点云 / 2 融合。
    /// 新键无值、或坏值（类型不对、小数、不在 0/1/2）都走同一套迁移：
    /// 旧 arShowPoints 明确关过 = 0，旧开或无旧键（旧键坏值也按旧默认
    /// 开处理）= 2。迁移只在读取时推导、不回写新键，用户真正选过档
    /// 才落盘；旧键也保留不动。写入只认 0/1/2，其他值直接不写。
    static var arDisplayMode: Int {
        get {
            if let value = optionalInt(Key.arDisplayMode, allowed: [0, 1, 2]) {
                return value
            }
            return bool(Key.arShowPoints, default: true) ? 2 : 0
        }
        set {
            guard [0, 1, 2].contains(newValue) else { return }
            set(newValue, Key.arDisplayMode)
        }
    }
    /// AR 实景压暗程度 0...0.8（0 = 不压暗）。无键/坏值回 0，越界钳制
    static var arSceneDim: Double {
        get {
            guard let value = number(Key.arSceneDim) else { return 0 }
            return min(0.8, max(0.0, value))
        }
        set { set(min(0.8, max(0.0, newValue.isFinite ? newValue : 0.0)), Key.arSceneDim) }
    }
    /// AR 差异提示是否显示，默认显示
    static var arDifferenceVisible: Bool {
        get { bool(Key.arDifferenceVisible, default: true) }
        set { set(newValue, Key.arDifferenceVisible) }
    }

    // MARK: - 3D（显示档/范围无偏好时回 nil，让页面按数据与模式定默认）

    static var currentModelDisplayMode: Int? {
        get { optionalInt(Key.currentModelDisplayMode, allowed: [0, 1, 2, 3]) }
        set { if let newValue { set(newValue, Key.currentModelDisplayMode) } }
    }
    static var currentModelCropRadius: Float? {
        get { optionalCropRadius(Key.currentModelCropRadius) }
        set { if let newValue { set(Double(newValue), Key.currentModelCropRadius) } }
    }
    static var currentModelInsideView: Bool {
        get { bool(Key.currentModelInsideView, default: false) }
        set { set(newValue, Key.currentModelInsideView) }
    }
    static var savedModelDisplayMode: Int? {
        get { optionalInt(Key.savedModelDisplayMode, allowed: [2, 3]) }
        set { if let newValue { set(newValue, Key.savedModelDisplayMode) } }
    }
    static var savedModelCropRadius: Float? {
        get { optionalCropRadius(Key.savedModelCropRadius) }
        set { if let newValue { set(Double(newValue), Key.savedModelCropRadius) } }
    }
    static var savedModelInsideView: Bool {
        get { bool(Key.savedModelInsideView, default: false) }
        set { set(newValue, Key.savedModelInsideView) }
    }
}

/// 扫一扫 Pro v1 — App 入口
/// 注意：本工程代码在云端 Linux 上起草，未经 Xcode 编译；首次在 Mac 上 build 时以编译器报错为准逐项修。
@main
struct LiDARScanApp: App {
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            ContentView()
                // App 在前台运行期间禁用自动锁屏休眠（2026-12-12 用户要求：
                // 扫着扫着锁屏就看不到画面了）。不只扫描时——回放、看模型、
                // 比对照片时同样不该自己黑。进后台/切走时恢复系统默认，
                // 别把用户的自动锁屏一直占着；手动按电源键锁屏不受影响。
                .onAppear { UIApplication.shared.isIdleTimerDisabled = true }
                .onChange(of: scenePhase) { _, phase in
                    UIApplication.shared.isIdleTimerDisabled = (phase == .active)
                }
        }
    }
}
