import ARKit
import Combine
import SceneKit
import simd
import SwiftUI

/// 一个必经点：世界坐标（AR 射线落到水平面上的点）
struct Waypoint: Identifiable {
    let id = UUID()
    var position: SIMD3<Float>
    var visited = false
}

/// 路线规划：必经点设置、路线顺序、扫描时引导（方向 + 距离 + 到达判断）
final class RoutePlanner: ObservableObject {
    /// 一次引导结果：相对当前朝向的方向角（度，正数 = 往右转）、水平距离（米）
    struct Guidance {
        let angleDegrees: Float
        let distance: Float
        let targetIndex: Int
    }

    @Published private(set) var waypoints: [Waypoint] = []
    @Published private(set) var currentIndex = 0
    @Published private(set) var isActive = false
    @Published private(set) var guidance: Guidance?
    /// 走完最后一个点后为 true（B6），ContentView 接住后在扫描页显示“路线走完了”
    @Published private(set) var finished = false
    /// 规划页点地面没落上时的提示（M3），约 3 秒自动清；只在主线程读写
    @Published private(set) var planningHint: String?

    /// update 在主队列跑（L1，见 update 注释），UI 改点也在主线程；
    /// 锁保留作状态一致性的兜底：读状态、推进、节流比较都整段在锁下做，
    /// 不出现“读了一半被推进”的中间态。
    private let lock = NSLock()
    /// 上次发布过的引导（P2）：变化不够大就不重复发布，引导文字不疯狂刷新。
    /// 只在锁下读写（M3）：推进/清空/开始/结束时清掉，节流比较带 targetIndex，
    /// 免得换了目标点却因角度距离碰巧接近、旧引导一直挂着不刷新。
    private var lastGuidance: Guidance?
    /// 提示定时器的代数（M3）：每次显示/清提示都 +1，旧定时器到点发现代数变了就不动手，
    /// 不会把刚显示的新提示提前清掉。只在主线程读写。
    private var planningHintToken = 0

    /// 到点阈值：水平距离 0.3 米内算到点（用水平距离不用三维距离，
    /// 因为必经点在地面上、手机在 1 米多高，三维距离永远到不了 0.3 米）
    let arrivalThreshold: Float = 0.3

    var currentTarget: Waypoint? {
        guard isActive, currentIndex < waypoints.count else { return nil }
        return waypoints[currentIndex]
    }

    @discardableResult
    func addWaypoint(_ position: SIMD3<Float>) -> Waypoint {
        lock.lock()
        defer { lock.unlock() }
        let waypoint = Waypoint(position: position)
        waypoints.append(waypoint)
        return waypoint
    }

    func removeWaypoints(at offsets: IndexSet) {
        lock.lock()
        defer { lock.unlock() }
        waypoints.remove(atOffsets: offsets)
        if currentIndex >= waypoints.count {
            currentIndex = max(0, waypoints.count - 1)
        }
    }

    func clear() {
        lock.lock()
        waypoints.removeAll()
        currentIndex = 0
        isActive = false
        guidance = nil
        finished = false
        lastGuidance = nil
        lock.unlock()
        clearPlanningHint()
    }

    /// 显示规划页提示（M3）：约 3 秒后自动清；token 防旧定时器清掉新提示。主线程调用。
    func showPlanningHint(_ text: String) {
        planningHintToken += 1
        let token = planningHintToken
        planningHint = text
        DispatchQueue.main.asyncAfter(deadline: .now() + 3) { [weak self] in
            guard let self = self, self.planningHintToken == token else { return }
            self.planningHint = nil
        }
    }

    /// 立刻清规划页提示（落点成功 / 清空路线 / 离开规划页时调），并作废在途定时器。主线程调用。
    func clearPlanningHint() {
        planningHintToken += 1
        planningHint = nil
    }

    func start() {
        lock.lock()
        guard !waypoints.isEmpty else { lock.unlock(); return }
        // B6：重新开始引导时所有点的 visited 复位
        for i in waypoints.indices { waypoints[i].visited = false }
        currentIndex = 0
        isActive = true
        finished = false
        lastGuidance = nil
        lock.unlock()
    }

    func skipCurrent() {
        guard isActive, currentIndex < waypoints.count else { return }
        markVisitedAndAdvance()
    }

    func finish() {
        lock.lock()
        defer { lock.unlock() }
        isActive = false
        guidance = nil
        lastGuidance = nil
    }

    /// 每帧由 ScannerView 的 Coordinator 转发调用：算引导、到点自动切下一个。
    /// 注意：SharedARSession 的 delegateQueue 是 Apple 默认的主队列（L1），本函数在主线程跑；
    /// 状态仍先在锁下快照、节流比较在锁下整段做，@Published 的修改派 DispatchQueue.main.async，
    /// 免得在帧回调里直接改状态触发 SwiftUI 重入。
    func update(cameraTransform: simd_float4x4) {
        lock.lock()
        let active = isActive
        let idx = currentIndex
        let target: SIMD3<Float>? = (active && idx < waypoints.count) ? waypoints[idx].position : nil
        lock.unlock()
        guard active, let target = target else { return }
        let cameraPos = SIMD3<Float>(cameraTransform.columns.3.x,
                                      cameraTransform.columns.3.y,
                                      cameraTransform.columns.3.z)
        let delta = target - cameraPos
        let horizontal = SIMD2<Float>(delta.x, delta.z)
        let distance = length(horizontal)
        if distance < arrivalThreshold {
            // B6：派发时带上当时的 currentIndex，执行时只有在 currentIndex
            // 和它相同时才推进，防止连着几帧都判到点、一次连推两个点
            DispatchQueue.main.async { [weak self] in
                guard let self = self, self.isActive, self.currentIndex == idx else { return }
                self.markVisitedAndAdvance()
            }
            return
        }
        // 相机朝向：前向 = -Z 列；右向不能直接用 X 列——
        // 竖屏时相机 X 轴（传感器行方向）指向屏幕下方，当“右”用左右全反。
        // 右向由水平前向直接转 90 度得（M3，见下面 right2），与设备朝向无关。
        let forward3 = SIMD3<Float>(-cameraTransform.columns.2.x, -cameraTransform.columns.2.y, -cameraTransform.columns.2.z)
        // P2：手机接近竖直朝下时前向的水平分量趋近 0，normalize 会出 NaN；
        // 改用相机 -X 列（竖屏时就是屏幕上方）的水平投影作为前方
        var forwardH = SIMD2<Float>(forward3.x, forward3.z)
        if length(forwardH) < 0.2 {
            let negX = SIMD3<Float>(-cameraTransform.columns.0.x, -cameraTransform.columns.0.y, -cameraTransform.columns.0.z)
            forwardH = SIMD2<Float>(negX.x, negX.z)
        }
        guard length(forwardH) > 1e-4 else { return }
        let forward2 = normalize(forwardH)
        // M3：水平面 (x, z) 里右向 = 前向转 90 度。等价于旧的 cross(前向, 世界上向)
        // 再取水平分量（cross((fx,fy,fz),(0,1,0)) = (-fz,0,fx)），但旧写法在手机接近
        // 竖直朝下、前向改用 -X 列兜底时，右向还是按原 forward3 算的：
        // 前向和右向不是一对、甚至右向退化成兜底的 (1,0,0)，角度全错。
        // 现在 right2 永远和实际用的 forward2 成对，且 forward2 是单位向量、不用再 normalize。
        let right2 = SIMD2<Float>(-forward2.y, forward2.x)
        let direction = normalize(horizontal)
        let angle = atan2(dot(direction, right2), dot(direction, forward2)) * 180 / .pi
        // P2：角度或距离不是有限值（NaN），这一帧不发布
        guard angle.isFinite, distance.isFinite else { return }
        let result = Guidance(angleDegrees: angle, distance: distance, targetIndex: idx)
        // P2 + M3：节流比较和写 lastGuidance 整段在锁下做；先确认目标点没被推进/清空换掉，
        // 再比——只有同一点、且角度变化 <2°、距离变化 <5cm 才跳过，引导文字不疯狂刷新；
        // 换了点（targetIndex 不同）一律发，不让旧点的引导挂着。
        lock.lock()
        guard isActive, currentIndex == idx else { lock.unlock(); return }
        if let last = lastGuidance, last.targetIndex == idx,
           abs(angle - last.angleDegrees) < 2, abs(distance - last.distance) < 0.05 {
            lock.unlock()
            return
        }
        lastGuidance = result
        lock.unlock()
        DispatchQueue.main.async { [weak self] in
            // 派发到执行之间可能已经推进/清空，过期引导不往 UI 上写
            guard let self = self, self.isActive, self.currentIndex == idx else { return }
            self.guidance = result
        }
    }

    private func markVisitedAndAdvance() {
        lock.lock()
        defer { lock.unlock() }
        guard currentIndex < waypoints.count else { return }
        waypoints[currentIndex].visited = true
        currentIndex += 1
        // M3：推进就清节流基准，下一帧新点的引导必发（节流比较也带 targetIndex，双保险）
        lastGuidance = nil
        if currentIndex >= waypoints.count {
            isActive = false
            guidance = nil
            finished = true
        }
    }
}

/// 规划路线页：点地面设必经点，列表可删；点“开始引导”回扫描页按路线走
struct RoutePlanningView: View {
    @ObservedObject var routePlanner: RoutePlanner
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            VStack(spacing: 12) {
                RoutePlanningARView(routePlanner: routePlanner)
                    .frame(height: 420)
                    .cornerRadius(12)
                Text("点一下地面，加一个必经点；按点的顺序走")
                    .font(.footnote)
                    .foregroundColor(.secondary)
                // M3：射线两次都落空时给一句提示（之前点了没反应、用户不知道为什么）
                if let hint = routePlanner.planningHint {
                    Text(hint)
                        .font(.footnote)
                        .foregroundColor(.orange)
                }
                List {
                    ForEach(Array(routePlanner.waypoints.enumerated()), id: \.element.id) { index, waypoint in
                        HStack {
                            Text("第 \(index + 1) 点")
                            Spacer()
                            Text(String(format: "%.1f, %.1f, %.1f", waypoint.position.x, waypoint.position.y, waypoint.position.z))
                                .font(.caption)
                                .foregroundColor(.secondary)
                        }
                    }
                    .onDelete { routePlanner.removeWaypoints(at: $0) }
                }
                HStack(spacing: 12) {
                    Button("清空路线") { routePlanner.clear() }
                        .buttonStyle(.bordered)
                    Button("开始引导") {
                        routePlanner.start()
                        dismiss()
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(routePlanner.waypoints.isEmpty)
                }
            }
            .padding()
            // M3：离页清提示（并作废在途定时器），下次进来不挂着旧提示
            .onDisappear { routePlanner.clearPlanningHint() }
            .navigationTitle("规划路线")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("完成") { dismiss() }
                }
            }
        }
    }
}

/// 规划用的 AR 视图：检测水平面，点一下地面落一个必经点（小蓝球标记 + 连线）
struct RoutePlanningARView: UIViewRepresentable {
    @ObservedObject var routePlanner: RoutePlanner

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        // A1 修法：共用全 App 唯一会话（不再自开会话），必经点与扫描同一坐标系。
        // 本页不设 session.delegate（唯一 delegate 是 ScannerView.Coordinator）；
        // 点选只用 raycast，不需要帧回调。
        view.session = SharedARSession.shared.session
        SharedARSession.shared.acquire()
        let tap = UITapGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handleTap(_:)))
        view.addGestureRecognizer(tap)
        return view
    }

    func updateUIView(_ view: ARSCNView, context: Context) {
        context.coordinator.syncMarkers(in: view)
    }

    static func dismantleUIView(_ view: ARSCNView, coordinator: Coordinator) {
        SharedARSession.shared.release()
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(routePlanner: routePlanner)
    }

    final class Coordinator: NSObject {
        let routePlanner: RoutePlanner
        private var markerNodes: [UUID: SCNNode] = [:]
        private var lineNode: SCNNode?

        init(routePlanner: RoutePlanner) {
            self.routePlanner = routePlanner
        }

        @objc func handleTap(_ gesture: UITapGestureRecognizer) {
            guard let view = gesture.view as? ARSCNView else { return }
            let point = gesture.location(in: view)
            // 先按已探测的水平面落点；没探测到平面时退到估计平面，保证点得上
            var result: ARRaycastResult?
            if let query = view.raycastQuery(from: point, allowing: .existingPlaneGeometry, alignment: .horizontal) {
                result = view.session.raycast(query).first
            }
            if result == nil,
               let query = view.raycastQuery(from: point, allowing: .estimatedPlane, alignment: .horizontal) {
                result = view.session.raycast(query).first
            }
            guard let result = result else {
                // M3：已有平面和估计平面两次射线都落空，明说原因，别静默没反应
                routePlanner.showPlanningHint("没识别到地面，慢慢扫一下地面再点")
                return
            }
            routePlanner.clearPlanningHint()
            let position = SIMD3<Float>(result.worldTransform.columns.3.x,
                                        result.worldTransform.columns.3.y,
                                        result.worldTransform.columns.3.z)
            let waypoint = routePlanner.addWaypoint(position)
            markerNodes[waypoint.id] = makeMarkerNode(at: position, in: view)
            syncLine(in: view)
        }

        /// 一个蓝球标记（点地面新建和 syncMarkers 补齐共用）
        private func makeMarkerNode(at position: SIMD3<Float>, in view: ARSCNView) -> SCNNode {
            let sphere = SCNSphere(radius: 0.05)
            sphere.firstMaterial?.diffuse.contents = UIColor.systemBlue
            sphere.firstMaterial?.lightingModel = .constant
            let node = SCNNode(geometry: sphere)
            node.simdPosition = position
            view.scene.rootNode.addChildNode(node)
            return node
        }

        /// 与 routePlanner.waypoints 对齐：删掉已删点的标记、补齐缺少的蓝球、重画连线。
        /// B6：再次打开规划页时，已有的点都要显示出来（之前只删不补）。
        func syncMarkers(in view: ARSCNView) {
            let liveIDs = Set(routePlanner.waypoints.map { $0.id })
            for (id, node) in markerNodes where !liveIDs.contains(id) {
                node.removeFromParentNode()
                markerNodes.removeValue(forKey: id)
            }
            for waypoint in routePlanner.waypoints where markerNodes[waypoint.id] == nil {
                markerNodes[waypoint.id] = makeMarkerNode(at: waypoint.position, in: view)
            }
            syncLine(in: view)
        }

        private func syncLine(in view: ARSCNView) {
            lineNode?.removeFromParentNode()
            lineNode = nil
            let points = routePlanner.waypoints.map { $0.position }
            guard points.count >= 2 else { return }
            var indices: [UInt32] = []
            for i in 0..<(points.count - 1) {
                indices.append(contentsOf: [UInt32(i), UInt32(i + 1)])
            }
            let node = SCNNode(geometry: SCNGeometry.lineStrip(points: points, indices: indices, color: .systemBlue))
            view.scene.rootNode.addChildNode(node)
            lineNode = node
        }
    }
}
