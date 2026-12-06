import CoreLocation
import CoreText
import MetalKit
import UIKit
import simd

private struct RouteCamera {
    static let curtainDepth: Float = 0.125
    private static let perspective: Float = 0.46

    struct OrbitBounds {
        private(set) var minimum = SIMD2<Float>(repeating: .infinity)
        private(set) var maximum = SIMD2<Float>(repeating: -.infinity)

        mutating func include(_ position: SIMD3<Float>, pitch: SIMD2<Float>? = nil) {
            let radius = hypot(position.x, position.z)
            let elevation = position.y
            let lengthSquared = radius * radius + elevation * elevation
            let perspective = RouteCamera.perspective

            // Yaw traces a circle. With free pitch, maximize over the entire 0–90° envelope.
            let tangentSine = lengthSquared > 0 ? min(1, max(0, elevation / (perspective * lengthSquared))) : 0
            let sine = pitch?.y ?? tangentSine
            let denominator = 1 - perspective * elevation * sine
            let depth = perspective * radius
            let horizontal = radius / sqrt(denominator * denominator - depth * depth * (1 - sine * sine))

            // Vertical extremes over yaw occur at the nearest or furthest point.
            if let pitch {
                let near = (radius * pitch.y - elevation * pitch.x) / (denominator - depth * pitch.x)
                let far = (-radius * pitch.y - elevation * pitch.x) / (denominator + depth * pitch.x)
                minimum = simd_min(minimum, SIMD2(-horizontal, min(near, far)))
                maximum = simd_max(maximum, SIMD2(horizontal, max(near, far)))
                return
            }

            // For each of those, pitch extrema are at the endpoints or where the
            // depth is perspective × length². Flattening only extends the envelope
            // to the orthographic endpoints ±radius.
            var top = -radius
            var bottom = radius
            let tangentDepth = perspective * lengthSquared
            let tangent = sqrt(lengthSquared * (1 - perspective * tangentDepth))
            for depth in [-radius, radius] {
                let level = -elevation / (1 - perspective * depth)
                let overhead = depth / (1 - perspective * elevation)
                top = min(top, level, overhead)
                bottom = max(bottom, level, overhead)

                for vertical in [-tangent, tangent] {
                    let cosine = depth * tangentDepth - elevation * vertical
                    let sine = elevation * tangentDepth + depth * vertical
                    if cosine >= 0, sine >= 0 {
                        let projected = vertical / (1 - perspective * tangentDepth)
                        top = min(top, projected)
                        bottom = max(bottom, projected)
                    }
                }
            }
            minimum = simd_min(minimum, SIMD2(-horizontal, top))
            maximum = simd_max(maximum, SIMD2(horizontal, bottom))
        }
    }

    private struct PaddedBounds {
        let orbit: OrbitBounds
        let leading: SIMD2<Float>
        let trailing: SIMD2<Float>
    }

    struct Framing {
        let span: Float
        let center: SIMD2<Float>

        static func fit(
            size: CGSize, route: OrbitBounds, flags: [(position: SIMD3<Float>, insets: UIEdgeInsets)],
            pitch: SIMD2<Float>?, bottomInset: CGFloat
        ) -> Framing? {
            let size = SIMD2(Float(size.width), Float(size.height))
            let margin = min(6, min(size.x, size.y) * 0.1)
            let leading = SIMD2<Float>(repeating: margin)
            let trailing = SIMD2(margin, max(margin, min(Float(bottomInset), size.y * 0.35)))
            let available = size - leading - trailing

            let padding = SIMD2<Float>(repeating: min(9, min(available.x, available.y) * 0.2))
            let route = PaddedBounds(orbit: route, leading: padding, trailing: padding)
            let labels = flags.map { flag in
                var orbit = OrbitBounds()
                orbit.include(flag.position, pitch: pitch)
                return PaddedBounds(
                    orbit: orbit,
                    leading: SIMD2(Float(flag.insets.left), Float(flag.insets.top)),
                    trailing: SIMD2(Float(flag.insets.right), Float(flag.insets.bottom))
                )
            }
            return fit([route] + labels, canvas: size, available: available, origin: leading)
                ?? fit([route], canvas: size, available: available, origin: leading)
        }

        private static func fit(
            _ content: [PaddedBounds], canvas: SIMD2<Float>, available: SIMD2<Float>, origin: SIMD2<Float>
        ) -> Framing? {
            var span = Float.infinity
            // The route and the fixed-size flags can define different sides of the envelope.
            for near in content {
                for far in content {
                    let distance = far.orbit.maximum - near.orbit.minimum
                    let room = available - near.leading - far.trailing
                    guard room.x > 0, room.y > 0 else { return nil }
                    if distance.x > 0 { span = min(span, room.x / distance.x) }
                    if distance.y > 0 { span = min(span, room.y / distance.y) }
                }
            }
            guard span.isFinite else { return nil }

            var minimum = SIMD2<Float>(repeating: .infinity)
            var maximum = SIMD2<Float>(repeating: -.infinity)
            for bounds in content {
                minimum = simd_min(minimum, bounds.orbit.minimum * span - bounds.leading)
                maximum = simd_max(maximum, bounds.orbit.maximum * span + bounds.trailing)
            }
            return Framing(span: span, center: (origin + (available - minimum - maximum) * 0.5) / canvas)
        }
    }

    let rotation: SIMD4<Float>
    let viewport: SIMD4<Float>
    let scene: SIMD4<Float>
    let styling: SIMD4<Float>

    init(size: CGSize, pixels: CGSize, yaw: Float, pitch: Float, flat: Float, framing: Framing) {
        let center = framing.center
        let scale = Float(pixels.width / size.width)
        let elevation = 1 - flat
        rotation = SIMD4(cos(yaw), sin(yaw), cos(pitch), sin(pitch))
        viewport = SIMD4(Float(pixels.width), Float(pixels.height), framing.span * scale, Self.perspective * elevation)
        scene = SIMD4(center.x * 2 - 1, 1 - center.y * 2, elevation, Self.curtainDepth * elevation)
        styling = SIMD4(scale, 0, 0, 0)
    }

    func point(_ position: SIMD3<Float>) -> CGPoint {
        let horizontal = position.x * rotation.x + position.z * rotation.y
        let depth = -position.x * rotation.y + position.z * rotation.x
        let elevation = position.y * scene.z
        let vertical = elevation * rotation.z - depth * rotation.w
        let towardCamera = elevation * rotation.w + depth * rotation.z
        let projected = SIMD2(horizontal, -vertical) / (1 - towardCamera * viewport.w)
        let size = SIMD2(viewport.x, viewport.y)
        let center = SIMD2(0.5 + 0.5 * scene.x, 0.5 - 0.5 * scene.y)
        let point = (size * center + projected * viewport.z) / styling.x
        return CGPoint(x: CGFloat(point.x), y: CGFloat(point.y))
    }
}

/// A Metal-backed preview of a GPS path that can be embedded in a UIKit layout.
public final class Route3DView: UIView {
    public enum Presentation: Equatable {
        case threeDimensional
        case overhead
    }

    public struct State: Equatable {
        public fileprivate(set) var presentation: Presentation = .threeDimensional
        /// The requested playback state, preserved across view and interaction changes.
        public fileprivate(set) var isAutoplayEnabled: Bool
        public fileprivate(set) var isManualRotationEnabled = false
    }

    @MainActor
    private struct Rendering {
        let renderer: RouteRenderer
        let metalView: RouteMetalView

        init(shaderBundle: Bundle) throws {
            let renderer = try RouteRenderer(shaderBundle: shaderBundle)
            self.renderer = renderer
            metalView = RouteMetalView(frame: .zero, device: renderer.device)
        }
    }

    @MainActor
    private struct TrackDrawing {
        let buffer: any MTLBuffer
        let orbitBounds: RouteCamera.OrbitBounds
        let highLabel: ElevationFlag
        let lowLabel: ElevationFlag
    }

    private struct Sample {
        let distance: Double
        let elevation: Double
        let position: SIMD3<Float>
    }

    private static let openingYaw: Float = 43 * .pi / 180
    private static let orbitDuration: Double = 14
    private static let markerDuration: Double = 16
    private static let orbitPitch: Float = 25.5 * .pi / 180
    private static let defaultRouteComponents = SIMD4<Float>(0.995, 0.992, 0.980, 1)

    /// Whether the route and its Metal rendering resources are ready.
    public var is3DAvailable: Bool { trackDrawing != nil }
    private var track: (samples: [Sample], vertices: [SIMD4<Float>], distanceMeters: Double, high: Sample, low: Sample)?
    private let shaderBundle: Bundle
    private var rendering: Rendering?
    private var trackDrawing: TrackDrawing?
    private var fittedFraming: RouteCamera.Framing?
    private var fixedPitchOrbit: (pitch: Float, bounds: RouteCamera.OrbitBounds)?
    private var usesProgrammaticPitchRange = false
    private var routeColorComponents = defaultRouteComponents
    private let marker = CALayer()
    private let markerCore = CALayer()
    private let rotationHint = UILabel()
    private let status = UILabel()
    private var displayLink: CADisplayLink?
    private var lastFrame: CFTimeInterval?
    private var yaw = openingYaw
    private var pitch = orbitPitch
    private var elapsed: Double = 0
    private var flat: Float = 0
    private var transition: (from: Float, elapsed: CFTimeInterval)?
    private let rotationGesture = UIPanGestureRecognizer()

    /// Called when the presentation, playback preference, or interaction mode changes.
    public var onStateChange: ((State) -> Void)?
    public private(set) var state = State(isAutoplayEnabled: false) {
        didSet {
            guard state != oldValue else { return }
            updateRotationControls()
            updateAccessibilityDescription()
            updateFrameClock()
            if state.presentation != oldValue.presentation
                || state.isManualRotationEnabled != oldValue.isManualRotationEnabled {
                updateFittedFraming()
                render()
            }
            onStateChange?(state)
        }
    }

    /// Set to false while the host covers the preview or scrolls it offscreen.
    public var isRenderingEnabled = true {
        didSet {
            guard isRenderingEnabled != oldValue else { return }
            updateFrameClock()
            if isRenderingEnabled { render() }
        }
    }

    /// The solid color used for the route, glow, shadow, and elevation leaders.
    public var routeColor = UIColor(
        red: CGFloat(defaultRouteComponents.x),
        green: CGFloat(defaultRouteComponents.y),
        blue: CGFloat(defaultRouteComponents.z),
        alpha: 1
    ) {
        didSet { updateRouteColor() }
    }

    public var yawDegrees: Double { Double(yaw) * 180 / .pi }
    public var pitchDegrees: Double { Double(pitch) * 180 / .pi }

    var routeMetrics: (distanceMeters: Double, minimumElevationMeters: Double, maximumElevationMeters: Double)? {
        guard let track else { return nil }
        return (track.distanceMeters, track.low.elevation, track.high.elevation)
    }

    var overheadPoints: [CGPoint] {
        track?.vertices.map { CGPoint(x: CGFloat($0.x), y: CGFloat($0.z)) } ?? []
    }

    var elevationProfilePoints: [CGPoint] {
        guard let track else { return [] }
        let high = track.high.elevation
        let range = max(1, high - track.low.elevation)
        return track.samples.map {
            CGPoint(x: $0.distance / track.distanceMeters, y: (high - $0.elevation) / range)
        }
    }

    /// Creates a preview from ordered locations, using their altitude in meters.
    /// Invalid locations or unavailable Metal shaders show a status message.
    public convenience init(points: [CLLocation], shaderBundle: Bundle = .main) {
        self.init(shaderBundle: shaderBundle)
        setPoints(points)
        backgroundColor = .red.withAlphaComponent(0.2)
    }

    /// Creates an empty preview. Assign a route later with `setPoints(_:)` or `setCoordinates(_:)`.
    public init(shaderBundle: Bundle = .main) {
        self.shaderBundle = shaderBundle
        super.init(frame: .zero)

        marker.isHidden = true
        marker.bounds = CGRect(x: 0, y: 0, width: 7, height: 7)
        marker.cornerRadius = 3.5
        marker.backgroundColor = UIColor(red: 1, green: 0.66, blue: 0.16, alpha: 0.27).cgColor
        marker.shadowColor = UIColor(red: 1, green: 0.58, blue: 0.10, alpha: 1).cgColor
        marker.shadowRadius = 5
        marker.shadowOpacity = 0.95
        marker.shadowOffset = .zero
        marker.shadowPath = CGPath(ellipseIn: marker.bounds, transform: nil)
        markerCore.bounds = CGRect(x: 0, y: 0, width: 5.6, height: 5.6)
        markerCore.cornerRadius = 2.8
        markerCore.position = CGPoint(x: 3.5, y: 3.5)
        markerCore.backgroundColor = UIColor(red: 1, green: 0.77, blue: 0.40, alpha: 1).cgColor
        marker.addSublayer(markerCore)
        layer.addSublayer(marker)

        rotationGesture.addTarget(self, action: #selector(panRoute(_:)))
        rotationGesture.maximumNumberOfTouches = 1
        rotationGesture.isEnabled = false
        addGestureRecognizer(rotationGesture)

        rotationHint.text = "Drag to rotate"
        rotationHint.font = .preferredFont(forTextStyle: .footnote)
        rotationHint.adjustsFontForContentSizeCategory = true
        rotationHint.textColor = UIColor.white.withAlphaComponent(0.75)
        rotationHint.textAlignment = .center
        rotationHint.isHidden = true
        rotationHint.translatesAutoresizingMaskIntoConstraints = false
        addSubview(rotationHint)

        status.isHidden = true
        status.font = .preferredFont(forTextStyle: .footnote)
        status.adjustsFontForContentSizeCategory = true
        status.textColor = .secondaryLabel
        status.textAlignment = .center
        status.numberOfLines = 0
        status.translatesAutoresizingMaskIntoConstraints = false
        addSubview(status)
        NSLayoutConstraint.activate([
            rotationHint.centerXAnchor.constraint(equalTo: centerXAnchor),
            rotationHint.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -12),
            rotationHint.leadingAnchor.constraint(greaterThanOrEqualTo: leadingAnchor, constant: 12),
            rotationHint.trailingAnchor.constraint(lessThanOrEqualTo: trailingAnchor, constant: -12),
            status.centerYAnchor.constraint(equalTo: centerYAnchor),
            status.leadingAnchor.constraint(equalTo: layoutMarginsGuide.leadingAnchor),
            status.trailingAnchor.constraint(equalTo: layoutMarginsGuide.trailingAnchor)
        ])
        updateAccessibilityDescription()

        registerForTraitChanges(UITraitCollection.systemTraitsAffectingColorAppearance) { (view: Route3DView, _) in
            view.updateRouteColor()
        }
        registerForTraitChanges([UITraitPreferredContentSizeCategory.self]) { (view: Route3DView, _) in
            guard view.state.isManualRotationEnabled else { return }
            view.updateFittedFraming()
            view.render()
        }
        NotificationCenter.default.addObserver(
            self, selector: #selector(sceneDidActivate(_:)), name: UIScene.didActivateNotification, object: nil
        )
        NotificationCenter.default.addObserver(
            self, selector: #selector(sceneWillDeactivate(_:)), name: UIScene.willDeactivateNotification, object: nil
        )
        NotificationCenter.default.addObserver(
            self, selector: #selector(motionPreferenceChanged),
            name: UIAccessibility.reduceMotionStatusDidChangeNotification, object: nil
        )
    }

    @available(*, unavailable)
    public required init?(coder: NSCoder) { fatalError("Use init(shaderBundle:) or init(points:shaderBundle:)") }

    /// Replaces the route, resets its playback progress, and leaves playback paused.
    /// Locations are ordered and their altitude is in meters.
    /// An empty array clears the view. Invalid points show a status message.
    public func setPoints(_ points: [CLLocation]) {
        projectTrack(points)
        trackDrawing?.highLabel.removeFromSuperview()
        trackDrawing?.lowLabel.removeFromSuperview()
        trackDrawing = nil
        fixedPitchOrbit = nil
        usesProgrammaticPitchRange = false
        elapsed = 0
        lastFrame = nil
        marker.isHidden = true

        status.text = track == nil && !points.isEmpty ? "Unable to load the route data." : nil
        accessibilityValue = nil
        if let track {
            do {
                let rendering = try prepareRendering()
                let buffer = try rendering.renderer.makeTrackBuffer(track.vertices)
                let drawing = TrackDrawing(
                    buffer: buffer,
                    orbitBounds: Self.orbitBounds(samples: track.samples, vertices: track.vertices),
                    highLabel: ElevationFlag(elevation: track.high.elevation, isHigh: true),
                    lowLabel: ElevationFlag(elevation: track.low.elevation, isHigh: false)
                )
                trackDrawing = drawing
                insertSubview(drawing.highLabel, belowSubview: rotationHint)
                insertSubview(drawing.lowLabel, belowSubview: rotationHint)
                accessibilityValue = "Highest \(Int(track.high.elevation)) meters, lowest \(Int(track.low.elevation)) meters"
            } catch {
                status.text = "3D preview unavailable"
                NSLog("Route preview: %@", String(describing: error))
            }
        }

        status.isHidden = status.text == nil
        rendering?.metalView.isHidden = !is3DAvailable
        updateRotationControls()
        isAccessibilityElement = is3DAvailable
        pauseAnimation()
        updateFrameClock()
        setNeedsLayout()
        updateFittedFraming()
        updateRouteColor()
    }

    /// Replaces the route using ordered latitude and longitude pairs at zero elevation.
    public func setCoordinates(_ coordinates: [(latitude: Double, longitude: Double)]) {
        setPoints(coordinates.map { CLLocation(latitude: $0.latitude, longitude: $0.longitude) })
    }

    private func prepareRendering() throws -> Rendering {
        if let rendering { return rendering }

        let rendering = try Rendering(shaderBundle: shaderBundle)
        let metalView = rendering.metalView
        metalView.frame = bounds
        metalView.isOpaque = false
        metalView.backgroundColor = .clear
        metalView.layer.isOpaque = false
        metalView.clearColor = MTLClearColorMake(0, 0, 0, 0)
        metalView.isPaused = true
        metalView.enableSetNeedsDisplay = true
        metalView.isUserInteractionEnabled = false
        metalView.renderFrame = { [weak self] view in self?.drawFrame(in: view) }
        insertSubview(metalView, at: 0)
        self.rendering = rendering
        return rendering
    }

    public override func layoutSubviews() {
        super.layoutSubviews()
        guard let metalView = rendering?.metalView, metalView.frame != bounds else { return }
        let sizeChanged = metalView.frame.size != bounds.size
        metalView.frame = bounds
        if sizeChanged { updateFittedFraming() }
        render()
    }

    public override func didMoveToWindow() {
        super.didMoveToWindow()
        updateFrameClock()
        updateRouteColor()
    }

    public override var isHidden: Bool {
        didSet {
            guard isHidden != oldValue else { return }
            updateFrameClock()
            if !isHidden { render() }
        }
    }

    /// Starts or resumes the route marker and camera rotation after a route is ready.
    public func startAnimation() {
        guard is3DAvailable else { return }
        setAutoplayEnabled(true)
    }

    /// Pauses the route marker and camera rotation at their current positions.
    public func pauseAnimation() {
        setAutoplayEnabled(false)
    }

    /// Updates the playback preference, including while manual mode is active.
    public func setAutoplayEnabled(_ enabled: Bool) {
        state.isAutoplayEnabled = enabled
    }

    /// Shows the route in 3D or from overhead. Overhead mode exits manual rotation.
    public func setPresentation(_ presentation: Presentation, animated: Bool = true) {
        guard presentation != state.presentation else { return }
        let overhead = presentation == .overhead
        if !is3DAvailable || !animated || UIAccessibility.isReduceMotionEnabled {
            flat = overhead ? 1 : 0
            transition = nil
        } else {
            transition = (flat, 0)
        }
        var next = state
        next.presentation = presentation
        if overhead { next.isManualRotationEnabled = false }
        state = next
        render()
    }

    /// Enables one-finger camera rotation in 3D and suspends autoplay until turned off.
    public func setManualRotationEnabled(_ enabled: Bool) {
        guard !enabled || state.presentation == .threeDimensional else { return }
        state.isManualRotationEnabled = enabled
    }

    /// Give manual rotation priority over scrolling when the preview is inside a scroll view.
    public func prioritizeRotation(in scrollView: UIScrollView) {
        scrollView.panGestureRecognizer.require(toFail: rotationGesture)
    }

    /// Sets the camera angle in degrees. Pitch is clamped to the interactive range.
    public func setCamera(yawDegrees: Double, pitchDegrees: Double) {
        guard yawDegrees.isFinite, pitchDegrees.isFinite else { return }
        yaw = Float(yawDegrees.truncatingRemainder(dividingBy: 360) * .pi / 180)
        let nextPitch = min(max(Float(pitchDegrees * .pi / 180), 0.14), 1.17)
        if nextPitch != pitch && !state.isManualRotationEnabled && !usesProgrammaticPitchRange {
            usesProgrammaticPitchRange = true
            updateFittedFraming()
        }
        pitch = nextPitch
        render()
    }

    /// Returns the camera to its opening angle.
    public func resetCamera() {
        yaw = Self.openingYaw
        pitch = Self.orbitPitch
        usesProgrammaticPitchRange = false
        updateFittedFraming()
        render()
    }

    private func updateRotationControls() {
        let canRotate = is3DAvailable && state.isManualRotationEnabled
        rotationGesture.isEnabled = canRotate
        rotationHint.isHidden = !canRotate
    }

    private func updateAccessibilityDescription() {
        accessibilityLabel = state.presentation == .overhead ? "Overhead trail route" : "3D trail route"
        accessibilityHint = state.isManualRotationEnabled
            ? "Drag to change the route angle."
            : "Use the route controls to change the preview."
    }

    private func updateRouteColor() {
        let color = routeColor.resolvedColor(with: traitCollection)
        var red: CGFloat = 0
        var green: CGFloat = 0
        var blue: CGFloat = 0
        var alpha: CGFloat = 0
        if color.getRed(&red, green: &green, blue: &blue, alpha: &alpha) {
            let components = SIMD4(Float(red), Float(green), Float(blue), Float(alpha))
            routeColorComponents = simd_clamp(components, SIMD4(repeating: 0), SIMD4(repeating: 1))
        } else {
            routeColorComponents = Self.defaultRouteComponents
        }
        if let trackDrawing {
            let components = routeColorComponents
            let leaderColor = UIColor(
                red: CGFloat(components.x), green: CGFloat(components.y),
                blue: CGFloat(components.z), alpha: CGFloat(components.w)
            ).cgColor
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            trackDrawing.highLabel.setLeaderColor(leaderColor)
            trackDrawing.lowLabel.setLeaderColor(leaderColor)
            CATransaction.commit()
        }
        render()
    }

    @objc private func motionPreferenceChanged() {
        guard UIAccessibility.isReduceMotionEnabled else { return }
        flat = state.presentation == .overhead ? 1 : 0
        transition = nil
        pauseAnimation()
        updateFrameClock()
        updateFittedFraming()
        render()
    }

    @objc private func sceneDidActivate(_ notification: Notification) {
        guard let scene = notification.object as? UIScene, scene === window?.windowScene else { return }
        updateFrameClock()
        render()
    }

    @objc private func sceneWillDeactivate(_ notification: Notification) {
        guard let scene = notification.object as? UIScene, scene === window?.windowScene else { return }
        suspend()
    }

    private var canRender: Bool {
        is3DAvailable && isRenderingEnabled && !isHidden && window?.windowScene?.activationState == .foregroundActive
    }

    private var shouldAutoplay: Bool {
        state.presentation == .threeDimensional && state.isAutoplayEnabled && !state.isManualRotationEnabled
    }

    private func updateFrameClock() {
        let isAnimating = transition != nil || shouldAutoplay
        guard canRender, isAnimating else {
            suspend()
            return
        }
        guard displayLink == nil else { return }
        let link = CADisplayLink(target: self, selector: #selector(animate(_:)))
        link.preferredFrameRateRange = CAFrameRateRange(minimum: 30, maximum: 60, preferred: 60)
        link.add(to: .main, forMode: .common)
        displayLink = link
    }

    private func suspend() {
        displayLink?.invalidate()
        displayLink = nil
        lastFrame = nil
    }

    @objc private func animate(_ link: CADisplayLink) {
        guard canRender else {
            suspend()
            return
        }
        let time = link.targetTimestamp
        let delta = lastFrame.map { min(max(time - $0, 0), 0.1) } ?? 0
        lastFrame = time
        if var transition {
            transition.elapsed += delta
            let progress = Float(min(transition.elapsed / 0.55, 1))
            let target: Float = state.presentation == .overhead ? 1 : 0
            flat = transition.from + (target - transition.from) * progress * progress * (3 - 2 * progress)
            self.transition = progress == 1 ? nil : transition
            if progress == 1, state.presentation == .threeDimensional { updateFittedFraming() }
        }
        if shouldAutoplay {
            yaw = (yaw - Float(delta / Self.orbitDuration) * 2 * .pi).truncatingRemainder(dividingBy: 2 * .pi)
            elapsed += delta
        }
        render()
        updateFrameClock()
    }

    private func render() {
        guard canRender, bounds.width > 0, bounds.height > 0 else { return }
        rendering?.metalView.setNeedsDisplay()
    }

    private func updateFittedFraming() {
        guard let track, let trackDrawing, bounds.width > 0, bounds.height > 0 else {
            fittedFraming = nil
            return
        }
        var route = trackDrawing.orbitBounds
        var orbitPitch: SIMD2<Float>?
        if state.presentation == .threeDimensional, transition == nil,
           !state.isManualRotationEnabled, !usesProgrammaticPitchRange {
            let rotation = SIMD2(cos(pitch), sin(pitch))
            orbitPitch = rotation
            if let fixedPitchOrbit, fixedPitchOrbit.pitch == pitch {
                route = fixedPitchOrbit.bounds
            } else {
                route = Self.orbitBounds(samples: track.samples, vertices: track.vertices, pitch: rotation)
                fixedPitchOrbit = (pitch, route)
            }
        }
        let hintFont = UIFont.preferredFont(forTextStyle: .footnote, compatibleWith: traitCollection)
        let hintInset = state.isManualRotationEnabled ? 16 + ceil(hintFont.lineHeight) : 0
        fittedFraming = RouteCamera.Framing.fit(size: bounds.size, route: route, flags: [
            (track.high.position, trackDrawing.highLabel.anchorInsets),
            (track.low.position, trackDrawing.lowLabel.anchorInsets)
        ], pitch: orbitPitch, bottomInset: hintInset)
    }

    private func drawFrame(in view: MTKView) {
        guard let track, let rendering, let trackDrawing, let fittedFraming, canRender,
              view.drawableSize.width > 0, view.drawableSize.height > 0 else { return }
        let camera = RouteCamera(
            size: bounds.size, pixels: view.drawableSize, yaw: yaw,
            pitch: pitch + (.pi / 2 - pitch) * flat, flat: flat, framing: fittedFraming
        )
        let highLabel = trackDrawing.highLabel
        let lowLabel = trackDrawing.lowLabel
        guard rendering.renderer.draw(
            camera: camera, routeColor: routeColorComponents,
            points: trackDrawing.buffer, count: track.vertices.count, in: view
        ) else {
            return
        }

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        let markerPhase = elapsed.truncatingRemainder(dividingBy: Self.markerDuration) / Self.markerDuration
        // The course is open-ended. Fade the marker through the finish-to-start reset.
        let markerFade = min(1, (1 - markerPhase) * 40, markerPhase * 40 + (elapsed < 0.5 ? 1 : 0))
        let pulse = CGFloat(0.5 + 0.5 * sin(elapsed * 2 * .pi / 1.15))
        marker.isHidden = false
        marker.position = camera.point(Self.position(at: markerPhase, samples: track.samples, distance: track.distanceMeters))
        marker.opacity = Float(markerFade) * (1 - flat)
        marker.shadowRadius = 4 + pulse * 3
        marker.shadowOpacity = Float(0.68 + pulse * 0.28)
        marker.transform = CATransform3DMakeScale(1 + pulse * 0.28, 1 + pulse * 0.28, 1)

        let high = camera.point(track.high.position)
        let low = camera.point(track.low.position)
        highLabel.place(at: high)
        lowLabel.place(at: low)
        highLabel.alpha = CGFloat(1 - flat)
        lowLabel.alpha = CGFloat(1 - flat)
        CATransaction.commit()
    }

    public override func gestureRecognizerShouldBegin(_ gestureRecognizer: UIGestureRecognizer) -> Bool {
        guard gestureRecognizer === rotationGesture else {
            return super.gestureRecognizerShouldBegin(gestureRecognizer)
        }
        return state.isManualRotationEnabled && canRender && transition == nil
    }

    @objc private func panRoute(_ recognizer: UIPanGestureRecognizer) {
        switch recognizer.state {
        case .began, .changed, .ended:
            let delta = recognizer.translation(in: self)
            recognizer.setTranslation(.zero, in: self)
            yaw = (yaw + Float(delta.x) * 0.009).truncatingRemainder(dividingBy: 2 * .pi)
            pitch = min(max(pitch + Float(delta.y) * 0.004, 0.14), 1.17)
            render()
        default:
            break
        }
    }
}

extension Route3DView {
    private static func orbitBounds(
        samples: [Sample], vertices: [SIMD4<Float>], pitch: SIMD2<Float>? = nil
    ) -> RouteCamera.OrbitBounds {
        var bounds = RouteCamera.OrbitBounds()
        for sample in samples { bounds.include(sample.position, pitch: pitch) }
        for vertex in vertices {
            bounds.include(SIMD3(vertex.x, vertex.y - RouteCamera.curtainDepth, vertex.z), pitch: pitch)
        }
        return bounds
    }

    private func projectTrack(_ points: [CLLocation]) {
        track = nil
        guard points.count >= 2, points.allSatisfy({
            CLLocationCoordinate2DIsValid($0.coordinate) && Int(exactly: $0.altitude.rounded()) != nil
        }) else { return }

        let highIndex = points.indices.max { points[$0].altitude < points[$1].altitude }!
        let lowIndex = points.indices.min { points[$0].altitude < points[$1].altitude }!
        let midElevation = (points[highIndex].altitude + points[lowIndex].altitude) / 2
        let meanLatitude = points.map(\.coordinate.latitude).reduce(0, +) / Double(points.count)
        let origin = points[0].coordinate
        let metersPerDegree = 6_371_008.8 * Double.pi / 180
        let longitudeScale = metersPerDegree * cos(meanLatitude * .pi / 180)

        // East, elevation, and south in a local tangent plane.
        let positions = points.map { point in
            var longitudeDelta = point.coordinate.longitude - origin.longitude
            if abs(longitudeDelta) > 180 {
                longitudeDelta += longitudeDelta > 0 ? -360 : 360
            }
            return SIMD3(
                longitudeDelta * longitudeScale,
                (point.altitude - midElevation) * 1.45,
                (origin.latitude - point.coordinate.latitude) * metersPerDegree
            )
        }
        let minX = positions.map(\.x).min()!
        let maxX = positions.map(\.x).max()!
        let minZ = positions.map(\.z).min()!
        let maxZ = positions.map(\.z).max()!
        let center = SIMD3((minX + maxX) / 2, 0, (minZ + maxZ) / 2)
        let horizontalDiameter = 2 * positions.map { hypot($0.x - center.x, $0.z - center.z) }.max()!
        guard horizontalDiameter > 0 else { return }
        let verticalDiameter = (points[highIndex].altitude - points[lowIndex].altitude) * 1.45
        let diameter = max(horizontalDiameter, verticalDiameter)

        var distance = 0.0
        let samples = points.indices.map { index in
            if index > 0 {
                distance += points[index].distance(from: points[index - 1])
            }
            return Sample(
                distance: distance,
                elevation: points[index].altitude,
                position: SIMD3<Float>((positions[index] - center) / diameter)
            )
        }

        guard distance.isFinite, distance > 0 else { return }

        // Preserve both extrema while removing subpixel bends from the render mesh.
        let anchors = Set([0, highIndex, lowIndex, samples.count - 1]).sorted()
        let indices = Self.simplifiedIndices(positions, anchors: anchors, tolerance: min(9, horizontalDiameter * 0.001))
        let vertices = indices.map { index in
            let point = samples[index].position
            return SIMD4(point.x, point.y, point.z, 1)
        }
        track = (samples, vertices, distance, samples[highIndex], samples[lowIndex])
    }

    private static func position(at fraction: Double, samples: [Sample], distance: Double) -> SIMD3<Float> {
        let target = min(max(fraction, 0), 1) * distance
        var lower = 0
        var upper = samples.count - 1
        while lower + 1 < upper {
            let middle = (lower + upper) / 2
            if samples[middle].distance < target {
                lower = middle
            } else {
                upper = middle
            }
        }
        let a = samples[lower]
        let b = samples[upper]
        let segment = b.distance - a.distance
        let amount = segment > 0 ? Float((target - a.distance) / segment) : 0
        return a.position + (b.position - a.position) * amount
    }

    private static func simplifiedIndices(
        _ points: [SIMD3<Double>],
        anchors: [Int],
        tolerance: Double
    ) -> [Int] {
        var kept = Set(anchors)
        var ranges = Array(zip(anchors, anchors.dropFirst()))
        let toleranceSquared = tolerance * tolerance
        while let (start, end) = ranges.popLast(), end > start {
            guard end - start > 1 else { continue }
            let a = points[start]
            let direction = points[end] - a
            let lengthSquared = simd_length_squared(direction)
            var split = start
            var maximum = toleranceSquared
            for index in (start + 1)..<end {
                let offset = points[index] - a
                let ratio = lengthSquared > 0 ? simd_dot(offset, direction) / lengthSquared : 0
                let error = simd_length_squared(offset - direction * min(max(ratio, 0), 1))
                if error > maximum {
                    maximum = error
                    split = index
                }
            }
            if split != start {
                kept.insert(split)
                ranges.append((start, split))
                ranges.append((split, end))
            }
        }
        return kept.sorted()
    }
}

private final class RouteMetalView: MTKView {
    var renderFrame: ((MTKView) -> Void)?

    override func draw(_ rect: CGRect) {
        renderFrame?(self)
    }
}

private final class RouteRenderer {
    let device: any MTLDevice
    private let queue: any MTLCommandQueue
    private let curtain: any MTLRenderPipelineState
    private let stroke: any MTLRenderPipelineState

    init(shaderBundle: Bundle) throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else { throw RenderError.unavailable }

        let library = try device.makeDefaultLibrary(bundle: shaderBundle)

        self.device = device
        self.queue = queue
        curtain = try Self.pipeline(device: device, library: library, name: "routeCurtain")
        stroke = try Self.pipeline(device: device, library: library, name: "routeStroke")
    }

    func makeTrackBuffer(_ track: [SIMD4<Float>]) throws -> any MTLBuffer {
        guard let buffer = device.makeBuffer(bytes: track, length: track.count * MemoryLayout<SIMD4<Float>>.stride) else {
            throw RenderError.unavailable
        }
        return buffer
    }

    private static func pipeline(
        device: any MTLDevice, library: any MTLLibrary, name: String
    ) throws -> any MTLRenderPipelineState {
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.label = name
        descriptor.vertexFunction = library.makeFunction(name: name + "Vertex")
        descriptor.fragmentFunction = library.makeFunction(name: name + "Fragment")
        let color = descriptor.colorAttachments[0]!
        color.pixelFormat = .bgra8Unorm
        color.isBlendingEnabled = true
        // Overlapping trail segments must not add brightness to the curtain or outline.
        color.rgbBlendOperation = .max
        color.alphaBlendOperation = .max
        color.sourceRGBBlendFactor = .one
        color.destinationRGBBlendFactor = .one
        color.sourceAlphaBlendFactor = .one
        color.destinationAlphaBlendFactor = .one
        return try device.makeRenderPipelineState(descriptor: descriptor)
    }

    fileprivate func draw(
        camera: RouteCamera, routeColor: SIMD4<Float>, points: any MTLBuffer, count: Int, in view: MTKView
    ) -> Bool {
        guard let pass = view.currentRenderPassDescriptor,
              let drawable = view.currentDrawable,
              let command = queue.makeCommandBuffer(),
              let encoder = command.makeRenderCommandEncoder(descriptor: pass) else { return false }
        var camera = camera
        var routeColor = routeColor
        encoder.setVertexBuffer(points, offset: 0, index: 0)
        encoder.setVertexBytes(&camera, length: MemoryLayout<RouteCamera>.stride, index: 1)
        encoder.setFragmentBytes(&camera, length: MemoryLayout<RouteCamera>.stride, index: 1)
        encoder.setFragmentBytes(&routeColor, length: MemoryLayout<SIMD4<Float>>.stride, index: 2)
        if camera.scene.z > 0 {
            encoder.setRenderPipelineState(curtain)
            encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: count * 2)
        }
        encoder.setRenderPipelineState(stroke)
        encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: count - 1)
        encoder.endEncoding()
        command.present(drawable)
        command.commit()
        return true
    }

    private enum RenderError: Error { case unavailable }
}

private final class ElevationFlag: UIView {
    private static let leaderHeight: CGFloat = 18

    private let arrowCenterX: CGFloat
    private let leader = CAShapeLayer()

    var anchorInsets: UIEdgeInsets {
        UIEdgeInsets(top: bounds.height, left: arrowCenterX, bottom: 0, right: bounds.width - arrowCenterX)
    }

    init(elevation: Double, isHigh: Bool) {
        let value = "\(isHigh ? "▲" : "▼")\(Int(elevation.rounded()))m"
        let font = UIFont.systemFont(ofSize: 9.5, weight: .heavy, width: .expanded)
        let text = NSAttributedString(string: value, attributes: [.font: font, .foregroundColor: UIColor.white])
        let ink = UIColor(white: 0.03, alpha: 0.96)
        let outline = NSAttributedString(
            string: value,
            attributes: [.font: font, .foregroundColor: ink, .strokeColor: ink, .strokeWidth: -20]
        )
        let inset: CGFloat = 2
        let arrow = text.attributedSubstring(from: NSRange(location: 0, length: 1))
        let arrowLine = CTLineCreateWithAttributedString(arrow as CFAttributedString)
        arrowCenterX = inset + CTLineGetBoundsWithOptions(arrowLine, .useGlyphPathBounds).midX
        let textSize = text.size()
        let size = CGSize(width: ceil(textSize.width) + 2 * inset, height: ceil(textSize.height) + 2 * inset)
        let image = UIGraphicsImageRenderer(size: size).image { _ in
            let origin = CGPoint(x: inset, y: inset)
            outline.draw(at: origin)
            text.draw(at: origin)
        }
        let height = size.height + Self.leaderHeight
        super.init(frame: CGRect(x: 0, y: 0, width: size.width, height: height))
        isUserInteractionEnabled = false
        let path = CGMutablePath()
        path.move(to: CGPoint(x: arrowCenterX, y: height))
        path.addLine(to: CGPoint(x: arrowCenterX, y: size.height))
        leader.path = path
        leader.lineWidth = 0.55
        layer.addSublayer(leader)
        addSubview(UIImageView(image: image))
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("Use init(elevation:isHigh:)") }

    func setLeaderColor(_ color: CGColor) {
        leader.strokeColor = color
    }

    func place(at point: CGPoint) {
        frame.origin = CGPoint(x: point.x - arrowCenterX, y: point.y - bounds.height)
    }
}
