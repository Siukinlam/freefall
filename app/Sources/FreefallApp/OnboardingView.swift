import FreefallClient
import FreefallCore
import SwiftUI

/// One page per permission, then pick a model, a dry run, and "Say hi".
/// 540 x 470, hidden title bar.
struct OnboardingView: View {
    enum Page: Int, CaseIterable { case microphone, screen, accessibility, model, tryIt, sayHi }

    @ObservedObject var state: AppState
    @StateObject var perms = PermissionsModel()
    @State var page: Page = .microphone
    @State var replied = false
    @State var keyDraft = KeychainDraft()
    var finish: () -> Void = {}

    /// `page` and `replied` set the initial values of the matching @State, so the
    /// screenshot mode (`--shot onboarding*`) can open a specific onboarding page.
    init(state: AppState, page: Page = .microphone, replied: Bool = false, finish: @escaping () -> Void = {}) {
        self.state = state
        _page = State(initialValue: page)
        _replied = State(initialValue: replied)
        self.finish = finish
    }

    var body: some View {
        VStack(spacing: 0) {
            art.frame(height: page == .sayHi ? 260 : page == .model ? 160 : 200).clipped()
            VStack(alignment: .leading, spacing: 0) {
                progress.padding(.bottom, 14)
                content
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 32)
            .padding(.top, 18)
            .padding(.bottom, 22)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .frame(width: 540, height: 470)
        .background(P.surface)
        .ignoresSafeArea()
        .animation(Theme.Motion.soft, value: page)
        .onAppear { perms.poll() }
        .onDisappear { perms.stopPolling() }
        .task(id: grantedPage) {
            guard let page = grantedPage else { return }
            let shouldAdvance = await PermissionAdvance.afterDelay(from: page, delay: {
                try await Task.sleep(for: .milliseconds(600))
            }, current: { grantedPage })
            if shouldAdvance { next() }
        }
    }

    var granted: Bool {
        switch page {
        case .microphone: return perms.microphone
        case .screen: return perms.screen
        case .accessibility: return perms.accessibility
        case .model, .tryIt, .sayHi: return false
        }
    }

    var grantedPage: Page? { granted ? page : nil }

    func next() {
        if let n = Page(rawValue: page.rawValue + 1) { page = n }
    }

    var progress: some View {
        HStack(spacing: 10) {
            HStack(spacing: 4) {
                ForEach(Page.allCases, id: \.self) { p in
                    Capsule()
                        .fill(p == page ? P.canopy : p.rawValue < page.rawValue ? P.canopy.opacity(0.5) : P.hairlineStrong)
                        .frame(width: 16, height: 3)
                }
            }
            Text("Step \(page.rawValue + 1) of \(Page.allCases.count)").font(T.caption).foregroundStyle(P.ink3)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Step \(page.rawValue + 1) of \(Page.allCases.count)")
    }

    struct Copy { let title, body, pane, waiting: String }
    var copy: Copy {
        switch page {
        case .microphone:
            return Copy(title: "Let Freefall hear you", body: "Freefall listens only while you hold the talk keys. Audio goes to the model you pick and nowhere else.",
                        pane: "Privacy_Microphone", waiting: "Waiting for Microphone")
        case .screen:
            return Copy(title: "Let Freefall see your screen", body: "Freefall looks at your screen only while a task runs, so it knows where to click. Frames go to the model you pick and nowhere else.",
                        pane: "Privacy_ScreenCapture", waiting: "Waiting for Screen Recording")
        case .accessibility:
            return Copy(title: "Let Freefall use your apps", body: "Accessibility lets Freefall press buttons and type for you, and stop the moment you touch the mouse or keyboard.",
                        pane: "Privacy_Accessibility", waiting: "Waiting for Accessibility")
        case .model:
            return Copy(title: "Pick a model", body: "Any provider works. Your key goes to the login Keychain and is handed only to the brain Freefall starts on this Mac.",
                        pane: "", waiting: "")
        case .tryIt:
            return Copy(title: "Try a dry run", body: "Freefall looks at your screen and plans its steps. Dry run: it draws where it would act and clicks nothing.",
                        pane: "", waiting: "")
        case .sayHi:
            return Copy(title: "Say hi", body: "Hold the two keys and say hello. Let go when you are done.", pane: "", waiting: "")
        }
    }

    @ViewBuilder var content: some View {
        let c = copy
        Text(c.title).font(T.display).tracking(-0.4).foregroundStyle(P.ink).padding(.bottom, 8)
        Text(c.body).font(T.body).foregroundStyle(P.ink2).lineLimit(2).fixedSize(horizontal: false, vertical: true)
            .padding(.bottom, page == .model ? 12 : 18)
        if page == .model {
            modelPicker
        } else if page == .tryIt {
            tryIt
        } else if page == .sayHi {
            HStack(spacing: 8) {
                keycap("control", "⌃", lit: state.listening)
                Text("+").font(T.body).foregroundStyle(P.ink3)
                keycap(nil, "space", lit: state.listening, wide: true)
            }
            .padding(.bottom, 16)
            HStack(spacing: 10) {
                Button(replied ? "Start using Freefall" : "Start using Freefall") {
                    state.onboarded = true
                    finish()
                }
                .buttonStyle(PrimaryButton())
                Button("Skip for now") { state.onboarded = true; finish() }.buttonStyle(LinkButton())
            }
        } else {
            HStack(spacing: 10) {
                Button("Open System Settings") { PermissionsModel.open(c.pane) }.buttonStyle(PrimaryButton())
                Button("Not now") { next() }.buttonStyle(SecondaryButton())
            }
            .padding(.bottom, 14)
            HStack(spacing: 6) {
                if granted {
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(P.landed).font(.system(size: 12))
                    Text("Done").font(T.callout).foregroundStyle(P.ink2)
                } else {
                    ProgressView().controlSize(.mini)
                    Text(c.waiting).font(T.callout).foregroundStyle(P.ink2)
                }
            }
        }
    }

    // MARK: - Pick a model

    var chosen: BrainLaunch.Provider { BrainLaunch.provider(named: state.provider) }
    var hasKey: Bool { chosen.keyAccount.map { KeychainStore.has(account: $0) } ?? true }

    @ViewBuilder var modelPicker: some View {
        HStack(spacing: 8) {
            Picker("", selection: Binding(get: { chosen.name }, set: { name in
                state.provider = name
                state.model = BrainLaunch.provider(named: name).defaultModel
                keyDraft = KeychainDraft()
            })) {
                ForEach(BrainLaunch.providers, id: \.name) { Text($0.name).tag($0.name) }
            }
            .labelsHidden().frame(width: 130)
            .accessibilityLabel("Provider")
            TextField("Model", text: $state.model).font(T.mono).textFieldStyle(.roundedBorder)
                .accessibilityLabel("Model")
        }
        .padding(.bottom, 8)
        if let account = chosen.keyAccount {
            HStack(spacing: 8) {
                if hasKey && !keyDraft.replacing {
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(P.landed).font(.system(size: 12))
                    Text("\(account) saved in Keychain").font(T.callout).foregroundStyle(P.ink2)
                    Spacer()
                    Button("Replace") { keyDraft.beginReplacement() }.buttonStyle(LinkButton())
                } else {
                    SecureField("Paste your \(chosen.name) key", text: $keyDraft.value).textFieldStyle(.roundedBorder)
                        .onSubmit(saveKey)
                    Button("Save", action: saveKey).buttonStyle(SecondaryButton()).disabled(!keyDraft.canSave)
                }
            }
            .padding(.bottom, 6)
        }
        if keyDraft.saveFailed {
            Text("Could not save to Keychain. Try again.").font(T.caption).foregroundStyle(P.cutaway)
        }
        Text(chosen.keyHint).font(T.caption).foregroundStyle(P.ink3).padding(.bottom, 12)
        HStack(spacing: 10) {
            Button("Continue") { next() }.buttonStyle(PrimaryButton())
            if !hasKey {
                Button("Use the Demo model") {
                    state.provider = "Demo"
                    state.model = "demo"
                }.buttonStyle(LinkButton())
            }
        }
    }

    func saveKey() {
        guard let account = chosen.keyAccount else { return }
        if keyDraft.save(using: { KeychainStore.save($0, account: account) }) {
            state.brainSettingsChanged()
        }
    }

    // MARK: - Dry run

    @ViewBuilder var tryIt: some View {
        HStack(spacing: 6) {
            switch state.demo {
            case .idle:
                Image(systemName: "eye").foregroundStyle(P.ink3).font(.system(size: 12))
                Text("Model: \(state.providerSpec)").font(T.callout).foregroundStyle(P.ink2).lineLimit(1)
            case .running:
                ProgressView().controlSize(.mini)
                Text(state.brainNote ?? (state.status == .connected ? "Planning on your screen" : "Connecting"))
                    .font(T.callout).foregroundStyle(P.ink2).lineLimit(1)
            case .done(let n, let said):
                Image(systemName: "checkmark.circle.fill").foregroundStyle(P.landed).font(.system(size: 12))
                Text((said.isEmpty ? "" : "\u{201C}\(said)\u{201D}\n") + "Planned \(n) step\(n == 1 ? "" : "s"). Nothing was clicked or typed.")
                    .font(T.callout).foregroundStyle(P.ink2).lineLimit(3)
            case .failed(let why):
                Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(P.cutaway).font(.system(size: 12))
                Text(why).font(T.callout).foregroundStyle(P.ink2).lineLimit(2).textSelection(.enabled)
            }
        }
        .frame(minHeight: 34, alignment: .topLeading)
        .padding(.bottom, 12)
        HStack(spacing: 10) {
            if case .done = state.demo {
                Button("Continue") { next() }.buttonStyle(PrimaryButton())
                Button("Run again") { state.runDemo() }.buttonStyle(SecondaryButton())
            } else {
                Button("Run a dry run") { state.runDemo() }.buttonStyle(PrimaryButton())
                    .disabled(state.demo == .running)
                Button("Skip") { next() }.buttonStyle(SecondaryButton())
            }
        }
    }

    func keycap(_ small: String?, _ main: String, lit: Bool, wide: Bool = false) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            if let small { Text(small).font(.system(size: 8)).foregroundStyle(P.ink3) }
            Text(main).font(.system(size: wide ? 13 : 15, weight: .medium)).foregroundStyle(P.ink)
        }
        .padding(.horizontal, 8)
        .frame(width: wide ? 96 : 50, height: 34, alignment: wide ? .leading : .center)
        .background(RoundedRectangle(cornerRadius: Theme.Radius.keycap).fill(P.surface))
        .overlay(RoundedRectangle(cornerRadius: Theme.Radius.keycap).stroke(lit ? P.canopy : P.hairlineStrong, lineWidth: lit ? 1.5 : 1))
    }

    // MARK: - Art

    struct Chip { let name: String; let x: CGFloat; let y: CGFloat }
    static let chips = [Chip(name: "OpenRouter", x: -175, y: -16), Chip(name: "OpenAI", x: -90, y: 20),
                        Chip(name: "Local", x: -65, y: -54), Chip(name: "DeepSeek", x: 65, y: -54),
                        Chip(name: "Anthropic", x: 175, y: -16), Chip(name: "Gemini", x: 90, y: 20)]

    func providerChip(_ name: String, x: CGFloat, y: CGFloat) -> some View {
        let on = name == chosen.name
        return Text(name).font(.system(size: 12, weight: .semibold)).foregroundStyle(Color.black.opacity(0.75))
            .padding(.horizontal, 12).frame(height: 28)
            .background(Capsule().fill(Color.white.opacity(on ? 1 : 0.7)))
            .overlay(Capsule().stroke(on ? P.canopy : Color.clear, lineWidth: 2))
            .offset(x: x, y: y)
    }

    @ViewBuilder var art: some View {
        ZStack {
            Theme.Gradient.altitude
            switch page {
            case .microphone:
                ZStack {
                    ForEach(0..<3) { i in
                        Circle().stroke(P.canopy.opacity(0.35 - Double(i) * 0.1), lineWidth: 2)
                            .frame(width: 70 + CGFloat(i) * 34, height: 70 + CGFloat(i) * 34)
                    }
                    BuddyView(state: .listening, micLevel: 0.5).scaleEffect(2.2)
                }
            case .screen:
                ZStack {
                    RoundedRectangle(cornerRadius: 8).fill(.white.opacity(0.85))
                        .frame(width: 180, height: 110)
                        .overlay(VStack(alignment: .leading, spacing: 7) {
                            ForEach(0..<4) { i in Capsule().fill(Color.black.opacity(0.12)).frame(width: CGFloat([120, 140, 90, 130][i]), height: 5) }
                        }.padding(.top, 14), alignment: .top)
                        .shadow(color: .black.opacity(0.15), radius: 10, y: 6)
                    CornerBrackets().stroke(P.canopy, lineWidth: 2).frame(width: 206, height: 136)
                    BuddyView(state: .idle).scaleEffect(1.6).offset(x: 94, y: 52)
                }
            case .accessibility:
                ZStack {
                    Text("Search").font(.system(size: 13, weight: .semibold)).foregroundStyle(.black.opacity(0.8))
                        .padding(.horizontal, 14).frame(height: 30)
                        .background(RoundedRectangle(cornerRadius: 8).fill(.white))
                        .shadow(color: .black.opacity(0.12), radius: 6, y: 3)
                    Circle().stroke(P.canopy, lineWidth: 2).frame(width: 40, height: 40).offset(x: 34, y: 14).opacity(0.6)
                    BuddyView(state: .working).scaleEffect(1.6).offset(x: 34 + 13 * 1.6 - 4, y: 14 + 13 * 1.6 - 4)
                }
            case .model:
                ZStack {
                    ForEach(Self.chips, id: \.name) { chip in providerChip(chip.name, x: chip.x, y: chip.y) }
                    BuddyView(state: .thinking).scaleEffect(1.8).offset(y: 50)
                }
            case .tryIt:
                ZStack {
                    RoundedRectangle(cornerRadius: 8).fill(.white.opacity(0.85))
                        .frame(width: 200, height: 120)
                        .shadow(color: .black.opacity(0.15), radius: 10, y: 6)
                    Circle().stroke(P.canopy, style: StrokeStyle(lineWidth: 2, dash: [4, 3])).frame(width: 40, height: 40)
                        .offset(x: 40, y: 10)
                    Text("DRY RUN").font(.system(size: 10, weight: .bold)).tracking(1).foregroundStyle(P.canopy)
                        .offset(x: -54, y: -42)
                    BuddyView(state: .working).scaleEffect(1.6).offset(x: 40 + 18, y: 10 + 18)
                }
            case .sayHi:
                ZStack {
                    ForEach(0..<2) { i in
                        Circle().stroke(P.canopy.opacity(0.3 - Double(i) * 0.12), lineWidth: 2)
                            .frame(width: 96 + CGFloat(i) * 40, height: 96 + CGFloat(i) * 40)
                    }
                    BuddyView(state: .listening, micLevel: 0.4).scaleEffect(2.4)
                    if replied {
                        Text("Hi. I'm here when you need me.")
                            .font(T.bubble).foregroundStyle(P.ink)
                            .padding(.vertical, 9).padding(.horizontal, 12)
                            .floatingSurface(Capsule(), material: .regularMaterial)
                            .fixedSize()
                            .offset(x: 150, y: -6)
                    }
                }
            }
        }
        .environment(\.colorScheme, .light)
        .accessibilityHidden(true)
    }
}

struct CornerBrackets: Shape {
    func path(in r: CGRect) -> Path {
        var p = Path()
        let l: CGFloat = 16
        for (c, dx, dy) in [(CGPoint(x: r.minX, y: r.minY), 1.0, 1.0), (CGPoint(x: r.maxX, y: r.minY), -1.0, 1.0),
                            (CGPoint(x: r.minX, y: r.maxY), 1.0, -1.0), (CGPoint(x: r.maxX, y: r.maxY), -1.0, -1.0)]
        {
            p.move(to: CGPoint(x: c.x + l * dx, y: c.y))
            p.addLine(to: c)
            p.addLine(to: CGPoint(x: c.x, y: c.y + l * dy))
        }
        return p
    }
}
