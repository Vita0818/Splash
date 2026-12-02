import AppKit
import WebKit

@MainActor
final class DeskWindow: NSObject, NSApplicationDelegate, WKScriptMessageHandler {
    private let address: URL
    private var window: NSWindow?
    private var webView: WKWebView?

    init(address: URL) {
        self.address = address
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        configuration.userContentController.add(self, name: "chooseFolder")
        configuration.userContentController.add(self, name: "copyText")

        let web = WKWebView(frame: .zero, configuration: configuration)
        let background = NSColor(srgbRed: 18.0 / 255.0, green: 19.0 / 255.0,
                                 blue: 22.0 / 255.0, alpha: 1)
        web.underPageBackgroundColor = background
        let panel = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1000, height: 660),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered, defer: false
        )
        panel.title = "Ternion Desk"
        panel.backgroundColor = background
        panel.titlebarAppearsTransparent = true
        panel.contentMinSize = NSSize(width: 610, height: 425)
        panel.contentView = web
        panel.isReleasedWhenClosed = false
        panel.center()
        window = panel
        webView = web

        let menu = NSMenu()
        let application = NSMenuItem()
        menu.addItem(application)
        application.submenu = NSMenu(title: "Ternion Desk")
        application.submenu?.addItem(withTitle: "Quit Ternion Desk",
                                     action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        NSApp.mainMenu = menu
        web.load(URLRequest(url: address))
        panel.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    func applicationWillTerminate(_ notification: Notification) {
        webView?.configuration.userContentController.removeScriptMessageHandler(forName: "chooseFolder")
        webView?.configuration.userContentController.removeScriptMessageHandler(forName: "copyText")
    }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.frameInfo.isMainFrame,
              message.frameInfo.securityOrigin.host == address.host,
              message.frameInfo.securityOrigin.port == address.port else { return }
        if message.name == "copyText", let value = message.body as? String {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(value, forType: .string)
            return
        }
        guard message.name == "chooseFolder", let window, window.attachedSheet == nil, let webView else { return }
        let picker = NSOpenPanel()
        picker.canChooseDirectories = true
        picker.canChooseFiles = false
        picker.allowsMultipleSelection = false
        picker.prompt = "Choose Folder"
        picker.message = "Choose a model folder."
        picker.beginSheetModal(for: window) { [weak webView] response in
            let folder = response == .OK ? picker.url?.path : nil
            guard let encoded = try? JSONEncoder().encode(folder) else { return }
            let argument = String(decoding: encoded, as: UTF8.self)
            webView?.evaluateJavaScript("window.receiveModelFolder(" + argument + ")")
        }
    }
}

@main
struct TernionDeskWindow {
    @MainActor
    static func main() {
        let arguments = CommandLine.arguments
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        app.appearance = NSAppearance(named: .darkAqua)
        if let icon = Bundle.main.url(forResource: "TernionDesk", withExtension: "icns"),
           let image = NSImage(contentsOf: icon) {
            app.applicationIconImage = image
        }

        if arguments.count == 3, arguments[1] == "--error" {
            let alert = NSAlert()
            alert.messageText = "Ternion Desk could not start"
            alert.informativeText = arguments[2]
            app.activate(ignoringOtherApps: true)
            alert.runModal()
            return
        }

        guard arguments.count == 2, let address = URL(string: arguments[1]),
              address.scheme == "http", address.host == "127.0.0.1", address.port != nil,
              address.path.hasPrefix("/desk/") else { exit(EXIT_FAILURE) }
        let delegate = DeskWindow(address: address)
        app.delegate = delegate
        withExtendedLifetime(delegate) {
            app.run()
        }
    }
}
