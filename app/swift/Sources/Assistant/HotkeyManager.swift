import Carbon.HIToolbox
import AppKit

/// Registers global keyboard shortcuts via Carbon's `RegisterEventHotKey`.
///
/// This is a different mechanism from `NSEvent.addGlobalMonitorForEvents` /
/// `CGEventTap`: it asks the OS hotkey manager to bind one specific key
/// combination, rather than tapping the raw keystroke stream. Because of
/// that, it has never required Accessibility (or Input Monitoring) — the
/// same reason older-generation launcher/utility apps could ship global
/// hotkeys with zero permission prompts. Using it here means Quick Ask
/// keeps working across every rebuild, even with an ad-hoc signature that
/// changes hash (and would otherwise invalidate an Accessibility grant).
final class HotkeyManager {
    typealias Handler = () -> Void

    static let shared = HotkeyManager()

    private var handlers: [UInt32: Handler] = [:]
    private var hotKeyRefs: [UInt32: EventHotKeyRef] = [:]
    private var nextID: UInt32 = 1
    private var eventHandler: EventHandlerRef?
    private static let signature: OSType = 0x41504153 // "APAS"

    private init() {
        var eventType = EventTypeSpec(
            eventClass: OSType(kEventClassKeyboard),
            eventKind: UInt32(kEventHotKeyPressed)
        )
        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        InstallEventHandler(GetApplicationEventTarget(), { _, eventRef, userData in
            guard let userData, let eventRef else { return noErr }
            let mgr = Unmanaged<HotkeyManager>.fromOpaque(userData).takeUnretainedValue()
            var hkID = EventHotKeyID()
            let status = GetEventParameter(
                eventRef, EventParamName(kEventParamDirectObject), EventParamType(typeEventHotKeyID),
                nil, MemoryLayout<EventHotKeyID>.size, nil, &hkID
            )
            if status == noErr { mgr.handlers[hkID.id]?() }
            return noErr
        }, 1, &eventType, selfPtr, &eventHandler)
    }

    /// Registers a global hotkey. `modifiers` combines Carbon flags
    /// (`cmdKey`, `optionKey`, `shiftKey`, `controlKey`); `keyCode` is a
    /// virtual keycode (e.g. 49 = Space, 8 = 'C').
    @discardableResult
    func register(keyCode: UInt32, modifiers: UInt32, handler: @escaping Handler) -> Bool {
        let id = nextID
        nextID += 1
        var hotKeyRef: EventHotKeyRef?
        let hkID = EventHotKeyID(signature: Self.signature, id: id)
        let status = RegisterEventHotKey(keyCode, modifiers, hkID, GetApplicationEventTarget(), 0, &hotKeyRef)
        guard status == noErr, let ref = hotKeyRef else { return false }
        hotKeyRefs[id] = ref
        handlers[id] = handler
        return true
    }

    func unregisterAll() {
        for (_, ref) in hotKeyRefs { UnregisterEventHotKey(ref) }
        hotKeyRefs.removeAll()
        handlers.removeAll()
    }
}
