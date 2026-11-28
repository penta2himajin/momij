import Foundation

/// Reject tool calls whose `name` is not in the request's registered tool
/// schema before they reach the client harness (which rejects them anyway
/// and invites retry loops).
///
/// Protocol tools (`ProtocolAbsorb`) are handled earlier; this guard only
/// sees names that would be forwarded as normal `tool_calls`.
public enum UnknownToolGuard {
    /// Default **on**. Set `MOMIJ_UNKNOWN_TOOL=0` to restore passthrough
    /// (unknown names reach the harness — legacy behavior).
    public static func rejectEnabled(
        env: String? = ProcessInfo.processInfo.environment["MOMIJ_UNKNOWN_TOOL"]
    ) -> Bool {
        env != "0"
    }

    /// Parsed calls whose name is non-empty but absent from `registered`.
    public static func unknownCalls(
        in calls: [OpenAIChatCompat.ToolCallSpec], registered: Set<String>
    ) -> [OpenAIChatCompat.ToolCallSpec] {
        calls.filter { !$0.name.isEmpty && !registered.contains($0.name) }
    }

    public static func firstUnknown(
        in calls: [OpenAIChatCompat.ToolCallSpec], registered: Set<String>
    ) -> String? {
        unknownCalls(in: calls, registered: registered).first?.name
    }

    /// User-visible assistant content after rejecting an unknown tool name.
    public static func rejectionContent(attempted: String, registered: Set<String>) -> String {
        let list = registered.sorted().joined(separator: ", ")
        let toolsLine = list.isEmpty ? "(none registered)" : list
        return """
        The tool `\(attempted)` is not available in this request. Registered tools: \(toolsLine). Do not retry that name. Continue in plain text or call one of the registered tools.
        """
    }

    /// When the request carried no `tools` field, parsed markup calls cannot
    /// be executed — drop them with a clear stop.
    public static func noToolsRegisteredContent(fallback cleaned: String) -> String {
        let trimmed = cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty { return trimmed }
        return "No tools were registered for this request. Tool calls were discarded. Reply in plain text."
    }
}