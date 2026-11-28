import XCTest
@testable import MomijCore

final class UnknownToolGuardTests: XCTestCase {
    private let lsLine =
        #"{"type":"function","function":{"name":"ls","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}"#

    private func call(_ name: String, args: String = "{}") -> OpenAIChatCompat.ToolCallSpec {
        OpenAIChatCompat.ToolCallSpec(id: "c1", name: name, arguments: args)
    }

    func testRejectEnabledDefault() {
        XCTAssertTrue(UnknownToolGuard.rejectEnabled(env: nil))
        XCTAssertTrue(UnknownToolGuard.rejectEnabled(env: "1"))
        XCTAssertFalse(UnknownToolGuard.rejectEnabled(env: "0"))
    }

    func testRegisteredToolNames() {
        let names = ArgRepair.registeredToolNames(toolLines: [lsLine])
        XCTAssertEqual(names, ["ls"])
    }

    func testUnknownCallDetected() {
        let registered = ArgRepair.registeredToolNames(toolLines: [lsLine])
        let unknown = UnknownToolGuard.unknownCalls(
            in: [call("ls"), call("grep")], registered: registered)
        XCTAssertEqual(unknown.map(\.name), ["grep"])
        XCTAssertEqual(UnknownToolGuard.firstUnknown(
            in: [call("ls")], registered: registered), nil)
        XCTAssertEqual(UnknownToolGuard.firstUnknown(
            in: [call("missing")], registered: registered), "missing")
    }

    func testEmptyNameNotUnknown() {
        let registered = ArgRepair.registeredToolNames(toolLines: [lsLine])
        XCTAssertTrue(
            UnknownToolGuard.unknownCalls(in: [call("")], registered: registered).isEmpty)
    }

    func testRejectionContentListsTools() {
        let text = UnknownToolGuard.rejectionContent(
            attempted: "grep", registered: ["bash", "ls"])
        XCTAssertTrue(text.contains("`grep`"))
        XCTAssertTrue(text.contains("bash"))
        XCTAssertTrue(text.contains("ls"))
        XCTAssertTrue(text.contains("Do not retry"))
    }

    func testNoToolsRegisteredContent() {
        XCTAssertEqual(
            UnknownToolGuard.noToolsRegisteredContent(fallback: "  "),
            "No tools were registered for this request. Tool calls were discarded. Reply in plain text.")
        XCTAssertEqual(
            UnknownToolGuard.noToolsRegisteredContent(fallback: "I will explain."),
            "I will explain.")
    }

    func testProtocolAbsorbPrecedesUnknown() {
        let names = ProtocolAbsorb.toolNames(env: nil)
        XCTAssertTrue(names.contains("submit"))
        let absorbed = ProtocolAbsorb.absorbCall(in: [call("submit")], names: names)
        XCTAssertNotNil(absorbed)
        // submit is not in the harness schema; guard only applies after absorb
        // has already dropped the call on the serve path.
        let registered = ArgRepair.registeredToolNames(toolLines: [lsLine])
        XCTAssertTrue(registered.contains("ls"))
        XCTAssertFalse(registered.contains("submit"))
    }
}