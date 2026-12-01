import { afterEach, describe, expect, it, vi } from "vitest";
import { closeTicket, startProcessing, loadReviewQueue, submitDecision, SupportApiError } from "./support";
import type { Ticket } from "./support";

afterEach(() => vi.unstubAllGlobals());

describe("human review transport", () => {
  it("uses staff-only processing and closure endpoints with explicit simulation amount", async () => {
    const fetcher = vi.fn().mockImplementation(() => Promise.resolve(new Response(JSON.stringify({ status: "closed" }))));
    vi.stubGlobal("fetch", fetcher);
    const ticket = { ticket_id: "tkt_0123456789abcdef", version: 3 } as Ticket;
    const signal = new AbortController().signal;
    await startProcessing("fixture", ticket, " 开始处理 ", signal);
    await closeTicket("fixture", ticket, "simulated_refund", " 模拟完成 ", 5000, signal);
    expect(fetcher.mock.calls[0]![0]).toContain("/processing");
    expect(fetcher.mock.calls[1]![0]).toContain("/close");
    expect(JSON.parse(fetcher.mock.calls[1]![1].body)).toEqual({ expected_version: 3, resolution: "simulated_refund", summary: "模拟完成", amount_cents: 5000 });
  });
  it("sends the displayed ticket version and public reason using staff authentication", async () => {
    const fetcher = vi.fn().mockResolvedValue(new Response(JSON.stringify({ status: "approved" })));
    vi.stubGlobal("fetch", fetcher);
    await submitDecision("staff-fixture", { ticket_id: "tkt_0123456789abcdef", version: 3 } as Ticket, "approve", " 同意后续人工处理 ", new AbortController().signal);
    const [url, options] = fetcher.mock.calls[0]!;
    expect(url).toContain("/admin/support/tickets/tkt_0123456789abcdef/decision");
    expect(options.headers["x-admin-token"]).toBe("staff-fixture");
    expect(JSON.parse(options.body)).toEqual({ expected_version: 3, decision: "approve", reason: "同意后续人工处理" });
  });

  it("preserves conflict status so the desk can refresh instead of overwriting", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({ message: "申请已变化" }), { status: 409 })));
    await expect(loadReviewQueue("fixture", new AbortController().signal)).rejects.toMatchObject({ status: 409, message: "申请已变化" });
  });

  it("rejects missing staff authorization", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("unauthorized", { status: 401 })));
    await expect(loadReviewQueue("", new AbortController().signal)).rejects.toBeInstanceOf(SupportApiError);
  });
});
