import { afterEach, expect, it, vi } from "vitest";
import { streamChat } from "./api";

afterEach(() => vi.restoreAllMocks());

it("surfaces a conversation conflict without accepting an answer or retrying", async () => {
  const onEvent = vi.fn();
  const frames = [
    { event: "started", trace_id: "t" },
    { event: "error", message: "会话已有更新，请重试。", error_code: "CONVERSATION_CONFLICT", trace_id: "t" },
    { event: "answer", data: { answer: "stale answer" } },
  ];
  const fetcher = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(
    frames.map((frame) => `data: ${JSON.stringify(frame)}\n\n`).join(""),
    { headers: { "Content-Type": "text/event-stream" } },
  ));
  await expect(streamChat({ message: "继续", user_id: "u_demo" }, onEvent, new AbortController().signal))
    .rejects.toThrow("会话已有更新，请重试。");
  expect(fetcher).toHaveBeenCalledTimes(1);
  expect(onEvent.mock.calls.map(([event]) => event.event)).toEqual(["started"]);
});
