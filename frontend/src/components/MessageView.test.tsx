import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { MessageView } from "./MessageView";
import type { Conversation } from "../types";

describe("answer presentation", () => {
  it("links HTTPS sources while preserving legacy citations", () => {
    const conversation: Conversation = {
      id: "sources", title: "耳机", updatedAt: 0,
      messages: [{ id: "a", role: "assistant", state: "complete", content: "参考资料。", citations: [
        { chunk_id: "official", document_id: "d1", title: "官方指南", section: null, source_url: "https://helpguide.sony.net/" },
        { chunk_id: "legacy", document_id: "d2", title: "旧格式来源", section: null },
        { chunk_id: "unsafe", document_id: "d3", title: "不安全链接", section: null, source_url: "javascript:alert(1)" },
      ] }],
    };
    const html = renderToStaticMarkup(<MessageView conversation={conversation} busy={false} onConfirm={() => {}} onCancel={() => {}} />);
    expect(html).toContain('href="https://helpguide.sony.net/"');
    expect(html).toContain('rel="noopener noreferrer"');
    expect(html).toContain("旧格式来源");
    expect(html).not.toContain('href="javascript:');
  });
  it("shows the answer and source without internal timing or route metadata", () => {
    const conversation: Conversation = {
      id: "chat-1",
      title: "退货政策",
      updatedAt: 0,
      messages: [{
        id: "answer-1",
        role: "assistant",
        state: "complete",
        content: "根据退货规则，质量问题可以申请售后。",
        strategy: "multi",
        latencyMs: 4200,
        citations: [{ chunk_id: "chunk-1", document_id: "policy-1", title: "退货规则", section: null }],
      }],
    };
    const html = renderToStaticMarkup(
      <MessageView conversation={conversation} busy={false} onConfirm={() => {}} onCancel={() => {}} />,
    );
    expect(html).toContain("质量问题可以申请售后");
    expect(html).toContain("退货规则");
    expect(html).not.toContain("多跳检索");
    expect(html).not.toContain("4.2 秒");
  });
});
