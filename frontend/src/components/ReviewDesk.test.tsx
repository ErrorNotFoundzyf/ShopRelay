import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import ReviewDesk from "./ReviewDesk";

it("requires explicit staff authentication before rendering queue data or decisions", () => {
  const html = renderToStaticMarkup(<ReviewDesk />);
  expect(html).toContain('type="password"');
  expect(html).toContain('for="staff-token"');
  expect(html).toContain("验证并查看申请");
  expect(html).not.toContain("批准进入后续处理");
  expect(html).not.toContain("ORD72001");
});
