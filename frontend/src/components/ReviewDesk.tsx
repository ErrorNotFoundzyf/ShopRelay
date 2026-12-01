import { useEffect, useRef, useState } from "react";
import { ArrowLeft, LockKeyhole, LogOut, RefreshCw } from "lucide-react";
import { closeTicket, startProcessing, loadReviewQueue, requestLabels, statusLabels, submitDecision, SupportApiError } from "../lib/support";
import type { Decision, Ticket } from "../lib/support";
import "./ReviewDesk.css";

function dateLabel(value: string) {
  const utc = /Z$|[+-]\d\d:\d\d$/.test(value) ? value : `${value}Z`;
  return new Date(utc).toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false });
}

export default function ReviewDesk() {
  const [tokenInput, setTokenInput] = useState("");
  const [token, setToken] = useState("");
  const [tickets, setTickets] = useState<Ticket[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [reason, setReason] = useState("");
  const [resolution, setResolution] = useState<"assistance" | "simulated_refund">("assistance");
  const [amount, setAmount] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);
  const selected = tickets.find((item) => item.ticket_id === selectedId);
  const waiting = tickets.filter((item) => item.status === "requested").length;

  function logout() {
    controller.current?.abort();
    setToken(""); setTokenInput(""); setTickets([]); setSelectedId(null); setReason(""); setError(""); setNotice(""); setBusy(false);
  }

  async function refresh(credential: string) {
    controller.current?.abort();
    const active = new AbortController(); controller.current = active;
    setBusy(true); setError("");
    try {
      const rows = await loadReviewQueue(credential, active.signal);
      if (active.signal.aborted) return;
      setTickets(rows); setToken(credential); setTokenInput("");
      setSelectedId((id) => rows.some((item) => item.ticket_id === id) ? id : rows[0]?.ticket_id ?? null);
    } catch (failure) {
      if (!active.signal.aborted) {
        if (failure instanceof SupportApiError && failure.status === 401) { setToken(""); setTickets([]); setSelectedId(null); }
        setError(failure instanceof Error ? failure.message : "暂时无法读取申请。");
      }
    } finally { if (!active.signal.aborted) setBusy(false); }
  }

  async function decide(decision: Decision | "start_processing" | "close_ticket") {
    if (!selected || busy || !reason.trim()) return;
    const active = new AbortController(); controller.current = active;
    setBusy(true); setError(""); setNotice("");
    try {
      const updated = decision === "start_processing"
        ? await startProcessing(token, selected, reason, active.signal)
        : decision === "close_ticket"
          ? await closeTicket(token, selected, resolution, reason, resolution === "simulated_refund" ? Number(amount) : null, active.signal)
          : await submitDecision(token, selected, decision, reason, active.signal);
      if (active.signal.aborted) return;
      setTickets((rows) => rows.map((item) => item.ticket_id === updated.ticket_id ? updated : item));
      setReason(""); setNotice("处理记录已保存，用户可以查询最新状态。");
    } catch (failure) {
      if (!active.signal.aborted) {
        if (failure instanceof SupportApiError && failure.status === 409) {
          await refresh(token);
          setError("申请已被更新，已刷新最新内容。请重新核对后处理。");
        } else if (failure instanceof SupportApiError && failure.status === 401) { logout(); setError("管理凭证已失效，请重新验证。"); }
        else setError(failure instanceof Error ? failure.message : "提交失败，请刷新后重试。");
      }
    } finally { if (!active.signal.aborted) setBusy(false); }
  }

  return <div className="review-desk">
    <header className="review-header"><a href="#" className="review-back"><ArrowLeft size={16} />返回客服对话</a><span>SUPPORT DESK <b>/ WH-CH720N</b></span>{token ? <button onClick={logout}><LogOut size={16} />退出审核</button> : <span className="review-private"><LockKeyhole size={14} />工作人员入口</span>}</header>
    <div className="review-masthead"><div><p className="review-eyebrow">故障受理 · 人工决定</p><h1>每一次处理，都有依据。</h1><p>核对用户的购买记录与故障描述，再作出审核决定。</p></div>{token && <div className="review-count"><strong>{waiting.toString().padStart(2, "0")}</strong><span>待审核申请</span></div>}</div>
    {error && <div role="alert" className="review-alert">{error}</div>}
    {notice && <div role="status" className="review-notice">{notice}</div>}
    {!token ? <form className="review-login" onSubmit={(event) => { event.preventDefault(); if (tokenInput.trim() && !busy) void refresh(tokenInput.trim()); }}><LockKeyhole size={24} /><h2>进入人工审核工作台</h2><p>使用工作人员管理凭证验证身份。离开页面或退出后需要重新验证。</p><label htmlFor="staff-token">管理凭证</label><input id="staff-token" type="password" value={tokenInput} onChange={(event) => setTokenInput(event.target.value)} autoComplete="off" required /><button className="review-primary" disabled={busy || !tokenInput.trim()}>{busy ? "验证中…" : "验证并查看申请"}</button></form>
      : <div className="review-workspace"><aside className="review-queue"><div className="review-section-title"><h2>申请列表 <small>{tickets.length}</small></h2><button aria-label="刷新申请列表" disabled={busy} onClick={() => void refresh(token)}><RefreshCw size={16} /></button></div>{!tickets.length && <p className="review-empty">当前没有申请。用户确认提交后，工单会出现在这里。</p>}<div className="review-queue-items">{tickets.map((item) => <button className={`review-queue-item ${item.ticket_id === selectedId ? "selected" : ""}`} key={item.ticket_id} disabled={busy} onClick={() => { setSelectedId(item.ticket_id); setReason(""); setNotice(""); setResolution("assistance"); setAmount(""); }}><div><span className={`review-status ${item.status}`}>{statusLabels[item.status]}</span><time>{dateLabel(item.updated_at)}</time></div><strong>{item.order_id}</strong><p>{item.description}</p><small>{requestLabels[item.desired_resolution]} · {item.ticket_id}</small></button>)}</div></aside>
        <main className="review-detail" aria-label="申请详情">{selected ? <><div className="review-detail-heading"><p className="review-eyebrow">APPLICATION / {selected.ticket_id}</p><h2>{selected.product_model} 故障售后申请</h2><span className={`review-status ${selected.status}`}>{statusLabels[selected.status]}</span></div><dl className="review-facts"><div><dt>订单</dt><dd>{selected.order_id}</dd></div><div><dt>用户</dt><dd>{selected.user_id}</dd></div><div><dt>处理诉求</dt><dd>{requestLabels[selected.desired_resolution]}</dd></div><div><dt>提交时间</dt><dd>{dateLabel(selected.created_at)}</dd></div></dl><section className="review-block"><h3>故障描述</h3><p>{selected.description}</p></section><section className="review-block"><h3>用户报告的排障记录</h3>{selected.diagnostic_snapshot ? <><p>{selected.diagnostic_snapshot.device_os ?? "系统未提供"} · {selected.diagnostic_snapshot.connection_type === "bluetooth" ? "蓝牙" : selected.diagnostic_snapshot.connection_type === "wired" ? "有线" : "连接方式未提供"}</p>{selected.diagnostic_snapshot.attempted_steps.length ? <ul>{selected.diagnostic_snapshot.attempted_steps.map((step) => <li key={step.code}>{step.evidence.quote}</li>)}</ul> : <p className="review-muted">未报告已尝试步骤。</p>}</> : <p className="review-muted">用户直接发起申请，未附排障记录。</p>}<small>这些信息来自用户报告，供人工核对，不代表硬件确诊。</small></section><section className="review-block"><h3>处理记录</h3><ol className="review-timeline">{selected.events.map((event) => <li key={event.version}><div><b>{event.actor_type === "staff" ? "人工审核" : "用户"}</b><time>{dateLabel(event.created_at)}</time><span>{statusLabels[event.to_status]}</span></div><p>{event.comment}</p></li>)}</ol></section>{selected.status === "requested" ? <section className="review-decision"><h3>作出审核决定</h3><label htmlFor="review-reason">处理说明（必填，用户可见）</label><textarea id="review-reason" maxLength={1000} value={reason} onChange={(event) => setReason(event.target.value)} placeholder="说明需要补充什么，或批准、拒绝的具体原因。" rows={4} disabled={busy} /><p>批准表示申请进入后续处理，不会自动退款、维修或创建物流。</p><div><button disabled={busy || !reason.trim()} onClick={() => void decide("request_information")}>要求补充资料</button><button disabled={busy || !reason.trim()} onClick={() => void decide("reject")}>拒绝申请</button><button className="review-primary" disabled={busy || !reason.trim()} onClick={() => void decide("approve")}>{busy ? "保存中…" : "批准进入后续处理"}</button></div></section> : <>{selected.status === "approved" || selected.status === "processing" ? <section className="review-decision"><h3>{selected.status === "approved" ? "开始人工处理" : "记录处理结果并结单"}</h3><label htmlFor="completion-note">{selected.status === "approved" ? "处理说明（用户可见）" : "最终处理结果（必填，用户可见）"}</label><textarea id="completion-note" value={reason} onChange={(event) => setReason(event.target.value)} maxLength={1000} rows={4} disabled={busy} />{selected.status === "processing" && <><label htmlFor="resolution-kind">结单方式</label><select id="resolution-kind" value={resolution} onChange={(event) => setResolution(event.target.value as "assistance" | "simulated_refund")} disabled={busy}><option value="assistance">人工协助处理结果</option><option value="simulated_refund">模拟退款（无真实资金流转）</option></select>{resolution === "simulated_refund" && <><label htmlFor="simulation-amount">模拟金额（分，必须由人工填写）</label><input id="simulation-amount" type="number" min="1" step="1" value={amount} onChange={(event) => setAmount(event.target.value)} disabled={busy} /><p>只创建模拟结果，不调用支付接口，不表示真实到账。</p></>}</>}<div><button className="review-primary" disabled={busy || !reason.trim() || (selected.status === "processing" && resolution === "simulated_refund" && (!Number.isInteger(Number(amount)) || Number(amount) <= 0))} onClick={() => void decide(selected.status === "approved" ? "start_processing" : "close_ticket")}>{selected.status === "approved" ? "开始处理" : resolution === "simulated_refund" ? "模拟退款并结单" : "保存结果并结单"}</button></div></section> : <div className="review-resolution">{selected.status === "needs_information" ? "正在等待用户补充。收到补充后，申请会重新进入待审核。" : selected.status === "closed" ? "申请已结单，最终处理记录已保存。" : "该申请已结束。"}</div>}{selected.outcome && <section className="review-block"><h3>{selected.outcome.simulated ? "模拟退款结果（无真实资金流转）" : "最终处理结果"}</h3><p>{selected.outcome.summary}</p><p>结果编号：{selected.outcome.reference_id}</p>{selected.outcome.simulated && <p>模拟金额：{selected.outcome.amount_cents} 分。仅为模拟记录，不表示实际到账。</p>}</section>}</>}</> : <div className="review-empty">选择一条申请开始审核。</div>}</main></div>}
  </div>;
}
