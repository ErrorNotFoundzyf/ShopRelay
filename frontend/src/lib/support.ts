export type TicketStatus = "requested" | "needs_information" | "approved" | "rejected" | "cancelled" | "processing" | "closed";
export type Decision = "request_information" | "approve" | "reject";
export interface Ticket {
  ticket_id: string;
  user_id: string;
  order_id: string;
  product_model: string;
  description: string;
  desired_resolution: "return" | "refund" | "repair" | "help";
  status: TicketStatus;
  version: number;
  outcome?: null | { reference_id: string; resolution: "assistance" | "simulated_refund"; summary: string; amount_cents: number | null; simulated: boolean; actor_id: string };
  created_at: string;
  updated_at: string;
  diagnostic_snapshot: null | { device_os: string | null; connection_type: string | null; attempted_steps: { code: string; evidence: { quote: string } }[] };
  events: { version: number; actor_type: "customer" | "staff"; actor_id: string; comment: string; to_status: TicketStatus; created_at: string }[];
}
export const statusLabels: Record<TicketStatus, string> = { requested: "待审核", needs_information: "待补充资料", approved: "审核通过", rejected: "审核未通过", cancelled: "已撤回", processing: "人工处理中", closed: "已结单" };
export const requestLabels = { return: "希望退货", refund: "希望退款", repair: "希望维修", help: "请人工协助" };
const API_BASE = import.meta.env.VITE_API_BASE ?? "";

export class SupportApiError extends Error {
  constructor(message: string, public status: number) { super(message); }
}

async function request<T>(token: string, path: string, signal: AbortSignal, body?: unknown): Promise<T> {
  const response = await fetch(`${API_BASE}/api/v1/admin/support/tickets${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers: { "x-admin-token": token, ...(body === undefined ? {} : { "Content-Type": "application/json" }) },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }), signal,
  });
  if (!response.ok) {
    const failure = await response.json().catch(() => ({}));
    throw new SupportApiError(failure.message || `请求失败（${response.status}）`, response.status);
  }
  return response.json() as Promise<T>;
}

export function loadReviewQueue(token: string, signal: AbortSignal) {
  return request<Ticket[]>(token, "", signal);
}

export function submitDecision(token: string, ticket: Ticket, decision: Decision, reason: string, signal: AbortSignal) {
  return request<Ticket>(token, `/${encodeURIComponent(ticket.ticket_id)}/decision`, signal, { expected_version: ticket.version, decision, reason: reason.trim() });
}

export function startProcessing(token: string, ticket: Ticket, note: string, signal: AbortSignal) {
  return request<Ticket>(token, `/${encodeURIComponent(ticket.ticket_id)}/processing`, signal, { expected_version: ticket.version, note: note.trim() });
}
export function closeTicket(token: string, ticket: Ticket, resolution: "assistance" | "simulated_refund", summary: string, amount: number | null, signal: AbortSignal) {
  return request<Ticket>(token, `/${encodeURIComponent(ticket.ticket_id)}/close`, signal, { expected_version: ticket.version, resolution, summary: summary.trim(), amount_cents: amount });
}
