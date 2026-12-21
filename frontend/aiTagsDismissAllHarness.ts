/**
 * The fake of ``aiTagsHarness`` plus the route Dismiss all calls,
 * ``POST /suggested-tag-index/dismiss-tag`` (SPEC-ADDON-231).
 *
 * The route behaves as the spec says the server does: it keeps the named ids that the
 * tag's whole list holds, removes the tag from their candidates, and answers how many
 * files it changed. Tests hold, fail or lose the response with the switches below.
 */

import { vi } from "vitest";

import {
  buttonsLabeled,
  install,
  numberIn,
  Server,
  type Call,
} from "@/addons/intelligence/aiTagsHarness";

const fold = (s: string) => s.trim().toLowerCase();

export const DISMISS_TAG = "/suggested-tag-index/dismiss-tag";

export class DismissServer extends Server {
  /** Bodies of the Dismiss all requests that left the page, in order. */
  dismissTagSent: Array<{ tag: string; file_ids: string[] }> = [];
  /** Holds every Dismiss all request before it reaches the server. */
  dismissTagGate: Promise<void> | null = null;
  /** How many per-card Dismiss requests have left the page. */
  cardDismissSent = 0;
  /** Holds every per-card Dismiss request before it reaches the server. */
  cardDismissGate: Promise<void> | null = null;
  /** Answers with this status and changes nothing. */
  dismissTagStatus: number | null = null;
  /** The server commits and the response never arrives. */
  dismissTagLoseResponse = false;
  /** Overrides the number the server answers. */
  dismissTagAnswers: number | null = null;

  respond(call: Call): { status: number; body: unknown } {
    if (call.method === "POST" && call.path.endsWith(`/api/addons/intelligence${DISMISS_TAG}`)) {
      if (this.dismissTagStatus !== null) {
        return { status: this.dismissTagStatus, body: { detail: "failed" } };
      }
      const { tag, file_ids } = call.body as { tag: string; file_ids: string[] };
      const listed = new Set(this.idsFor(tag));
      const changed = [...new Set(file_ids)].filter((id) => listed.has(id));
      for (const id of changed) {
        const left = (this.candidates.get(id) ?? []).filter((t) => fold(t) !== fold(tag));
        this.candidates.set(id, left);
      }
      if (this.dismissTagLoseResponse) {
        this.dismissTagLoseResponse = false;
        throw new TypeError("network error");
      }
      return {
        status: 200,
        body: { status: "ok", dismissed: this.dismissTagAnswers ?? changed.length },
      };
    }
    return super.respond(call);
  }

  dismissTagCalls(): Call[] {
    return this.callsTo(DISMISS_TAG, "POST");
  }

  cardDismissCalls(): Call[] {
    return this.callsTo("/suggested-tag-index/dismiss", "POST");
  }
}

/** ``install`` plus the gates, which have to sit in front of the server's own fake. */
export function installDismiss(server: DismissServer) {
  const inner = install(server);
  const gated = vi.fn(async (input: unknown, init?: RequestInit) => {
    const url = new URL(String(input instanceof Request ? input.url : input), "http://host");
    const method = (init?.method ?? "GET").toUpperCase();
    if (method === "POST" && url.pathname.endsWith(DISMISS_TAG)) {
      const raw = init?.body;
      server.dismissTagSent.push(typeof raw === "string" ? JSON.parse(raw) : undefined!);
      if (server.dismissTagGate) await server.dismissTagGate;
    }
    if (method === "POST" && url.pathname.endsWith("/suggested-tag-index/dismiss")) {
      server.cardDismissSent += 1;
      if (server.cardDismissGate) await server.cardDismissGate;
    }
    return inner(input, init);
  });
  vi.stubGlobal("fetch", gated);
  return gated;
}

export function gate(): { promise: Promise<void>; release: () => void } {
  let release!: () => void;
  const promise = new Promise<void>((resolve) => {
    release = resolve;
  });
  return { promise, release };
}

export const DISMISS_ALL = /^[\d,]+ ?件すべて却下$/;
export const dismissAllButtons = () => buttonsLabeled(DISMISS_ALL);
export const DISMISS_CONFIRM = /^[\d,]+ ?件を却下$/;
export const RESULT = /([\d,]+) ?件を却下しました/;
export const FAILED_LINE = "却下できませんでした。何も変更されていません。";
export const RUNNING = "却下中…";

/** The number on "N 件すべて却下". */
export function dismissAllCount(): number {
  const [button] = dismissAllButtons();
  if (!button) throw new Error("no Dismiss all button on the page");
  return numberIn(button);
}

export function resultCount(text: string): number | null {
  const found = RESULT.exec(text);
  return found ? Number(found[1].replace(/,/g, "")) : null;
}
