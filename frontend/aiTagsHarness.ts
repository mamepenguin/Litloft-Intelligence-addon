/**
 * A fake of everything the AI tags page talks to, at the `fetch` boundary:
 * the addon's tag index routes, the core listing and the core file read.
 * `saveFileTags` is mocked by the test file; this module supplies its behaviour.
 */

import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import * as React from "react";
import { fireEvent, waitFor } from "@testing-library/react";
import { vi } from "vitest";

export const DRIVE = "family";
export const BASE = `/drive/${DRIVE}/addons/intelligence/ai-tags`;

export interface CoreFile {
  id: string;
  filename: string;
  title: string;
  mime_type: string;
  drive: string;
  file_type: string;
  folder_path: string;
  description: string;
  thumbnail_url: string;
  has_thumbnail: boolean;
  file_size: number;
  duration: number | null;
  liked_at: string | null;
  is_favorite: boolean;
  tags: string[];
  subtitles: unknown[];
  deleted_at: string | null;
  missing_since: string | null;
  created_at: string;
  updated_at: string;
}

export interface Call {
  method: string;
  path: string;
  search: URLSearchParams;
  headers: Headers;
  body: unknown;
}

export function coreFile(
  name: string,
  tags: string[] = [],
  mime = "text/markdown",
): CoreFile {
  const id = name.replace(/\.[^.]+$/, "");
  return {
    id,
    filename: name,
    title: name,
    mime_type: mime,
    drive: DRIVE,
    file_type: mime.startsWith("image/") ? "image" : "document",
    folder_path: "notes",
    description: "",
    thumbnail_url: "",
    has_thumbnail: false,
    file_size: 10,
    duration: null,
    liked_at: null,
    is_favorite: false,
    tags,
    subtitles: [],
    deleted_at: null,
    missing_since: null,
    created_at: "2026-04-01T00:00:00Z",
    updated_at: "2026-04-01T00:00:00Z",
  };
}

const fold = (s: string) => s.trim().toLowerCase();

export class Server {
  files = new Map<string, CoreFile>();
  candidates = new Map<string, string[]>();
  /** Files the index still lists although the core already holds the tag. */
  staleApplied = new Set<string>();
  /** Files the core listing leaves out, as trashed or missing files are. */
  hiddenFromListing = new Set<string>();
  calls: Call[] = [];

  indexStatus: Partial<Record<"tags" | "files", number>> = {};
  available = true;
  tagsBody: ((q: string | null) => unknown) | null = null;
  listingFailures: number[] = [];
  dismissFailures = new Set<string>();

  /** A gate every `saveFileTags` waits on, when a test wants to hold saves. */
  saveGate: Promise<void> | null = null;
  /** A gate the ids request waits on, when a test wants to hold it. */
  filesGate: Promise<void> | null = null;
  saveFailures = new Map<string, () => Error>();
  conflictOnce = new Map<string, string>();
  alwaysConflict = new Set<string>();
  saveLies = new Set<string>();
  rewriteTagCase = new Map<string, string>();
  inflight = 0;
  maxInflight = 0;
  saves: Array<{ id: string; tags: string[]; argc: number }> = [];
  makeConflict: () => Error = () => new Error("conflict");

  add(name: string, candidates: string[], tags: string[] = [], mime = "text/markdown") {
    const file = coreFile(name, tags, mime);
    this.files.set(file.id, file);
    this.candidates.set(file.id, candidates);
    return file;
  }

  pendingTags(id: string): string[] {
    const file = this.files.get(id);
    const have = new Set((file?.tags ?? []).map(fold));
    return (this.candidates.get(id) ?? []).filter(
      (t) => this.staleApplied.has(id) || !have.has(fold(t)),
    );
  }

  idsFor(tag: string): string[] {
    return [...this.files.keys()]
      .filter((id) => this.pendingTags(id).some((t) => fold(t) === fold(tag)))
      .sort();
  }

  tagRows(q: string | null) {
    const counts = new Map<string, number>();
    for (const id of this.files.keys()) {
      for (const tag of new Set(this.pendingTags(id).map(fold))) {
        counts.set(tag, (counts.get(tag) ?? 0) + 1);
      }
    }
    const rows = [...counts.entries()]
      .filter(([tag]) => !q || tag.includes(fold(q)))
      .map(([tag, count]) => ({ tag, count }))
      .sort((a, b) => b.count - a.count || a.tag.localeCompare(b.tag));
    return { rows: rows.slice(0, 1000), total: counts.size };
  }

  respond(call: Call): { status: number; body: unknown } {
    const { path, method } = call;
    const addon = "/api/addons/intelligence/suggested-tag-index";
    if (method === "GET" && path === `${addon}/tags`) {
      const status = this.indexStatus.tags ?? 200;
      if (status !== 200) return { status, body: { detail: "failed" } };
      if (!this.available) return { status: 200, body: { available: false } };
      const q = call.search.get("q");
      if (this.tagsBody) return { status: 200, body: this.tagsBody(q) };
      const { rows, total } = this.tagRows(q);
      return {
        status: 200,
        body: { available: true, total_tags: total, tags: rows },
      };
    }
    if (method === "GET" && path === `${addon}/files`) {
      const status = this.indexStatus.files ?? 200;
      if (status !== 200) return { status, body: { detail: "failed" } };
      if (!this.available) return { status: 200, body: { available: false } };
      const tag = call.search.get("tag") ?? "";
      const all = this.idsFor(tag);
      return {
        status: 200,
        body: { available: true, tag, total: all.length, file_ids: all.slice(0, 10000) },
      };
    }
    if (method === "POST" && path === `${addon}/dismiss`) {
      const { file_id, tag } = call.body as { file_id: string; tag: string };
      if (this.dismissFailures.has(file_id)) {
        return { status: 500, body: { detail: "boom" } };
      }
      const left = (this.candidates.get(file_id) ?? []).filter((t) => fold(t) !== fold(tag));
      this.candidates.set(file_id, left);
      return { status: 200, body: { status: "ok" } };
    }
    if (method === "POST" && path === `/api/drives/${DRIVE}/files/query`) {
      const failure = this.listingFailures.shift();
      if (failure) return { status: failure, body: { detail: "failed" } };
      const wanted = new Set((call.body as { file_ids: string[] }).file_ids);
      const page = Number(call.search.get("page") ?? "1");
      const limit = Number(call.search.get("limit") ?? "30");
      const found = [...wanted]
        .filter((id) => this.files.has(id) && !this.hiddenFromListing.has(id))
        .map((id) => this.files.get(id)!)
        .sort((a, b) => (a.title < b.title ? -1 : a.title > b.title ? 1 : 0));
      return {
        status: 200,
        body: {
          data: found.slice((page - 1) * limit, page * limit),
          meta: { total: found.length, page, limit },
        },
      };
    }
    const read = /^\/api\/files\/([^/]+)$/.exec(path);
    if (method === "GET" && read) {
      const file = this.files.get(read[1]);
      return file
        ? { status: 200, body: file }
        : { status: 404, body: { detail: "Not found" } };
    }
    return { status: 404, body: { detail: `unhandled ${method} ${path}` } };
  }

  /** What `saveFileTags(file, tags)` does in this world. */
  async save(file: { id: string }, tags: string[], argc = 2): Promise<void> {
    this.saves.push({ id: file.id, tags: [...tags], argc });
    this.inflight += 1;
    this.maxInflight = Math.max(this.maxInflight, this.inflight);
    try {
      if (this.saveGate) await this.saveGate;
      const failure = this.saveFailures.get(file.id);
      if (failure) throw failure();
      const stored = this.files.get(file.id)!;
      const lateEdit = this.conflictOnce.get(file.id);
      if (lateEdit) {
        this.conflictOnce.delete(file.id);
        stored.tags = [...stored.tags, lateEdit];
        throw this.makeConflict();
      }
      if (this.alwaysConflict.has(file.id)) throw this.makeConflict();
      if (this.saveLies.has(file.id)) return;
      const recased = this.rewriteTagCase.get(file.id);
      stored.tags = recased
        ? tags.map((t) => (fold(t) === fold(recased) ? recased : t))
        : [...tags];
    } finally {
      this.inflight -= 1;
    }
  }

  writes(): Call[] {
    return this.calls.filter(
      (c) => c.method !== "GET" && !c.path.endsWith("/files/query"),
    );
  }

  callsTo(suffix: string, method = "GET"): Call[] {
    return this.calls.filter((c) => c.method === method && c.path.endsWith(suffix));
  }
}

export function install(server: Server) {
  const stub = vi.fn(async (input: unknown, init?: RequestInit) => {
    const url = new URL(String(input instanceof Request ? input.url : input), "http://host");
    const raw = init?.body;
    const call: Call = {
      method: (init?.method ?? "GET").toUpperCase(),
      path: url.pathname,
      search: url.searchParams,
      headers: new Headers(init?.headers),
      body: typeof raw === "string" ? JSON.parse(raw) : undefined,
    };
    server.calls.push(call);
    if (server.filesGate && call.path.endsWith("/suggested-tag-index/files")) {
      await server.filesGate;
    }
    const { status, body } = server.respond(call);
    return new Response(JSON.stringify(body), {
      status,
      headers: { "content-type": "application/json" },
    });
  });
  vi.stubGlobal("fetch", stub);
  return stub;
}

export function nextIntlJa() {
  const root = [
    resolve(process.cwd(), "../addons/intelligence"),
    resolve(process.cwd(), "addons/intelligence"),
  ].find((candidate) => existsSync(resolve(candidate, "manifest.json")))!;
  const read = (path: string) => JSON.parse(readFileSync(path, "utf-8"));
  const merge = (a: Record<string, unknown>, b: Record<string, unknown>) => {
    const out: Record<string, unknown> = { ...a };
    for (const [k, v] of Object.entries(b)) {
      const cur = out[k];
      out[k] =
        typeof v === "object" && v !== null && typeof cur === "object" && cur !== null
          ? merge(cur as Record<string, unknown>, v as Record<string, unknown>)
          : v;
    }
    return out;
  };
  const messages = merge(
    read(resolve(process.cwd(), "src/messages/ja.json")),
    read(resolve(root, "frontend/messages/ja.json")),
  );
  const lookup = (path: string): unknown =>
    path
      .split(".")
      .reduce<unknown>(
        (tree, part) =>
          typeof tree === "object" && tree !== null
            ? (tree as Record<string, unknown>)[part]
            : undefined,
        messages,
      );
  return {
    useTranslations: (namespace?: string) => (key: string, values?: Record<string, unknown>) => {
      const found = lookup(namespace ? `${namespace}.${key}` : key);
      const text = typeof found === "string" ? found : key;
      return values
        ? Object.entries(values).reduce(
            (out, [name, value]) => out.replace(`{${name}}`, String(value)),
            text,
          )
        : text;
    },
    useLocale: () => "ja",
    NextIntlClientProvider: ({ children }: { children: unknown }) => children,
  };
}

export const jaMessage = (path: string): string => {
  const t = nextIntlJa().useTranslations();
  return t(path);
};

export const nav = {
  search: "",
  listeners: new Set<() => void>(),
  pushed: [] as string[],
};

export function setSearch(search: string) {
  nav.search = search.replace(/^\?/, "");
  nav.listeners.forEach((listener) => listener());
}

export function resetNav() {
  nav.pushed = [];
  nav.search = "";
}

export function navigationMock() {
  const go = (url: string) => {
    nav.pushed.push(url);
    setSearch(url.includes("?") ? url.slice(url.indexOf("?") + 1) : "");
  };
  const router = {
    push: go,
    replace: go,
    back: () => {},
    forward: () => {},
    refresh: () => {},
    prefetch: () => {},
  };
  const subscribe = (listener: () => void) => {
    nav.listeners.add(listener);
    return () => {
      nav.listeners.delete(listener);
    };
  };
  return {
    useSearchParams: () => {
      const search = React.useSyncExternalStore(subscribe, () => nav.search, () => nav.search);
      return React.useMemo(() => new URLSearchParams(search), [search]);
    },
    useRouter: () => router,
    usePathname: () => BASE,
    useParams: () => ({ drive: DRIVE }),
  };
}

const text = (el: Element) => (el.textContent ?? "").replace(/\s+/g, " ").trim();

export function buttonsLabeled(label: string | RegExp, root: ParentNode = document) {
  return [...root.querySelectorAll("button")].filter((b) =>
    typeof label === "string" ? text(b) === label : label.test(text(b)),
  ) as HTMLButtonElement[];
}

export const approveButtons = () => buttonsLabeled("承認");
export const dismissButtons = () => buttonsLabeled("却下");
export const APPROVE_ALL = /^[\d,]+ ?件すべて承認$/;
export const approveAllButtons = () => buttonsLabeled(APPROVE_ALL);
export const CONFIRM = /^[\d,]+ ?件を承認$/;

export function numberIn(el: Element): number {
  return Number(/([\d,]+)/.exec(text(el))![1].replace(/,/g, ""));
}

/** The number on "N 件すべて承認", which the page keeps equal to the ids it holds. */
export function heldCount(): number {
  const [button] = approveAllButtons();
  if (!button) throw new Error("no Approve all button on the page");
  return numberIn(button);
}

export function cardOf(name: string): HTMLElement {
  const hits = [...document.querySelectorAll("*")].filter(
    (el) => el.children.length === 0 && text(el) === name,
  );
  for (const hit of hits) {
    let el: HTMLElement | null = hit as HTMLElement;
    while (el && buttonsLabeled("承認", el).length === 0) el = el.parentElement;
    if (el && buttonsLabeled("承認", el).length === 1) return el;
  }
  throw new Error(`no card for ${name}`);
}

export const hasCard = (name: string) => {
  try {
    cardOf(name);
    return true;
  } catch {
    return false;
  }
};

export const cardNames = (names: string[]) => names.filter(hasCard);

export function approveOn(name: string) {
  fireEvent.click(buttonsLabeled("承認", cardOf(name))[0]);
}

export function dismissOn(name: string) {
  fireEvent.click(buttonsLabeled("却下", cardOf(name))[0]);
}

export const bodyText = () => text(document.body);

export async function settle(ms = 60) {
  await new Promise((r) => setTimeout(r, ms));
  await waitFor(() => {});
}

export function openDialog(): HTMLElement | null {
  return document.querySelector('[role="dialog"], [role="alertdialog"]');
}

export const retryButtons = () => buttonsLabeled(/再読み込み|再試行|リトライ/);

const PAGE_MODULE = "@/addons/intelligence/pages/ai-tags";

/** Loaded inside each test, so a missing page fails that test and not the whole file. */
export async function loadPage(): Promise<React.ComponentType> {
  return (await import(/* @vite-ignore */ PAGE_MODULE)).default;
}
