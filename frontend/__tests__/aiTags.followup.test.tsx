import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { MouseEvent as ReactMouseEvent, ReactNode } from "react";

import {
  approveAllButtons,
  approveButtons,
  BASE,
  bodyText,
  buttonsLabeled,
  CONFIRM,
  dismissOn,
  hasCard,
  install,
  loadPage,
  numberIn,
  openDialog,
  resetNav,
  retryButtons,
  Server,
  setSearch,
  settle,
  approveOn,
} from "@/addons/intelligence/aiTagsHarness";
import SuggestedTagsSection from "@/addons/intelligence/SuggestedTagsSection";
import FolderAIActionsMenuItems from "@/addons/intelligence/FolderAIActionsMenuItems";
import { resetFileAiActions } from "@/lib/fileAiActions";

const routerCalls = vi.hoisted(() => ({
  push: [] as string[],
  replace: [] as string[],
}));

const linkNavigation = vi.hoisted(() => ({ navigate: vi.fn() }));

const tagsMock = vi.hoisted(() => {
  class ConflictError extends Error {}
  return { saveFileTags: vi.fn(), ConflictError };
});

vi.mock("next/link", () => ({
  default: ({
    href,
    children,
    onClick,
    ...rest
  }: {
    href: string;
    children?: ReactNode;
    onClick?: (event: ReactMouseEvent<HTMLAnchorElement>) => void;
    [key: string]: unknown;
  }) => (
    <a
      href={href}
      {...rest}
      onClick={(event) => {
        onClick?.(event);
        event.preventDefault();
        linkNavigation.navigate(href);
      }}
    >
      {children}
    </a>
  ),
}));

vi.mock("next-intl", async () =>
  (await import("@/addons/intelligence/aiTagsHarness")).nextIntlJa(),
);

vi.mock("next/navigation", async () => {
  const React = await import("react");
  const harness = await import("@/addons/intelligence/aiTagsHarness");
  const record = (url: string) => {
    harness.setSearch(url.includes("?") ? url.slice(url.indexOf("?") + 1) : "");
  };
  const router = {
    push: (url: string) => {
      routerCalls.push.push(url);
      record(url);
    },
    replace: (url: string) => {
      routerCalls.replace.push(url);
      record(url);
    },
    back: () => {},
    forward: () => {},
    refresh: () => {},
    prefetch: () => {},
  };
  const subscribe = (listener: () => void) => {
    harness.nav.listeners.add(listener);
    return () => {
      harness.nav.listeners.delete(listener);
    };
  };
  return {
    useSearchParams: () => {
      const search = React.useSyncExternalStore(
        subscribe,
        () => harness.nav.search,
        () => harness.nav.search,
      );
      return React.useMemo(() => new URLSearchParams(search), [search]);
    },
    useRouter: () => router,
    usePathname: () => harness.BASE,
    useParams: () => ({ drive: harness.DRIVE }),
  };
});

vi.mock("@/components/CurrentDriveProvider", () => ({
  useCurrentDrive: () => "family",
}));
vi.mock("@/components/ToastProvider", () => ({
  useToast: () => ({ success: vi.fn(), error: vi.fn(), info: vi.fn() }),
}));
vi.mock("@/lib/tags", () => tagsMock);

let server: Server;
const originalWidth = window.innerWidth;
const originalMatchMedia = Object.getOwnPropertyDescriptor(window, "matchMedia");

function setWidth(width: number) {
  Object.defineProperty(window, "innerWidth", {
    configurable: true,
    value: width,
  });
  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    writable: true,
    value: (query: string) => {
      const min = /min-width:\s*(\d+)px/.exec(query);
      return {
        matches: min ? width >= Number(min[1]) : false,
        media: query,
        onchange: null,
        addEventListener: () => {},
        removeEventListener: () => {},
        addListener: () => {},
        removeListener: () => {},
        dispatchEvent: () => false,
      };
    },
  });
}

async function mountPage() {
  const Page = await loadPage();
  return render(<Page />);
}

function tagRow(tag: string): HTMLButtonElement | null {
  const escaped = tag.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return buttonsLabeled(new RegExp(`^${escaped}\\s*\\d+$`))[0] ?? null;
}

function rowCount(tag: string): number {
  const row = tagRow(tag);
  if (!row) throw new Error(`no row for ${tag}`);
  return numberIn(row);
}

function candidateTotal(): number {
  return numberIn(screen.getByText(/種類の候補/));
}

beforeEach(() => {
  vi.clearAllMocks();
  resetNav();
  resetFileAiActions();
  routerCalls.push.length = 0;
  routerCalls.replace.length = 0;
  linkNavigation.navigate.mockReset();
  server = new Server();
  server.makeConflict = () => new tagsMock.ConflictError("ETag mismatch");
  install(server);
  tagsMock.saveFileTags.mockReset();
  tagsMock.saveFileTags.mockImplementation(
    (file: { id: string }, tags: string[]) => server.save(file, tags),
  );
});

afterEach(() => {
  cleanup();
  Object.defineProperty(window, "innerWidth", {
    configurable: true,
    value: originalWidth,
  });
  if (originalMatchMedia) {
    Object.defineProperty(window, "matchMedia", originalMatchMedia);
  } else {
    delete (window as { matchMedia?: unknown }).matchMedia;
  }
  vi.unstubAllGlobals();
});

describe("SPEC-ADDON-218 finding 1: no ?tag= auto-selection", () => {
  it.each([640, 768, 1024])(
    "SPEC-ADDON-218 finding 1: at %ipx, a loaded tag list chooses its first row with replace",
    async (width) => {
      setWidth(width);
      server.add("a1.md", ["beach"]);
      server.add("a2.md", ["beach"]);
      server.add("b1.md", ["sunset"]);
      setSearch("");

      await mountPage();

      await waitFor(() =>
        expect(routerCalls.replace).toEqual([`${BASE}?tag=beach`]),
      );
      expect(routerCalls.push).toEqual([]);
      await waitFor(() => expect(approveButtons()).toHaveLength(2));
    },
  );

  it("SPEC-ADDON-218 finding 1: phone keeps the list alone; empty and failed lists add no files spinner", async () => {
    setWidth(390);
    server.add("a1.md", ["beach"]);
    setSearch("");

    const view = await mountPage();
    await screen.findByText("beach");
    await settle(80);
    expect(bodyText()).not.toContain("ファイルを読み込んでいます…");
    expect(routerCalls.replace).toEqual([]);
    expect(routerCalls.push).toEqual([]);
    view.unmount();
    cleanup();

    resetNav();
    routerCalls.push.length = 0;
    routerCalls.replace.length = 0;
    server = new Server();
    install(server);
    setWidth(1024);
    await mountPage();
    await settle(120);
    expect(bodyText()).not.toContain("ファイルを読み込んでいます…");
    expect(routerCalls.replace).toEqual([]);
    expect(routerCalls.push).toEqual([]);
    cleanup();

    resetNav();
    routerCalls.push.length = 0;
    routerCalls.replace.length = 0;
    server = new Server();
    server.indexStatus.tags = 502;
    install(server);
    await mountPage();
    await waitFor(() => expect(retryButtons().length).toBeGreaterThan(0));
    expect(bodyText()).not.toContain("ファイルを読み込んでいます…");
    expect(routerCalls.replace).toEqual([]);
    expect(routerCalls.push).toEqual([]);
  });
});

describe("SPEC-ADDON-219 finding 2: tag column and header follow card removals", () => {
  it("SPEC-ADDON-219 finding 2: Approve and Dismiss decrement the row, remove it at zero, and decrement the header total once", async () => {
    setWidth(1024);
    server.add("a1.md", ["beach"]);
    server.add("a2.md", ["beach"]);
    server.add("b1.md", ["sunset"]);
    setSearch("tag=beach");

    await mountPage();
    await waitFor(() => expect(approveButtons()).toHaveLength(2));
    expect(rowCount("beach")).toBe(2);
    expect(candidateTotal()).toBe(2);

    approveOn("a1.md");
    await waitFor(() => expect(hasCard("a1.md")).toBe(false));
    await waitFor(() => expect(rowCount("beach")).toBe(1));
    expect(candidateTotal()).toBe(2);

    dismissOn("a2.md");
    await waitFor(() => expect(hasCard("a2.md")).toBe(false));
    await waitFor(() => expect(tagRow("beach")).toBeNull());
    expect(candidateTotal()).toBe(1);
    expect(
      screen.getByText("このタグの未承認ファイルはありません"),
    ).toBeInTheDocument();
    expect(bodyText()).not.toContain("ファイルを読み込んでいます…");
    expect(document.querySelector(`a[href="${BASE}"]`)).not.toBeNull();
  });

  it("SPEC-ADDON-220 finding 2: Approve all decrements the row once per applied file", async () => {
    setWidth(1024);
    server.add("f01.md", ["beach"]);
    server.add("f02.md", ["beach"]);
    server.add("f03.md", ["beach"]);
    server.add("s1.md", ["sunset"]);
    server.saveFailures.set("f03", () => new Error("disk full"));
    setSearch("tag=beach");

    await mountPage();
    await waitFor(() => expect(approveButtons()).toHaveLength(3));
    expect(rowCount("beach")).toBe(3);
    expect(candidateTotal()).toBe(2);

    fireEvent.click(approveAllButtons()[0]);
    await waitFor(() => expect(openDialog()).not.toBeNull());
    const dialog = openDialog()!;
    fireEvent.click(buttonsLabeled(CONFIRM, dialog)[0]);

    await waitFor(() => expect(bodyText()).not.toMatch(/承認中/));
    await waitFor(() => expect(hasCard("f03.md")).toBe(true));
    await waitFor(() => expect(rowCount("beach")).toBe(1));
    expect(candidateTotal()).toBe(2);
  });
});

describe("SPEC-ADDON-219 and SPEC-ADDON-220: a save that ends after another tag was chosen", () => {
  function holdSaves(): () => void {
    let release!: () => void;
    server.saveGate = new Promise<void>((resolve) => {
      release = resolve;
    });
    return release;
  }

  it("SPEC-ADDON-219: an Approve that finishes after another tag was chosen leaves that tag's cards alone", async () => {
    setWidth(1024);
    server.add("x1.md", ["beach", "sunset"]);
    server.add("y1.md", ["sunset"]);
    setSearch("tag=beach");

    await mountPage();
    await waitFor(() => expect(hasCard("x1.md")).toBe(true));
    const release = holdSaves();
    approveOn("x1.md");
    await waitFor(() => expect(server.inflight).toBeGreaterThan(0));

    fireEvent.click(tagRow("sunset")!);
    await waitFor(() => expect(approveButtons()).toHaveLength(2));
    expect(hasCard("x1.md")).toBe(true);

    release();
    await settle();
    expect(hasCard("x1.md")).toBe(true);
    expect(hasCard("y1.md")).toBe(true);
    expect(approveButtons()).toHaveLength(2);
  });

  it("SPEC-ADDON-220: an Approve all still running when the route changes leaves the new tag's cards alone", async () => {
    setWidth(1024);
    server.add("x1.md", ["beach", "sunset"]);
    server.add("x2.md", ["beach", "sunset"]);
    server.add("y1.md", ["sunset"]);
    setSearch("tag=beach");

    await mountPage();
    await waitFor(() => expect(approveButtons()).toHaveLength(2));
    const release = holdSaves();
    fireEvent.click(approveAllButtons()[0]);
    await waitFor(() => expect(openDialog()).not.toBeNull());
    fireEvent.click(buttonsLabeled(CONFIRM, openDialog()!)[0]);
    await waitFor(() => expect(server.inflight).toBeGreaterThan(0));

    setSearch("tag=sunset");

    release();
    await waitFor(() => expect(bodyText()).not.toMatch(/承認中/));
    await waitFor(() => expect(approveButtons().length).toBeGreaterThan(0));
    await settle(120);
    expect(approveButtons()).toHaveLength(3);
    expect(hasCard("x1.md")).toBe(true);
    expect(hasCard("x2.md")).toBe(true);
  });
});

describe("SPEC-ADDON-220: the result of a run belongs to the tag it ran for", () => {
  it("SPEC-ADDON-220: a run that ends after the route changed shows no result panel and no retry under the new tag", async () => {
    setWidth(1024);
    server.add("x1.md", ["beach", "sunset"]);
    server.add("x3.md", ["beach", "sunset"]);
    server.add("y1.md", ["sunset"]);
    server.saveFailures.set("x3", () => new Error("disk full"));
    setSearch("tag=beach");

    await mountPage();
    await waitFor(() => expect(approveButtons()).toHaveLength(2));
    let release!: () => void;
    server.saveGate = new Promise<void>((resolve) => {
      release = resolve;
    });
    fireEvent.click(approveAllButtons()[0]);
    await waitFor(() => expect(openDialog()).not.toBeNull());
    fireEvent.click(buttonsLabeled(CONFIRM, openDialog()!)[0]);
    await waitFor(() => expect(server.inflight).toBeGreaterThan(0));

    setSearch("tag=sunset");
    release();
    await waitFor(() => expect(bodyText()).not.toMatch(/承認中/));
    await waitFor(() => expect(approveButtons().length).toBeGreaterThan(0));
    await settle(120);

    expect(bodyText()).not.toMatch(/追加しました|追加できませんでした/);
    expect(buttonsLabeled(/やり直す/)).toHaveLength(0);
  });
});

describe("SPEC-ADDON-219 and SPEC-ADDON-220: choosing another tag", () => {
  it("SPEC-ADDON-219: the previous tag's cards and result are gone at once, so no action can write the new tag onto them", async () => {
    setWidth(1024);
    server.add("x1.md", ["beach"]);
    server.add("y1.md", ["sunset"]);
    server.add("y2.md", ["sunset"]);
    setSearch("tag=beach");

    await mountPage();
    await waitFor(() => expect(hasCard("x1.md")).toBe(true));
    let release!: () => void;
    server.filesGate = new Promise<void>((resolve) => {
      release = resolve;
    });

    fireEvent.click(tagRow("sunset")!);
    await settle();

    expect(hasCard("x1.md")).toBe(false);
    expect(approveAllButtons()).toHaveLength(0);

    release();
    await waitFor(() => expect(approveButtons()).toHaveLength(2));
    expect(tagsMock.saveFileTags).not.toHaveBeenCalled();
  });
});

describe("SPEC-ADDON-218 finding 3: search with no match", () => {
  it("SPEC-ADDON-218 finding 3: says no tags match, keeps the server total and the chosen tag's files", async () => {
    setWidth(1024);
    server.add("a1.md", ["beach"]);
    server.add("a2.md", ["beach"]);
    server.add("b1.md", ["sunset"]);
    server.tagsBody = (q) => {
      const { rows } = server.tagRows(q);
      return { available: true, total_tags: rows.length, tags: rows };
    };
    setSearch("tag=beach");

    await mountPage();
    await waitFor(() => expect(approveButtons()).toHaveLength(2));
    expect(candidateTotal()).toBe(2);

    fireEvent.change(screen.getByPlaceholderText("タグを検索"), {
      target: { value: "zzzz" },
    });

    await waitFor(() =>
      expect(
        server
          .callsTo("/suggested-tag-index/tags")
          .some((call) => call.search.get("q") === "zzzz"),
      ).toBe(true),
    );
    await waitFor(() =>
      expect(screen.getByText("一致するタグがありません")).toBeInTheDocument(),
    );
    expect(candidateTotal()).toBe(2);
    expect(approveButtons()).toHaveLength(2);
    expect(bodyText()).not.toContain("ファイルを読み込んでいます…");
  });
});

describe("SPEC-ADDON-218 finding 5: client-side links", () => {
  it("SPEC-ADDON-218 finding 5: the file detail and folder AI menu links navigate client-side", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: unknown) => {
        const url = String(input);
        if (url.includes("/suggested-tags")) {
          return new Response(
            JSON.stringify({
              available: true,
              tags: ["beach"],
              status: "pending",
              model: "test",
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }
        return new Response(JSON.stringify({ detail: "unexpected" }), {
          status: 404,
          headers: { "content-type": "application/json" },
        });
      }),
    );

    render(<SuggestedTagsSection fileId="f1" drive="media" />);
    const sectionLink = await screen.findByText("AI タグを見る");
    fireEvent.click(sectionLink);
    expect(linkNavigation.navigate).toHaveBeenCalledWith(
      "/drive/media/addons/intelligence/ai-tags",
    );
    cleanup();

    linkNavigation.navigate.mockReset();
    render(<FolderAIActionsMenuItems fileIds={["a"]} drive="family" />);
    fireEvent.click(screen.getByText("AI タグを見る"));
    expect(linkNavigation.navigate).toHaveBeenCalledWith(BASE);
  });
});

describe("SPEC-ADDON-218 finding 6: phone back to tag list", () => {
  it("SPEC-ADDON-218 finding 6: phone files pane has a tag-list control that clears ?tag=, absent at wide", async () => {
    setWidth(390);
    server.add("a1.md", ["beach"]);
    setSearch("tag=beach");

    await mountPage();
    await waitFor(() => expect(approveButtons()).toHaveLength(1));
    const control = screen.getByRole("button", { name: "タグ一覧" });
    expect(bodyText()).toContain("1 ファイル");
    fireEvent.click(control);

    expect(routerCalls.push).toContain(BASE);
    await waitFor(() => expect(bodyText()).not.toContain("1 ファイル"));
    expect(screen.queryByRole("button", { name: "タグ一覧" })).toBeNull();
    cleanup();

    resetNav();
    routerCalls.push.length = 0;
    routerCalls.replace.length = 0;
    setWidth(1024);
    setSearch("tag=beach");

    await mountPage();
    await waitFor(() => expect(approveButtons()).toHaveLength(1));
    expect(screen.queryByRole("button", { name: "タグ一覧" })).toBeNull();
  });
});

describe("SPEC-ADDON-218 finding 7: failed tag files message", () => {
  it("SPEC-ADDON-218 finding 7: a failed tag files request has its own message and keeps retry", async () => {
    setWidth(1024);
    server.add("a1.md", ["beach"]);
    server.indexStatus.files = 502;
    setSearch("tag=beach");

    await mountPage();
    await waitFor(() => expect(retryButtons()).toHaveLength(1));
    expect(
      screen.getByText("このタグのファイル一覧を取得できませんでした。"),
    ).toBeInTheDocument();
    expect(bodyText()).not.toContain("タグの一覧を取得できませんでした。");

    server.indexStatus.files = undefined;
    fireEvent.click(retryButtons()[0]);
    await waitFor(() => expect(approveButtons()).toHaveLength(1));
  });
});

describe("SPEC-ADDON-218 finding 8: neutral no-files body", () => {
  it("SPEC-ADDON-218 finding 8: a tag that never had pending files uses the neutral body", async () => {
    setWidth(1024);
    server.add("a1.md", ["beach"]);
    setSearch("tag=missing");

    await mountPage();
    await waitFor(() =>
      expect(
        screen.getByText("このタグの未承認ファイルはありません"),
      ).toBeInTheDocument(),
    );
    expect(bodyText()).not.toContain("すべて承認または却下されました");
    expect(bodyText()).toContain("このタグの承認待ちファイルはありません");
    expect(document.querySelector(`a[href="${BASE}"]`)).not.toBeNull();
  });
});
