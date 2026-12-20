/**
 * SPEC-ADDON-218: the AI tags page, tag list and the files behind one tag.
 * Invariants I5, I13 and I16 of SPEC-ADDON-218 to 220.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";

import {
  approveAllButtons,
  approveButtons,
  buttonsLabeled,
  cardNames,
  heldCount,
  install,
  loadPage,
  resetNav,
  retryButtons,
  Server,
  setSearch,
  settle,
  bodyText,
} from "@/addons/intelligence/aiTagsHarness";

const tagsMock = vi.hoisted(() => {
  class ConflictError extends Error {}
  return { saveFileTags: vi.fn(), ConflictError };
});

vi.mock("@/lib/tags", () => tagsMock);
vi.mock("next-intl", async () => (await import("@/addons/intelligence/aiTagsHarness")).nextIntlJa());
vi.mock("next/navigation", async () =>
  (await import("@/addons/intelligence/aiTagsHarness")).navigationMock(),
);
vi.mock("@/components/CurrentDriveProvider", () => ({ useCurrentDrive: () => "family" }));
vi.mock("@/components/ToastProvider", () => ({
  useToast: () => ({ success: vi.fn(), error: vi.fn(), info: vi.fn() }),
}));


let server: Server;

async function mount() {
  const Page = await loadPage();
  return render(<Page />);
}

beforeEach(() => {
  resetNav();
  server = new Server();
  install(server);
  tagsMock.saveFileTags.mockReset();
  tagsMock.saveFileTags.mockImplementation((file: { id: string }, tags: string[]) =>
    server.save(file, tags),
  );
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const order = (names: string[]) =>
  names
    .map((n) => screen.getByText(n))
    .sort((a, b) => (a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1))
    .map((el) => el.textContent);

function seedThree() {
  server.add("n1.md", ["beach", "sunset"]);
  server.add("n2.md", ["beach", "sunset"]);
  server.add("n3.md", ["beach"]);
  server.add("n4.md", ["zeta"]);
  server.add("n5.md", ["zeta"]);
}

describe("SPEC-ADDON-218 the tag list", () => {
  it("asks the addon for the current drive's tags and lists them most files first, then by name", async () => {
    seedThree();

    await mount();

    await screen.findByText("beach");
    expect(order(["beach", "sunset", "zeta"])).toEqual(["beach", "sunset", "zeta"]);
    const [first] = server.callsTo("/suggested-tag-index/tags");
    expect(first.headers.get("X-Lit-Drive")).toBe("family");
    expect(first.search.get("q") ?? "").toBe("");
  });

  it("I5: opening the page and choosing a tag write nothing", async () => {
    seedThree();
    setSearch("tag=beach");

    await mount();

    await waitFor(() => expect(approveButtons()).toHaveLength(3));
    expect(server.writes()).toEqual([]);
    expect(tagsMock.saveFileTags).not.toHaveBeenCalled();
  });

  it("choosing a tag asks for that tag's file ids and lists those files", async () => {
    seedThree();
    await mount();

    fireEvent.click(await screen.findByText("sunset"));

    await waitFor(() => expect(approveButtons()).toHaveLength(2));
    const asked = server.callsTo("/suggested-tag-index/files");
    expect(asked.map((c) => c.search.get("tag"))).toContain("sunset");
    expect(asked[0].headers.get("X-Lit-Drive")).toBe("family");
    expect(cardNames(["n1.md", "n2.md", "n3.md"])).toEqual(["n1.md", "n2.md"]);
    expect(server.writes()).toEqual([]);
  });

  it("I16: the search box sends its text to the server, debounced, and shows what comes back", async () => {
    seedThree();
    await mount();
    await screen.findByText("beach");
    const box = screen.getByPlaceholderText("タグを検索");

    fireEvent.change(box, { target: { value: "z" } });
    fireEvent.change(box, { target: { value: "zet" } });

    await waitFor(() =>
      expect(
        server.callsTo("/suggested-tag-index/tags").some((c) => c.search.get("q") === "zet"),
      ).toBe(true),
    );
    await waitFor(() => expect(screen.queryByText("beach")).toBeNull());
    expect(screen.getByText("zeta")).toBeInTheDocument();
    expect(
      server.callsTo("/suggested-tag-index/tags").some((c) => c.search.get("q") === "z"),
    ).toBe(false);
  });

  it("I16: with more tags than the list holds, says how many are shown of how many exist", async () => {
    const word = (i: number) =>
      String.fromCharCode(
        97 + (Math.floor(i / 676) % 26),
        97 + (Math.floor(i / 26) % 26),
        97 + (i % 26),
      );
    server.tagsBody = () => ({
      available: true,
      total_tags: 1234,
      tags: Array.from({ length: 1000 }, (_, i) => ({ tag: word(i), count: 1 })),
    });

    await mount();

    await screen.findByText("aaa");
    expect(bodyText()).toMatch(/1,?000/);
    expect(bodyText()).toMatch(/1,?234/);
  });

  it("a list that holds every tag makes no claim about a cut-off", async () => {
    server.tagsBody = () => ({
      available: true,
      total_tags: 3,
      tags: [
        { tag: "aa", count: 3 },
        { tag: "bb", count: 2 },
        { tag: "cc", count: 1 },
      ],
    });

    await mount();

    await screen.findByText("aa");
    expect(bodyText()).not.toMatch(/1,?000/);
  });
});

describe("SPEC-ADDON-218 one tag's files", () => {
  const names = (n: number) => Array.from({ length: n }, (_, i) => `b${String(i).padStart(3, "0")}.md`);

  it("lists the files through the core listing, 60 a page, by title, and counts the ids it holds", async () => {
    for (const name of names(130)) server.add(name, ["beach"]);
    setSearch("tag=beach");

    await mount();

    await waitFor(() => expect(approveButtons()).toHaveLength(60));
    const [listing] = server.calls.filter((c) => c.path === "/api/drives/family/files/query");
    expect(listing.search.get("limit")).toBe("60");
    expect(listing.search.get("sort")).toBe("title");
    expect(listing.search.get("order")).toBe("asc");
    expect(listing.search.get("page")).toBe("1");
    expect((listing.body as { file_ids: string[] }).file_ids.sort()).toEqual(
      names(130).map((n) => n.replace(".md", "")),
    );
    expect(heldCount()).toBe(130);
    expect(bodyText()).toMatch(/1\s*\/\s*3/);

    fireEvent.click(buttonsLabeled("次へ")[0]);
    await waitFor(() => expect(cardNames(["b060.md"])).toEqual(["b060.md"]));
    expect(approveButtons()).toHaveLength(60);
    expect(
      server.calls.filter((c) => c.path === "/api/drives/family/files/query").pop()!.search.get("page"),
    ).toBe("2");
  });

  it("shows the number of ids held and not the total the listing reports", async () => {
    server.add("c1.md", ["beach"]);
    server.add("c2.md", ["beach"]);
    server.add("c3.md", ["beach"]);
    server.hiddenFromListing.add("c3");
    setSearch("tag=beach");

    await mount();

    await waitFor(() => expect(approveButtons()).toHaveLength(2));
    expect(cardNames(["c1.md", "c2.md", "c3.md"])).toEqual(["c1.md", "c2.md"]);
    expect(heldCount()).toBe(3);
  });

  it("a tag with no remaining files says so, links back to the list and lists nothing", async () => {
    server.add("d1.md", ["beach"]);
    setSearch("tag=typed-by-hand");

    await mount();

    await waitFor(() =>
      expect(server.callsTo("/suggested-tag-index/files").length).toBeGreaterThan(0),
    );
    await waitFor(() => expect(document.querySelector(`a[href$="/ai-tags"]`)).not.toBeNull());
    expect(approveButtons()).toHaveLength(0);
    expect(approveAllButtons()).toHaveLength(0);
    expect(server.calls.filter((c) => c.path === "/api/drives/family/files/query")).toEqual([]);
  });

  it("a failed first listing shows an inline error with a retry, and the retry lists the files", async () => {
    server.add("e1.md", ["beach"]);
    server.add("e2.md", ["beach"]);
    server.listingFailures = [500];
    setSearch("tag=beach");

    await mount();

    await waitFor(() => expect(retryButtons()).toHaveLength(1));
    expect(approveButtons()).toHaveLength(0);
    expect(heldCount()).toBe(2);

    fireEvent.click(retryButtons()[0]);

    await waitFor(() => expect(approveButtons()).toHaveLength(2));
    expect(heldCount()).toBe(2);
  });

  it("a failed later page keeps the count and its retry fetches that page again", async () => {
    for (const name of names(70)) server.add(name, ["beach"]);
    setSearch("tag=beach");
    await mount();
    await waitFor(() => expect(approveButtons()).toHaveLength(60));

    server.listingFailures = [500];
    fireEvent.click(buttonsLabeled("次へ")[0]);

    await waitFor(() => expect(retryButtons()).toHaveLength(1));
    expect(heldCount()).toBe(70);
    fireEvent.click(retryButtons()[0]);
    await waitFor(() => expect(cardNames(["b069.md"])).toEqual(["b069.md"]));
    expect(heldCount()).toBe(70);
  });
});

describe("SPEC-ADDON-218 states of the index", () => {
  it("I13: with auto tags off, shows a disabled state that is neither the list nor the empty message", async () => {
    server.available = false;
    server.add("g1.md", ["beach"]);
    await mount();
    await settle(150);
    const disabled = bodyText();
    cleanup();

    server.available = true;
    server.candidates.set("g1", []);
    await mount();
    await settle(150);
    const nothingPending = bodyText();

    expect(disabled).not.toBe(nothingPending);
    expect(disabled).not.toContain("beach");
  });

  it("I13: a locked drive shows a link to unlock and no retry", async () => {
    server.indexStatus.tags = 403;
    await mount();

    await waitFor(() => expect(document.querySelector('a[href*="unlock"]')).not.toBeNull());
    expect(retryButtons()).toHaveLength(0);
  });

  it("I13: a drive whose policy is off is told apart from a lock and from a failure", async () => {
    server.indexStatus.tags = 404;
    await mount();

    await waitFor(() => expect(server.callsTo("/suggested-tag-index/tags")).toHaveLength(1));
    await settle(150);
    expect(document.querySelector('a[href*="unlock"]')).toBeNull();
    expect(retryButtons()).toHaveLength(0);
    expect(approveAllButtons()).toHaveLength(0);
  });

  it("I13: the locked, unavailable, failed and disabled states each read differently", async () => {
    const texts: string[] = [];
    for (const state of ["locked", "unavailable", "failed", "off"] as const) {
      server = new Server();
      install(server);
      server.add("z1.md", ["beach"]);
      if (state === "locked") server.indexStatus.tags = 403;
      if (state === "unavailable") server.indexStatus.tags = 404;
      if (state === "failed") server.indexStatus.tags = 502;
      if (state === "off") server.available = false;
      await mount();
      await waitFor(() => expect(server.callsTo("/suggested-tag-index/tags")).toHaveLength(1));
      await settle(150);
      texts.push(bodyText());
      cleanup();
    }

    expect(new Set(texts).size).toBe(4);
    for (const t of texts) expect(t).not.toContain("beach");
  });

  it("a failed index load shows an error with a retry, never a partial list", async () => {
    server.indexStatus.tags = 502;
    await mount();

    await waitFor(() => expect(retryButtons()).toHaveLength(1));
    expect(document.querySelector('a[href*="unlock"]')).toBeNull();

    server.indexStatus.tags = undefined;
    server.add("h1.md", ["beach"]);
    fireEvent.click(retryButtons()[0]);

    await screen.findByText("beach");
  });

  it("a failed search keeps the list that was already shown and offers a retry", async () => {
    seedThree();
    await mount();
    await screen.findByText("beach");

    server.indexStatus.tags = 502;
    fireEvent.change(screen.getByPlaceholderText("タグを検索"), { target: { value: "zet" } });

    await waitFor(() => expect(retryButtons().length).toBeGreaterThan(0));
    expect(screen.getByText("beach")).toBeInTheDocument();
  });
});
