/**
 * SPEC-ADDON-219: Approve and Dismiss on one card of the AI tags page.
 * Invariants I6, I7, I8, I12 (page side) and I15 of SPEC-ADDON-218 to 220.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, waitFor } from "@testing-library/react";

import {
  approveButtons,
  approveOn,
  buttonsLabeled,
  cardNames,
  dismissOn,
  hasCard,
  heldCount,
  install,
  loadPage,
  resetNav,
  retryButtons,
  Server,
  setSearch,
  settle,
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

async function mount(tag = "beach") {
  setSearch(`tag=${tag}`);
  const Page = await loadPage();
  render(<Page />);
  await waitFor(() => expect(approveButtons().length).toBeGreaterThan(0));
}

beforeEach(() => {
  resetNav();
  server = new Server();
  server.makeConflict = () => new tagsMock.ConflictError("ETag mismatch");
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

const tenTags = Array.from({ length: 10 }, (_, i) => `have${i}`);

describe("SPEC-ADDON-219 Approve", () => {
  it("I6, I15: merges the tag into the file's tags through two-argument saveFileTags, then the card leaves and the count drops by one", async () => {
    server.add("a1.md", ["beach"], ["existing"]);
    server.add("a2.md", ["beach"], []);
    await mount();
    expect(heldCount()).toBe(2);

    approveOn("a1.md");

    await waitFor(() => expect(hasCard("a1.md")).toBe(false));
    expect(tagsMock.saveFileTags).toHaveBeenCalledTimes(1);
    const [file, tags, ...rest] = tagsMock.saveFileTags.mock.calls[0];
    expect(file.id).toBe("a1");
    expect([...tags].sort()).toEqual(["beach", "existing"]);
    expect(rest).toEqual([]);
    expect(heldCount()).toBe(1);
    expect(hasCard("a2.md")).toBe(true);
    expect(server.files.get("a1")!.tags.map((t) => t.toLowerCase())).toContain("beach");
  });

  it("I6: a tag reaches a file only through saveFileTags, never through another write", async () => {
    server.add("a1.md", ["beach"], ["existing"]);
    await mount();

    approveOn("a1.md");

    await waitFor(() => expect(hasCard("a1.md")).toBe(false));
    expect(server.writes()).toEqual([]);
  });

  it("I15: paging back does not show an approved file again, and the pages are computed from the ids still held", async () => {
    const names = Array.from({ length: 125 }, (_, i) => `p${String(i).padStart(3, "0")}.md`);
    for (const name of names) server.add(name, ["beach"], []);
    await mount();
    expect(approveButtons()).toHaveLength(60);

    approveOn("p000.md");
    await waitFor(() => expect(hasCard("p000.md")).toBe(false));
    expect(heldCount()).toBe(124);

    fireEvent.click(buttonsLabeled("次へ")[0]);
    await waitFor(() => expect(hasCard("p061.md")).toBe(true));
    fireEvent.click(buttonsLabeled("前へ")[0]);

    await waitFor(() => expect(hasCard("p061.md")).toBe(false));
    expect(hasCard("p000.md")).toBe(false);
    expect(hasCard("p001.md")).toBe(true);
    expect(approveButtons()).toHaveLength(60);
  });

  it("I7: refuses, before any write, a file that already has ten tags, whatever its type", async () => {
    server.add("note.md", ["beach"], tenTags, "text/markdown");
    server.add("pic.jpg", ["beach"], tenTags, "image/jpeg");
    await mount();

    approveOn("note.md");
    approveOn("pic.jpg");

    await settle(150);
    expect(tagsMock.saveFileTags).not.toHaveBeenCalled();
    expect(server.writes()).toEqual([]);
    expect(cardNames(["note.md", "pic.jpg"])).toEqual(["note.md", "pic.jpg"]);
    expect(heldCount()).toBe(2);
    expect(server.files.get("note")!.tags).toEqual(tenTags);
  });

  it("I7: nine tags is not the limit", async () => {
    server.add("nine.md", ["beach"], tenTags.slice(0, 9));
    await mount();

    approveOn("nine.md");

    await waitFor(() => expect(hasCard("nine.md")).toBe(false));
    expect(tagsMock.saveFileTags).toHaveBeenCalledTimes(1);
  });

  it("I7: a file that is not .md and holds a tag the save would drop is refused before any write", async () => {
    server.add("pic.jpg", ["beach"], ["fine", "has space"], "image/jpeg");
    server.add("long.png", ["beach"], ["fine", "x".repeat(31)], "image/png");
    await mount();

    approveOn("pic.jpg");
    approveOn("long.png");

    await settle(150);
    expect(tagsMock.saveFileTags).not.toHaveBeenCalled();
    expect(cardNames(["pic.jpg", "long.png"])).toEqual(["pic.jpg", "long.png"]);
    expect(heldCount()).toBe(2);
  });

  it("I7: a tag at exactly 30 characters is kept, so a non-.md file holding one is approved", async () => {
    server.add("edge.jpg", ["beach"], ["x".repeat(30), "日本語"], "image/jpeg");
    await mount();

    approveOn("edge.jpg");

    await waitFor(() => expect(hasCard("edge.jpg")).toBe(false));
    expect(tagsMock.saveFileTags).toHaveBeenCalledTimes(1);
  });

  it("I7: the same unsavable tag does not stop a .md note, whose frontmatter is rewritten", async () => {
    server.add("note.md", ["beach"], ["fine", "has space"], "text/markdown");
    await mount();

    approveOn("note.md");

    await waitFor(() => expect(tagsMock.saveFileTags).toHaveBeenCalledTimes(1));
  });

  it("I7: counts the approval as done only when the re-read file holds the tag, and keeps the card otherwise", async () => {
    server.add("lie.md", ["beach"], ["existing"]);
    server.add("ok.md", ["beach"], []);
    server.saveLies.add("lie");
    await mount();

    approveOn("lie.md");
    await waitFor(() => expect(tagsMock.saveFileTags).toHaveBeenCalledTimes(1));
    await settle(150);

    expect(hasCard("lie.md")).toBe(true);
    expect(heldCount()).toBe(2);
    expect(server.callsTo("/api/files/lie").length).toBeGreaterThanOrEqual(2);
  });

  it("I7: a save that loses a tag the file had is not done", async () => {
    server.add("lossy.md", ["beach"], ["existing", "other"]);
    await mount();
    tagsMock.saveFileTags.mockImplementation(async (file: { id: string }) => {
      server.files.get(file.id)!.tags = ["beach"];
    });

    approveOn("lossy.md");
    await waitFor(() => expect(tagsMock.saveFileTags).toHaveBeenCalledTimes(1));
    await settle(150);

    expect(hasCard("lossy.md")).toBe(true);
    expect(heldCount()).toBe(1);
  });

  it("I7: compares the saved tag case-insensitively", async () => {
    server.add("case.md", ["beach"], ["existing"]);
    server.add("other.md", ["beach"], []);
    server.rewriteTagCase.set("case", "Beach");
    await mount();

    approveOn("case.md");

    await waitFor(() => expect(hasCard("case.md")).toBe(false));
    expect(heldCount()).toBe(1);
  });

  it("I8: on a ConflictError refetches the file, merges again and saves once more", async () => {
    server.add("race.md", ["beach"], ["existing"]);
    server.conflictOnce.set("race", "later-edit");
    await mount();

    approveOn("race.md");

    await waitFor(() => expect(hasCard("race.md")).toBe(false));
    expect(tagsMock.saveFileTags).toHaveBeenCalledTimes(2);
    expect([...tagsMock.saveFileTags.mock.calls[1][1]].sort()).toEqual([
      "beach",
      "existing",
      "later-edit",
    ]);
    expect(tagsMock.saveFileTags.mock.calls.every((c: unknown[]) => c.length === 2)).toBe(true);
  });

  it("I8: a second conflict is not retried a third time and the card stays with its tags unchanged", async () => {
    server.add("stuck.md", ["beach"], ["existing"]);
    server.alwaysConflict.add("stuck");
    await mount();

    approveOn("stuck.md");
    await waitFor(() => expect(tagsMock.saveFileTags).toHaveBeenCalledTimes(2));
    await settle(150);

    expect(tagsMock.saveFileTags).toHaveBeenCalledTimes(2);
    expect(hasCard("stuck.md")).toBe(true);
    expect(heldCount()).toBe(1);
    expect(server.files.get("stuck")!.tags).toEqual(["existing"]);
    expect(retryButtons().length).toBeGreaterThan(0);
  });

  it("I8: an error that is not a conflict, a note the save refuses included, is sent once and not retried", async () => {
    server.add("odd.md", ["beach"], ["existing"]);
    server.saveFailures.set("odd", () => new Error("tags is not a list"));
    await mount();

    approveOn("odd.md");
    await waitFor(() => expect(tagsMock.saveFileTags).toHaveBeenCalledTimes(1));
    await settle(150);

    expect(tagsMock.saveFileTags).toHaveBeenCalledTimes(1);
    expect(hasCard("odd.md")).toBe(true);
    expect(heldCount()).toBe(1);
    expect(retryButtons().length).toBeGreaterThan(0);
  });

  it("the retry on a failed card approves it once the cause is gone", async () => {
    server.add("again.md", ["beach"], ["existing"]);
    server.saveFailures.set("again", () => new Error("disk full"));
    await mount();
    approveOn("again.md");
    await waitFor(() => expect(retryButtons().length).toBeGreaterThan(0));

    server.saveFailures.clear();
    fireEvent.click(retryButtons()[0]);

    await waitFor(() => expect(hasCard("again.md")).toBe(false));
    expect(tagsMock.saveFileTags).toHaveBeenCalledTimes(2);
  });
});

describe("SPEC-ADDON-219 Dismiss", () => {
  it("I12, I15: removes the one tag from the file's candidates, then the card leaves and the count drops by one", async () => {
    server.add("d1.md", ["beach", "sunset"], []);
    server.add("d2.md", ["beach"], []);
    await mount();

    dismissOn("d1.md");

    await waitFor(() => expect(hasCard("d1.md")).toBe(false));
    const [call] = server.callsTo("/suggested-tag-index/dismiss", "POST");
    expect(call.body).toEqual({ file_id: "d1", tag: "beach" });
    expect(call.headers.get("X-Lit-Drive")).toBe("family");
    expect(heldCount()).toBe(1);
    expect(hasCard("d2.md")).toBe(true);
    expect(server.candidates.get("d1")).toEqual(["sunset"]);
  });

  it("I6: dismissing saves no tag and writes nothing to the core", async () => {
    server.add("d1.md", ["beach"], ["existing"]);
    await mount();

    dismissOn("d1.md");

    await waitFor(() => expect(hasCard("d1.md")).toBe(false));
    expect(tagsMock.saveFileTags).not.toHaveBeenCalled();
    expect(server.writes().map((c) => c.path)).toEqual([
      "/api/addons/intelligence/suggested-tag-index/dismiss",
    ]);
    expect(server.files.get("d1")!.tags).toEqual(["existing"]);
  });

  it("I15: a failed dismiss leaves the card and the count and shows an inline error", async () => {
    server.add("d1.md", ["beach"], []);
    server.add("d2.md", ["beach"], []);
    server.dismissFailures.add("d1");
    await mount();

    dismissOn("d1.md");

    await waitFor(() => expect(retryButtons().length).toBeGreaterThan(0));
    expect(hasCard("d1.md")).toBe(true);
    expect(heldCount()).toBe(2);
  });
});
