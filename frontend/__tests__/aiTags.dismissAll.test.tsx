/**
 * SPEC-ADDON-231: Dismiss all on the AI tags page.
 * Invariants I8 and I9 (SPEC-ADDON-220 I11 as revised), and the states and failure cases
 * of items 1 to 3.
 */

import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, waitFor } from "@testing-library/react";

import {
  approveAllButtons,
  approveButtons,
  approveOn,
  bodyText,
  buttonsLabeled,
  CONFIRM,
  dismissButtons,
  dismissOn,
  hasCard,
  heldCount,
  loadPage,
  nav,
  openDialog,
  resetNav,
  retryButtons,
  setSearch,
  settle,
} from "@/addons/intelligence/aiTagsHarness";
import {
  DISMISS_CONFIRM,
  dismissAllButtons,
  dismissAllCount,
  DismissServer,
  FAILED_LINE,
  gate,
  installDismiss,
  resultCount,
  RUNNING,
} from "@/addons/intelligence/aiTagsDismissAllHarness";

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

let server: DismissServer;
const originalWidth = window.innerWidth;
const originalMatchMedia = Object.getOwnPropertyDescriptor(window, "matchMedia");

function setWidth(width: number) {
  Object.defineProperty(window, "innerWidth", { configurable: true, value: width });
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

function tagRow(tag: string): HTMLButtonElement | null {
  const escaped = tag.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return buttonsLabeled(new RegExp(`^${escaped}\\s*\\d+$`))[0] ?? null;
}

async function mount(tag = "beach") {
  setSearch(`tag=${tag}`);
  const Page = await loadPage();
  const view = render(<Page />);
  await waitFor(() => expect(approveButtons().length).toBeGreaterThan(0));
  return view;
}

/** Press Dismiss all; the button must be there, so a missing feature fails here and says so. */
async function pressDismissAll() {
  expect(dismissAllButtons(), "the page has a Dismiss all button").not.toHaveLength(0);
  fireEvent.click(dismissAllButtons()[0]);
}

async function openConfirmation(): Promise<HTMLElement> {
  await pressDismissAll();
  await waitFor(() => expect(openDialog()).not.toBeNull());
  return openDialog()!;
}

const confirmButton = (dialog: HTMLElement) => buttonsLabeled(DISMISS_CONFIRM, dialog)[0];

async function confirm(dialog: HTMLElement) {
  expect(confirmButton(dialog), "the dialog has a confirm action").toBeDefined();
  fireEvent.click(confirmButton(dialog));
}

const files = (n: number, prefix = "f") =>
  Array.from({ length: n }, (_, i) => `${prefix}${String(i + 1).padStart(2, "0")}.md`);

function seed(n: number, candidates: string[] = ["beach"], prefix = "f") {
  for (const name of files(n, prefix)) server.add(name, candidates);
}

beforeEach(() => {
  resetNav();
  setWidth(1024);
  server = new DismissServer();
  server.makeConflict = () => new tagsMock.ConflictError("ETag mismatch");
  installDismiss(server);
  tagsMock.saveFileTags.mockReset();
  tagsMock.saveFileTags.mockImplementation((file: { id: string }, tags: string[]) =>
    server.save(file, tags),
  );
});

afterEach(() => {
  cleanup();
  Object.defineProperty(window, "innerWidth", { configurable: true, value: originalWidth });
  if (originalMatchMedia) {
    Object.defineProperty(window, "matchMedia", originalMatchMedia);
  } else {
    delete (window as { matchMedia?: unknown }).matchMedia;
  }
  vi.unstubAllGlobals();
});

describe("SPEC-ADDON-231 the header and the confirmation", () => {
  it("item 1: the header shows Dismiss all N with the count Approve all N shows", async () => {
    seed(3);
    await mount();

    expect(dismissAllCount()).toBe(3);
    expect(heldCount()).toBe(3);
    expect(approveAllButtons()).toHaveLength(1);
  });

  it("item 1 and I8: pressing it fetches the tag's ids again and the dialog names the tag and that many files", async () => {
    seed(3);
    await mount();
    const fetchedBefore = server.callsTo("/suggested-tag-index/files").length;
    server.candidates.set("f03", []);

    const dialog = await openConfirmation();

    expect(server.callsTo("/suggested-tag-index/files").length).toBe(fetchedBefore + 1);
    expect(dialog.textContent).toContain("「beach」を 2 件すべて却下しますか");
    expect(confirmButton(dialog).textContent).toMatch(/^2 ?件を却下$/);
    expect(dialog.textContent).toMatch(/再び提案されません/);
    expect(dialog.textContent).toMatch(/取り消しはできません/);
    expect(buttonsLabeled("キャンセル", dialog)).toHaveLength(1);
    expect(server.dismissTagSent).toEqual([]);
    expect(server.cardDismissCalls()).toEqual([]);
  });

  it("item 1: cancelling sends nothing and leaves the cards", async () => {
    seed(3);
    await mount();
    const dialog = await openConfirmation();

    fireEvent.click(buttonsLabeled("キャンセル", dialog)[0]);

    await waitFor(() => expect(openDialog()).toBeNull());
    expect(server.dismissTagSent).toEqual([]);
    expect(approveButtons()).toHaveLength(3);
    expect(dismissAllCount()).toBe(3);
    expect(server.writes()).toEqual([]);
  });

  it("item 1: with more than 10,000 files the dialog says the first 10,000 of the total, and the request carries those 10,000", async () => {
    seed(12345, ["beach"], "m");
    await mount();

    const dialog = await openConfirmation();

    expect(dialog.textContent).toMatch(/10,?000/);
    expect(dialog.textContent).toMatch(/12,?345/);
    expect(confirmButton(dialog).textContent).toMatch(/^10,?000 ?件を却下$/);

    const listed = server.idsFor("beach").slice(0, 10000);

    await confirm(dialog);

    await waitFor(() => expect(server.dismissTagSent).toHaveLength(1));
    const [sent] = server.dismissTagSent;
    expect(sent.tag).toBe("beach");
    expect(sent.file_ids).toHaveLength(10000);
    expect([...sent.file_ids].sort()).toEqual(listed);
    await waitFor(() => expect(bodyText()).toMatch(/10,?000 ?件を却下しました/));
    expect(server.idsFor("beach")).toHaveLength(2345);
    await waitFor(() => expect(heldCount()).toBe(2345));
    expect(dismissAllCount()).toBe(2345);
  }, 60000);
});

describe("SPEC-ADDON-231 I8: the request carries the ids the dialog counted", () => {
  it("one request with the tag and exactly the counted ids, never a request per file", async () => {
    seed(4);
    server.add("g01.md", ["sunset"]);
    await mount();
    const dialog = await openConfirmation();
    const counted = Number(/^(\d+)/.exec(confirmButton(dialog).textContent!.trim())![1]);

    await confirm(dialog);

    await waitFor(() => expect(server.dismissTagSent).toHaveLength(1));
    const [sent] = server.dismissTagSent;
    expect(sent.tag).toBe("beach");
    expect([...sent.file_ids].sort()).toEqual(["f01", "f02", "f03", "f04"]);
    expect(sent.file_ids).toHaveLength(counted);
    await waitFor(() => expect(bodyText()).toMatch(/4 ?件を却下しました/));
    expect(server.cardDismissCalls()).toEqual([]);
    expect(server.dismissTagCalls()).toHaveLength(1);
    expect(tagsMock.saveFileTags).not.toHaveBeenCalled();
  });

  it("a file that gains the tag after the dialog opened is not named and is not dismissed", async () => {
    seed(3);
    await mount();
    const dialog = await openConfirmation();
    server.add("late.md", ["beach"]);

    await confirm(dialog);

    await waitFor(() => expect(server.dismissTagSent).toHaveLength(1));
    expect(server.dismissTagSent[0].file_ids).not.toContain("late");
    await waitFor(() => expect(bodyText()).toMatch(/3 ?件を却下しました/));
    expect(server.candidates.get("late")).toEqual(["beach"]);
    await waitFor(() => expect(hasCard("late.md")).toBe(true));
    expect(heldCount()).toBe(1);
    expect(dismissAllCount()).toBe(1);
    expect(approveButtons()).toHaveLength(1);
  });
});

describe("SPEC-ADDON-231 the outcome", () => {
  it("item 1: reloads the index and the list, shows N dismissed, and the tag's empty state when none remain", async () => {
    seed(3);
    server.add("s1.md", ["sunset"]);
    await mount();
    expect(tagRow("beach")).not.toBeNull();
    const tagsBefore = server.callsTo("/suggested-tag-index/tags").length;
    const filesBefore = server.callsTo("/suggested-tag-index/files").length;
    const dialog = await openConfirmation();

    await confirm(dialog);

    await waitFor(() => expect(resultCount(bodyText())).toBe(3));
    await waitFor(() => expect(approveButtons()).toHaveLength(0));
    expect(server.callsTo("/suggested-tag-index/tags").length).toBeGreaterThan(tagsBefore);
    expect(server.callsTo("/suggested-tag-index/files").length).toBeGreaterThan(filesBefore + 1);
    await waitFor(() => expect(tagRow("beach")).toBeNull());
    expect(tagRow("sunset")).not.toBeNull();
    expect(bodyText()).toContain("このタグの未承認ファイルはありません");
    expect(dismissAllButtons()).toHaveLength(0);
    expect(approveAllButtons()).toHaveLength(0);
    expect(openDialog()).toBeNull();
    expect(bodyText()).not.toContain(FAILED_LINE);
  });

  it("item 1: drops the Approve all result panel and its retry", async () => {
    seed(4);
    server.saveFailures.set("f04", () => new Error("disk full"));
    await mount();
    fireEvent.click(approveAllButtons()[0]);
    await waitFor(() => expect(openDialog()).not.toBeNull());
    fireEvent.click(buttonsLabeled(CONFIRM, openDialog()!)[0]);
    await waitFor(() => expect(bodyText()).toMatch(/追加できませんでした/));
    await waitFor(() => expect(buttonsLabeled(/やり直す/)).toHaveLength(1));
    expect(hasCard("f04.md")).toBe(true);

    const dialog = await openConfirmation();
    await confirm(dialog);

    await waitFor(() => expect(resultCount(bodyText())).toBe(1));
    expect(bodyText()).not.toMatch(/追加しました|追加できませんでした|飛ばしました/);
    expect(buttonsLabeled(/やり直す/)).toHaveLength(0);
  });

  it("item 1: drops the card errors, including one on a card that stays", async () => {
    seed(3);
    server.dismissFailures.add("f02");
    await mount();
    dismissOn("f02.md");
    await waitFor(() => expect(bodyText()).toMatch(/却下できませんでした/));
    server.dismissFailures.clear();
    server.candidates.set("f02", []);
    const dialog = await openConfirmation();
    expect(confirmButton(dialog).textContent).toMatch(/^2 ?件を却下$/);
    server.candidates.set("f02", ["beach"]);

    await confirm(dialog);

    await waitFor(() => expect(resultCount(bodyText())).toBe(2));
    await waitFor(() => expect(hasCard("f02.md")).toBe(true));
    await waitFor(() => expect(hasCard("f01.md")).toBe(false));
    expect(bodyText()).not.toMatch(/却下できませんでした/);
  });

  it("item 1: when the server answers 0 no result line is shown and the page shows the tag as it now is", async () => {
    seed(3);
    await mount();
    const dialog = await openConfirmation();
    for (const file of server.files.values()) file.tags = ["beach"];

    await confirm(dialog);

    await waitFor(() => expect(server.dismissTagCalls()).toHaveLength(1));
    await waitFor(() => expect(approveButtons()).toHaveLength(0));
    expect(bodyText()).not.toMatch(/件を却下しました/);
    expect(bodyText()).not.toContain(FAILED_LINE);
    expect(bodyText()).toContain("このタグの未承認ファイルはありません");
  });

  it("item 3 states: the button is busy and the page says Dismissing while the request is in flight", async () => {
    seed(3);
    await mount();
    const held = gate();
    server.dismissTagGate = held.promise;
    const dialog = await openConfirmation();

    await confirm(dialog);

    await waitFor(() => expect(server.dismissTagSent).toHaveLength(1));
    await waitFor(() => expect(bodyText()).toContain(RUNNING));
    expect(openDialog()).toBeNull();
    expect(approveButtons()).toHaveLength(3);

    held.release();

    await waitFor(() => expect(resultCount(bodyText())).toBe(3));
    expect(bodyText()).not.toContain(RUNNING);
  });
});

describe("SPEC-ADDON-231 failure cases", () => {
  it.each([
    ["a server error", { status: 500 }],
    ["a lost connection", { lose: true }],
  ])("%s closes the dialog with an error line and a retry, and leaves the list, counts and cards", async (_label, how) => {
    seed(3);
    server.add("s1.md", ["sunset"]);
    await mount();
    const dialog = await openConfirmation();
    if ("status" in how) server.dismissTagStatus = how.status;
    if ("lose" in how) server.dismissTagLoseResponse = true;

    await confirm(dialog);

    await waitFor(() => expect(bodyText()).toContain(FAILED_LINE));
    expect(openDialog()).toBeNull();
    expect(retryButtons().length).toBeGreaterThan(0);
    expect(approveButtons()).toHaveLength(3);
    expect(dismissAllCount()).toBe(3);
    expect(heldCount()).toBe(3);
    expect(tagRow("beach")).not.toBeNull();
    expect(bodyText()).not.toMatch(/件を却下しました/);
  });

  it("the retry re-presses the button: it fetches the list again and opens the dialog with the count of that moment", async () => {
    seed(3);
    await mount();
    server.dismissTagStatus = 500;
    await confirm(await openConfirmation());
    await waitFor(() => expect(bodyText()).toContain(FAILED_LINE));
    server.dismissTagStatus = null;
    server.candidates.set("f03", []);
    const fetched = server.callsTo("/suggested-tag-index/files").length;

    const retry = retryButtons().find((b) => /再試行/.test(b.textContent ?? ""));
    expect(retry, "the error line has a 再試行 button").toBeDefined();
    fireEvent.click(retry!);

    await waitFor(() => expect(openDialog()).not.toBeNull());
    expect(server.callsTo("/suggested-tag-index/files").length).toBe(fetched + 1);
    expect(confirmButton(openDialog()!).textContent).toMatch(/^2 ?件を却下$/);
    expect(bodyText()).not.toContain(FAILED_LINE);
    expect(server.dismissTagSent).toHaveLength(1);
  });

  it("a response lost after the server committed: the retry finds nothing left and the page shows the empty state alone", async () => {
    seed(3);
    await mount();
    server.dismissTagLoseResponse = true;
    await confirm(await openConfirmation());
    await waitFor(() => expect(bodyText()).toContain(FAILED_LINE));
    expect(server.idsFor("beach")).toEqual([]);

    const retry = retryButtons().find((b) => /再試行/.test(b.textContent ?? ""));
    expect(retry, "the error line has a 再試行 button").toBeDefined();
    fireEvent.click(retry!);

    await waitFor(() => expect(bodyText()).toContain("このタグの未承認ファイルはありません"));
    expect(openDialog()).toBeNull();
    expect(bodyText()).not.toContain(FAILED_LINE);
    expect(bodyText()).not.toMatch(/件を却下しました/);
    expect(approveButtons()).toHaveLength(0);
  });

  it("the tag changed by browser navigation while the request was in flight: only the index reloads and no result is shown for the other tag", async () => {
    server.add("x1.md", ["beach", "sunset"]);
    server.add("x2.md", ["beach", "sunset"]);
    server.add("y1.md", ["sunset"]);
    await mount();
    const held = gate();
    server.dismissTagGate = held.promise;
    await confirm(await openConfirmation());
    await waitFor(() => expect(server.dismissTagSent).toHaveLength(1));
    const listsOf = (tag: string) =>
      server
        .callsTo("/suggested-tag-index/files")
        .filter((c) => c.search.get("tag") === tag).length;
    const tagsBefore = server.callsTo("/suggested-tag-index/tags").length;

    setSearch("tag=sunset");
    held.release();

    await waitFor(() => expect(approveButtons()).toHaveLength(3));
    await waitFor(() =>
      expect(server.callsTo("/suggested-tag-index/tags").length).toBeGreaterThan(tagsBefore),
    );
    const beachBefore = listsOf("beach");
    await settle(150);
    expect(bodyText()).not.toMatch(/件を却下しました/);
    expect(bodyText()).not.toContain(FAILED_LINE);
    expect(listsOf("beach")).toBe(beachBefore);
    expect(approveButtons()).toHaveLength(3);
    expect(hasCard("x1.md")).toBe(true);
    expect(hasCard("y1.md")).toBe(true);
    expect(server.candidates.get("x1")).toEqual(["sunset"]);
  });
});

describe("SPEC-ADDON-231 pressing it when the list cannot be used", () => {
  type Outcome = {
    text: string;
    dialog: boolean;
    posted: number;
    retry: number;
    approveAll: number;
    dismissAll: number;
    cards: number;
  };

  async function outcomeOf(which: "approve" | "dismiss", make: () => void): Promise<Outcome> {
    server = new DismissServer();
    server.makeConflict = () => new tagsMock.ConflictError("ETag mismatch");
    installDismiss(server);
    resetNav();
    seed(3);
    await mount();
    make();
    if (which === "approve") {
      fireEvent.click(approveAllButtons()[0]);
    } else {
      await pressDismissAll();
    }
    await settle(200);
    const outcome: Outcome = {
      text: bodyText(),
      dialog: openDialog() !== null,
      posted: server.dismissTagSent.length + server.saves.length,
      retry: retryButtons().length,
      approveAll: approveAllButtons().length,
      dismissAll: dismissAllButtons().length,
      cards: approveButtons().length,
    };
    cleanup();
    return outcome;
  }

  it.each([
    ["answers available: false", () => (server.available = false)],
    [
      "finds the list empty",
      () => {
        for (const id of ["f01", "f02", "f03"]) server.candidates.set(id, []);
      },
    ],
    ["fails to fetch the list", () => (server.indexStatus.files = 500)],
  ])("when the file list %s it ends as Approve all does, with no dialog and no write", async (_label, make) => {
    const approve = await outcomeOf("approve", make);
    cleanup();
    const dismiss = await outcomeOf("dismiss", make);

    expect(dismiss.dialog).toBe(false);
    expect(dismiss.posted).toBe(0);
    expect(approve.dialog).toBe(false);
    const bare = (text: string) =>
      text.replace(/\d+ ?件すべて(却下|承認)/g, "").replace(/\s+/g, " ");
    expect(bare(dismiss.text)).toBe(bare(approve.text));
    expect(dismiss.retry).toBe(approve.retry);
    expect(dismiss.cards).toBe(approve.cards);
  });

  it("when the list request fails the error line offers a retry that works once the list can be read", async () => {
    seed(3);
    await mount();
    server.indexStatus.files = 500;
    await pressDismissAll();
    await waitFor(() => expect(retryButtons().length).toBeGreaterThan(0));
    expect(openDialog()).toBeNull();
    expect(server.dismissTagSent).toEqual([]);

    server.indexStatus.files = undefined;
    fireEvent.click(retryButtons()[0]);
    await waitFor(() => expect(approveButtons().length).toBeGreaterThan(0));
    await pressDismissAll();
    await waitFor(() => expect(openDialog()).not.toBeNull());
  });
});

describe("SPEC-ADDON-231 I9: nothing else can start while Approve all or Dismiss all is busy", () => {
  /** Every control that could start something, then a click on each of them. */
  function pressEverything() {
    const controls = [
      ...approveButtons(),
      ...dismissButtons(),
      ...approveAllButtons(),
      ...dismissAllButtons(),
      ...buttonsLabeled("次へ"),
      ...[tagRow("beach"), tagRow("sunset")].filter((b): b is HTMLButtonElement => b !== null),
    ];
    expect(controls.length, "there are controls to press").toBeGreaterThan(4);
    for (const control of controls) fireEvent.click(control);
  }

  async function mountPaged() {
    seed(70);
    server.add("s1.md", ["sunset"]);
    return mount();
  }

  function snapshot() {
    return {
      saves: server.saves.length,
      cardDismiss: server.cardDismissCalls().length,
      files: server.callsTo("/suggested-tag-index/files").length,
      listing: server.calls.filter((c) => c.path.endsWith("/files/query")).length,
      pushed: nav.pushed.length,
      search: nav.search,
      writes: server.writes().length,
    };
  }

  it("while it loads its list", async () => {
    await mountPaged();
    const held = gate();
    server.filesGate = held.promise;
    await pressDismissAll();
    await waitFor(() =>
      expect(server.callsTo("/suggested-tag-index/files").length).toBeGreaterThan(1),
    );
    const before = snapshot();

    pressEverything();
    await settle(100);

    expect(snapshot()).toEqual(before);
    expect(server.dismissTagSent).toEqual([]);
    expect(openDialog()).toBeNull();
    held.release();
    await waitFor(() => expect(openDialog()).not.toBeNull());
    expect(confirmButton(openDialog()!).textContent).toMatch(/^70 ?件を却下$/);
  });

  it("while its dialog is shown", async () => {
    await mountPaged();
    const dialog = await openConfirmation();
    const before = snapshot();
    const sentBefore = server.dismissTagSent.length;

    pressEverything();
    await settle(100);

    expect(snapshot()).toEqual(before);
    expect(server.dismissTagSent).toHaveLength(sentBefore);
    expect(openDialog()).not.toBeNull();
    expect(confirmButton(openDialog() ?? dialog).textContent).toMatch(/^70 ?件を却下$/);
  });

  it("while its request runs", async () => {
    await mountPaged();
    const held = gate();
    server.dismissTagGate = held.promise;
    await confirm(await openConfirmation());
    await waitFor(() => expect(server.dismissTagSent).toHaveLength(1));
    const before = snapshot();

    pressEverything();
    await settle(100);

    expect(snapshot()).toEqual(before);
    expect(server.dismissTagSent).toHaveLength(1);
    expect(openDialog()).toBeNull();
    expect(approveButtons().length).toBeGreaterThan(0);

    held.release();
    await waitFor(() => expect(resultCount(bodyText())).toBe(70));
  });

  it("while Approve all loads its list, shows its dialog or runs, Dismiss all cannot start", async () => {
    seed(3);
    await mount();
    const listing = gate();
    server.filesGate = listing.promise;
    fireEvent.click(approveAllButtons()[0]);
    await waitFor(() =>
      expect(server.callsTo("/suggested-tag-index/files").length).toBeGreaterThan(1),
    );
    const loadingBefore = server.callsTo("/suggested-tag-index/files").length;
    expect(dismissAllButtons()).toHaveLength(1);
    fireEvent.click(dismissAllButtons()[0]);
    await settle(100);
    expect(server.callsTo("/suggested-tag-index/files").length).toBe(loadingBefore);
    listing.release();
    await waitFor(() => expect(openDialog()).not.toBeNull());
    expect(buttonsLabeled(CONFIRM, openDialog()!)).toHaveLength(1);

    fireEvent.click(dismissAllButtons()[0]);
    await settle(100);
    expect(buttonsLabeled(DISMISS_CONFIRM)).toHaveLength(0);
    expect(buttonsLabeled(CONFIRM, openDialog()!)).toHaveLength(1);

    const saving = gate();
    server.saveGate = saving.promise;
    fireEvent.click(buttonsLabeled(CONFIRM, openDialog()!)[0]);
    await waitFor(() => expect(server.inflight).toBeGreaterThan(0));
    fireEvent.click(dismissAllButtons()[0]);
    await settle(100);
    expect(openDialog()).toBeNull();
    expect(server.dismissTagSent).toEqual([]);
    saving.release();
    await waitFor(() => expect(approveButtons()).toHaveLength(0));
  });

  it.each(["approve", "dismiss"] as const)(
    "while a card %s is in flight neither Approve all nor Dismiss all can start",
    async (which) => {
      seed(3);
      await mount();
      const held = gate();
      if (which === "approve") server.saveGate = held.promise;
      else server.cardDismissGate = held.promise;
      if (which === "approve") approveOn("f01.md");
      else dismissOn("f01.md");
      await waitFor(() =>
        expect(which === "approve" ? server.inflight : server.cardDismissSent).toBeGreaterThan(0),
      );
      await settle(50);
      const filesBefore = server.callsTo("/suggested-tag-index/files").length;
      expect(approveAllButtons()).toHaveLength(1);
      expect(dismissAllButtons()).toHaveLength(1);

      fireEvent.click(approveAllButtons()[0]);
      fireEvent.click(dismissAllButtons()[0]);
      await settle(100);

      expect(openDialog()).toBeNull();
      expect(server.callsTo("/suggested-tag-index/files").length).toBe(filesBefore);
      expect(server.dismissTagSent).toEqual([]);
      held.release();
      await waitFor(() => expect(hasCard("f01.md")).toBe(false));
    },
  );

  it("while a card Dismiss is in flight the retry of a failed Approve all cannot start", async () => {
    seed(4);
    server.saveFailures.set("f04", () => new Error("disk full"));
    await mount();
    fireEvent.click(approveAllButtons()[0]);
    await waitFor(() => expect(openDialog()).not.toBeNull());
    fireEvent.click(buttonsLabeled(CONFIRM, openDialog()!)[0]);
    await waitFor(() => expect(buttonsLabeled(/やり直す/)).toHaveLength(1));
    const held = gate();
    server.cardDismissGate = held.promise;
    dismissOn("f04.md");
    await waitFor(() => expect(server.cardDismissSent).toBeGreaterThan(0));
    await settle(50);
    const savesBefore = server.saves.length;

    expect(buttonsLabeled(/やり直す/)[0].disabled).toBe(true);
    fireEvent.click(buttonsLabeled(/やり直す/)[0]);
    await settle(100);

    expect(server.saves).toHaveLength(savesBefore);
    held.release();
    await waitFor(() => expect(hasCard("f04.md")).toBe(false));
  });

  it("leaving the page while the list loads starts nothing further", async () => {
    seed(3);
    const view = await mount();
    const held = gate();
    server.filesGate = held.promise;
    await pressDismissAll();
    await waitFor(() =>
      expect(server.callsTo("/suggested-tag-index/files").length).toBeGreaterThan(1),
    );

    view.unmount();
    held.release();
    await settle(200);

    expect(server.dismissTagSent).toEqual([]);
    expect(openDialog()).toBeNull();
    expect(server.writes()).toEqual([]);
  });

  it("after a failure the controls work again", async () => {
    seed(3);
    await mount();
    server.dismissTagStatus = 500;
    await confirm(await openConfirmation());
    await waitFor(() => expect(bodyText()).toContain(FAILED_LINE));

    expect(approveButtons().length).toBeGreaterThan(0);
    expect(approveButtons().every((b) => !b.disabled)).toBe(true);
    expect(dismissButtons().every((b) => !b.disabled)).toBe(true);
    expect(approveAllButtons()[0].disabled).toBe(false);
    expect(dismissAllButtons()).toHaveLength(1);
    expect(dismissAllButtons()[0].disabled).toBe(false);
    dismissOn("f01.md");
    await waitFor(() => expect(hasCard("f01.md")).toBe(false));
  });
});

describe("SPEC-ADDON-231 item 9: the agreed strings", () => {
  const read = (locale: string): string[] => {
    const root = [
      resolve(process.cwd(), "../addons/intelligence"),
      resolve(process.cwd(), "addons/intelligence"),
    ].find((candidate) => existsSync(resolve(candidate, "manifest.json")))!;
    const messages = JSON.parse(
      readFileSync(resolve(root, `frontend/messages/${locale}.json`), "utf-8"),
    );
    return Object.values(messages.aiTags as Record<string, unknown>).filter(
      (v): v is string => typeof v === "string",
    );
  };

  it.each([
    [
      "ja",
      [
        "{count} 件すべて却下",
        "「{tag}」を {count} 件すべて却下しますか",
        "キャンセル",
        "{count} 件を却下",
        "却下中…",
        "却下できませんでした。何も変更されていません。",
        "{count} 件を却下しました",
      ],
    ],
    [
      "en",
      [
        "Dismiss all {count}",
        "Dismiss \u201c{tag}\u201d for all {count} files?",
        "Cancel",
        "Dismiss {count}",
        "Dismissing\u2026",
        "Could not dismiss. Nothing was changed.",
        "Dismissed {count} files",
      ],
    ],
  ])("%s has every string of item 9 in the aiTags messages", (locale, expected) => {
    const values = read(locale);

    for (const text of expected) expect(values, text).toContain(text);
  });
});
