/**
 * SPEC-ADDON-220: Approve all on the AI tags page.
 * Invariants I9, I10 and I11 of SPEC-ADDON-218 to 220.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, waitFor } from "@testing-library/react";

import {
  approveAllButtons,
  approveButtons,
  bodyText,
  buttonsLabeled,
  CONFIRM,
  dismissButtons,
  hasCard,
  heldCount,
  install,
  loadPage,
  openDialog,
  resetNav,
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
  const view = render(<Page />);
  await waitFor(() => expect(approveButtons().length).toBeGreaterThan(0));
  return view;
}

async function openConfirmation(): Promise<HTMLElement> {
  fireEvent.click(approveAllButtons()[0]);
  await waitFor(() => expect(openDialog()).not.toBeNull());
  return openDialog()!;
}

async function confirm(dialog: HTMLElement) {
  fireEvent.click(buttonsLabeled(CONFIRM, dialog)[0]);
}

function hold() {
  let release!: () => void;
  server.saveGate = new Promise<void>((resolve) => {
    release = resolve;
  });
  return release;
}

const files = (n: number, prefix = "f") =>
  Array.from({ length: n }, (_, i) => `${prefix}${String(i + 1).padStart(2, "0")}.md`);

const standalone = (n: number) => new RegExp(`(?<![\\w.])${n}(?![\\w.])`);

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

describe("SPEC-ADDON-220 the confirmation", () => {
  it("I10: fetches the ids again when it opens and names the tag and that many files", async () => {
    for (const name of files(3)) server.add(name, ["beach"]);
    await mount();
    expect(heldCount()).toBe(3);
    const fetchedBefore = server.callsTo("/suggested-tag-index/files").length;
    server.candidates.set("f03", []);

    const dialog = await openConfirmation();

    expect(server.callsTo("/suggested-tag-index/files").length).toBe(fetchedBefore + 1);
    expect(dialog.textContent).toContain("beach");
    expect(buttonsLabeled(CONFIRM, dialog)[0].textContent).toMatch(/^2 ?件を承認$/);
    expect(tagsMock.saveFileTags).not.toHaveBeenCalled();
  });

  it("cancelling saves nothing and leaves the cards", async () => {
    for (const name of files(3)) server.add(name, ["beach"]);
    await mount();
    const dialog = await openConfirmation();

    fireEvent.click(buttonsLabeled("キャンセル", dialog)[0]);

    await waitFor(() => expect(openDialog()).toBeNull());
    expect(tagsMock.saveFileTags).not.toHaveBeenCalled();
    expect(approveButtons()).toHaveLength(3);
    expect(server.writes()).toEqual([]);
  });

  it("I10: with more than 10,000 files it says the first 10,000 of the total", async () => {
    for (const name of files(12345, "m")) server.add(name, ["beach"]);
    await mount();

    const dialog = await openConfirmation();

    expect(dialog.textContent).toMatch(/10,?000/);
    expect(dialog.textContent).toMatch(/12,?345/);
    expect(buttonsLabeled(CONFIRM, dialog)[0].textContent).toMatch(/^10,?000 ?件を承認$/);
  });
});

describe("SPEC-ADDON-220 the run", () => {
  it("approves on every file, at most 4 at a time, with a progress line", async () => {
    for (const name of files(10)) server.add(name, ["beach"]);
    await mount();
    const release = hold();
    const dialog = await openConfirmation();

    await confirm(dialog);

    await waitFor(() => expect(server.inflight).toBe(4));
    await settle(100);
    expect(server.saves).toHaveLength(4);
    expect(server.maxInflight).toBe(4);
    expect(bodyText()).toMatch(/承認中\s*\d+\s*\/\s*10/);

    release();

    await waitFor(() => expect(server.saves).toHaveLength(10));
    await settle(100);
    expect(server.maxInflight).toBe(4);
    expect(server.saves.every((s) => s.argc === 2)).toBe(true);
    for (const file of server.files.values()) expect(file.tags).toContain("beach");
    expect(approveButtons()).toHaveLength(0);
  });

  it("I11: while it runs no Approve, Dismiss or Approve all can start, and afterwards they can again", async () => {
    for (const name of files(6)) server.add(name, ["beach"]);
    server.saveFailures.set("f06", () => new Error("disk full"));
    await mount();
    const release = hold();
    const dialog = await openConfirmation();
    await confirm(dialog);
    await waitFor(() => expect(server.inflight).toBe(4));

    const controls = [...approveButtons(), ...dismissButtons(), ...approveAllButtons()];
    expect(controls.length).toBeGreaterThan(0);
    expect(controls.every((c) => c.disabled)).toBe(true);
    fireEvent.click(approveButtons()[0]);
    fireEvent.click(dismissButtons()[0]);
    for (const c of approveAllButtons()) fireEvent.click(c);
    await settle(100);
    expect(server.saves).toHaveLength(4);
    expect(server.callsTo("/suggested-tag-index/dismiss", "POST")).toEqual([]);
    expect(openDialog()).toBeNull();

    release();

    await waitFor(() => expect(hasCard("f06.md")).toBe(true));
    await waitFor(() => expect(approveButtons()).toHaveLength(1));
    await waitFor(() => expect(approveButtons()[0].disabled).toBe(false));
    expect(dismissButtons()[0].disabled).toBe(false);
    expect(approveAllButtons()[0].disabled).toBe(false);
  });

  it("I11: leaving the page starts no further file, and files already written stay written", async () => {
    for (const name of files(10)) server.add(name, ["beach"]);
    const view = await mount();
    const release = hold();
    const dialog = await openConfirmation();
    await confirm(dialog);
    await waitFor(() => expect(server.inflight).toBe(4));

    view.unmount();
    release();
    await settle(200);

    expect(server.saves).toHaveLength(4);
    const written = [...server.files.values()].filter((f) => f.tags.includes("beach"));
    expect(written.map((f) => f.id).sort()).toEqual(server.saves.map((s) => s.id).sort());
  });

  it("I9: a failing file does not stop the others, and the result counts applied, skipped and failed", async () => {
    for (const name of files(11)) server.add(name, ["beach"]);
    for (const id of ["f07", "f08", "f09"]) {
      server.files.get(id)!.tags = ["Beach"];
      server.staleApplied.add(id);
    }
    server.saveFailures.set("f10", () => new Error("disk full"));
    server.saveFailures.set("f11", () => new Error("note tags cannot be edited"));
    await mount();
    const dialog = await openConfirmation();

    await confirm(dialog);

    await waitFor(() => expect(bodyText()).not.toMatch(/承認中/));
    await waitFor(() => expect(hasCard("f01.md")).toBe(false));
    const saved = server.saves.map((s) => s.id).sort();
    expect(saved).toEqual(["f01", "f02", "f03", "f04", "f05", "f06", "f10", "f11"]);
    expect(hasCard("f10.md")).toBe(true);
    expect(hasCard("f11.md")).toBe(true);
    expect(bodyText()).toMatch(standalone(6));
    expect(bodyText()).toMatch(standalone(3));
    expect(bodyText()).toMatch(standalone(2));
  });

  it("I9: a file that fails first does not prevent the rest from being approved", async () => {
    for (const name of files(5)) server.add(name, ["beach"]);
    server.saveFailures.set("f01", () => new Error("boom"));
    await mount();
    const dialog = await openConfirmation();

    await confirm(dialog);

    await waitFor(() => expect(server.saves).toHaveLength(5));
    await waitFor(() => expect(approveButtons()).toHaveLength(1));
    expect(hasCard("f01.md")).toBe(true);
    for (const id of ["f02", "f03", "f04", "f05"]) {
      expect(server.files.get(id)!.tags).toContain("beach");
    }
  });

  it("I9: running it again fetches the ids again and covers only the files that still carry the candidate", async () => {
    for (const name of files(6)) server.add(name, ["beach"]);
    server.saveFailures.set("f05", () => new Error("boom"));
    server.saveFailures.set("f06", () => new Error("boom"));
    await mount();
    await confirm(await openConfirmation());
    await waitFor(() => expect(bodyText()).not.toMatch(/承認中/));
    await waitFor(() => expect(approveButtons()).toHaveLength(2));
    server.saveFailures.clear();
    const fetched = server.callsTo("/suggested-tag-index/files").length;

    const dialog = await openConfirmation();

    expect(server.callsTo("/suggested-tag-index/files").length).toBe(fetched + 1);
    expect(buttonsLabeled(CONFIRM, dialog)[0].textContent).toMatch(/^2 ?件を承認$/);
    server.saves.length = 0;
    await confirm(dialog);
    await waitFor(() => expect(server.saves.map((s) => s.id).sort()).toEqual(["f05", "f06"]));
  });
});
