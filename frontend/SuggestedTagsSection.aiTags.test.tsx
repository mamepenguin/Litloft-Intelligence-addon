/**
 * SPEC-ADDON-218 item 6 and I17: the file detail's suggested-tags section links to the
 * AI tags page exactly where the section is shown. SPEC-ADDON-218 section 7 and I14:
 * Approve and Accept all keep saving the same tags, with the same single retry.
 */

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent, waitFor, cleanup } from "@testing-library/react";

vi.mock("@/lib/tags", () => {
  class MockConflictError extends Error {
    constructor() {
      super("ETag mismatch");
      this.name = "ConflictError";
    }
  }
  return { saveFileTags: vi.fn(), ConflictError: MockConflictError };
});

vi.mock("@/lib/api", () => ({ fetchJSON: vi.fn() }));

vi.mock("./api", () => ({
  getSuggestedTags: vi.fn(),
  dismissSuggestedTags: vi.fn(),
  regenerateSuggestedTags: vi.fn(),
}));

import SuggestedTagsSection from "@/addons/intelligence/SuggestedTagsSection";
import { resetFileAiActions } from "@/lib/fileAiActions";
import { fetchJSON } from "@/lib/api";
import { getSuggestedTags } from "@/addons/intelligence/api";
import { ConflictError, saveFileTags } from "@/lib/tags";

const mdFile = {
  id: "fMd000000001",
  filename: "note.md",
  title: "note.md",
  mime_type: "text/markdown",
  drive: "media",
  file_type: "document",
  folder_path: "",
  tags: ["existing"],
};

const PAGE = "/drive/media/addons/intelligence/ai-tags";
const pageLinks = () =>
  [...document.querySelectorAll("a")].filter((a) => a.getAttribute("href") === PAGE);

beforeEach(() => {
  vi.clearAllMocks();
  resetFileAiActions();
  vi.mocked(getSuggestedTags).mockResolvedValue({
    available: true,
    tags: ["new-one", "new-two"],
    status: "pending",
    model: "test-model",
  } as never);
  vi.mocked(fetchJSON).mockResolvedValue(mdFile);
});

afterEach(() => {
  cleanup();
});

describe("the suggested-tags section links to the AI tags page", () => {
  it("I17: shows the link while the section shows candidates and none where it shows nothing", async () => {
    render(<SuggestedTagsSection fileId="fMd000000001" drive="media" />);
    await waitFor(() => expect(screen.getByText("new-one")).toBeInTheDocument());
    expect(pageLinks()).toHaveLength(1);
    cleanup();

    vi.mocked(getSuggestedTags).mockResolvedValue({
      available: false,
      tags: [],
      status: null,
      model: null,
    } as never);
    render(<SuggestedTagsSection fileId="fMd000000001" drive="media" />);
    await waitFor(() => expect(getSuggestedTags).toHaveBeenCalledTimes(2));
    await new Promise((r) => setTimeout(r, 50));

    expect(pageLinks()).toHaveLength(0);
  });
});

describe("the file detail's Approve after the merge helper moved", () => {
  it("I14: saves the merged tags with two arguments", async () => {
    vi.mocked(saveFileTags).mockResolvedValue(undefined);
    render(<SuggestedTagsSection fileId="fMd000000001" drive="media" />);
    await waitFor(() => expect(screen.getByText("new-one")).toBeInTheDocument());

    fireEvent.click(screen.getByLabelText(/Add tag new-one/));

    await waitFor(() => expect(saveFileTags).toHaveBeenCalledTimes(1));
    const call = vi.mocked(saveFileTags).mock.calls[0];
    expect(call).toHaveLength(2);
    expect([...(call[1] as string[])].sort()).toEqual(["existing", "new-one"]);
  });

  it("I14: retries once after a ConflictError and not a second time", async () => {
    vi.mocked(saveFileTags).mockRejectedValue(new ConflictError());
    vi.spyOn(console, "error").mockImplementation(() => {});
    render(<SuggestedTagsSection fileId="fMd000000001" drive="media" />);
    await waitFor(() => expect(screen.getByText("new-one")).toBeInTheDocument());

    fireEvent.click(screen.getByLabelText(/Add tag new-one/));

    await waitFor(() => expect(saveFileTags).toHaveBeenCalledTimes(2));
    await new Promise((r) => setTimeout(r, 100));
    expect(saveFileTags).toHaveBeenCalledTimes(2);
  });
});
