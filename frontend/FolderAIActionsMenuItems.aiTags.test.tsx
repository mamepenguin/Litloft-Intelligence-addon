/**
 * SPEC-ADDON-218 item 6 and I17: the folder AI actions menu offers the AI tags page
 * wherever it offers "generate folder tags".
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";

import { nav, resetNav } from "@/addons/intelligence/aiTagsHarness";

const { toast, api, router } = vi.hoisted(() => ({
  toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() },
  api: {
    batchSuggestedTags: vi.fn(),
    batchSummaries: vi.fn(),
    generateFolderVisualDescription: vi.fn(),
  },
  router: { push: vi.fn(), replace: vi.fn(), back: vi.fn(), prefetch: vi.fn(), refresh: vi.fn() },
}));

vi.mock("@/components/ToastProvider", () => ({ useToast: () => toast }));
vi.mock("next-intl", async () => (await import("@/addons/intelligence/aiTagsHarness")).nextIntlJa());
vi.mock("next/navigation", () => ({
  useRouter: () => router,
  usePathname: () => "/drive/family",
  useSearchParams: () => new URLSearchParams(),
}));
vi.mock("@/addons/intelligence/api", () => api);

import FolderAIActionsMenuItems from "@/addons/intelligence/FolderAIActionsMenuItems";

const AI_TAGS_PATH = "/drive/family/addons/intelligence/ai-tags";
const LABEL = "AI タグを見る";

beforeEach(() => {
  resetNav();
  vi.clearAllMocks();
});

afterEach(() => {
  cleanup();
});

describe("the folder AI actions menu and the AI tags page", () => {
  it("I17: offers the AI tags page exactly while the menu offers its other rows", () => {
    const { container, rerender } = render(
      <FolderAIActionsMenuItems fileIds={["a", "b"]} drive="family" />,
    );
    expect(screen.getByText(LABEL)).toBeInTheDocument();

    rerender(<FolderAIActionsMenuItems fileIds={[]} drive="family" />);

    expect(container.innerHTML).toBe("");
  });

  it("leads to the AI tags page of the folder's drive and queues no batch", () => {
    render(<FolderAIActionsMenuItems fileIds={["a", "b"]} drive="family" />);
    const item = screen.getByText(LABEL);

    const anchor = item.closest("a");
    if (anchor) {
      expect(anchor.getAttribute("href")).toBe(AI_TAGS_PATH);
    } else {
      fireEvent.click(item);
      expect(router.push).toHaveBeenCalledWith(AI_TAGS_PATH);
    }
    expect(api.batchSuggestedTags).not.toHaveBeenCalled();
    expect(nav.pushed).toEqual([]);
  });
});
