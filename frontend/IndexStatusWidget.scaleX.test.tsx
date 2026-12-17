/**
 * SPEC-ADDON-214 (SPEC-CORE-214 I7): the index progress bars fill with
 * `scaleX(fraction)` at the track's width, never with a percentage width.
 */

import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen } from "@testing-library/react";

vi.mock("@/addons/intelligence/api", () => ({
  getSearchStatus: vi.fn(),
  searchQueuePause: vi.fn(),
  searchQueueResume: vi.fn(),
  getFailedJobs: vi.fn(),
}));

import IndexStatusWidget from "@/addons/intelligence/IndexStatusWidget";
import { getSearchStatus } from "@/addons/intelligence/api";

const mockedStatus = getSearchStatus as unknown as ReturnType<typeof vi.fn>;

beforeEach(() => {
  vi.clearAllMocks();
  mockedStatus.mockResolvedValue({
    available: true,
    indexed: { total: 40, metadata: 40, clip: 40, whisper: 0, text: 0, ocr: 3 },
    pending: { total: 2, metadata: 0, clip: 0, whisper: 0, text: 0, ocr: 2 },
    queue: { processing: 0, waiting: 0, paused: false, tasks: {} },
  });
});

describe("SPEC-ADDON-214 the index progress bars", () => {
  it("draw the OCR bar, three of five done, as scaleX(0.6), and no fill narrower than its track", async () => {
    const { container } = render(<IndexStatusWidget />);
    await screen.findByText(/Text in image.*3 \/ 5|semanticSearch\.ocrFiles/);

    const all = [container, ...container.querySelectorAll<HTMLElement>("*")] as HTMLElement[];
    const partialWidths = all.map((el) => el.style.width).filter((w) => /%$/.test(w) && w !== "100%");
    const scales = all
      .map((el) => el.style.transform.match(/scaleX\(\s*([\d.]+)\s*\)/)?.[1])
      .filter((v): v is string => v !== undefined)
      .map(Number);

    expect(partialWidths).toEqual([]);
    expect(scales.some((f) => Math.abs(f - 0.6) < 1e-6)).toBe(true);
  });
});
