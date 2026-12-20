/**
 * SPEC-ADDON-218 I2: the browser's tag rule gives the same answer as the addon's rule
 * on the shared case table ``tests/fixtures/ai_tag_validity_cases.json``.
 */

import { describe, expect, it } from "vitest";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

import { extractValidTags } from "@/lib/frontmatter";

const ROOT = [
  resolve(process.cwd(), "../addons/intelligence"),
  resolve(process.cwd(), "addons/intelligence"),
].find((candidate) => existsSync(resolve(candidate, "manifest.json")))!;

const CASES: Array<{ name: string; tag: string; valid: boolean }> = JSON.parse(
  readFileSync(resolve(ROOT, "tests/fixtures/ai_tag_validity_cases.json"), "utf-8"),
);

describe("the AI tag validity case table", () => {
  it.each(CASES.map((c) => [c.name, c.tag, c.valid] as const))(
    "I2: %s",
    (_name, tag, valid) => {
      expect(extractValidTags({ tags: [tag] })).toEqual(valid ? [tag] : []);
    },
  );
});
