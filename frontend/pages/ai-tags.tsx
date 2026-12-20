"use client";

import { Suspense } from "react";
import AiTagsPage from "../AiTagsPage";

export default function AiTagsPageRoute() {
  return (
    <Suspense fallback={null}>
      <AiTagsPage />
    </Suspense>
  );
}
