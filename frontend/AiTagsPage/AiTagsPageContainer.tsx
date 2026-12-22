"use client";

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";

import { useCurrentDrive } from "@/components/CurrentDriveProvider";
import { fetchJSON, getDriveFilesWithFileIds } from "@/lib/api";
import { extractValidTags, TagEditRefusedError } from "@/lib/frontmatter";
import type { FileItem } from "@/types";
import {
  dismissSuggestedTag,
  dismissSuggestedTagAll,
  getSuggestedTagFiles,
  getSuggestedTagIndex,
  LLMRequestError,
} from "../api";
import { mergeAndSaveTags } from "../mergeAndSaveTags";
import AiTagsPagePresenter, {
  type AiTagReasonKey,
  type ApproveAllResult,
  type CardError,
  type ConfirmState,
  type DismissConfirmState,
  type RunProgress,
  type TagListError,
} from "./AiTagsPagePresenter";

const PAGE_SIZE = 60;
const MAX_CONCURRENT = 4;
const SEARCH_DEBOUNCE_MS = 250;
const MAX_TAGS = 10;
const SIDE_BY_SIDE_QUERY = "(min-width: 640px)";

function subscribeToMedia(onChange: () => void): () => void {
  if (typeof window.matchMedia !== "function") return () => {};
  const mql = window.matchMedia(SIDE_BY_SIDE_QUERY);
  mql.addEventListener("change", onChange);
  return () => mql.removeEventListener("change", onChange);
}

function isSideBySideNow(): boolean {
  return (
    typeof window.matchMedia === "function" &&
    window.matchMedia(SIDE_BY_SIDE_QUERY).matches
  );
}

function useSideBySideLayout(): boolean {
  return useSyncExternalStore(subscribeToMedia, isSideBySideNow, () => false);
}

const fold = (value: string) => value.trim().toLowerCase();

function isMarkdownFile(file: Pick<FileItem, "mime_type" | "filename">): boolean {
  return (
    file.mime_type === "text/markdown" ||
    file.filename.toLowerCase().endsWith(".md")
  );
}

function fileHasTag(tags: string[], tag: string): boolean {
  const key = fold(tag);
  return tags.some((candidate) => fold(candidate) === key);
}

function tagsWouldDrop(tags: string[]): boolean {
  const kept = extractValidTags({ tags });
  return (
    kept.length !== tags.length ||
    kept.some((tag, index) => tag !== tags[index])
  );
}

function errorStatus(err: unknown): number | null {
  return err instanceof LLMRequestError ? err.status : null;
}

function errorTagListState(err: unknown): TagListError {
  const status = errorStatus(err);
  if (status === 403) return "locked";
  if (status === 404) return "unavailable";
  return "failed";
}

function approveErrorKey(err: unknown): AiTagReasonKey {
  if (err instanceof TagEditRefusedError) return "errorNoteRefused";
  return "errorSaveFailed";
}

type ApproveOutcome =
  | { kind: "applied"; fileName: string }
  | { kind: "skipped"; fileName: string }
  | { kind: "failed"; fileName: string; reasonKey: AiTagReasonKey };

async function readFile(fileId: string): Promise<FileItem> {
  return fetchJSON<FileItem>(`/api/files/${fileId}`);
}

async function approveFile(
  fileId: string,
  tag: string,
  skipIfPresent: boolean,
): Promise<ApproveOutcome> {
  let file: FileItem;
  try {
    file = await readFile(fileId);
  } catch {
    return { kind: "failed", fileName: fileId, reasonKey: "errorReadFailed" };
  }
  if (skipIfPresent && fileHasTag(file.tags, tag)) {
    return { kind: "skipped", fileName: file.filename };
  }
  if (file.tags.length >= MAX_TAGS) {
    return {
      kind: "failed",
      fileName: file.filename,
      reasonKey: "errorTagLimit",
    };
  }
  if (!isMarkdownFile(file) && tagsWouldDrop(file.tags)) {
    return {
      kind: "failed",
      fileName: file.filename,
      reasonKey: "errorUnsavableTags",
    };
  }
  try {
    await mergeAndSaveTags(file, [tag]);
  } catch (err) {
    return {
      kind: "failed",
      fileName: file.filename,
      reasonKey: approveErrorKey(err),
    };
  }
  let after: FileItem;
  try {
    after = await readFile(fileId);
  } catch {
    return {
      kind: "failed",
      fileName: file.filename,
      reasonKey: "errorReadFailed",
    };
  }
  if (
    !fileHasTag(after.tags, tag) ||
    !file.tags.every((previous) => fileHasTag(after.tags, previous))
  ) {
    return {
      kind: "failed",
      fileName: file.filename,
      reasonKey: "errorNotApplied",
    };
  }
  return { kind: "applied", fileName: file.filename };
}

export default function AiTagsPageContainer() {
  const drive = useCurrentDrive();
  const pathname = usePathname();
  const router = useRouter();
  const searchParams = useSearchParams();
  const activeDrive = drive ?? "";
  const selectedTag = (searchParams.get("tag") ?? "").trim();
  const basePath =
    pathname || `/drive/${encodeURIComponent(activeDrive)}/addons/intelligence/ai-tags`;

  const mountedRef = useRef(true);
  const selectedTagRef = useRef(selectedTag);
  const runTokenRef = useRef(0);
  const tagsReqRef = useRef(0);
  const filesReqRef = useRef(0);
  const listingReqRef = useRef(0);

  const [searchInput, setSearchInput] = useState("");
  const [debouncedQuery, setDebouncedQuery] = useState("");
  const [tagIndex, setTagIndex] = useState<{
    data: Awaited<ReturnType<typeof getSuggestedTagIndex>> | null;
    total: number | null;
  }>({ data: null, total: null });
  const tagList = tagIndex.data;
  const totalTags = tagIndex.total;
  const [tagListLoading, setTagListLoading] = useState(true);
  const [tagListError, setTagListError] = useState<TagListError>(null);
  const [tagListReloadTick, setTagListReloadTick] = useState(0);
  const isWide = useSideBySideLayout();
  const autoSelectedRef = useRef<string | null>(null);

  const [tagFiles, setTagFiles] = useState<
    Awaited<ReturnType<typeof getSuggestedTagFiles>> | null
  >(null);
  const [tagFilesLoading, setTagFilesLoading] = useState(false);
  const [tagFilesError, setTagFilesError] = useState<TagListError>(null);
  const [tagFilesReloadTick, setTagFilesReloadTick] = useState(0);
  const [heldIds, setHeldIds] = useState<string[] | null>(null);

  const [page, setPage] = useState(1);
  const [files, setFiles] = useState<FileItem[]>([]);
  const [listingLoading, setListingLoading] = useState(false);
  const [listingError, setListingError] = useState(false);
  const [listingReloadTick, setListingReloadTick] = useState(0);

  const [running, setRunning] = useState<RunProgress | null>(null);
  const [result, setResult] = useState<ApproveAllResult | null>(null);
  const [cardErrors, setCardErrors] = useState<Record<string, CardError>>({});
  const [busyIds, setBusyIds] = useState<Set<string>>(new Set());
  const [confirm, setConfirm] = useState<ConfirmState | null>(null);
  const [confirmBusy, setConfirmBusy] = useState(false);
  const [confirmError, setConfirmError] = useState(false);
  const [dismissFetchBusy, setDismissFetchBusy] = useState(false);
  const [dismissConfirm, setDismissConfirm] =
    useState<DismissConfirmState | null>(null);
  const [dismissing, setDismissing] = useState<string | null>(null);
  const [dismissResult, setDismissResult] = useState<number | null>(null);
  const [dismissFetchError, setDismissFetchError] = useState(false);
  const [dismissRequestError, setDismissRequestError] = useState(false);

  const bulkLocked =
    confirmBusy ||
    confirm !== null ||
    running !== null ||
    dismissFetchBusy ||
    dismissConfirm !== null ||
    dismissing !== null;

  // The cards, held ids and run result belong to the tag they were loaded for;
  // dropping them in the render that sees another tag leaves no frame in which
  // an action on an old card would read the new tag.
  const [loadedTag, setLoadedTag] = useState(selectedTag);
  if (loadedTag !== selectedTag) {
    setLoadedTag(selectedTag);
    setTagFiles(null);
    setTagFilesError(null);
    setTagFilesLoading(selectedTag !== "");
    setHeldIds(null);
    setFiles([]);
    setPage(1);
    setResult(null);
    setCardErrors({});
    setDismissConfirm(null);
    setDismissResult(null);
    setDismissFetchError(false);
    setDismissRequestError(false);
  }

  useEffect(() => {
    selectedTagRef.current = selectedTag;
  }, [selectedTag]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      runTokenRef.current += 1;
    };
  }, []);

  useEffect(() => {
    const timer = setTimeout(
      () => setDebouncedQuery(searchInput.trim()),
      SEARCH_DEBOUNCE_MS,
    );
    return () => clearTimeout(timer);
  }, [searchInput]);

  useEffect(() => {
    if (!activeDrive) return;
    const request = ++tagsReqRef.current;
    const query = debouncedQuery;
    let cancelled = false;
    setTagListLoading(true);
    getSuggestedTagIndex(activeDrive, query)
      .then((res) => {
        if (cancelled || request !== tagsReqRef.current) return;
        setTagIndex((prev) => ({
          data: res,
          total: res.available
            ? query === ""
              ? res.total_tags
              : (prev.total ?? res.total_tags)
            : null,
        }));
        setTagListError(null);
      })
      .catch((err) => {
        if (cancelled || request !== tagsReqRef.current) return;
        setTagListError(errorTagListState(err));
      })
      .finally(() => {
        if (!cancelled && request === tagsReqRef.current) {
          setTagListLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [activeDrive, debouncedQuery, tagListReloadTick]);

  useEffect(() => {
    if (selectedTag !== "") {
      autoSelectedRef.current = null;
      return;
    }
    if (
      !isWide ||
      !activeDrive ||
      tagListLoading ||
      tagListError !== null ||
      !tagList ||
      !tagList.available ||
      tagList.tags.length === 0
    ) {
      return;
    }
    const firstTag = [...tagList.tags].sort(
      (a, b) => b.count - a.count || a.tag.localeCompare(b.tag),
    )[0]?.tag;
    if (!firstTag) return;
    const key = `${activeDrive}\u0000${firstTag}`;
    if (autoSelectedRef.current === key) return;
    autoSelectedRef.current = key;
    router.replace(`${basePath}?tag=${encodeURIComponent(firstTag)}`);
  }, [
    activeDrive,
    basePath,
    isWide,
    router,
    selectedTag,
    tagList,
    tagListError,
    tagListLoading,
  ]);

  useEffect(() => {
    if (!activeDrive || !selectedTag) {
      filesReqRef.current += 1;
      setTagFiles(null);
      setTagFilesError(null);
      setTagFilesLoading(false);
      setHeldIds(null);
      setFiles([]);
      setListingError(false);
      setListingLoading(false);
      setPage(1);
      setResult(null);
      setCardErrors({});
      return;
    }
    const request = ++filesReqRef.current;
    let cancelled = false;
    setTagFilesLoading(true);
    setTagFilesError(null);
    getSuggestedTagFiles(activeDrive, selectedTag)
      .then((res) => {
        if (cancelled || request !== filesReqRef.current) return;
        setTagFiles(res);
        if (res.available) {
          setHeldIds(res.file_ids);
          setFiles([]);
          setListingError(false);
          setListingLoading(false);
          setPage(1);
          setResult(null);
          setCardErrors({});
        } else {
          setHeldIds(null);
        }
      })
      .catch((err) => {
        if (cancelled || request !== filesReqRef.current) return;
        setTagFilesError(errorTagListState(err));
      })
      .finally(() => {
        if (!cancelled && request === filesReqRef.current) {
          setTagFilesLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [activeDrive, selectedTag, tagFilesReloadTick]);

  const heldCount = heldIds ? heldIds.length : null;
  const heldKey = heldIds ? heldIds.join("\u0000") : "";
  const totalPages = Math.max(1, Math.ceil((heldCount ?? 0) / PAGE_SIZE));

  useEffect(() => {
    if (page > totalPages) setPage(totalPages);
  }, [page, totalPages]);

  useEffect(() => {
    if (
      !activeDrive ||
      !selectedTag ||
      !heldIds ||
      heldIds.length === 0 ||
      running !== null
    ) {
      return;
    }
    const request = ++listingReqRef.current;
    let cancelled = false;
    setListingLoading(true);
    setListingError(false);
    getDriveFilesWithFileIds(
      activeDrive,
      { sort: "title", order: "asc", page, limit: PAGE_SIZE },
      heldIds,
    )
      .then((res) => {
        if (cancelled || request !== listingReqRef.current) return;
        setFiles(res.data);
      })
      .catch(() => {
        if (cancelled || request !== listingReqRef.current) return;
        setListingError(true);
      })
      .finally(() => {
        if (!cancelled && request === listingReqRef.current) {
          setListingLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [
    activeDrive,
    selectedTag,
    heldKey,
    heldIds,
    page,
    running,
    listingReloadTick,
  ]);

  const heldIdSet = new Set(heldIds ?? []);
  const displayedFiles = files.filter((file) => heldIdSet.has(file.id));

  // A save can end after another tag was chosen; the held ids then belong to
  // that tag, and a file still pending there must stay.
  function dropHeldId(tag: string, fileId: string) {
    if (fold(selectedTagRef.current) !== fold(tag)) return;
    setHeldIds((prev) =>
      prev ? prev.filter((id) => id !== fileId) : prev,
    );
  }

  function dropFileFromTagRow(tag: string) {
    const key = fold(tag);
    if (!key) return;
    setTagIndex((prev) => {
      const data = prev.data;
      if (!data || !data.available) return prev;
      const index = data.tags.findIndex((row) => fold(row.tag) === key);
      if (index < 0) return prev;
      const row = data.tags[index];
      if (row.count <= 1) {
        return {
          data: {
            ...data,
            total_tags: Math.max(0, data.total_tags - 1),
            tags: data.tags.filter((_, i) => i !== index),
          },
          total:
            prev.total === null ? null : Math.max(0, prev.total - 1),
        };
      }
      return {
        ...prev,
        data: {
          ...data,
          tags: data.tags.map((rowItem, i) =>
            i === index ? { ...rowItem, count: rowItem.count - 1 } : rowItem,
          ),
        },
      };
    });
  }

  function clearCardError(fileId: string) {
    setCardErrors((prev) => {
      if (!(fileId in prev)) return prev;
      const next = { ...prev };
      delete next[fileId];
      return next;
    });
  }

  async function handleApprove(file: FileItem) {
    if (
      !activeDrive ||
      !selectedTag ||
      bulkLocked ||
      busyIds.has(file.id)
    ) {
      return;
    }
    setBusyIds((prev) => new Set(prev).add(file.id));
    clearCardError(file.id);
    const outcome = await approveFile(file.id, selectedTag, false);
    if (!mountedRef.current) return;
    if (outcome.kind === "failed") {
      setCardErrors((prev) => ({
        ...prev,
        [file.id]: { action: "approve", reasonKey: outcome.reasonKey },
      }));
    } else {
      dropHeldId(selectedTag, file.id);
      dropFileFromTagRow(selectedTag);
    }
    setBusyIds((prev) => {
      const next = new Set(prev);
      next.delete(file.id);
      return next;
    });
  }

  async function handleDismiss(file: FileItem) {
    if (
      !activeDrive ||
      !selectedTag ||
      bulkLocked ||
      busyIds.has(file.id)
    ) {
      return;
    }
    setBusyIds((prev) => new Set(prev).add(file.id));
    clearCardError(file.id);
    try {
      await dismissSuggestedTag(file.id, selectedTag, activeDrive);
      if (!mountedRef.current) return;
      dropHeldId(selectedTag, file.id);
      dropFileFromTagRow(selectedTag);
    } catch {
      if (!mountedRef.current) return;
      setCardErrors((prev) => ({
        ...prev,
        [file.id]: { action: "dismiss", reasonKey: "errorDismissFailed" },
      }));
    } finally {
      if (mountedRef.current) {
        setBusyIds((prev) => {
          const next = new Set(prev);
          next.delete(file.id);
          return next;
        });
      }
    }
  }

  function handleRetryCard(file: FileItem) {
    const error = cardErrors[file.id];
    if (error?.action === "dismiss") {
      void handleDismiss(file);
    } else {
      void handleApprove(file);
    }
  }

  async function handleApproveAll() {
    if (
      !activeDrive ||
      !selectedTag ||
      bulkLocked ||
      busyIds.size > 0
    ) {
      return;
    }
    setConfirmBusy(true);
    setConfirmError(false);
    try {
      const res = await getSuggestedTagFiles(activeDrive, selectedTag);
      if (!mountedRef.current) return;
      if (!res.available) {
        setTagFiles(res);
        setHeldIds(null);
        return;
      }
      if (res.file_ids.length === 0) {
        setTagFiles(res);
        setHeldIds([]);
        setFiles([]);
        return;
      }
      setConfirm({
        tag: selectedTag,
        fileIds: res.file_ids,
        total: res.total,
      });
    } catch {
      if (mountedRef.current) setConfirmError(true);
    } finally {
      if (mountedRef.current) setConfirmBusy(false);
    }
  }

  async function runApproveAll(tag: string, ids: string[]) {
    if (!activeDrive || ids.length === 0) return;
    const token = ++runTokenRef.current;
    const isActive = () =>
      mountedRef.current && runTokenRef.current === token;
    setResult(null);
    setConfirmError(false);
    setCardErrors((prev) => {
      let changed = false;
      const next = { ...prev };
      for (const id of ids) {
        if (id in next) {
          delete next[id];
          changed = true;
        }
      }
      return changed ? next : prev;
    });
    setRunning({ tag, total: ids.length, processed: 0 });
    let nextIndex = 0;
    let applied = 0;
    let skipped = 0;
    const failed: ApproveAllResult["failed"] = [];

    const worker = async () => {
      while (isActive()) {
        const index = nextIndex++;
        if (index >= ids.length) return;
        const id = ids[index];
        const outcome = await approveFile(id, tag, true);
        if (!isActive()) return;
        if (outcome.kind === "applied") applied += 1;
        else if (outcome.kind === "skipped") skipped += 1;
        else {
          failed.push({
            fileId: id,
            fileName: outcome.fileName,
            reasonKey: outcome.reasonKey,
          });
        }
        if (outcome.kind !== "failed") {
          dropHeldId(tag, id);
          dropFileFromTagRow(tag);
        }
        setRunning((prev) =>
          prev ? { ...prev, processed: prev.processed + 1 } : prev,
        );
      }
    };

    const workerCount = Math.min(MAX_CONCURRENT, ids.length);
    await Promise.all(
      Array.from({ length: workerCount }, () => worker()),
    );
    if (!isActive()) return;
    setRunning(null);
    if (fold(selectedTagRef.current) !== fold(tag)) return;
    setResult({ applied, skipped, failed });
    if (failed.length > 0) {
      setCardErrors((prev) => {
        const next = { ...prev };
        for (const item of failed) {
          next[item.fileId] = {
            action: "approve",
            reasonKey: item.reasonKey,
          };
        }
        return next;
      });
    }
  }

  function handleConfirmApprove() {
    if (!confirm) return;
    const { tag, fileIds } = confirm;
    setConfirm(null);
    void runApproveAll(tag, fileIds);
  }

  async function handleDismissAll() {
    if (
      !activeDrive ||
      !selectedTag ||
      bulkLocked ||
      busyIds.size > 0
    ) {
      return;
    }
    const tag = selectedTag;
    setDismissFetchBusy(true);
    setDismissFetchError(false);
    setDismissRequestError(false);
    setDismissResult(null);
    try {
      const res = await getSuggestedTagFiles(activeDrive, tag);
      if (!mountedRef.current) return;
      if (fold(selectedTagRef.current) !== fold(tag)) return;
      if (!res.available) {
        setTagFiles(res);
        setHeldIds(null);
        return;
      }
      if (res.file_ids.length === 0) {
        setTagFiles(res);
        setHeldIds([]);
        setFiles([]);
        return;
      }
      setDismissConfirm({
        tag,
        fileIds: res.file_ids,
        total: res.total,
      });
    } catch {
      if (mountedRef.current && fold(selectedTagRef.current) === fold(tag)) {
        setDismissFetchError(true);
      }
    } finally {
      if (mountedRef.current) setDismissFetchBusy(false);
    }
  }

  async function runDismissAll(tag: string, ids: string[]) {
    if (!activeDrive || ids.length === 0) return;
    setDismissing(tag);
    setDismissRequestError(false);
    try {
      const res = await dismissSuggestedTagAll(tag, ids, activeDrive);
      if (!mountedRef.current) return;
      setTagListReloadTick((value) => value + 1);
      if (fold(selectedTagRef.current) !== fold(tag)) return;
      setResult(null);
      setCardErrors({});
      setDismissResult(res.dismissed > 0 ? res.dismissed : null);
      setTagFilesReloadTick((value) => value + 1);
    } catch {
      if (!mountedRef.current) return;
      if (fold(selectedTagRef.current) !== fold(tag)) return;
      setDismissRequestError(true);
    } finally {
      if (mountedRef.current) setDismissing(null);
    }
  }

  function handleConfirmDismiss() {
    if (!dismissConfirm) return;
    const { tag, fileIds } = dismissConfirm;
    setDismissConfirm(null);
    void runDismissAll(tag, fileIds);
  }

  function handleRetryFailed() {
    if (!result || bulkLocked || busyIds.size > 0 || !selectedTag) return;
    const ids = result.failed.map((item) => item.fileId);
    if (ids.length === 0) return;
    void runApproveAll(selectedTag, ids);
  }

  function handleSelectTag(tag: string) {
    if (bulkLocked) return;
    if (fold(tag) === fold(selectedTag)) return;
    router.push(`${basePath}?tag=${encodeURIComponent(tag)}`);
  }

  function handleClearTag() {
    if (bulkLocked) return;
    router.push(basePath);
  }

  function handlePrevPage() {
    if (bulkLocked) return;
    setPage((value) => Math.max(1, value - 1));
  }

  function handleNextPage() {
    if (bulkLocked) return;
    setPage((value) => Math.min(totalPages, value + 1));
  }

  return (
    <AiTagsPagePresenter
      drive={activeDrive}
      basePath={basePath}
      tagList={tagList}
      totalTags={totalTags}
      tagListLoading={tagListLoading}
      tagListError={tagListError}
      searchInput={searchInput}
      searchQuery={debouncedQuery}
      onSearchInputChange={setSearchInput}
      onRetryTags={() => setTagListReloadTick((value) => value + 1)}
      selectedTag={selectedTag}
      onSelectTag={handleSelectTag}
      onClearTag={handleClearTag}
      isWide={isWide}
      tagFiles={tagFiles}
      tagFilesLoading={tagFilesLoading}
      tagFilesError={tagFilesError}
      onRetryTagFiles={() => setTagFilesReloadTick((value) => value + 1)}
      heldCount={heldCount}
      files={displayedFiles}
      listingLoading={listingLoading}
      listingError={listingError}
      onRetryListing={() => setListingReloadTick((value) => value + 1)}
      page={page}
      totalPages={totalPages}
      onPrevPage={handlePrevPage}
      onNextPage={handleNextPage}
      running={running}
      result={result}
      cardErrors={cardErrors}
      busyIds={busyIds}
      confirmBusy={confirmBusy}
      confirmError={confirmError}
      dismissFetchBusy={dismissFetchBusy}
      dismissConfirm={dismissConfirm}
      dismissing={dismissing !== null}
      dismissResult={dismissResult}
      dismissFetchError={dismissFetchError}
      dismissRequestError={dismissRequestError}
      onApproveAll={() => void handleApproveAll()}
      onDismissAll={() => void handleDismissAll()}
      onApprove={(file) => void handleApprove(file)}
      onDismiss={(file) => void handleDismiss(file)}
      onRetryCard={handleRetryCard}
      onRetryFailed={handleRetryFailed}
      confirm={confirm}
      onCancelConfirm={() => setConfirm(null)}
      onConfirmApprove={handleConfirmApprove}
      onCancelDismissConfirm={() => setDismissConfirm(null)}
      onConfirmDismiss={handleConfirmDismiss}
    />
  );
}
