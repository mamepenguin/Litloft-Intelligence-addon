"use client";

import type { ReactNode } from "react";
import { useTranslations } from "next-intl";
import {
  AlertCircle,
  Check,
  ChevronLeft,
  Loader2,
  Lock,
  Search,
  Sparkles,
  Tag,
} from "lucide-react";

import { Button, buttonClass } from "@/components/Button";
import { PageFrame } from "@/components/PageFrame";
import { PageHeader } from "@/components/PageHeader";
import { FileTypeIcon } from "@/components/FileTypeIcon";
import { formatDuration } from "@/lib/format";
import { hasKnownLength } from "@/lib/primaryMeta";
import { hasThumbnail } from "@/lib/textExcerpt";
import { thumbnailSrc } from "@/lib/api";
import type { FileItem } from "@/types";
import type {
  SuggestedTagFileIdsResponse,
  SuggestedTagIndexResponse,
} from "../api";

export type TagListError = "locked" | "unavailable" | "failed" | null;

export type AiTagReasonKey =
  | "errorTagLimit"
  | "errorUnsavableTags"
  | "errorNotApplied"
  | "errorNoteRefused"
  | "errorSaveFailed"
  | "errorDismissFailed"
  | "errorReadFailed";

export interface CardError {
  action: "approve" | "dismiss";
  reasonKey: AiTagReasonKey;
}

export interface RunProgress {
  tag: string;
  total: number;
  processed: number;
}

export interface ApproveAllResult {
  applied: number;
  skipped: number;
  failed: Array<{ fileId: string; fileName: string; reasonKey: AiTagReasonKey }>;
}

export interface ConfirmState {
  tag: string;
  fileIds: string[];
  total: number;
}

export interface DismissConfirmState {
  tag: string;
  fileIds: string[];
  total: number;
}

export interface AiTagsPagePresenterProps {
  drive: string;
  basePath: string;
  tagList: SuggestedTagIndexResponse | null;
  totalTags: number | null;
  tagListLoading: boolean;
  tagListError: TagListError;
  searchInput: string;
  searchQuery: string;
  onSearchInputChange: (value: string) => void;
  onRetryTags: () => void;
  selectedTag: string;
  onSelectTag: (tag: string) => void;
  onClearTag: () => void;
  isWide: boolean;
  tagFiles: SuggestedTagFileIdsResponse | null;
  tagFilesLoading: boolean;
  tagFilesError: TagListError;
  onRetryTagFiles: () => void;
  heldCount: number | null;
  files: FileItem[];
  listingLoading: boolean;
  listingError: boolean;
  onRetryListing: () => void;
  page: number;
  totalPages: number;
  onPrevPage: () => void;
  onNextPage: () => void;
  running: RunProgress | null;
  result: ApproveAllResult | null;
  cardErrors: Record<string, CardError>;
  busyIds: ReadonlySet<string>;
  confirmBusy: boolean;
  confirmError: boolean;
  dismissFetchBusy: boolean;
  dismissConfirm: DismissConfirmState | null;
  dismissing: boolean;
  dismissResult: number | null;
  dismissFetchError: boolean;
  dismissRequestError: boolean;
  onApproveAll: () => void;
  onDismissAll: () => void;
  onApprove: (file: FileItem) => void;
  onDismiss: (file: FileItem) => void;
  onRetryCard: (file: FileItem) => void;
  onRetryFailed: () => void;
  confirm: ConfirmState | null;
  onCancelConfirm: () => void;
  onConfirmApprove: () => void;
  onCancelDismissConfirm: () => void;
  onConfirmDismiss: () => void;
}

const MAX_TAG_ROWS = 1000;

function formatCount(value: number): string {
  return value.toLocaleString("ja-JP");
}

function StatePanel({
  icon,
  title,
  body,
  action,
}: {
  icon: ReactNode;
  title: string;
  body: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex min-h-[176px] max-w-xl flex-col gap-2 rounded-xl bg-bg-elevated p-6">
      <div>{icon}</div>
      <div className="text-base font-semibold leading-[1.4] text-text-primary">
        {title}
      </div>
      <div className="text-sm leading-[1.55] text-text-muted">{body}</div>
      {action && <div className="mt-1">{action}</div>}
    </div>
  );
}

function LoadingPanel({ label }: { label: string }) {
  return (
    <div className="flex min-h-[176px] max-w-xl flex-col gap-2 rounded-xl bg-bg-elevated p-6">
      <div className="text-text-muted">
        <Loader2 size={22} className="animate-spin" aria-hidden="true" />
      </div>
      <div className="text-base font-semibold leading-[1.4] text-text-primary">
        {label}
      </div>
    </div>
  );
}

function AiTagCard({
  file,
  error,
  disabled,
  busy,
  onApprove,
  onDismiss,
  onRetry,
}: {
  file: FileItem;
  error: CardError | undefined;
  disabled: boolean;
  busy: boolean;
  onApprove: () => void;
  onDismiss: () => void;
  onRetry: () => void;
}) {
  const t = useTranslations("aiTags");
  const locked = disabled || busy;

  return (
    <div className="flex min-w-0 flex-col overflow-hidden rounded-xl bg-bg-card shadow-card">
      <div className="relative aspect-video overflow-hidden bg-bg-elevated">
        {hasThumbnail(file) ? (
          <img
            src={thumbnailSrc(file)}
            alt=""
            loading="lazy"
            draggable={false}
            className="h-full w-full object-cover"
          />
        ) : (
          <div className="flex h-full w-full items-center justify-center">
            <FileTypeIcon
              fileType={file.file_type}
              size={28}
              className="text-text-muted"
            />
          </div>
        )}
        {file.file_type === "video" && hasKnownLength(file) && (
          <span className="absolute bottom-2 right-2 rounded-lg bg-black/70 px-1.5 py-0.5 text-xs font-medium tabular-nums text-white">
            {formatDuration(file.duration)}
          </span>
        )}
      </div>
      <div className="flex flex-1 flex-col gap-1 p-3">
        <div className="line-clamp-2 text-base font-medium leading-[1.4] text-text-primary">
          {file.title}
        </div>
        <div className="truncate text-[13px] leading-[1.45] text-text-muted">
          {file.folder_path}
        </div>
        {error && (
          <div className="mt-1 flex items-start gap-1.5 text-danger">
            <AlertCircle
              size={14}
              className="mt-0.5 shrink-0"
              aria-hidden="true"
            />
            <span className="min-w-0 flex-1 text-[13px] leading-[1.45]">
              {t(error.reasonKey)}
            </span>
            <Button
              variant="ghost"
              size="sm"
              disabled={disabled || busy}
              onClick={onRetry}
              className="shrink-0 px-2 py-0.5 text-xs"
            >
              {t("retryAction")}
            </Button>
          </div>
        )}
        <div className="mt-auto flex gap-2 pt-2">
          <Button
            variant="secondary"
            disabled={locked}
            onClick={onApprove}
            className="flex-1"
          >
            {t("approve")}
          </Button>
          <Button variant="ghost" disabled={locked} onClick={onDismiss}>
            {t("dismiss")}
          </Button>
        </div>
      </div>
    </div>
  );
}

function ResultPanel({
  result,
  onRetryFailed,
  retryDisabled,
}: {
  result: ApproveAllResult;
  onRetryFailed: () => void;
  retryDisabled: boolean;
}) {
  const t = useTranslations("aiTags");
  return (
    <div className="mb-4 flex flex-col gap-2.5 rounded-xl bg-accent-teal/8 px-5 py-4">
      <div className="flex items-center gap-2 text-base font-semibold leading-[1.4] text-accent-teal">
        <Check size={18} strokeWidth={2.2} aria-hidden="true" />
        <span>{t("resultApplied", { count: formatCount(result.applied) })}</span>
      </div>
      <div className="text-sm leading-[1.5] text-text-muted">
        {t("resultSkipped", { count: formatCount(result.skipped) })}
      </div>
      <div className="flex items-center gap-2 text-sm font-semibold leading-[1.4] text-danger">
        <AlertCircle size={16} aria-hidden="true" />
        <span>{t("resultFailed", { count: formatCount(result.failed.length) })}</span>
      </div>
      {result.failed.length > 0 && (
        <div>
          {result.failed.map((item) => (
            <div
              key={item.fileId}
              className="flex justify-between gap-4 border-t border-bg-border py-1.5 text-sm leading-[1.5]"
            >
              <span>{item.fileName}</span>
              <span className="text-danger">{t(item.reasonKey)}</span>
            </div>
          ))}
        </div>
      )}
      {result.failed.length > 0 && (
        <div>
          <Button
            variant="secondary"
            onClick={onRetryFailed}
            disabled={retryDisabled}
          >
            {t("retryFailed", { count: formatCount(result.failed.length) })}
          </Button>
        </div>
      )}
    </div>
  );
}

function DismissResultPanel({ count }: { count: number }) {
  const t = useTranslations("aiTags");
  return (
    <div className="mb-4 flex items-center gap-2 rounded-xl border border-bg-border bg-bg-elevated px-3 py-2.5 text-sm leading-[1.4] text-text-primary">
      <span>{t("dismissResult", { count: formatCount(count) })}</span>
    </div>
  );
}

function DismissConfirmDialog({
  confirm,
  onCancel,
  onConfirm,
}: {
  confirm: DismissConfirmState;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  const t = useTranslations("aiTags");
  const count = confirm.fileIds.length;
  const capped = confirm.total > count;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 p-4">
      <div
        role="dialog"
        aria-modal="true"
        aria-label={t("dismissConfirmDialogLabel")}
        className="flex w-full max-w-[440px] flex-col gap-4 rounded-2xl bg-bg-card p-6 shadow-lg"
      >
        <h2 className="text-lg font-bold leading-[1.4] text-text-primary">
          {t("dismissConfirmTitle", {
            tag: confirm.tag,
            count: formatCount(count),
          })}
        </h2>
        <p className="text-[15px] leading-[1.6] text-text-primary">
          {t("dismissConfirmBody", { count: formatCount(count) })}
        </p>
        {capped && (
          <p className="text-sm leading-[1.5] text-text-muted">
            {t("confirmCapped", {
              total: formatCount(confirm.total),
              shown: formatCount(count),
            })}
          </p>
        )}
        <div className="flex justify-end gap-3">
          <Button variant="secondary" onClick={onCancel}>
            {t("cancel")}
          </Button>
          <Button variant="danger" onClick={onConfirm}>
            {t("dismissConfirmAction", { count: formatCount(count) })}
          </Button>
        </div>
      </div>
    </div>
  );
}

function ConfirmDialog({
  confirm,
  onCancel,
  onConfirm,
}: {
  confirm: ConfirmState;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  const t = useTranslations("aiTags");
  const count = confirm.fileIds.length;
  const capped = confirm.total > count;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 p-4">
      <div
        role="dialog"
        aria-modal="true"
        aria-label={t("confirmDialogLabel")}
        className="flex w-full max-w-[440px] flex-col gap-4 rounded-2xl bg-bg-card p-6 shadow-lg"
      >
        <h2 className="text-lg font-bold leading-[1.4] text-text-primary">
          {t("confirmTitle", { tag: confirm.tag, count: formatCount(count) })}
        </h2>
        <p className="text-[15px] leading-[1.6] text-text-primary">
          {t("confirmBody", { tag: confirm.tag, count: formatCount(count) })}
        </p>
        {capped && (
          <p className="text-sm leading-[1.5] text-text-muted">
            {t("confirmCapped", {
              total: formatCount(confirm.total),
              shown: formatCount(count),
            })}
          </p>
        )}
        <div className="flex justify-end gap-3">
          <Button variant="secondary" onClick={onCancel}>
            {t("cancel")}
          </Button>
          <Button variant="primary" onClick={onConfirm}>
            {t("confirmAction", { count: formatCount(count) })}
          </Button>
        </div>
      </div>
    </div>
  );
}

export default function AiTagsPagePresenter({
  drive,
  basePath,
  tagList,
  totalTags,
  tagListLoading,
  tagListError,
  searchInput,
  searchQuery,
  onSearchInputChange,
  onRetryTags,
  selectedTag,
  onSelectTag,
  onClearTag,
  isWide,
  tagFiles,
  tagFilesLoading,
  tagFilesError,
  onRetryTagFiles,
  heldCount,
  files,
  listingLoading,
  listingError,
  onRetryListing,
  page,
  totalPages,
  onPrevPage,
  onNextPage,
  running,
  result,
  cardErrors,
  busyIds,
  confirmBusy,
  confirmError,
  dismissFetchBusy,
  dismissConfirm,
  dismissing,
  dismissResult,
  dismissFetchError,
  dismissRequestError,
  onApproveAll,
  onDismissAll,
  onApprove,
  onDismiss,
  onRetryCard,
  onRetryFailed,
  confirm,
  onCancelConfirm,
  onConfirmApprove,
  onCancelDismissConfirm,
  onConfirmDismiss,
}: AiTagsPagePresenterProps) {
  const t = useTranslations("aiTags");
  const bulkLocked =
    confirmBusy ||
    confirm !== null ||
    running !== null ||
    dismissFetchBusy ||
    dismissConfirm !== null ||
    dismissing;
  const bulkActionsDisabled = bulkLocked || busyIds.size > 0;
  const driveHref = `/drive/${encodeURIComponent(drive)}`;
  const listHref = `${driveHref}/addons/intelligence/ai-tags`;
  const redirect = selectedTag
    ? `${basePath}?tag=${encodeURIComponent(selectedTag)}`
    : basePath;
  const unlockHref = `/unlock?redirect=${encodeURIComponent(redirect)}`;

  const off =
    tagList?.available === false || tagFiles?.available === false;
  const sortedTags =
    tagList && tagList.available
      ? [...tagList.tags].sort(
          (a, b) => b.count - a.count || a.tag.localeCompare(b.tag),
        )
      : [];
  const showsCapped =
    tagList &&
    tagList.available &&
    tagList.total_tags > sortedTags.length &&
    sortedTags.length >= MAX_TAG_ROWS;

  let state: ReactNode = null;
  if (tagListError === "locked") {
    state = (
      <StatePanel
        icon={<Lock size={22} strokeWidth={1.8} className="text-text-primary" aria-hidden="true" />}
        title={t("stateLockedTitle")}
        body={t("stateLockedBody")}
        action={
          <a href={unlockHref} className={buttonClass({ variant: "secondary" })}>
            {t("stateLockedAction")}
          </a>
        }
      />
    );
  } else if (tagListError === "unavailable") {
    state = (
      <StatePanel
        icon={<AlertCircle size={22} strokeWidth={1.8} className="text-text-primary" aria-hidden="true" />}
        title={t("stateUnavailableTitle")}
        body={t("stateUnavailableBody")}
      />
    );
  } else if (off) {
    state = (
      <StatePanel
        icon={<Sparkles size={22} strokeWidth={1.8} className="text-accent-amber" aria-hidden="true" />}
        title={t("stateOffTitle")}
        body={t("stateOffBody")}
      />
    );
  } else if (tagList === null && tagListLoading) {
    state = <LoadingPanel label={t("loadingTags")} />;
  } else if (tagList === null && tagListError === "failed") {
    state = (
      <StatePanel
        icon={<AlertCircle size={22} strokeWidth={1.8} className="text-danger" aria-hidden="true" />}
        title={t("stateLoadErrorTitle")}
        body={t("stateLoadErrorBody")}
        action={
          <Button variant="secondary" onClick={onRetryTags}>
            {t("retry")}
          </Button>
        }
      />
    );
  } else if (
    tagList &&
    tagList.available &&
    sortedTags.length === 0 &&
    !selectedTag &&
    !searchInput.trim()
  ) {
    state = (
      <StatePanel
        icon={<Check size={22} strokeWidth={1.8} className="text-accent-teal" aria-hidden="true" />}
        title={t("stateNothingPendingTitle")}
        body={t("stateNothingPendingBody")}
      />
    );
  }

  const filesPane = (() => {
    if (!selectedTag) return null;
    if (tagFilesError === "locked") {
      return (
        <StatePanel
          icon={<Lock size={22} strokeWidth={1.8} className="text-text-primary" aria-hidden="true" />}
          title={t("stateLockedTitle")}
          body={t("stateLockedBody")}
          action={
            <a href={unlockHref} className={buttonClass({ variant: "secondary" })}>
              {t("stateLockedAction")}
            </a>
          }
        />
      );
    }
    if (tagFilesError === "unavailable") {
      return (
        <StatePanel
          icon={<AlertCircle size={22} strokeWidth={1.8} className="text-text-primary" aria-hidden="true" />}
          title={t("stateUnavailableTitle")}
          body={t("stateUnavailableBody")}
        />
      );
    }
    if (tagFilesError === "failed" && heldCount === null) {
      return (
        <StatePanel
          icon={<AlertCircle size={22} strokeWidth={1.8} className="text-danger" aria-hidden="true" />}
          title={t("stateLoadErrorTitle")}
          body={t("stateFilesLoadErrorBody")}
          action={
            <Button variant="secondary" onClick={onRetryTagFiles}>
              {t("retry")}
            </Button>
          }
        />
      );
    }
    if (heldCount === null) {
      return <LoadingPanel label={t("loadingFiles")} />;
    }
    if (heldCount === 0 && running === null) {
      return (
        <>
          {result && (
            <ResultPanel
              result={result}
              onRetryFailed={onRetryFailed}
              retryDisabled={bulkActionsDisabled}
            />
          )}
          {dismissResult !== null && (
            <DismissResultPanel count={dismissResult} />
          )}
          <StatePanel
            icon={<Tag size={22} strokeWidth={1.8} className="text-text-primary" aria-hidden="true" />}
            title={t("stateNoFilesTitle")}
            body={t("stateNoFilesBody")}
            action={
              <a href={listHref} className={buttonClass({ variant: "secondary" })}>
                {t("stateNoFilesAction")}
              </a>
            }
          />
        </>
      );
    }
    return (
      <>
        {result && (
          <ResultPanel
              result={result}
              onRetryFailed={onRetryFailed}
              retryDisabled={bulkActionsDisabled}
            />
        )}
        {dismissResult !== null && (
          <DismissResultPanel count={dismissResult} />
        )}
        {tagFilesError === "failed" && (
          <div
            role="alert"
            className="mb-4 flex items-center justify-between gap-3 rounded-xl border border-danger/20 bg-danger/10 px-3 py-2 text-sm text-danger"
          >
            <span>{t("stateFilesLoadErrorBody")}</span>
            <Button variant="secondary" size="sm" onClick={onRetryTagFiles}>
              {t("retry")}
            </Button>
          </div>
        )}
        {tagFilesLoading && (
          <div
            role="status"
            className="mb-3 flex items-center gap-2 text-xs text-text-muted"
          >
            <Loader2 size={12} className="animate-spin" aria-hidden="true" />
            {t("loadingFiles")}
          </div>
        )}
        <div className="mb-4 flex flex-col gap-3 sm:min-h-11 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between">
          <div className="flex min-w-0 max-w-full items-center gap-3">
            {!isWide && (
              <button
                type="button"
                onClick={onClearTag}
                disabled={bulkLocked}
                className="inline-flex shrink-0 items-center gap-1 rounded-xl px-2 py-1 text-sm font-medium text-text-muted transition-colors enabled:hover:bg-bg-elevated enabled:hover:text-text-primary disabled:cursor-not-allowed disabled:text-warm-silver pointer-coarse:min-h-11 sm:hidden"
              >
                <ChevronLeft size={16} aria-hidden="true" />
                {t("backToTagList")}
              </button>
            )}
            <span className="inline-flex min-w-0 max-w-full items-center gap-1.5 rounded-full border border-dashed border-accent-amber bg-accent-amber/8 px-2.5 py-0.5 text-[15px] font-medium leading-[1.5] text-accent-amber">
              <Sparkles size={12} className="shrink-0" aria-hidden="true" />
              <span className="truncate">{selectedTag}</span>
            </span>
            <span className="shrink-0 text-sm leading-[1.4] text-text-muted">
              {t("filesCount", { count: formatCount(heldCount) })}
            </span>
          </div>
          <div className="flex w-full flex-col-reverse gap-2 sm:ml-auto sm:w-auto sm:flex-row sm:flex-wrap sm:justify-end">
            <Button
              variant="secondary"
              onClick={onDismissAll}
              disabled={bulkActionsDisabled}
              className="w-full whitespace-nowrap sm:w-auto sm:shrink-0"
            >
              {(dismissFetchBusy || dismissing) && (
                <Loader2 size={14} className="animate-spin" aria-hidden="true" />
              )}
              {dismissing
                ? t("dismissing")
                : t("dismissAll", { count: formatCount(heldCount) })}
            </Button>
            {running !== null ? (
              <div className="flex min-w-0 flex-1 items-center gap-3 sm:min-w-[340px] sm:flex-none">
                <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-sand">
                  <div
                    className="h-full bg-accent"
                    style={{
                      width: `${running.total > 0 ? Math.round((running.processed / running.total) * 100) : 0}%`,
                    }}
                  />
                </div>
                <span className="shrink-0 text-sm font-medium tabular-nums leading-[1.4] text-text-primary">
                  {t("approving", {
                    done: formatCount(running.processed),
                    total: formatCount(running.total),
                  })}
                </span>
              </div>
            ) : (
              <Button
                variant="primary"
                onClick={onApproveAll}
                disabled={bulkActionsDisabled}
                className="w-full whitespace-nowrap sm:w-auto sm:shrink-0"
              >
                {confirmBusy && (
                  <Loader2 size={14} className="animate-spin" aria-hidden="true" />
                )}
                {t("approveAll", { count: formatCount(heldCount) })}
              </Button>
            )}
          </div>
        </div>
        {confirmError && (
          <div
            role="alert"
            className="mb-4 flex items-center justify-between gap-3 rounded-xl border border-danger/20 bg-danger/10 px-3 py-2 text-sm text-danger"
          >
            <span>{t("approveAllFetchError")}</span>
            <Button variant="secondary" size="sm" onClick={onApproveAll}>
              {t("retryAction")}
            </Button>
          </div>
        )}
        {dismissFetchError && (
          <div
            role="alert"
            className="mb-4 flex items-center justify-between gap-3 rounded-xl border border-danger/20 bg-danger/10 px-3 py-2 text-sm text-danger"
          >
            <span>{t("approveAllFetchError")}</span>
            <Button
              variant="secondary"
              size="sm"
              onClick={onDismissAll}
              className="shrink-0 whitespace-nowrap"
            >
              {t("retryAction")}
            </Button>
          </div>
        )}
        {dismissRequestError && (
          <div
            role="alert"
            className="mb-4 flex items-center justify-between gap-3 rounded-xl border border-danger/20 bg-danger/10 px-3 py-2 text-sm text-danger"
          >
            <span>{t("dismissFailed")}</span>
            <Button
              variant="secondary"
              size="sm"
              onClick={onDismissAll}
              className="shrink-0 whitespace-nowrap"
            >
              {t("retryAction")}
            </Button>
          </div>
        )}
        {listingError && (
          <div
            role="alert"
            className="mb-4 flex items-center justify-between gap-3 rounded-xl border border-danger/20 bg-danger/10 px-3 py-2 text-sm text-danger"
          >
            <span>{t("listingError")}</span>
            <Button variant="secondary" size="sm" onClick={onRetryListing}>
              {t("retry")}
            </Button>
          </div>
        )}
        {listingLoading && files.length > 0 && (
          <div
            role="status"
            className="mb-3 flex items-center gap-2 text-xs text-text-muted"
          >
            <Loader2 size={12} className="animate-spin" aria-hidden="true" />
            {t("loadingFiles")}
          </div>
        )}
        {listingLoading && files.length === 0 ? (
          <LoadingPanel label={t("loadingFiles")} />
        ) : files.length > 0 ? (
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4 lg:gap-4">
            {files.map((file) => (
              <AiTagCard
                key={file.id}
                file={file}
                error={cardErrors[file.id]}
                disabled={bulkLocked}
                busy={busyIds.has(file.id)}
                onApprove={() => onApprove(file)}
                onDismiss={() => onDismiss(file)}
                onRetry={() => onRetryCard(file)}
              />
            ))}
          </div>
        ) : null}
        {totalPages > 1 && (
          <div className="mt-2 flex items-center justify-center gap-4">
            <Button
              variant="secondary"
              disabled={page <= 1 || bulkLocked}
              onClick={onPrevPage}
            >
              {t("prev")}
            </Button>
            <span className="text-sm tabular-nums leading-[1.4] text-text-muted">
              {t("page", {
                page: formatCount(page),
                total: formatCount(totalPages),
              })}
            </span>
            <Button
              variant="secondary"
              disabled={page >= totalPages || bulkLocked}
              onClick={onNextPage}
            >
              {t("next")}
            </Button>
          </div>
        )}
      </>
    );
  })();

  return (
    <PageFrame
      width="full"
      header={
        <PageHeader
          breadcrumb={
            <a
              href={driveHref}
              className="inline-flex w-fit items-center gap-2 text-[13px] leading-[1.4] text-text-muted transition-colors hover:text-text-primary"
            >
              <ChevronLeft size={16} aria-hidden="true" />
              <span>{drive}</span>
            </a>
          }
          title={
            <span className="inline-flex min-w-0 items-center gap-2.5">
              <Sparkles
                size={22}
                strokeWidth={1.8}
                className="shrink-0 text-accent-amber"
                aria-hidden="true"
              />
              <span className="shrink-0">{t("title")}</span>
              {totalTags !== null && (
                <span className="ml-1 text-sm font-normal leading-[1.4] text-text-muted">
                  {t("candidateCount", { count: formatCount(totalTags) })}
                </span>
              )}
            </span>
          }
          scope={t("intro")}
        />
      }
    >
      {state !== null ? (
        <div className="px-4 pb-6">{state}</div>
      ) : (
        <div className="flex flex-col items-start gap-4 px-4 pb-6 sm:flex-row sm:gap-6">
          <aside
            className={`${selectedTag ? "hidden sm:flex" : "flex"} w-full flex-none flex-col gap-3 sm:w-80`}
          >
            <label className="flex h-11 w-full items-center gap-2 rounded-2xl border border-bg-border bg-bg-card px-3.5 text-text-muted focus-within:ring-2 focus-within:ring-focus-ring">
              <Search size={16} className="shrink-0" aria-hidden="true" />
              <input
                type="text"
                value={searchInput}
                onChange={(e) => onSearchInputChange(e.target.value)}
                placeholder={t("searchPlaceholder")}
                className="min-w-0 flex-1 bg-transparent text-[15px] leading-[1.5] text-text-primary outline-none placeholder:text-text-muted"
              />
            </label>
            {tagListLoading && tagList !== null && (
              <div
                role="status"
                className="flex items-center gap-2 text-xs text-text-muted"
              >
                <Loader2 size={12} className="animate-spin" aria-hidden="true" />
                {t("refreshingTags")}
              </div>
            )}
            {tagListError === "failed" && tagList !== null && (
              <div
                role="alert"
                className="flex items-center justify-between gap-2 rounded-xl border border-danger/20 bg-danger/10 px-3 py-2 text-xs text-danger"
              >
                <span>{t("searchFailed")}</span>
                <Button variant="secondary" size="sm" onClick={onRetryTags}>
                  {t("retry")}
                </Button>
              </div>
            )}
            {tagList && tagList.available && (
              <>
                <div className="flex flex-col gap-0.5">
                  {sortedTags.map((row) => {
                    const selected =
                      row.tag.trim().toLowerCase() ===
                      selectedTag.trim().toLowerCase();
                    return (
                      <button
                        key={row.tag}
                        type="button"
                        disabled={bulkLocked}
                        aria-pressed={selected}
                        onClick={() => onSelectTag(row.tag)}
                        className={`flex min-h-11 w-full items-center justify-between gap-3 rounded-xl border px-3.5 text-left transition-colors disabled:cursor-not-allowed ${
                          selected
                            ? "border-accent bg-accent/8"
                            : "border-transparent enabled:hover:bg-bg-elevated"
                        }`}
                      >
                        <span
                          className={`truncate text-[15px] leading-[1.5] ${
                            selected ? "font-semibold" : "font-normal"
                          } ${
                            bulkLocked
                              ? "text-warm-silver"
                              : "text-text-primary"
                          }`}
                        >
                          {row.tag}
                        </span>
                        <span className="shrink-0 text-[13px] font-medium tabular-nums leading-[1.4] text-text-muted">
                          {formatCount(row.count)}
                        </span>
                      </button>
                    );
                  })}
                </div>
                {showsCapped && (
                  <p className="text-xs leading-[1.5] text-text-muted">
                    {t("showingCapped", {
                      shown: formatCount(sortedTags.length),
                      total: formatCount(tagList.total_tags),
                    })}
                  </p>
                )}
                {!tagListLoading &&
                  tagListError === null &&
                  sortedTags.length === 0 &&
                  searchQuery.trim() !== "" && (
                    <p className="text-sm leading-[1.5] text-text-muted">
                      {t("noTagMatches")}
                    </p>
                  )}
              </>
            )}
          </aside>
          <section
            className={
              selectedTag ? "min-w-0 w-full flex-1" : "hidden min-w-0 flex-1 sm:block"
            }
          >
            {" "}
            {filesPane}
          </section>
        </div>
      )}
      {confirm && (
        <ConfirmDialog
          confirm={confirm}
          onCancel={onCancelConfirm}
          onConfirm={onConfirmApprove}
        />
      )}
      {dismissConfirm && (
        <DismissConfirmDialog
          confirm={dismissConfirm}
          onCancel={onCancelDismissConfirm}
          onConfirm={onConfirmDismiss}
        />
      )}
    </PageFrame>
  );
}
