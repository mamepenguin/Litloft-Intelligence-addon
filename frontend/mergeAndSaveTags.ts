import { fetchJSON } from "@/lib/api";
import { ConflictError, saveFileTags } from "@/lib/tags";
import type { FileItem } from "@/types";

async function getFileData(fileId: string): Promise<FileItem> {
  return fetchJSON<FileItem>(`/api/files/${fileId}`);
}

export async function mergeAndSaveTags(
  file: FileItem,
  newTags: string[],
): Promise<void> {
  const merged = [...new Set([...file.tags, ...newTags])];
  try {
    await saveFileTags(file, merged);
    return;
  } catch (err) {
    if (!(err instanceof ConflictError)) throw err;
  }
  const fresh = await getFileData(file.id);
  const remerged = [...new Set([...fresh.tags, ...newTags])];
  await saveFileTags(fresh, remerged);
}
