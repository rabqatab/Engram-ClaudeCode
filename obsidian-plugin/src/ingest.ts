import { App, Notice } from "obsidian";
import type { ApiClient } from "./api-client";

export async function ingestCurrentNote(app: App, apiClient: ApiClient): Promise<void> {
  const file = app.workspace.getActiveFile();
  if (!file) {
    new Notice("No active file to ingest.");
    return;
  }

  try {
    new Notice(`Ingesting ${file.name}...`);
    const result = await apiClient.ingest(file.path);
    new Notice(
      `Ingested ${file.name}: ${result.doc_chunks_created} chunks, ` +
      `${result.entities_extracted} entities, ${result.edges_created} edges`
    );
  } catch (err) {
    new Notice(
      `Ingest failed: ${err instanceof Error ? err.message : "Unknown error"}`
    );
  }
}
