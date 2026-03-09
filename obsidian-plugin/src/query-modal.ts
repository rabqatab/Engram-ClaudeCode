import { App, Modal, Setting } from "obsidian";
import type { ApiClient, QueryResult, ScoredCandidate, CommunitySummary } from "./api-client";

export class QueryModal extends Modal {
  private queryText = "";
  private mode = "";
  private apiClient: ApiClient;
  private defaultMode: string;

  constructor(app: App, apiClient: ApiClient, defaultMode: string, initialQuery = "") {
    super(app);
    this.apiClient = apiClient;
    this.defaultMode = defaultMode;
    this.queryText = initialQuery;
  }

  onOpen(): void {
    const { contentEl } = this;
    contentEl.empty();
    contentEl.createEl("h2", { text: "Query Agentic Memory" });

    new Setting(contentEl)
      .setName("Query")
      .addText((text) =>
        text
          .setPlaceholder("Enter your query...")
          .setValue(this.queryText)
          .onChange((value) => (this.queryText = value))
      );

    new Setting(contentEl)
      .setName("Mode")
      .addDropdown((dropdown) =>
        dropdown
          .addOption("", "Auto")
          .addOption("LOCAL", "Local")
          .addOption("GLOBAL", "Global")
          .addOption("HYBRID", "Hybrid")
          .setValue(this.mode || this.defaultMode)
          .onChange((value) => (this.mode = value))
      );

    const resultsEl = contentEl.createDiv({ cls: "am-results" });

    new Setting(contentEl).addButton((btn) =>
      btn
        .setButtonText("Search")
        .setCta()
        .onClick(async () => {
          if (!this.queryText.trim()) return;
          btn.setButtonText("Searching...");
          btn.setDisabled(true);
          try {
            const result = await this.apiClient.query(
              this.queryText,
              this.mode || this.defaultMode || undefined
            );
            this.renderResults(resultsEl, result);
          } catch (err) {
            resultsEl.empty();
            resultsEl.createEl("p", {
              text: `Error: ${err instanceof Error ? err.message : "Query failed"}`,
              cls: "am-error",
            });
          } finally {
            btn.setButtonText("Search");
            btn.setDisabled(false);
          }
        })
    );

    // Auto-search if initial query provided
    if (this.queryText.trim()) {
      const searchBtn = contentEl.querySelector(".mod-cta") as HTMLButtonElement;
      searchBtn?.click();
    }
  }

  private renderResults(container: HTMLElement, result: QueryResult): void {
    container.empty();

    container.createEl("p", {
      text: `Mode: ${result.mode}`,
      cls: "am-mode-label",
    });

    if (result.results.length > 0) {
      container.createEl("h3", { text: "Results" });
      for (const r of result.results) {
        const card = container.createDiv({ cls: "am-result-card" });
        card.createEl("div", {
          text: `${r.node_id} (score: ${r.score.toFixed(3)})`,
          cls: "am-result-header",
        });
        const props = Object.entries(r.properties)
          .filter(([k]) => k !== "embedding")
          .map(([k, v]) => `${k}: ${String(v).substring(0, 150)}`)
          .join("\n");
        if (props) {
          card.createEl("pre", { text: props, cls: "am-result-props" });
        }
      }
    }

    if (result.community_summaries.length > 0) {
      container.createEl("h3", { text: "Community Summaries" });
      for (const cs of result.community_summaries) {
        const card = container.createDiv({ cls: "am-result-card" });
        card.createEl("div", {
          text: `${cs.community_id} (score: ${cs.score.toFixed(3)})`,
          cls: "am-result-header",
        });
        card.createEl("p", { text: cs.summary });
      }
    }

    if (result.results.length === 0 && result.community_summaries.length === 0) {
      container.createEl("p", { text: "No results found." });
    }
  }

  onClose(): void {
    this.contentEl.empty();
  }
}
