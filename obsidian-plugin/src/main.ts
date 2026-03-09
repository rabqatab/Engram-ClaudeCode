import { Plugin } from "obsidian";
import { ApiClient } from "./api-client";
import { ingestCurrentNote } from "./ingest";
import { QueryModal } from "./query-modal";
import {
  AgenticMemorySettingTab,
  DEFAULT_SETTINGS,
  type AgenticMemorySettings,
} from "./settings";
import { STATUS_VIEW_TYPE, StatusView } from "./status-view";

export default class AgenticMemoryPlugin extends Plugin {
  settings: AgenticMemorySettings = DEFAULT_SETTINGS;
  apiClient!: ApiClient;

  async onload(): Promise<void> {
    await this.loadSettings();

    this.apiClient = new ApiClient(this.settings.apiUrl);

    // Settings tab
    this.addSettingTab(new AgenticMemorySettingTab(this.app, this));

    // Register the status sidebar view
    this.registerView(STATUS_VIEW_TYPE, (leaf) => new StatusView(leaf, this.apiClient));

    // Commands
    this.addCommand({
      id: "query",
      name: "Query knowledge graph",
      callback: () => {
        new QueryModal(
          this.app,
          this.apiClient,
          this.settings.defaultQueryMode
        ).open();
      },
    });

    this.addCommand({
      id: "query-selection",
      name: "Query with selected text",
      editorCallback: (editor) => {
        const selection = editor.getSelection();
        new QueryModal(
          this.app,
          this.apiClient,
          this.settings.defaultQueryMode,
          selection
        ).open();
      },
    });

    this.addCommand({
      id: "ingest-note",
      name: "Ingest current note",
      callback: () => ingestCurrentNote(this.app, this.apiClient),
    });

    this.addCommand({
      id: "toggle-status",
      name: "Toggle status sidebar",
      callback: () => this.toggleStatusView(),
    });

    // Ribbon icon
    this.addRibbonIcon("brain", "Agentic Memory Status", () => {
      this.toggleStatusView();
    });
  }

  async onunload(): Promise<void> {
    this.app.workspace.detachLeavesOfType(STATUS_VIEW_TYPE);
  }

  async loadSettings(): Promise<void> {
    this.settings = Object.assign({}, DEFAULT_SETTINGS, await this.loadData());
  }

  async saveSettings(): Promise<void> {
    await this.saveData(this.settings);
    this.apiClient?.setBaseUrl(this.settings.apiUrl);
  }

  private async toggleStatusView(): Promise<void> {
    const existing = this.app.workspace.getLeavesOfType(STATUS_VIEW_TYPE);
    if (existing.length > 0) {
      existing[0].detach();
      return;
    }
    const leaf = this.app.workspace.getRightLeaf(false);
    if (leaf) {
      await leaf.setViewState({ type: STATUS_VIEW_TYPE, active: true });
      this.app.workspace.revealLeaf(leaf);
    }
  }
}
