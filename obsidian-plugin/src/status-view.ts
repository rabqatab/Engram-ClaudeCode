import { ItemView, WorkspaceLeaf } from "obsidian";
import type { ApiClient, GraphStatus } from "./api-client";

export const STATUS_VIEW_TYPE = "agentic-memory-status";

export class StatusView extends ItemView {
  private apiClient: ApiClient;
  private status: GraphStatus | null = null;
  private error: string | null = null;

  constructor(leaf: WorkspaceLeaf, apiClient: ApiClient) {
    super(leaf);
    this.apiClient = apiClient;
  }

  getViewType(): string {
    return STATUS_VIEW_TYPE;
  }

  getDisplayText(): string {
    return "Agentic Memory Status";
  }

  getIcon(): string {
    return "brain";
  }

  async onOpen(): Promise<void> {
    await this.refresh();
  }

  async refresh(): Promise<void> {
    try {
      this.status = await this.apiClient.getStatus();
      this.error = null;
    } catch (err) {
      this.error = err instanceof Error ? err.message : "Connection failed";
      this.status = null;
    }
    this.render();
  }

  private render(): void {
    const container = this.containerEl.children[1];
    container.empty();

    // Header with refresh button
    const header = container.createDiv({ cls: "am-status-header" });
    header.createEl("h3", { text: "Graph Status" });
    const refreshBtn = header.createEl("button", { text: "Refresh" });
    refreshBtn.addEventListener("click", () => this.refresh());

    // Connection indicator
    const indicator = container.createDiv({ cls: "am-connection" });
    if (this.error) {
      indicator.createEl("span", {
        text: "Disconnected",
        cls: "am-status-disconnected",
      });
      indicator.createEl("p", { text: this.error, cls: "am-error" });
      return;
    }

    indicator.createEl("span", {
      text: "Connected",
      cls: "am-status-connected",
    });

    if (!this.status) return;

    // Counts
    const counts = container.createDiv({ cls: "am-counts" });
    counts.createEl("div", {
      text: `Nodes: ${this.status.total_nodes}`,
    });
    counts.createEl("div", {
      text: `Edges: ${this.status.total_edges}`,
    });

    // Node breakdown
    if (Object.keys(this.status.nodes).length > 0) {
      container.createEl("h4", { text: "Nodes by Label" });
      const nodeList = container.createEl("ul");
      for (const [label, count] of Object.entries(this.status.nodes)) {
        nodeList.createEl("li", { text: `${label}: ${count}` });
      }
    }

    // Edge breakdown
    if (Object.keys(this.status.edges).length > 0) {
      container.createEl("h4", { text: "Edges by Type" });
      const edgeList = container.createEl("ul");
      for (const [type, count] of Object.entries(this.status.edges)) {
        edgeList.createEl("li", { text: `${type}: ${count}` });
      }
    }
  }

  async onClose(): Promise<void> {
    // cleanup
  }
}
