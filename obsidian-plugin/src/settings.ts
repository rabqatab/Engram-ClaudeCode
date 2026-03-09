import { App, PluginSettingTab, Setting } from "obsidian";
import type AgenticMemoryPlugin from "./main";

export interface AgenticMemorySettings {
  apiUrl: string;
  defaultQueryMode: "" | "LOCAL" | "GLOBAL" | "HYBRID";
}

export const DEFAULT_SETTINGS: AgenticMemorySettings = {
  apiUrl: "http://localhost:8000",
  defaultQueryMode: "",
};

export class AgenticMemorySettingTab extends PluginSettingTab {
  plugin: AgenticMemoryPlugin;

  constructor(app: App, plugin: AgenticMemoryPlugin) {
    super(app, plugin);
    this.plugin = plugin;
  }

  display(): void {
    const { containerEl } = this;
    containerEl.empty();

    new Setting(containerEl)
      .setName("API URL")
      .setDesc("Base URL of the Agentic Memory REST API")
      .addText((text) =>
        text
          .setPlaceholder("http://localhost:8000")
          .setValue(this.plugin.settings.apiUrl)
          .onChange(async (value) => {
            this.plugin.settings.apiUrl = value;
            await this.plugin.saveSettings();
          })
      );

    new Setting(containerEl)
      .setName("Default query mode")
      .setDesc("Default retrieval mode (leave blank for auto)")
      .addDropdown((dropdown) =>
        dropdown
          .addOption("", "Auto")
          .addOption("LOCAL", "Local")
          .addOption("GLOBAL", "Global")
          .addOption("HYBRID", "Hybrid")
          .setValue(this.plugin.settings.defaultQueryMode)
          .onChange(async (value) => {
            this.plugin.settings.defaultQueryMode = value as AgenticMemorySettings["defaultQueryMode"];
            await this.plugin.saveSettings();
          })
      );
  }
}
