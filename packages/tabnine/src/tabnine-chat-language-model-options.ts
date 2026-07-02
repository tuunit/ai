export type TabnineThinkingMode = 'none' | 'structured' | 'tag';

export interface TabnineLanguageModelChatOptions {
  /**
   * Provider-advertised capabilities for the selected model.
   */
  capabilities?: string[];

  /**
   * Enables Tabnine reasoning requests when the provider does not inject this
   * automatically through a model registry.
   */
  thinkingEnabled?: boolean;

  /**
   * Controls how assistant reasoning content is serialized back to Tabnine.
   */
  thinkingMode?: TabnineThinkingMode;
}

export interface TabnineModelConfig {
  id?: string;
  capabilities?: string[];
  thinking_enabled?: boolean;
  thinking_mode?: TabnineThinkingMode;
}

export type TabnineModelRegistry = Record<string, TabnineModelConfig>;

export type TabnineModelRegistrySource =
  | TabnineModelRegistry
  | (() => TabnineModelRegistry | undefined);
