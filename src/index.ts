export { checkWebGpuSupport, isMobileDevice, type WebGpuCheckOptions } from "./capabilities.js";
export { PromptCompleter } from "./completer.js";
export {
  computeHealPlan,
  logSoftmaxAt,
  topKIndices,
  type DecodeTokenFn,
  type HealPlan,
} from "./healing.js";
export { PromptHistory, type HistoryEntry, type HistoryMatch, type PromptHistoryOptions } from "./history.js";
export {
  DEFAULT_MODELS_CATALOG_URL,
  discoverHuggingFaceModels,
  fetchModelCatalog,
  getBundledModelCatalog,
  type CatalogModel,
  type DiscoverModelsOptions,
  type DiscoveredModel,
  type FetchModelCatalogOptions,
  type ModelCatalog,
} from "./models.js";
export {
  GhostPromptStore,
  type GhostPromptStoreOptions,
  type UpdateInputOptions,
} from "./store.js";
export {
  extractNextWord,
  formatPromptContext,
  selectTypeaheadCandidates,
  sliceTypeahead,
  splitPromptContext,
  trimCompletion,
  type SplitPromptContext,
  type TrimCompletionOptions,
} from "./text.js";
export {
  MODEL_PRESETS,
  type CompleterOptions,
  type CompletionCandidate,
  type CompletionPartial,
  type CompletionProvider,
  type CompletionRequest,
  type CompletionResult,
  type ConversationTurn,
  type GhostPromptSnapshot,
  type LoadProgress,
  type ModelPreset,
  type ModelPresetId,
  type ProviderState,
  type SupportStatus,
  type Thresholds,
  type Turn1Mode,
} from "./types.js";
