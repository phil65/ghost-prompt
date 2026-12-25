import { Prec, StateEffect, StateField, type Extension } from "@codemirror/state";
import { Decoration, EditorView, ViewPlugin, WidgetType, keymap, type ViewUpdate } from "@codemirror/view";
import { GhostPromptStore, type GhostPromptStoreOptions } from "./store.js";
import type { ConversationTurn, GhostPromptSnapshot } from "./types.js";

export interface GhostPromptExtensionOptions extends GhostPromptStoreOptions {
  /** Reuse an existing `GhostPromptStore` instead of creating a new one. */
  store?: GhostPromptStore;
  /** Dynamic callback returning recent conversation turns for Turn 2+ context. */
  getConversationTail?: () => ConversationTurn[] | undefined;
  /** Dynamic callback returning workspace/entity hints (e.g. active filenames or symbols). */
  getContextHints?: () => string[] | undefined;
  /** CSS color for the inline ghost suggestion (default `"rgba(128, 128, 128, 0.55)"`). */
  ghostColor?: string;
  /** Optional listener invoked whenever store snapshot state changes. */
  onStateChange?: (snapshot: GhostPromptSnapshot) => void;
}

export interface GhostPromptExtensionHandle {
  /** CodeMirror 6 `Extension` to include in `EditorState.create({ extensions: [...] })`. */
  readonly extension: Extension;
  /** Underlying reactive store instance. */
  readonly store: GhostPromptStore;
  /** Cycle to the next predicted candidate when `maxCandidates > 1`. */
  nextCandidate(): void;
  /** Cycle to the previous predicted candidate when `maxCandidates > 1`. */
  prevCandidate(): void;
  /** Check WebGPU / provider support. */
  checkSupport(): Promise<boolean>;
  /** Opt in and load/download the configured model provider. */
  loadModel(): Promise<boolean>;
  /** Proactively prefill the static turn-boundary cache for the current conversation context. */
  prewarm(): Promise<void>;
  /** Record a submitted prompt into local history and clear active ghost text. */
  recordPrompt(prompt: string): void;
  /** Clear cached model weights from browser storage. */
  clearCache(): Promise<void>;
  /** Dispose the store (if owned by this handle). */
  destroy(): Promise<void>;
}

const setGhostTextEffect = StateEffect.define<string>();

class GhostTextWidget extends WidgetType {
  constructor(
    readonly text: string,
    readonly color: string,
  ) {
    super();
  }

  override eq(other: GhostTextWidget): boolean {
    return other.text === this.text && other.color === this.color;
  }

  override toDOM(): HTMLElement {
    const span = document.createElement("span");
    span.className = "cm-ghost-prompt";
    span.dataset.ghostPromptText = "true";
    span.setAttribute("aria-hidden", "true");
    span.textContent = this.text;
    span.style.color = this.color;
    span.style.pointerEvents = "none";
    span.style.userSelect = "none";
    span.style.whiteSpace = "pre-wrap";
    return span;
  }

  override ignoreEvent(): boolean {
    return true;
  }
}

/**
 * Creates a CodeMirror 6 inline ghost-text autocompletion extension powered by `GhostPromptStore`.
 *
 * Uses CodeMirror's native `Decoration.widget` (zero `<textarea>` mirror-div CSS quirks) and
 * built-in `view.composing` IME detection.
 *
 * Keyboard controls:
 * - `Tab`: accept full ghost suggestion
 * - `Alt+ArrowRight` or `Ctrl+ArrowRight`: accept next word
 * - `Alt+]` / `Alt+[`: cycle between alternative candidates (when `maxCandidates > 1`)
 * - `Escape`: dismiss suggestion
 */
export function createGhostPromptExtension(options: GhostPromptExtensionOptions = {}): GhostPromptExtensionHandle {
  const ownsStore = !options.store;
  const store = options.store ?? new GhostPromptStore(options);
  const ghostColor = options.ghostColor ?? "rgba(128, 128, 128, 0.55)";

  const ghostTextField = StateField.define<string>({
    create: () => "",
    update(value, tr) {
      for (const effect of tr.effects) {
        if (effect.is(setGhostTextEffect)) {
          return effect.value;
        }
      }
      const sel = tr.state.selection.main;
      if (!sel.empty || sel.head !== tr.state.doc.length) {
        return "";
      }
      return value;
    },
  });

  const ghostDecorations = EditorView.decorations.compute([ghostTextField, "selection", "doc"], (state) => {
    const suggestion = state.field(ghostTextField);
    if (!suggestion) return Decoration.none;
    const sel = state.selection.main;
    if (!sel.empty || sel.head !== state.doc.length) return Decoration.none;
    return Decoration.set([
      Decoration.widget({
        widget: new GhostTextWidget(suggestion, ghostColor),
        side: 1,
      }).range(sel.head),
    ]);
  });

  const syncPlugin = ViewPlugin.fromClass(
    class {
      private destroyed = false;
      private inUpdate = false;
      private lastSyncedSuggestion = "";
      private wasComposing = false;
      private readonly unsubscribe: () => void;

      constructor(private readonly view: EditorView) {
        this.unsubscribe = store.subscribe(() => {
          const snap = store.getSnapshot();
          options.onStateChange?.(snap);
          this.syncSuggestion(snap.suggestion);
        });
      }

      private syncSuggestion(next: string): void {
        if (this.destroyed || next === this.lastSyncedSuggestion) return;
        this.lastSyncedSuggestion = next;
        const dispatch = () => {
          if (this.destroyed) return;
          if (this.view.state.field(ghostTextField) === next) return;
          this.view.dispatch({ effects: setGhostTextEffect.of(next) });
        };
        if (this.inUpdate) {
          queueMicrotask(dispatch);
        } else {
          dispatch();
        }
      }

      update(viewUpdate: ViewUpdate): void {
        this.inUpdate = true;
        try {
          const composing = viewUpdate.view.composing;
          if (composing) {
            this.wasComposing = true;
            store.dismiss();
            return;
          }

          if (viewUpdate.state.readOnly) {
            store.dismiss();
            return;
          }

          const compositionEnded = this.wasComposing && !composing;
          this.wasComposing = false;

          if (!viewUpdate.docChanged && !viewUpdate.selectionSet && !compositionEnded) {
            return;
          }

          const docText = viewUpdate.state.doc.toString();
          const sel = viewUpdate.state.selection.main;
          const cursorAtEnd = sel.empty && sel.head === docText.length;

          store.updateInput(docText, {
            cursorAtEnd,
            conversationTail: options.getConversationTail?.(),
            contextHints: options.getContextHints?.(),
          });
        } finally {
          this.inUpdate = false;
        }
      }

      destroy(): void {
        this.destroyed = true;
        this.unsubscribe();
      }
    },
  );

  const acceptFull = (view: EditorView): boolean => {
    if (view.composing || view.state.readOnly) return false;
    if (!store.getSnapshot().suggestion) return false;
    const accepted = store.accept();
    if (!accepted) return false;
    const head = view.state.selection.main.head;
    view.dispatch({
      changes: { from: head, insert: accepted },
      selection: { anchor: head + accepted.length },
      effects: setGhostTextEffect.of(store.getSnapshot().suggestion),
    });
    return true;
  };

  const acceptNextWord = (view: EditorView): boolean => {
    if (view.composing || view.state.readOnly) return false;
    if (!store.getSnapshot().suggestion) return false;
    const accepted = store.acceptWord();
    if (!accepted) return false;
    const head = view.state.selection.main.head;
    view.dispatch({
      changes: { from: head, insert: accepted },
      selection: { anchor: head + accepted.length },
      effects: setGhostTextEffect.of(store.getSnapshot().suggestion),
    });
    return true;
  };

  const cycleNext = (view: EditorView): boolean => {
    if (view.composing) return false;
    if (store.getSnapshot().candidates.length <= 1) return false;
    store.nextCandidate();
    view.dispatch({ effects: setGhostTextEffect.of(store.getSnapshot().suggestion) });
    return true;
  };

  const cyclePrev = (view: EditorView): boolean => {
    if (view.composing) return false;
    if (store.getSnapshot().candidates.length <= 1) return false;
    store.prevCandidate();
    view.dispatch({ effects: setGhostTextEffect.of(store.getSnapshot().suggestion) });
    return true;
  };

  const dismiss = (view: EditorView): boolean => {
    if (!store.getSnapshot().suggestion) return false;
    store.dismiss();
    view.dispatch({ effects: setGhostTextEffect.of("") });
    return true;
  };

  const domHandlers = EditorView.domEventHandlers({
    blur: () => {
      store.dismiss();
      return false;
    },
    keydown: (event, view) => {
      if (view.composing || event.isComposing) return false;
      if (!event.altKey || event.ctrlKey || event.metaKey) return false;
      if (event.code === "BracketRight" || event.key === "]") {
        if (cycleNext(view)) {
          event.preventDefault();
          return true;
        }
      } else if (event.code === "BracketLeft" || event.key === "[") {
        if (cyclePrev(view)) {
          event.preventDefault();
          return true;
        }
      }
      return false;
    },
  });

  const extension: Extension = [
    ghostTextField,
    ghostDecorations,
    syncPlugin,
    domHandlers,
    Prec.highest(
      keymap.of([
        { key: "Tab", run: acceptFull },
        { key: "Alt-ArrowRight", run: acceptNextWord },
        { key: "Ctrl-ArrowRight", run: acceptNextWord },
        { key: "Alt-]", run: cycleNext },
        { key: "Alt-[", run: cyclePrev },
        { key: "Escape", run: dismiss },
      ]),
    ),
  ];

  return {
    extension,
    store,
    nextCandidate: () => store.nextCandidate(),
    prevCandidate: () => store.prevCandidate(),
    checkSupport: () => store.checkSupport(),
    loadModel: () => store.loadModel(),
    prewarm: () => store.prewarm(options.getConversationTail?.(), options.getContextHints?.()),
    recordPrompt: (prompt: string) => store.recordPrompt(prompt),
    clearCache: () => store.clearCache(),
    async destroy() {
      if (ownsStore) {
        await store.dispose();
      }
    },
  };
}

/** Convenience shorthand returning only the CodeMirror 6 `Extension` (pass an existing `store`). */
export function ghostPrompt(options: GhostPromptExtensionOptions): Extension {
  return createGhostPromptExtension(options).extension;
}
