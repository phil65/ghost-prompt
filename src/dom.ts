import { insertAtCaret, isCaretAtEnd } from "./caret.js";
import { syncOverlayScroll } from "./overlay.js";
import { GhostPromptStore, type GhostPromptStoreOptions } from "./store.js";
import type { ConversationTurn, GhostPromptSnapshot } from "./types.js";

export interface AttachGhostPromptOptions extends GhostPromptStoreOptions {
  /** Reuse an existing `GhostPromptStore` instead of creating a new one. */
  store?: GhostPromptStore;
  /** Dynamic callback returning recent conversation turns for Turn 2+ context. */
  getConversationTail?: () => ConversationTurn[] | undefined;
  /** Dynamic callback returning workspace/entity hints (e.g. active filenames or symbols). */
  getContextHints?: () => string[] | undefined;
  /** CSS color for the inline ghost suggestion (default `"rgba(128, 128, 128, 0.55)"`). */
  ghostColor?: string;
  /** Optional listener invoked whenever snapshot state changes. */
  onStateChange?: (snapshot: GhostPromptSnapshot) => void;
}

export interface AttachedGhostPrompt {
  readonly store: GhostPromptStore;
  /** Cycle to the next predicted candidate when `maxCandidates > 1`. */
  nextCandidate(): void;
  /** Cycle to the previous predicted candidate when `maxCandidates > 1`. */
  prevCandidate(): void;
  /** Record a submitted prompt into local history and clear active ghost text. */
  recordPrompt(prompt?: string): void;
  /** Trigger model opt-in loading. */
  loadModel(): Promise<boolean>;
  /** Check WebGPU / provider support. */
  checkSupport(): Promise<boolean>;
  /** Remove event listeners, unwrap overlay DOM, and optionally dispose the store. */
  destroy(): void;
}

const MIRRORED_STYLES = [
  "fontFamily",
  "fontSize",
  "fontWeight",
  "fontStyle",
  "letterSpacing",
  "lineHeight",
  "textTransform",
  "textIndent",
  "wordSpacing",
  "tabSize",
  "paddingTop",
  "borderTopWidth",
  "borderRightWidth",
  "borderBottomWidth",
  "borderLeftWidth",
] as const;

/** Runs `move`, which puts `textarea` elsewhere in the document, so that it does not lose focus and scroll position. */
function keepingFocus(textarea: HTMLTextAreaElement, move: () => void): void {
  const focused = textarea.matches(":focus");
  const { selectionStart, selectionEnd, selectionDirection, scrollTop, scrollLeft } = textarea;
  move();
  if (focused) {
    textarea.focus({ preventScroll: true });
    textarea.setSelectionRange(selectionStart, selectionEnd, selectionDirection);
  }
  textarea.scrollTop = scrollTop;
  textarea.scrollLeft = scrollLeft;
}

/**
 * Attaches inline ghost-text autocompletion to any native `<textarea>` element.
 *
 * Keyboard controls:
 * - `Tab`: accept full ghost suggestion
 * - `Alt+ArrowRight` or `Ctrl+ArrowRight`: accept next word
 * - `Alt+]` / `Alt+[`: cycle between alternative candidates (when `maxCandidates > 1`)
 * - `Escape`: dismiss suggestion
 *
 * Works in plain HTML, Svelte, Vue, Solid, HTMX, or browser extensions with zero dependencies.
 */
export function attachGhostPrompt(
  textarea: HTMLTextAreaElement,
  options: AttachGhostPromptOptions = {},
): AttachedGhostPrompt {
  const ownsStore = !options.store;
  const store = options.store ?? new GhostPromptStore(options);
  const ghostColor = options.ghostColor ?? "rgba(128, 128, 128, 0.55)";

  const doc = textarea.ownerDocument;
  const parent = textarea.parentElement;

  const wrapper = doc.createElement("div");
  wrapper.dataset.ghostPromptWrapper = "true";
  wrapper.style.position = "relative";
  wrapper.style.display = "inline-grid";
  // A percentage stays on the textarea and refers to the wrapper, so it must not apply twice
  const inlineWidth = textarea.style.width;
  wrapper.style.width = !inlineWidth || inlineWidth.includes("%") ? "100%" : inlineWidth;

  const backdrop = doc.createElement("div");
  backdrop.dataset.ghostPromptBackdrop = "true";
  backdrop.setAttribute("aria-hidden", "true");
  backdrop.style.position = "absolute";
  backdrop.style.margin = "0";
  backdrop.style.boxSizing = "border-box";
  backdrop.style.pointerEvents = "none";
  backdrop.style.overflow = "hidden";
  backdrop.style.whiteSpace = "pre-wrap";
  backdrop.style.wordWrap = "break-word";
  backdrop.style.overflowWrap = "break-word";
  backdrop.style.borderStyle = "solid";
  backdrop.style.borderColor = "transparent";
  backdrop.style.background = "transparent";
  backdrop.style.color = "transparent";
  // Above the textarea, which can so keep its background
  backdrop.style.zIndex = "2";

  const prefixSpan = doc.createElement("span");
  prefixSpan.style.color = "transparent";
  prefixSpan.style.whiteSpace = "pre-wrap";

  const ghostSpan = doc.createElement("span");
  ghostSpan.dataset.ghostPromptText = "true";
  ghostSpan.style.color = ghostColor;
  ghostSpan.style.whiteSpace = "pre-wrap";

  backdrop.append(prefixSpan, ghostSpan);

  const prevPos = textarea.style.position;
  const prevZ = textarea.style.zIndex;

  if (parent) {
    keepingFocus(textarea, () => {
      parent.insertBefore(wrapper, textarea);
      wrapper.append(backdrop, textarea);
    });
  }

  textarea.style.position = "relative";
  textarea.style.zIndex = "1";

  const syncStyles = () => {
    const cs = doc.defaultView?.getComputedStyle(textarea);
    if (!cs) return;
    for (const prop of MIRRORED_STYLES) {
      backdrop.style[prop] = cs[prop];
    }
    // The textarea may be smaller than the wrapper or have a margin. Its offset size is rounded, the exact one
    // from the client rect is only usable without a transform
    const { offsetWidth, offsetHeight } = textarea;
    const rect = textarea.getBoundingClientRect();
    const exact = Math.abs(rect.width - offsetWidth) < 1 && Math.abs(rect.height - offsetHeight) < 1;
    backdrop.style.left = `${textarea.offsetLeft}px`;
    backdrop.style.top = `${textarea.offsetTop}px`;
    backdrop.style.width = `${exact ? rect.width : offsetWidth}px`;
    backdrop.style.height = `${exact ? rect.height : offsetHeight}px`;
    syncOverlayScroll(textarea, backdrop);
  };

  const renderOverlay = () => {
    const snap = store.getSnapshot();
    if (!snap.suggestion) {
      prefixSpan.textContent = "";
      ghostSpan.textContent = "";
      return;
    }
    prefixSpan.textContent = textarea.value;
    ghostSpan.textContent = snap.suggestion;
    syncStyles();
  };

  let isComposing = false;

  const notifyInput = () => {
    if (isComposing) return;
    store.updateInput(textarea.value, {
      cursorAtEnd: isCaretAtEnd(textarea),
      conversationTail: options.getConversationTail?.(),
      contextHints: options.getContextHints?.(),
    });
  };

  const insertAccepted = (text: string) => {
    if (!text) return;
    const before = textarea.value;
    if (insertAtCaret(textarea, text)) {
      // No room left: the store must not go on with a text that is not there
      if (textarea.value === before) store.dismiss();
      return;
    }
    textarea.value += text;
    const end = textarea.value.length;
    textarea.setSelectionRange(end, end);
    textarea.dispatchEvent(new Event("input", { bubbles: true }));
  };

  const onInput = () => {
    if (isComposing) {
      renderOverlay();
      return;
    }
    renderOverlay();
    notifyInput();
  };

  const onCompositionStart = () => {
    isComposing = true;
    store.dismiss();
  };

  const onCompositionEnd = () => {
    isComposing = false;
    renderOverlay();
    notifyInput();
  };

  const onKeyDown = (event: KeyboardEvent) => {
    if (isComposing || event.isComposing) return;
    const snap = store.getSnapshot();
    if (!snap.suggestion) return;
    if (textarea.readOnly || !isCaretAtEnd(textarea)) {
      store.dismiss();
      return;
    }

    if (event.key === "Tab" && !event.shiftKey && !event.ctrlKey && !event.metaKey && !event.altKey) {
      event.preventDefault();
      insertAccepted(store.accept());
      return;
    }

    if (event.key === "ArrowRight" && (event.altKey || event.ctrlKey) && !event.metaKey) {
      event.preventDefault();
      insertAccepted(store.acceptWord());
      return;
    }

    if (event.altKey && !event.ctrlKey && !event.metaKey && (event.key === "]" || event.code === "BracketRight")) {
      if (snap.candidates.length > 1) {
        event.preventDefault();
        store.nextCandidate();
      }
      return;
    }

    if (event.altKey && !event.ctrlKey && !event.metaKey && (event.key === "[" || event.code === "BracketLeft")) {
      if (snap.candidates.length > 1) {
        event.preventDefault();
        store.prevCandidate();
      }
      return;
    }

    if (event.key === "Escape") {
      event.preventDefault();
      store.dismiss();
    }
  };

  const onScroll = () => {
    backdrop.scrollTop = textarea.scrollTop;
    backdrop.scrollLeft = textarea.scrollLeft;
  };

  const onSelection = () => {
    if (!isCaretAtEnd(textarea)) store.dismiss();
  };

  const onBlur = () => {
    store.dismiss();
  };

  syncStyles();
  const unsubscribe = store.subscribe(() => {
    renderOverlay();
    options.onStateChange?.(store.getSnapshot());
  });

  textarea.addEventListener("input", onInput);
  textarea.addEventListener("compositionstart", onCompositionStart);
  textarea.addEventListener("compositionend", onCompositionEnd);
  textarea.addEventListener("keydown", onKeyDown);
  textarea.addEventListener("scroll", onScroll);
  textarea.addEventListener("click", onSelection);
  textarea.addEventListener("keyup", onSelection);
  textarea.addEventListener("blur", onBlur);

  let resizeObserver: ResizeObserver | null = null;
  if (typeof ResizeObserver !== "undefined") {
    resizeObserver = new ResizeObserver(syncStyles);
    resizeObserver.observe(textarea);
  }

  return {
    store,
    nextCandidate: () => store.nextCandidate(),
    prevCandidate: () => store.prevCandidate(),
    recordPrompt(prompt?: string) {
      store.recordPrompt(prompt ?? textarea.value);
    },
    loadModel: () => store.loadModel(),
    checkSupport: () => store.checkSupport(),
    destroy() {
      unsubscribe();
      resizeObserver?.disconnect();
      textarea.removeEventListener("input", onInput);
      textarea.removeEventListener("compositionstart", onCompositionStart);
      textarea.removeEventListener("compositionend", onCompositionEnd);
      textarea.removeEventListener("keydown", onKeyDown);
      textarea.removeEventListener("scroll", onScroll);
      textarea.removeEventListener("click", onSelection);
      textarea.removeEventListener("keyup", onSelection);
      textarea.removeEventListener("blur", onBlur);

      textarea.style.position = prevPos;
      textarea.style.zIndex = prevZ;

      const outer = wrapper.parentElement;
      if (outer) {
        keepingFocus(textarea, () => outer.insertBefore(textarea, wrapper));
        wrapper.remove();
      }
      if (ownsStore) {
        void store.dispose();
      }
    },
  };
}
