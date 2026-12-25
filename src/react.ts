import {
  createElement,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useSyncExternalStore,
  type CSSProperties,
  type KeyboardEvent,
  type ReactElement,
  type TextareaHTMLAttributes,
} from "react";
import { insertAtCaret, isCaretAtEnd } from "./caret.js";
import { syncOverlayScroll } from "./overlay.js";
import { GhostPromptStore, type GhostPromptStoreOptions } from "./store.js";
import type { ConversationTurn, GhostPromptSnapshot } from "./types.js";

export interface UseGhostPromptOptions extends GhostPromptStoreOptions {
  /** Controlled input value. */
  value: string;
  /** Controlled value setter called when user accepts ghost text (`Tab` or `Alt+Right`). */
  onChange: (nextValue: string) => void;
  /** Recent conversation turns for Turn 2+ prompt completion. */
  conversationTail?: ConversationTurn[];
  /** Optional workspace/entity hints (e.g. active filenames, symbols, slash commands). */
  contextHints?: string[];
  /** Changing this key disposes the old store and creates a fresh one. */
  resetKey?: string | number;
  /** Whether the caret is currently at the end of `value` (default: read from the element that uses `onKeyDown`). */
  cursorAtEnd?: boolean;
}

export interface UseGhostPromptResult extends GhostPromptSnapshot {
  /** Attach directly to your `<textarea onKeyDown={...} />`. */
  onKeyDown: (event: KeyboardEvent<HTMLTextAreaElement | HTMLInputElement>) => void;
  /** Attach to `<textarea onCompositionStart={...} />` to guard IME input. */
  onCompositionStart: () => void;
  /** Attach to `<textarea onCompositionEnd={...} />` to resume after IME composition. */
  onCompositionEnd: () => void;
  /** Accept full active ghost suggestion. */
  accept: () => string;
  /** Accept next word of active ghost suggestion. */
  acceptWord: () => string;
  /** Cycle to the next predicted candidate when `maxCandidates > 1`. */
  nextCandidate: () => void;
  /** Cycle to the previous predicted candidate when `maxCandidates > 1`. */
  prevCandidate: () => void;
  /** Dismiss active ghost suggestion. */
  dismiss: () => void;
  /** Record submitted prompt into local history. */
  recordPrompt: (prompt?: string) => void;
  /** Check WebGPU / provider support. */
  checkSupport: () => Promise<boolean>;
  /** Opt in and load/download the configured model provider. */
  loadModel: () => Promise<boolean>;
  /** Proactively prefill the static turn-boundary cache for the current conversation context. */
  prewarm: () => Promise<void>;
  /** Clear cached model weights from browser storage. */
  clearCache: () => Promise<void>;
  /** Underlying reactive store instance. */
  store: GhostPromptStore;
}

/**
 * React 18/19 hook wrapping `GhostPromptStore` via `useSyncExternalStore`.
 *
 * StrictMode-safe (defers disposal across dev mount -> unmount -> mount cycles).
 */
export function useGhostPrompt(options: UseGhostPromptOptions): UseGhostPromptResult {
  const storeRef = useRef<{ key: string | number | undefined; store: GhostPromptStore } | null>(null);
  if (!storeRef.current || storeRef.current.key !== options.resetKey || storeRef.current.store.isDisposed) {
    void storeRef.current?.store.dispose();
    storeRef.current = {
      key: options.resetKey,
      store: new GhostPromptStore({
        provider: options.provider,
        history: options.history,
        turn1Mode: options.turn1Mode,
        minInputLength: options.minInputLength,
        maxContextChars: options.maxContextChars,
        turn2Thresholds: options.turn2Thresholds,
        turn1Thresholds: options.turn1Thresholds,
        stopCommaAfterWords: options.stopCommaAfterWords,
        maxCandidates: options.maxCandidates,
        debounceMs: options.debounceMs,
        wordBoundaryDebounceMs: options.wordBoundaryDebounceMs,
        chainOnAccept: options.chainOnAccept,
        enabled: options.enabled,
        autoLoadModel: options.autoLoadModel,
      }),
    };
  }

  const store = storeRef.current.store;
  const snapshot = useSyncExternalStore(store.subscribe, store.getSnapshot, store.getSnapshot);
  const composingRef = useRef(false);

  // Sync enabled flag
  useEffect(() => {
    if (options.enabled !== undefined) {
      store.setEnabled(options.enabled);
    }
  }, [store, options.enabled]);

  // Sync maxCandidates option
  useEffect(() => {
    if (options.maxCandidates !== undefined) {
      store.setMaxCandidates(options.maxCandidates);
    }
  }, [store, options.maxCandidates]);

  // StrictMode-safe deferred unmount disposal
  const mountedRef = useRef(0);
  useEffect(() => {
    mountedRef.current++;
    return () => {
      mountedRef.current--;
      setTimeout(() => {
        // A mount counter, not a DOM node: StrictMode may have mounted again by now, so read it late
        // eslint-disable-next-line react-hooks/exhaustive-deps
        if (mountedRef.current === 0 || storeRef.current?.store !== store) {
          void store.dispose();
        }
      }, 0);
    };
  }, [store]);

  const valueRef = useRef(options.value);
  valueRef.current = options.value;
  const onChangeRef = useRef(options.onChange);
  onChangeRef.current = options.onChange;
  const tailRef = useRef(options.conversationTail);
  tailRef.current = options.conversationTail;
  const hintsRef = useRef(options.contextHints);
  hintsRef.current = options.contextHints;
  const cursorAtEndRef = useRef(options.cursorAtEnd);
  cursorAtEndRef.current = options.cursorAtEnd;
  /** The element of the last `onKeyDown`, which comes before the change of the value. */
  const elementRef = useRef<HTMLTextAreaElement | HTMLInputElement | null>(null);
  const isCursorAtEnd = useCallback(
    () => cursorAtEndRef.current ?? (elementRef.current?.isConnected ? isCaretAtEnd(elementRef.current) : true),
    [],
  );

  // Feed value updates into store (skipped during IME composition). The conversation context is read from the
  // refs and is no dependency: inline arrays are new on every render, which would restart the request each time
  useEffect(() => {
    if (composingRef.current) return;
    store.updateInput(options.value, {
      cursorAtEnd: isCursorAtEnd(),
      conversationTail: tailRef.current,
      contextHints: hintsRef.current,
    });
  }, [store, isCursorAtEnd, options.value, options.cursorAtEnd]);

  const onCompositionStart = useCallback(() => {
    composingRef.current = true;
    store.dismiss();
  }, [store]);

  const onCompositionEnd = useCallback(() => {
    composingRef.current = false;
    store.updateInput(valueRef.current, {
      cursorAtEnd: isCursorAtEnd(),
      conversationTail: tailRef.current,
      contextHints: hintsRef.current,
    });
  }, [store, isCursorAtEnd]);

  const accept = useCallback(() => {
    const accepted = store.accept();
    if (accepted) onChangeRef.current(valueRef.current + accepted);
    return accepted;
  }, [store]);

  const acceptWord = useCallback(() => {
    const accepted = store.acceptWord();
    if (accepted) onChangeRef.current(valueRef.current + accepted);
    return accepted;
  }, [store]);

  const insertAccepted = useCallback(
    (element: HTMLTextAreaElement | HTMLInputElement, accepted: string) => {
      if (!accepted) return;
      const value = valueRef.current;
      const before = element.value;
      if (!insertAtCaret(element, accepted)) {
        onChangeRef.current(value + accepted);
      } else if (element.value !== before) {
        // The insertion itself only calls the `onChange` of the element. `value` may be only a part of its text
        // (the last line), and `maxlength` may have cut what was accepted
        onChangeRef.current(value + element.value.slice(before.length));
      } else {
        // No room left: the store must not go on with a text that is not there
        store.dismiss();
      }
    },
    [store],
  );

  const nextCandidate = useCallback(() => store.nextCandidate(), [store]);
  const prevCandidate = useCallback(() => store.prevCandidate(), [store]);
  const dismiss = useCallback(() => store.dismiss(), [store]);

  const recordPrompt = useCallback((prompt?: string) => store.recordPrompt(prompt ?? valueRef.current), [store]);

  const onKeyDown = useCallback(
    (event: KeyboardEvent<HTMLTextAreaElement | HTMLInputElement>) => {
      elementRef.current = event.currentTarget;
      if (composingRef.current || event.nativeEvent?.isComposing) return;
      const snap = store.getSnapshot();
      if (!snap.suggestion) return;
      if (event.currentTarget.readOnly || !isCaretAtEnd(event.currentTarget)) {
        dismiss();
        return;
      }
      if (event.key === "Tab" && !event.shiftKey && !event.ctrlKey && !event.metaKey && !event.altKey) {
        event.preventDefault();
        insertAccepted(event.currentTarget, store.accept());
      } else if (event.key === "ArrowRight" && (event.altKey || event.ctrlKey) && !event.metaKey) {
        event.preventDefault();
        insertAccepted(event.currentTarget, store.acceptWord());
      } else if (
        event.altKey &&
        !event.ctrlKey &&
        !event.metaKey &&
        (event.key === "]" || event.code === "BracketRight")
      ) {
        if (snap.candidates.length > 1) {
          event.preventDefault();
          nextCandidate();
        }
      } else if (
        event.altKey &&
        !event.ctrlKey &&
        !event.metaKey &&
        (event.key === "[" || event.code === "BracketLeft")
      ) {
        if (snap.candidates.length > 1) {
          event.preventDefault();
          prevCandidate();
        }
      } else if (event.key === "Escape") {
        event.preventDefault();
        dismiss();
      }
    },
    [store, insertAccepted, nextCandidate, prevCandidate, dismiss],
  );

  return {
    ...snapshot,
    onKeyDown,
    onCompositionStart,
    onCompositionEnd,
    accept,
    acceptWord,
    nextCandidate,
    prevCandidate,
    dismiss,
    recordPrompt,
    checkSupport: () => store.checkSupport(),
    loadModel: () => store.loadModel(),
    prewarm: () => store.prewarm(tailRef.current, hintsRef.current),
    clearCache: () => store.clearCache(),
    store,
  };
}

export interface GhostTextareaProps extends Omit<TextareaHTMLAttributes<HTMLTextAreaElement>, "value" | "onChange"> {
  value: string;
  onChange: (nextValue: string) => void;
  /** Ghost text to display inline after `value`. */
  suggestion: string;
  /** CSS color for the ghost suggestion (default `"rgba(128, 128, 128, 0.55)"`). */
  ghostColor?: string;
  /** Wrapper container style. */
  containerStyle?: CSSProperties;
}

/** React 18 warns about `useLayoutEffect` when it renders on a server. */
const useIsomorphicLayoutEffect = typeof document === "undefined" ? useEffect : useLayoutEffect;

/**
 * Lightweight controlled `<textarea>` with a synchronized inline ghost-text overlay.
 * Pair with `useGhostPrompt()` for `suggestion` and `onKeyDown`.
 */
export function GhostTextarea(props: GhostTextareaProps): ReactElement {
  const {
    value,
    onChange,
    suggestion,
    ghostColor = "rgba(128, 128, 128, 0.55)",
    containerStyle,
    style,
    className,
    onScroll,
    ...rest
  } = props;

  const backdropRef = useRef<HTMLDivElement | null>(null);

  useIsomorphicLayoutEffect(() => {
    const textarea = backdropRef.current?.nextElementSibling;
    if (textarea) syncOverlayScroll(textarea as HTMLTextAreaElement, backdropRef.current!);
  });

  const sharedTypography: CSSProperties = {
    fontFamily: "inherit",
    fontSize: "inherit",
    fontWeight: "inherit",
    lineHeight: "inherit",
    letterSpacing: "inherit",
    padding: "8px 10px",
    margin: 0,
    border: "1px solid transparent",
    boxSizing: "border-box",
    whiteSpace: "pre-wrap",
    wordWrap: "break-word",
    overflowWrap: "break-word",
    width: "100%",
    height: "100%",
  };

  return createElement(
    "div",
    {
      style: {
        position: "relative",
        display: "grid",
        width: "100%",
        ...containerStyle,
      },
    },
    createElement(
      "div",
      {
        ref: backdropRef,
        "aria-hidden": true,
        className,
        style: {
          ...sharedTypography,
          ...style,
          position: "absolute",
          inset: 0,
          pointerEvents: "none",
          overflow: "hidden",
          borderColor: "transparent",
          color: "transparent",
          zIndex: 1,
        },
      },
      createElement("span", { style: { color: "transparent" } }, value),
      createElement("span", { style: { color: ghostColor } }, suggestion),
    ),
    createElement("textarea", {
      ...rest,
      className,
      value,
      style: {
        ...sharedTypography,
        ...style,
        position: "relative",
        zIndex: 2,
        // The overlay below shows the background of `style` and `className`. The longhands are named as well, or
        // a changed `style.backgroundColor` would come through on the next render
        background: "transparent",
        backgroundColor: "transparent",
        backgroundImage: "none",
      },
      onChange: (e: { target: { value: string } }) => onChange(e.target.value),
      onScroll: (e: Parameters<NonNullable<TextareaHTMLAttributes<HTMLTextAreaElement>["onScroll"]>>[0]) => {
        if (backdropRef.current) {
          backdropRef.current.scrollTop = e.currentTarget.scrollTop;
          backdropRef.current.scrollLeft = e.currentTarget.scrollLeft;
        }
        onScroll?.(e);
      },
    }),
  );
}
