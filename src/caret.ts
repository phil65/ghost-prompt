/** Whether the caret is at the end of the text, where the ghost text belongs, with nothing selected. */
export function isCaretAtEnd(element: HTMLTextAreaElement | HTMLInputElement): boolean {
  const { selectionStart, selectionEnd, value } = element;
  // Some input types, such as "email", do not tell
  if (selectionStart === null) return true;
  return selectionStart === value.length && selectionEnd === value.length;
}

/**
 * Inserts `text` at the caret of the focused element like typed text: it can be undone, respects `maxlength` and
 * fires an `input` event. Returns `false` if the browser cannot do that.
 */
export function insertAtCaret(element: HTMLTextAreaElement | HTMLInputElement, text: string): boolean {
  const root = element.getRootNode() as Document | ShadowRoot;
  // Deprecated, but nothing else keeps the undo history, which an assignment to `value` discards. jsdom and
  // happy-dom do not have it
  const doc: Partial<Document> = element.ownerDocument;
  return root.activeElement === element && (doc.execCommand?.("insertText", false, text) ?? false);
}
