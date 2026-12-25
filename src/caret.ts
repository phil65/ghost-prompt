/** Whether the caret is at the end of the text, where the ghost text belongs, with nothing selected. */
export function isCaretAtEnd(element: HTMLTextAreaElement | HTMLInputElement): boolean {
  const { selectionStart, selectionEnd, value } = element;
  // Some input types, such as "email", do not tell
  if (selectionStart === null) return true;
  return selectionStart === value.length && selectionEnd === value.length;
}
