/**
 * Gives `overlay` the wrapping width and scroll position of `textarea`, which it covers with the same border and
 * padding. A classic scrollbar takes space from the text of the textarea only, so its width becomes padding.
 */
export function syncOverlayScroll(textarea: HTMLTextAreaElement, overlay: HTMLElement): void {
  const cs = textarea.ownerDocument.defaultView?.getComputedStyle(textarea);
  if (cs) {
    const px = (value: string) => Number.parseFloat(value) || 0;
    // In right-to-left text the scrollbar is on the left, and `clientLeft` includes it
    const left = Math.max(0, textarea.clientLeft - Math.round(px(cs.borderLeftWidth)));
    const right = Math.max(
      0,
      textarea.offsetWidth - textarea.clientWidth - textarea.clientLeft - Math.round(px(cs.borderRightWidth)),
    );
    const bottom = Math.max(
      0,
      textarea.offsetHeight - textarea.clientHeight - textarea.clientTop - Math.round(px(cs.borderBottomWidth)),
    );
    overlay.style.paddingLeft = `${px(cs.paddingLeft) + left}px`;
    overlay.style.paddingRight = `${px(cs.paddingRight) + right}px`;
    overlay.style.paddingBottom = `${px(cs.paddingBottom) + bottom}px`;
  }
  overlay.scrollTop = textarea.scrollTop;
  overlay.scrollLeft = textarea.scrollLeft;
}
