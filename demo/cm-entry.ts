import { EditorState } from "@codemirror/state";
import { EditorView, placeholder } from "@codemirror/view";
import { createGhostPromptExtension, type GhostPromptExtensionOptions } from "../src/codemirror.js";

const darkTheme = EditorView.theme(
  {
    "&": {
      color: "#e6edf3",
      backgroundColor: "#0d1117",
      border: "1px solid #30363d",
      borderRadius: "8px",
      fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
      fontSize: "0.95rem",
      minHeight: "92px",
    },
    "&.cm-focused": {
      outline: "none",
      borderColor: "#58a6ff",
    },
    ".cm-content": {
      padding: "10px 12px",
      lineHeight: "1.5",
      caretColor: "#e6edf3",
    },
    ".cm-scroller": {
      overflow: "auto",
      fontFamily: "inherit",
    },
    ".cm-line": {
      padding: 0,
    },
    ".cm-placeholder": {
      color: "#6e7681",
    },
  },
  { dark: true },
);

export function mountCodeMirror(
  parent: HTMLElement,
  options: GhostPromptExtensionOptions,
): { view: EditorView; getValue: () => string; setValue: (v: string) => void; destroy: () => void } {
  const handle = createGhostPromptExtension(options);
  const view = new EditorView({
    state: EditorState.create({
      doc: "",
      extensions: [
        darkTheme,
        EditorView.lineWrapping,
        placeholder("Start typing a follow-up prompt in CodeMirror 6…"),
        handle.extension,
      ],
    }),
    parent,
  });

  return {
    view,
    getValue: () => view.state.doc.toString(),
    setValue: (v: string) => {
      view.dispatch({
        changes: { from: 0, to: view.state.doc.length, insert: v },
        selection: { anchor: v.length },
      });
    },
    destroy: () => {
      view.destroy();
      void handle.destroy();
    },
  };
}
