export const WORKSPACES = [
  { id: "images", label: "Images", group: "primary" },
  { id: "video", label: "Video", group: "primary" },
  { id: "history", label: "History", group: "primary" },
  { id: "llm", label: "Chat", group: "primary" },
  { id: "notes", label: "Notes", group: "Utilities" },
  { id: "tts", label: "TTS", group: "Audio" },
  { id: "transcription", label: "Transcribe", group: "Audio" },
  { id: "code", label: "Code", group: "Utilities" },
  { id: "rag", label: "RAG", group: "Utilities" },
  { id: "voice", label: "Voice", group: "Audio" },
  { id: "models", label: "Models", group: "primary" },
  { id: "system", label: "System", group: "App" },
  { id: "settings", label: "Settings", group: "App" },
] as const;

export type View = (typeof WORKSPACES)[number]["id"];

export const VIEW_IDS = WORKSPACES.map(({ id }) => id) as readonly View[];

export const PRIMARY_WORKSPACES = WORKSPACES.filter(({ group }) => group === "primary");
export const TOOL_GROUPS = ["Audio", "Utilities", "App"] as const;

export function getToolWorkspace(view: View) {
  return WORKSPACES.find((workspace) => workspace.id === view && workspace.group !== "primary");
}
