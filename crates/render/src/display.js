export function extendRange(canvas) {
  try {
    const context = canvas.getContext("webgpu");
    const config = context.getConfiguration();
    if (config?.format !== "rgba16float") return false;
    context.configure({ ...config, toneMapping: { mode: "extended" } });
    return context.getConfiguration()?.toneMapping?.mode === "extended";
  } catch {
    return false;
  }
}
