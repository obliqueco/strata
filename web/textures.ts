export interface DetailTarget {
  supportsDetail(): boolean;
  uploadDetail(
    layer: number,
    mip: number,
    row: number,
    bytes: Uint8Array,
  ): void;
  activateDetail(count: number): void;
}

export function packTerrain(
  data: Uint8Array,
  layerCount: number,
  gains: readonly number[],
) {
  const stride = data.length / layerCount;
  if (
    !Number.isInteger(layerCount) ||
    layerCount < gains.length * 3 ||
    !Number.isInteger(stride) ||
    stride <= 0 ||
    stride % 4
  )
    throw new RangeError("Expected three equal RGBA mip chains per material");
  const linear = Float32Array.from({ length: 256 }, (_, n) => (n / 255) ** 2.2);
  for (const [layer, gain] of gains.entries()) {
    const start = layer * 3 * stride;
    for (let i = start; i < start + stride; i += 4) {
      const normal = i + stride;
      const arm = normal + stride;
      const intensity =
        linear[data[i]] + linear[data[i + 1]] + linear[data[i + 2]];
      data[i + 3] = data[arm];
      data[normal + 2] = data[arm + 1];
      data[normal + 3] = data[arm + 2];
      data[arm + 3] = data[arm];
      data[arm] = data[normal];
      data[arm + 1] = data[normal + 1];
      data[arm + 2] = Math.min(255, Math.round(127.5 * gain * intensity));
    }
  }
  return data;
}

export async function streamBc7(
  engine: DetailTarget,
  signal: AbortSignal,
  redraw: () => void,
  layers: readonly { name: string; path: string }[],
  firstVisible: number,
) {
  if (!engine.supportsDetail() || typeof DecompressionStream === "undefined")
    return;
  const block = new Uint8Array(2 ** 21);
  for (const [layer, { name, path }] of layers.entries()) {
    signal.throwIfAborted();
    const response = await fetch(path, { signal });
    if (!response.ok || !response.body) throw new Error(`Missing ${name}`);
    const reader = response.body
      .pipeThrough(new DecompressionStream("gzip"))
      .getReader();
    let mip = 0;
    let row = 0;
    let used = 0;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      for (let i = 0; i < value.length;) {
        const width = 8192 >> mip;
        if (width < 4) throw new Error(`Oversized ${name}`);
        const size = Math.min(block.length, width * width);
        const n = Math.min(size - used, value.length - i);
        block.set(value.subarray(i, i + n), used);
        i += n;
        used += n;
        if (used !== size) continue;
        if (size === block.length) await new Promise(requestAnimationFrame);
        signal.throwIfAborted();
        engine.uploadDetail(layer, mip, row, block.subarray(0, used));
        row += used / width;
        used = 0;
        if (row === width) {
          mip++;
          row = 0;
        }
      }
    }
    if (mip !== 12) throw new Error(`Incomplete ${name}`);
    signal.throwIfAborted();
    if (layer + 1 >= firstVisible) {
      engine.activateDetail(layer + 1);
      redraw();
    }
  }
}

export async function mipChains(
  layers: (Blob | Promise<Blob>)[],
  width: number,
  height = width,
) {
  if (![width, height].every((n) => Number.isInteger(n) && n > 0 && n <= 8192))
    throw new RangeError("Invalid texture dimensions");
  let pixels = 0;
  for (let w = width, h = height; w && h; w >>= 1, h >>= 1) pixels += w * h;
  const bytes = new Uint8Array(layers.length * 4 * pixels);
  await Promise.all(
    layers.map(async (source, i) => {
      const bitmap = await createImageBitmap(await source, {
        colorSpaceConversion: "none",
      });
      const ctx = new OffscreenCanvas(width, height).getContext("2d", {
        willReadFrequently: true,
      })!;
      let offset = (i * bytes.length) / layers.length;
      ctx.globalCompositeOperation = "copy";
      ctx.drawImage(bitmap, 0, 0, width, height);
      bitmap.close();
      let previousWidth = width,
        previousHeight = height;
      for (let w = width, h = height; w && h; w >>= 1, h >>= 1) {
        if (w < width)
          ctx.drawImage(
            ctx.canvas,
            0,
            0,
            previousWidth,
            previousHeight,
            0,
            0,
            w,
            h,
          );
        previousWidth = w;
        previousHeight = h;
        const level = ctx.getImageData(0, 0, w, h).data;
        bytes.set(level, offset);
        offset += level.length;
      }
    }),
  );
  return bytes;
}
