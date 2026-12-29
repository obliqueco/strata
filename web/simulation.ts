export interface DynamicsModule {
  HEAPF64: Float64Array;
  _telemetry(): number;
  _reset(...initial: number[]): number;
  _step(...inputs: number[]): number;
}

export interface ModelFS {
  FS_unlink(path: string): void;
  FS_createDataFile(
    dir: string,
    name: string,
    data: Uint8Array,
    read: boolean,
    write: boolean,
  ): void;
}

export async function loadModule<T>(path: string): Promise<T> {
  const url = new URL(path, window.location.href).href;
  const { default: create } = await import(/* @vite-ignore */ url);
  return create();
}

export class Dynamics<M extends DynamicsModule> {
  private module: M;
  private length: number;

  constructor(module: M, length: number) {
    if (!Number.isSafeInteger(length) || length < 1)
      throw new RangeError("Invalid simulation state length");
    this.module = module;
    this.length = length;
  }

  private read(ptr: number, length: number) {
    const start = ptr / Float64Array.BYTES_PER_ELEMENT;
    const heap = this.module.HEAPF64;
    if (
      start <= 0 ||
      !Number.isInteger(start) ||
      !Number.isSafeInteger(length) ||
      length < 1 ||
      start + length > heap.length
    )
      throw new RangeError("Invalid simulation buffer");
    const state = heap.subarray(start, start + length);
    if (!state.every(Number.isFinite))
      throw new Error("Invalid simulation state");
    return state;
  }

  telemetry(length: number) {
    return this.read(this.module._telemetry(), length);
  }

  reset(...initial: Parameters<M["_reset"]>) {
    return this.read(this.module._reset(...initial), this.length);
  }

  step(...inputs: Parameters<M["_step"]>) {
    return this.read(this.module._step(...inputs), this.length);
  }
}
