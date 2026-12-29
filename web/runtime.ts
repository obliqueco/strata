import { Pacing } from "./pacing.ts";

export class FixedStep {
  readonly hz: number;
  private remainder = 0;

  constructor(hz: number) {
    if (!(hz > 0 && Number.isFinite(hz)))
      throw new RangeError("Invalid tick rate");
    this.hz = hz;
  }

  get fraction() {
    return this.remainder;
  }

  reset() {
    this.remainder = 0;
  }

  advance(seconds: number) {
    if (!Number.isFinite(seconds) || seconds <= 0) return 0;
    const ticks = this.remainder + seconds * this.hz;
    const count = Math.floor(ticks + 1e-9);
    this.remainder = Math.max(0, ticks - count);
    return count;
  }
}

export interface RenderTarget {
  gpuTime(): number;
  gpuBusy(): boolean;
  setRenderScale(scale: number, highRefresh: boolean): void;
  resize(width: number, height: number, hdr: boolean): void;
}

export type Tick = {
  now: number;
  interval: number;
  elapsed: number;
  gpu: number;
  scale: number;
};

export type FrameMode = "running" | "paused" | "preview" | "suspended";

export class FrameLoop {
  private id?: number;
  private last?: number;
  private intervals: number[] = [];
  private pacing = new Pacing();
  private step?: number;
  private adaptive: boolean;
  private mode?: FrameMode;

  constructor({
    step,
    adaptive = true,
  }: { step?: number; adaptive?: boolean } = {}) {
    if (step !== undefined && !(Number.isFinite(step) && step > 0))
      throw new RangeError("Invalid simulation step");
    this.step = step;
    this.adaptive = adaptive;
  }

  measure() {
    this.stop();
    this.intervals.length = 0;
    let previous: number | undefined;
    const sample = (now: number) => {
      if (previous !== undefined) this.intervals.push(now - previous);
      previous = now;
      this.id =
        this.intervals.length < 120 ? requestAnimationFrame(sample) : undefined;
    };
    this.id = requestAnimationFrame(sample);
  }

  resize(
    target: RenderTarget,
    size: { width: number; height: number },
    hdr: boolean,
    capture: boolean,
  ) {
    target.resize(size.width, size.height, hdr);
    target.setRenderScale(
      capture || !this.adaptive ? 1 : this.pacing.scale,
      !capture && this.adaptive && this.pacing.highRefresh,
    );
    this.pacing.restart();
  }

  reset() {
    this.last = undefined;
    this.mode = undefined;
    this.pacing.restart();
  }

  start(
    target: RenderTarget,
    mode: () => FrameMode,
    tick: (t: Tick) => boolean | void,
  ) {
    this.stop();
    this.pacing.calibrate(this.intervals);
    this.intervals.length = 0;
    const frame = (now: number) => {
      const request = this.id;
      const state = mode();
      if (this.mode !== state) {
        this.reset();
        this.mode = state;
      }
      const running = state === "running";
      const interval = now - (this.last ?? now);
      if (state !== "suspended" && !(running && interval && target.gpuBusy())) {
        const gpu = target.gpuTime();
        if (running && interval && this.adaptive) {
          const scale = this.pacing.update(interval, gpu);
          target.setRenderScale(scale, this.pacing.highRefresh);
        }
        this.last = running || state === "preview" ? now : undefined;
        const elapsed = interval ? (this.step ?? interval / 1000) : 0;
        if (
          tick({ now, interval, elapsed, gpu, scale: this.pacing.scale }) ===
            false &&
          request === this.id
        ) {
          this.stop();
          return;
        }
      }
      if (request === this.id) this.id = requestAnimationFrame(frame);
    };
    this.id = requestAnimationFrame(frame);
  }

  stop() {
    if (this.id !== undefined) cancelAnimationFrame(this.id);
    this.id = undefined;
    this.reset();
  }
}
