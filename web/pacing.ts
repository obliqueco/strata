const floor = 0.6;
const window = 45;
const fastest = 1000 / 240;

/**
 * Lowers the render scale when the GPU makes frames miss the display refresh.
 * GPU time alone cannot decide this: an underused GPU lowers its clock until
 * light work nearly fills the frame.
 */
export class Pacing {
  scale = 1;
  private refresh = 1000 / 60;
  private faster = 0;
  private duration = 0;
  private frames = 0;
  private missed = 0;
  private work = 0;
  private timed = 0;
  private overBudget = 0;
  private nearBudget = 0;
  private tail = 0;
  private clean = 0;
  private patience = 4;
  private raised = false;

  get highRefresh() {
    return this.refresh < 1000 / 120;
  }

  /** Frame intervals from an idle page reveal the display's refresh period. */
  calibrate(intervals: number[]) {
    if (intervals.length < 8) return;
    const sorted = [...intervals].sort((a, b) => a - b);
    const typical = sorted[Math.floor(sorted.length * 0.25)];
    this.refresh = Math.min(1000 / 60, Math.max(fastest, typical));
    this.restart();
  }

  restart() {
    this.faster = this.duration = 0;
    this.frames = this.missed = this.work = this.timed = 0;
    this.overBudget = this.nearBudget = this.tail = 0;
  }

  /** Takes a frame interval and GPU milliseconds, or zero if unmeasured. */
  update(interval: number, gpu: number) {
    if (!(interval > 0)) return this.scale;
    if (interval >= 250) {
      this.restart();
      return this.scale;
    }
    if (interval < this.refresh * 0.92 && this.refresh > fastest) {
      this.duration += interval;
      if (++this.faster === 8) {
        this.refresh = Math.max(fastest, this.duration / this.faster);
        this.restart();
      }
    } else {
      this.faster = this.duration = 0;
    }
    this.frames++;
    if (interval > this.refresh * 1.4) this.missed++;
    if (Number.isFinite(gpu) && gpu > 0) {
      this.work += gpu;
      this.timed++;
      const load = gpu / this.refresh;
      if (load > 0.96) this.nearBudget++;
      if (load > 1.08) this.tail++;
      this.overBudget = Math.max(
        0,
        this.overBudget + (load > 1.3 ? 2 : load > 1.02 ? 1 : -1),
      );
    }
    // A slow frame with an idle GPU is script work, which fewer pixels won't fix.
    const load = this.timed ? this.work / (this.timed * this.refresh) : 0;
    const heavy = !this.timed || load > 0.6;
    const late = this.missed >= 2;
    const saturated =
      this.timed >= 8 &&
      ((this.nearBudget * 2 >= this.timed && load > 0.92) ||
        (this.tail >= 3 && this.tail * 5 >= this.timed && load > 0.79));
    if (
      this.frames >= 5 &&
      heavy &&
      (late || this.overBudget >= 5 || saturated)
    ) {
      if (this.raised) this.patience = Math.min(64, this.patience * 2);
      const drop =
        this.timed >= 4 && load > 1.48
          ? 0.74
          : late || this.overBudget >= 5
            ? 0.87
            : 0.94;
      this.scale = Math.max(floor, this.scale * drop);
      this.clean = 0;
      this.raised = false;
    } else if (this.frames < window) {
      return this.scale;
    } else if (
      this.missed ||
      (heavy && (this.overBudget > 1 || this.tail > 1 || load > 0.82))
    ) {
      this.clean = 0;
    } else if (++this.clean >= this.patience && this.scale < 1) {
      this.scale = Math.min(1, this.scale + (load > 0.72 ? 0.03 : 0.06));
      this.clean = 0;
      this.raised = true;
    }
    this.restart();
    return this.scale;
  }
}
