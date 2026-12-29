type Direction = readonly [number, number, number];
type WallPair = readonly [
  min: number,
  max: number,
  reflection: number,
  cutoff: number,
];

export interface Room {
  speaker: Direction;
  walls: readonly [WallPair, WallPair, WallPair];
}

export function roomPaths({ speaker, walls }: Room, side: -1 | 1, speed = 343) {
  const origin = [side * speaker[0], speaker[1], speaker[2]];
  const direct = Math.hypot(...origin);
  if (!(
    speed > 0 &&
    Number.isFinite(speed) &&
    direct > 0 &&
    Number.isFinite(direct)
  ))
    throw new RangeError("Invalid speaker position or sound speed");
  function path(position: number[], reflection: number, cutoff: number) {
    const distance = Math.hypot(...position);
    return {
      position,
      delay: distance / speed,
      gain: (reflection * direct) / distance,
      cutoff,
    };
  }
  const early = [];
  const late = [];
  for (const [axis, wall] of walls.entries()) {
    const [lo, hi, reflect, cutoff] = wall;
    if (!(
      lo < Math.min(origin[axis], 0) &&
      hi > Math.max(origin[axis], 0) &&
      reflect >= 0 &&
      reflect <= 1 &&
      cutoff > 0 &&
      wall.every(Number.isFinite)
    ))
      throw new RangeError("Invalid room bounds or acoustic material");
    for (const face of [0, 1]) {
      const image = origin.slice();
      image[axis] = 2 * wall[face] - origin[axis];
      early.push(path(image, reflect, cutoff));
      const second = image.slice();
      second[axis] = 2 * wall[1 - face] - image[axis];
      late.push(path(second, reflect * reflect, cutoff * 0.8));
    }
  }
  const strongest = (a: { gain: number }, b: { gain: number }) =>
    b.gain - a.gain;
  return [
    path(origin, 1, 19000),
    ...early.sort(strongest).slice(0, 2),
    late.sort(strongest)[0],
  ];
}

export function stereoRoom(
  ctx: AudioContext,
  output: AudioNode,
  room: Room,
  gain = 1,
) {
  const speakers = new GainNode(ctx, {
    channelCount: 2,
    channelCountMode: "explicit",
    gain,
  });
  const split = new ChannelSplitterNode(ctx, { numberOfOutputs: 2 });
  speakers.connect(split);
  for (const side of [-1, 1] as const) {
    for (const { position, delay, gain, cutoff } of roomPaths(room, side)) {
      const [positionX, positionY, positionZ] = position;
      const tap = new DelayNode(ctx, {
        maxDelayTime: Math.max(0.05, delay),
        delayTime: delay,
      });
      split.connect(tap, side < 0 ? 0 : 1);
      tap
        .connect(
          new BiquadFilterNode(ctx, {
            type: "lowpass",
            frequency: Math.min(cutoff, ctx.sampleRate * 0.48),
            Q: -3,
          }),
        )
        .connect(
          new PannerNode(ctx, {
            panningModel: "HRTF",
            positionX,
            positionY,
            positionZ,
            rolloffFactor: 0,
          }),
        )
        .connect(new GainNode(ctx, { gain }))
        .connect(output);
    }
  }
  return speakers;
}

export type Arrival = {
  position: Direction;
  direction?: Direction;
  gain: number;
  cutoff: number;
  speed: number;
  cut: boolean;
  leadTime?: number;
  buffered?: number;
};

export function spatialPath(
  context: AudioContext,
  input: AudioNode,
  bus: AudioNode,
  options: PannerOptions = {},
) {
  const node = new PannerNode(context, {
    panningModel: "HRTF",
    distanceModel: "inverse",
    rolloffFactor: 0.65,
    ...options,
  });
  const delay = new DelayNode(context, {
    maxDelayTime: options.maxDistance ? 7 : 2.5,
  });
  const filter = new BiquadFilterNode(context, {
    type: "lowpass",
    frequency: 18000,
    Q: -3,
  });
  const level = new GainNode(context, { gain: 0 });
  input
    .connect(delay)
    .connect(filter)
    .connect(node)
    .connect(level)
    .connect(bus);
  let lastDelay = -1;

  let resetAt = -Infinity;

  function reset(now: number) {
    resetAt = now;
    lastDelay = -1;
    level.gain.cancelScheduledValues(now);
    level.gain.setTargetAtTime(0, now, 0.003);
  }

  function update(
    now: number,
    {
      position: [x, y, z],
      direction,
      gain,
      cutoff,
      speed,
      cut,
      leadTime = 0,
      buffered = 0,
    }: Arrival,
  ) {
    const distance = Math.hypot(x, y, z);
    if (options.maxDistance)
      gain *= Math.min(1, Math.max(0, (node.maxDistance - distance) / 250));
    if (!gain || !(speed > 0 && distance < node.maxDistance)) {
      if (lastDelay >= 0) level.gain.setTargetAtTime(0, now, 0.025);
      lastDelay = -1;
      return;
    }
    const seconds = Math.min(
      delay.delayTime.maxValue,
      Math.max(0, distance / speed - leadTime),
    );
    const jump = cut || Math.abs(seconds - lastDelay) > 0.055;
    const at = jump && lastDelay >= 0 ? now + 0.012 : now;
    if (at > now) level.gain.setTargetAtTime(0, now, 0.002);
    const move = (param: AudioParam, value: number, tau = 0.025) => {
      if (jump) param.setValueAtTime(value, at);
      else param.setTargetAtTime(value, at, tau);
    };
    move(node.positionX, x);
    move(node.positionY, y);
    move(node.positionZ, z);

    if (direction) {
      move(node.orientationX, direction[0]);
      move(node.orientationY, direction[1]);
      move(node.orientationZ, direction[2]);
    }
    move(delay.delayTime, seconds, 0.065);
    const air = 19000 / (1 + distance * 0.005);
    move(
      filter.frequency,
      Math.min(air, cutoff, context.sampleRate * 0.48),
      0.05,
    );
    level.gain.setTargetAtTime(
      at < resetAt + seconds + buffered ? 0 : gain,
      at,
      jump ? 0.009 : 0.04,
    );
    lastDelay = seconds;
  }
  return { update, reset };
}
