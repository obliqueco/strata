use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU32, Ordering::Relaxed},
};
use wgpu::*;

struct Slot {
    readback: Buffer,
    busy: Arc<AtomicBool>,
}

/// Measures the GPU time between the first and last pass of a frame. Results
/// arrive a few frames late, so several readbacks can be in flight at once.
pub struct Timer {
    queries: QuerySet,
    resolved: Buffer,
    slots: [Slot; 6],
    active: Option<usize>,
    latest: Arc<AtomicU32>,
    period: f32,
}

impl Timer {
    pub fn new(device: &Device, period: f32) -> Option<Self> {
        if !device.features().contains(Features::TIMESTAMP_QUERY) {
            return None;
        }
        let buffer = |usage| {
            device.create_buffer(&BufferDescriptor {
                label: Some("Frame timing"),
                size: 16,
                usage,
                mapped_at_creation: false,
            })
        };
        Some(Self {
            period,
            queries: device.create_query_set(&QuerySetDescriptor {
                label: Some("Frame timing"),
                ty: QueryType::Timestamp,
                count: 2,
            }),
            resolved: buffer(BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC),
            slots: std::array::from_fn(|_| Slot {
                readback: buffer(BufferUsages::MAP_READ | BufferUsages::COPY_DST),
                busy: Default::default(),
            }),
            active: None,
            latest: Default::default(),
        })
    }

    pub fn full(&self) -> bool {
        self.slots.iter().all(|slot| slot.busy.load(Relaxed))
    }

    pub fn begin(&mut self) -> Option<ComputePassTimestampWrites<'_>> {
        self.active = self.slots.iter().position(|slot| !slot.busy.load(Relaxed));
        self.active.map(|_| ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: None,
        })
    }

    pub fn end(&self) -> Option<RenderPassTimestampWrites<'_>> {
        self.active.map(|_| RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(1),
        })
    }

    pub fn resolve(&self, encoder: &mut CommandEncoder) {
        if let Some(slot) = self.active {
            encoder.resolve_query_set(&self.queries, 0..2, &self.resolved, 0);
            encoder.copy_buffer_to_buffer(&self.resolved, 0, &self.slots[slot].readback, 0, 16);
        }
    }

    pub fn read(&self) {
        let Some(slot) = self.active.map(|slot| &self.slots[slot]) else {
            return;
        };
        slot.busy.store(true, Relaxed);
        let period = self.period;
        let (buffer, busy, latest) = (
            slot.readback.clone(),
            slot.busy.clone(),
            self.latest.clone(),
        );
        slot.readback
            .slice(..)
            .map_async(MapMode::Read, move |result| {
                if result.is_ok() {
                    let mapped = buffer.slice(..).get_mapped_range();
                    let [start, end]: [u64; 2] = bytemuck::pod_read_unaligned(&mapped);
                    drop(mapped);
                    buffer.unmap();
                    let milliseconds = end.saturating_sub(start) as f32 * period / 1e6;
                    if start > 0 && (0.01..1000.).contains(&milliseconds) {
                        latest.store(milliseconds.to_bits(), Relaxed);
                    }
                }
                busy.store(false, Relaxed);
            });
    }

    /// Returns each measurement once, or zero when there is nothing new.
    pub fn take(&self) -> f32 {
        f32::from_bits(self.latest.swap(0, Relaxed))
    }
}
