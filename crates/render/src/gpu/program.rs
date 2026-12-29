use super::*;
use crate::shaders::Shader;

pub(crate) fn texture(binding: u32, view: &TextureView) -> BindGroupEntry<'_> {
    BindGroupEntry {
        binding,
        resource: BindingResource::TextureView(view),
    }
}

pub(crate) fn buffer(binding: u32, buffer: &Buffer) -> BindGroupEntry<'_> {
    BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

pub(crate) struct Resources<'a> {
    pub device: &'a Device,
    pub module: &'a ShaderModule,
    pub shader: Shader,
    pub entries: Vec<BindGroupEntry<'a>>,
}

impl Resources<'_> {
    fn bind(
        &self,
        label: &str,
        layout: &BindGroupLayout,
        mut slots: u64,
        overrides: &[BindGroupEntry],
    ) -> BindGroup {
        let mut entries = Vec::with_capacity(slots.count_ones() as usize);
        while slots != 0 {
            let binding = slots.trailing_zeros();
            slots &= slots - 1;
            let entry = overrides
                .iter()
                .chain(&self.entries)
                .find(|e| e.binding == binding)
                .unwrap_or_else(|| panic!("{label} requires binding {binding}"));
            entries.push(entry.clone());
        }
        self.device.create_bind_group(&BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &entries,
        })
    }

    pub fn kernel(&self, name: &str) -> ComputePipeline {
        self.device
            .create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: self.module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
    }

    pub fn inputs(
        &self,
        name: &str,
        kernel: &ComputePipeline,
        overrides: &[BindGroupEntry],
    ) -> BindGroup {
        self.bind(
            name,
            &kernel.get_bind_group_layout(0),
            self.shader.bindings(name),
            overrides,
        )
    }

    pub fn compute(
        &self,
        name: &str,
        overrides: &[BindGroupEntry],
    ) -> (ComputePipeline, BindGroup) {
        let kernel = self.kernel(name);
        let group = self.inputs(name, &kernel, overrides);
        (kernel, group)
    }
}

const ATMOSPHERE: usize = 1;
const WATER: usize = 2;
const STREAMED: usize = 4;

#[derive(Clone, Copy)]
pub(super) struct FrameSet(usize);

impl FrameSet {
    pub(super) fn new(volume: usize, water: usize, streamed: bool) -> Self {
        Self((volume * ATMOSPHERE) | (water * WATER) | (usize::from(streamed) * STREAMED))
    }
}

pub(super) struct Program {
    pipeline: RenderPipeline,
    groups: Vec<BindGroup>,
    variants: usize,
}

impl Program {
    pub(super) fn bind(&self, pass: &mut RenderPass, frame: FrameSet) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.groups[frame.0 & self.variants], &[]);
    }
}

pub(super) struct Programs<'a> {
    pub resources: &'a Resources<'a>,
    pub reflected: &'a Buffer,
    pub scattering: &'a [TextureView; 2],
    pub water: &'a [TextureView; 2],
    pub detail: Option<&'a TextureView>,
}

impl Programs<'_> {
    pub(super) fn create(
        &self,
        vs: &str,
        fs: Option<&str>,
        buffers: &[VertexBufferLayout],
        write: bool,
        mirror: bool,
        blend: Option<BlendState>,
    ) -> Program {
        let targets = [
            Some(ColorTargetState {
                format: HDR,
                blend,
                write_mask: ColorWrites::ALL,
            }),
            Some(ColorTargetState {
                format: TextureFormat::R16Float,
                blend: None,
                write_mask: if blend.is_some() {
                    ColorWrites::empty()
                } else {
                    ColorWrites::ALL
                },
            }),
        ];
        let resources = self.resources;
        let module = resources.module;
        let label = fs.unwrap_or(vs);
        let pipeline = resources
            .device
            .create_render_pipeline(&RenderPipelineDescriptor {
                label: Some(label),
                layout: None,
                vertex: VertexState {
                    module,
                    entry_point: Some(vs),
                    buffers,
                    compilation_options: Default::default(),
                },
                fragment: fs.map(|entry| FragmentState {
                    module,
                    entry_point: Some(entry),
                    targets: &targets[..if mirror { 1 } else { 2 }],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                multisample: MultisampleState {
                    count: if fs.is_none() || mirror { 1 } else { SAMPLES },
                    ..Default::default()
                },
                multiview: None,
                cache: None,
                depth_stencil: Some(DepthStencilState {
                    format: TextureFormat::Depth24Plus,
                    depth_write_enabled: write,
                    depth_compare: CompareFunction::LessEqual,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
            });
        let layout = pipeline.get_bind_group_layout(0);
        let slots =
            resources.shader.bindings(vs) | fs.map_or(0, |name| resources.shader.bindings(name));
        let mut variants = 0;
        if slots & (1 << 12) != 0 {
            variants |= ATMOSPHERE;
        }
        if slots & (1 << 28) != 0 {
            variants |= WATER;
        }
        if self.detail.is_some() && slots & (1 << 24) != 0 {
            variants |= STREAMED;
        }
        let mut groups: Vec<BindGroup> = Vec::with_capacity(variants + 1);
        for key in 0..=variants {
            if key & variants != key {
                groups.push(groups[key & variants].clone());
                continue;
            }
            let mut overrides = vec![
                texture(12, &self.scattering[usize::from(key & ATMOSPHERE != 0)]),
                texture(28, &self.water[usize::from(key & WATER != 0)]),
            ];
            if mirror {
                overrides.push(buffer(0, self.reflected));
            }
            if key & STREAMED != 0 {
                overrides.push(texture(24, self.detail.unwrap()));
            }
            groups.push(resources.bind(label, &layout, slots, &overrides));
        }
        Program {
            pipeline,
            groups,
            variants,
        }
    }
}
