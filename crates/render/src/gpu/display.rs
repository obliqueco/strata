use super::*;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

enum Target {
    Window {
        surface: Surface<'static>,
        #[cfg(target_arch = "wasm32")]
        canvas: web_sys::HtmlCanvasElement,
    },
    #[cfg(not(target_arch = "wasm32"))]
    Offscreen(Texture),
}

pub struct Display {
    target: Target,
    #[cfg(target_arch = "wasm32")]
    sdr_format: TextureFormat,
    pub(super) device: Device,
    pub(super) queue: Queue,
    pub(super) config: SurfaceConfiguration,
}

pub(super) fn attachment(
    device: &Device,
    c: &SurfaceConfiguration,
    format: TextureFormat,
    sample_count: u32,
) -> TextureView {
    device
        .create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d {
                width: c.width,
                height: c.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT
                | if sample_count == 1 {
                    TextureUsages::TEXTURE_BINDING
                } else {
                    TextureUsages::empty()
                },
            view_formats: &[],
        })
        .create_view(&Default::default())
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(module = "/src/display.js")]
extern "C" {
    #[wasm_bindgen(js_name = extendRange)]
    fn extend_range(canvas: &web_sys::HtmlCanvasElement) -> bool;
}

impl Display {
    async fn request(
        instance: &Instance,
        compatible_surface: Option<&Surface<'_>>,
    ) -> Result<(Adapter, Device, Queue), String> {
        let adapter = instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                compatible_surface,
                ..Default::default()
            })
            .await
            .ok_or("No compatible GPU adapter")?;
        let (device, queue) = adapter
            .request_device(
                &DeviceDescriptor {
                    required_features: adapter.features()
                        & (Features::TIMESTAMP_QUERY | Features::TEXTURE_COMPRESSION_BC),
                    ..Default::default()
                },
                None,
            )
            .await
            .map_err(|e| e.to_string())?;
        Ok((adapter, device, queue))
    }

    #[cfg(target_arch = "wasm32")]
    pub async fn open(canvas: web_sys::HtmlCanvasElement, hdr: bool) -> Result<Self, String> {
        let view = Viewport::new(canvas.width(), canvas.height(), hdr);
        Self::window(SurfaceTarget::Canvas(canvas.clone()), view, canvas).await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub async fn open(
        window: impl Into<SurfaceTarget<'static>>,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        Self::window(window.into(), Viewport::new(width, height, false)).await
    }

    async fn window(
        target: SurfaceTarget<'static>,
        view: Viewport,
        #[cfg(target_arch = "wasm32")] canvas: web_sys::HtmlCanvasElement,
    ) -> Result<Self, String> {
        let instance = Instance::default();
        let surface = instance.create_surface(target).map_err(|e| e.to_string())?;
        let (adapter, device, queue) = Self::request(&instance, Some(&surface)).await?;
        let mut config = surface
            .get_default_config(&adapter, view.width, view.height)
            .ok_or("Unsupported display")?;
        config.format = config.format.remove_srgb_suffix();
        let mut display = Self {
            target: Target::Window {
                surface,
                #[cfg(target_arch = "wasm32")]
                canvas,
            },
            #[cfg(target_arch = "wasm32")]
            sdr_format: config.format,
            device,
            queue,
            config,
        };
        display.configure(view.width, view.height, view.hdr);
        Ok(display)
    }

    pub fn viewport(&self) -> Viewport {
        Viewport::new(
            self.config.width,
            self.config.height,
            self.config.format == HDR,
        )
    }

    pub(super) fn acquire(&self) -> Result<(TextureView, Option<SurfaceTexture>), SurfaceError> {
        match &self.target {
            Target::Window { surface, .. } => {
                let frame = surface.get_current_texture()?;
                Ok((frame.texture.create_view(&Default::default()), Some(frame)))
            }
            #[cfg(not(target_arch = "wasm32"))]
            Target::Offscreen(image) => Ok((image.create_view(&Default::default()), None)),
        }
    }

    pub(super) fn configure(&mut self, width: u32, height: u32, hdr: bool) {
        let view = Viewport::new(width, height, hdr);
        self.config.width = view.width;
        self.config.height = view.height;
        match &mut self.target {
            Target::Window {
                surface,
                #[cfg(target_arch = "wasm32")]
                canvas,
            } => {
                #[cfg(target_arch = "wasm32")]
                {
                    if view.hdr {
                        self.config.format = HDR;
                        surface.configure(&self.device, &self.config);
                        if extend_range(canvas) {
                            return;
                        }
                    }
                    self.config.format = self.sdr_format;
                }
                surface.configure(&self.device, &self.config);
            }
            #[cfg(not(target_arch = "wasm32"))]
            Target::Offscreen(image) => *image = Self::image(&self.device, &self.config),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Display {
    pub async fn headless(width: u32, height: u32) -> Result<Self, String> {
        let view = Viewport::new(width, height, false);
        let (_, device, queue) = Self::request(&Instance::default(), None).await?;
        let config = SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            format: TextureFormat::Rgba8Unorm,
            width: view.width,
            height: view.height,
            present_mode: PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: CompositeAlphaMode::Opaque,
            view_formats: Vec::new(),
        };
        Ok(Self {
            target: Target::Offscreen(Self::image(&device, &config)),
            device,
            queue,
            config,
        })
    }

    fn image(device: &Device, config: &SurfaceConfiguration) -> Texture {
        device.create_texture(&TextureDescriptor {
            label: Some("Offscreen output"),
            size: Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: config.format,
            usage: config.usage,
            view_formats: &[],
        })
    }

    pub(super) fn readback(&self) -> Result<Vec<u8>, String> {
        let Target::Offscreen(image) = &self.target else {
            return Err("Readback requires a headless display".into());
        };
        let row = image.width() * 4;
        let pitch = row.next_multiple_of(COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("Offscreen readback"),
            size: u64::from(pitch) * u64::from(image.height()),
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            image.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch),
                    rows_per_image: None,
                },
            },
            image.size(),
        );
        self.queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device.poll(Maintain::Wait);
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let mut bytes = Vec::with_capacity((row * image.height()) as usize);
        for line in slice.get_mapped_range().chunks_exact(pitch as usize) {
            bytes.extend_from_slice(&line[..row as usize]);
        }
        buffer.unmap();
        Ok(bytes)
    }
}
