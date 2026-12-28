use crate::{
    render_asset::{
        AssetExtractionError, ExtractedAssets, PrepareAssetError, RenderAsset,
        RenderAssetBytesPerFrameLimiter,
    },
    render_resource::{DefaultImageSampler, Sampler, Texture, TextureView},
    renderer::{RenderDevice, RenderQueue},
};
use bevy_asset::{AssetId, RenderAssetUsages};
use bevy_ecs::{
    resource::Resource,
    system::{
        lifetimeless::{SRes, SResMut},
        Res, ResMut, SystemParamItem,
    },
};
use bevy_image::{Image, ImageSampler};
use bevy_log::warn;
use bevy_math::{AspectRatio, UVec2};
use bevy_platform::collections::HashMap;
use core::ops::Range;
use wgpu::{
    Extent3d, Origin3d, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureDimension,
    TextureFormat, TextureUsages, TextureViewDimension,
};
use wgpu_types::{TextureDataOrder, TextureDescriptor, TextureViewDescriptor};

const MIN_SLICED_UPLOAD_BYTES: usize = 1024 * 1024;
const MAX_SLICE_BYTES: u32 = 512 * 1024;

#[derive(Resource, Default)]
pub struct PartialImageUploads(HashMap<AssetId<Image>, PartialImageUpload>);

struct PartialImageUpload {
    texture: Texture,
    slices_written: usize,
}

pub(super) fn cancel_stale_image_uploads(
    extracted_images: Res<ExtractedAssets<GpuImage>>,
    mut uploads: ResMut<PartialImageUploads>,
) {
    if uploads.0.is_empty() {
        return;
    }
    for id in extracted_images
        .added
        .iter()
        .chain(&extracted_images.removed)
    {
        uploads.0.remove(id);
    }
}

#[derive(Debug, PartialEq)]
struct ImageSlice {
    mip: u32,
    origin: Origin3d,
    size: Extent3d,
    bytes_per_row: u32,
    data: Range<usize>,
}

fn image_slices(image: &Image) -> Option<Vec<ImageSlice>> {
    let desc = &image.texture_descriptor;
    let block_bytes = desc.format.block_copy_size(None)?;
    if desc.dimension != TextureDimension::D2 {
        return None;
    }
    let (block_width, block_height) = desc.format.block_dimensions();
    let (layer_count, mip_count) = (desc.array_layer_count(), desc.mip_level_count);

    let mut slices = Vec::new();
    let mut offset = 0;
    for index in 0..layer_count * mip_count {
        let (layer, mip) = match image.data_order {
            TextureDataOrder::LayerMajor => (index / mip_count, index % mip_count),
            TextureDataOrder::MipMajor => (index % layer_count, index / layer_count),
        };
        let physical_size = desc.mip_level_size(mip)?.physical_size(desc.format);
        let bytes_per_row = physical_size.width / block_width * block_bytes;
        let rows = physical_size.height / block_height;
        let rows_per_slice = (MAX_SLICE_BYTES / bytes_per_row).max(1);
        for row in (0..rows).step_by(rows_per_slice as usize) {
            let slice_rows = rows_per_slice.min(rows - row);
            let end = offset + (bytes_per_row * slice_rows) as usize;
            slices.push(ImageSlice {
                mip,
                origin: Origin3d {
                    x: 0,
                    y: row * block_height,
                    z: layer,
                },
                size: Extent3d {
                    width: physical_size.width,
                    height: slice_rows * block_height,
                    depth_or_array_layers: 1,
                },
                bytes_per_row,
                data: offset..end,
            });
            offset = end;
        }
    }
    (Some(offset) == image.data.as_ref().map(Vec::len)).then_some(slices)
}

impl PartialImageUploads {
    fn upload(
        &mut self,
        id: AssetId<Image>,
        image: &Image,
        data: &[u8],
        slices: &[ImageSlice],
        render_device: &RenderDevice,
        render_queue: &RenderQueue,
        limiter: &RenderAssetBytesPerFrameLimiter,
    ) -> Option<Texture> {
        let upload = self.0.entry(id).or_insert_with(|| {
            let mut descriptor = image.texture_descriptor.clone();
            descriptor.usage |= TextureUsages::COPY_DST;
            PartialImageUpload {
                texture: render_device.create_texture(&descriptor),
                slices_written: 0,
            }
        });
        for slice in &slices[upload.slices_written..] {
            render_queue.write_texture(
                TexelCopyTextureInfo {
                    mip_level: slice.mip,
                    origin: slice.origin,
                    ..upload.texture.as_image_copy()
                },
                &data[slice.data.clone()],
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(slice.bytes_per_row),
                    rows_per_image: None,
                },
                slice.size,
            );
            upload.slices_written += 1;
            limiter.write_bytes(slice.data.len());
            if limiter.exhausted() {
                break;
            }
        }
        if upload.slices_written < slices.len() {
            return None;
        }
        self.0.remove(&id).map(|upload| upload.texture)
    }
}

/// The GPU-representation of an [`Image`].
/// Consists of the [`Texture`], its [`TextureView`] and the corresponding [`Sampler`], and the texture's size.
#[derive(Debug, Clone)]
pub struct GpuImage {
    pub texture: Texture,
    pub texture_view: TextureView,
    pub sampler: Sampler,
    pub texture_descriptor: TextureDescriptor<Option<&'static str>, &'static [TextureFormat]>,
    pub texture_view_descriptor: Option<TextureViewDescriptor<Option<&'static str>>>,
    pub had_data: bool,
}

impl RenderAsset for GpuImage {
    type SourceAsset = Image;
    type Param = (
        SRes<RenderDevice>,
        SRes<RenderQueue>,
        SRes<DefaultImageSampler>,
        SResMut<PartialImageUploads>,
        SRes<RenderAssetBytesPerFrameLimiter>,
    );

    #[inline]
    fn asset_usage(image: &Self::SourceAsset) -> RenderAssetUsages {
        image.asset_usage
    }

    fn take_gpu_data(
        source: &mut Self::SourceAsset,
        previous_gpu_asset: Option<&Self>,
    ) -> Result<Self::SourceAsset, AssetExtractionError> {
        let data = source.data.take();

        // check if this image originally had data and no longer does, that implies it
        // has already been extracted
        let valid_upload = data.is_some() || previous_gpu_asset.is_none_or(|prev| !prev.had_data);

        valid_upload
            .then(|| Self::SourceAsset {
                data,
                ..source.clone()
            })
            .ok_or(AssetExtractionError::AlreadyExtracted)
    }

    #[inline]
    fn byte_len(image: &Self::SourceAsset) -> Option<usize> {
        image.data.as_ref().map(Vec::len)
    }

    /// Converts the extracted image into a [`GpuImage`].
    fn prepare_asset(
        mut image: Self::SourceAsset,
        id: AssetId<Self::SourceAsset>,
        (render_device, render_queue, default_sampler, partial_uploads, limiter): &mut SystemParamItem<Self::Param>,
        previous_asset: Option<&Self>,
    ) -> Result<Self, PrepareAssetError<Self::SourceAsset>> {
        let had_data = image.data.is_some();

        if image
            .texture_descriptor
            .texture_binding_view_dimension
            .is_none()
        {
            let layers = image.texture_descriptor.array_layer_count();
            image.texture_descriptor.texture_binding_view_dimension = image
                .texture_view_descriptor
                .as_ref()
                .and_then(|descriptor| descriptor.dimension)
                .filter(|dimension| match dimension {
                    TextureViewDimension::D2 => layers == 1,
                    TextureViewDimension::Cube => layers == 6,
                    TextureViewDimension::CubeArray => false,
                    _ => true,
                });
        }

        let texture = if let Some(prev) = previous_asset
            && prev.texture_descriptor == image.texture_descriptor
            && (!had_data
                || prev
                    .texture_descriptor
                    .usage
                    .contains(TextureUsages::COPY_DST))
            && let Some(block_bytes) = image.texture_descriptor.format.block_copy_size(None)
        {
            if let Some(ref data) = image.data {
                write_texture_data(render_queue, &prev.texture, id, &image, data, block_bytes);
            }

            if !image.copy_on_resize {
                // TODO else could clear here? probably not necessary as textures without data are only useful as render
                // targets and will normally be overwritten immediately anyway
            }

            // reuse previous texture
            prev.texture.clone()
        } else if limiter.max_bytes.is_some()
            && let Some(ref data) = image.data
            && data.len() >= MIN_SLICED_UPLOAD_BYTES
            && let Some(slices) = image_slices(&image)
        {
            let uploaded = partial_uploads.upload(
                id,
                &image,
                data,
                &slices,
                render_device,
                render_queue,
                limiter,
            );
            match uploaded {
                Some(texture) => texture,
                None => return Err(PrepareAssetError::RetryNextUpdate(image)),
            }
        } else if let Some(ref data) = image.data {
            render_device.create_texture_with_data(
                render_queue,
                &image.texture_descriptor,
                image.data_order,
                data,
            )
        } else {
            let new_texture = render_device.create_texture(&image.texture_descriptor);
            if image.copy_on_resize {
                if let Some(previous) = previous_asset {
                    let mut command_encoder =
                        render_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("copy_image_on_resize"),
                        });
                    let copy_size = Extent3d {
                        width: image
                            .texture_descriptor
                            .size
                            .width
                            .min(previous.texture_descriptor.size.width),
                        height: image
                            .texture_descriptor
                            .size
                            .height
                            .min(previous.texture_descriptor.size.height),
                        depth_or_array_layers: image
                            .texture_descriptor
                            .size
                            .depth_or_array_layers
                            .min(previous.texture_descriptor.size.depth_or_array_layers),
                    };

                    command_encoder.copy_texture_to_texture(
                        previous.texture.as_image_copy(),
                        new_texture.as_image_copy(),
                        copy_size,
                    );
                    render_queue.submit([command_encoder.finish()]);
                } else {
                    warn!("No previous asset to copy from for image: {:?}", image);
                }
            }
            new_texture
        };

        let texture_view = if let Some(prev) = previous_asset.as_ref()
            && prev.texture_descriptor == image.texture_descriptor
            && prev
                .texture_descriptor
                .usage
                .contains(TextureUsages::COPY_DST)
            && prev.texture_view_descriptor == image.texture_view_descriptor
        {
            prev.texture_view.clone()
        } else {
            image
                .texture_view_descriptor
                .as_ref()
                .map(|desc| texture.create_view(desc))
                .unwrap_or_else(|| texture.create_view(&TextureViewDescriptor::default()))
        };
        let sampler = match image.sampler {
            ImageSampler::Default => (***default_sampler).clone(),
            ImageSampler::Descriptor(descriptor) => {
                render_device.create_sampler(&descriptor.as_wgpu())
            }
        };

        Ok(GpuImage {
            texture,
            texture_view,
            sampler,
            texture_descriptor: image.texture_descriptor,
            texture_view_descriptor: image.texture_view_descriptor,
            had_data,
        })
    }
}

/// Writes all mip levels and array layers using the same data layout as
/// `wgpu::util::DeviceExt::create_texture_with_data`.
fn write_texture_data(
    queue: &RenderQueue,
    texture: &Texture,
    id: AssetId<Image>,
    image: &Image,
    data: &[u8],
    block_bytes: u32,
) {
    let desc = &image.texture_descriptor;
    let (block_width, block_height) = desc.format.block_dimensions();
    let layer_count = desc.array_layer_count();
    let (outer_count, inner_count) = match image.data_order {
        TextureDataOrder::LayerMajor => (layer_count, desc.mip_level_count),
        TextureDataOrder::MipMajor => (desc.mip_level_count, layer_count),
    };

    let mut offset = 0;
    for outer in 0..outer_count {
        for inner in 0..inner_count {
            let (layer, mip) = match image.data_order {
                TextureDataOrder::LayerMajor => (outer, inner),
                TextureDataOrder::MipMajor => (inner, outer),
            };
            let mut mip_size = desc.mip_level_size(mip).unwrap();
            // Copy each array layer separately. Keep the mip depth for 3D textures.
            if desc.dimension != TextureDimension::D3 {
                mip_size.depth_or_array_layers = 1;
            }

            // Round compressed mip sizes up to a multiple of the block dimensions.
            let physical_size = mip_size.physical_size(desc.format);
            let bytes_per_row = physical_size.width / block_width * block_bytes;
            let rows_per_image = physical_size.height / block_height;
            let data_size = bytes_per_row * rows_per_image * mip_size.depth_or_array_layers;
            let end_offset = offset + data_size as usize;
            if end_offset > data.len() {
                warn!(
                    "Data for image {id} ends before mip level {mip} of layer {layer}. That level and the ones after it were not updated."
                );
                return;
            }

            queue.write_texture(
                TexelCopyTextureInfo {
                    mip_level: mip,
                    origin: Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    ..texture.as_image_copy()
                },
                &data[offset..end_offset],
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(rows_per_image),
                },
                physical_size,
            );
            offset = end_offset;
        }
    }
}

impl GpuImage {
    /// Returns the aspect ratio (width / height) of a 2D image.
    #[inline]
    pub fn aspect_ratio(&self) -> AspectRatio {
        AspectRatio::try_from_pixels(
            self.texture_descriptor.size.width,
            self.texture_descriptor.size.height,
        )
        .expect(
            "Failed to calculate aspect ratio: Image dimensions must be positive, non-zero values",
        )
    }

    /// Returns the size of a 2D image.
    #[inline]
    pub fn size_2d(&self) -> UVec2 {
        UVec2::new(
            self.texture_descriptor.size.width,
            self.texture_descriptor.size.height,
        )
    }

    /// Gets the view format of this image.
    /// If the view format is not explicitly provided, falls back to the base image format
    #[inline]
    pub fn view_format(&self) -> TextureFormat {
        self.texture_view_descriptor
            .as_ref()
            .and_then(|view_desc| view_desc.format)
            .unwrap_or(self.texture_descriptor.format)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::create_dummy_device;

    fn image(format: TextureFormat, layers: u32, mips: u32) -> Image {
        let mut image = Image::default();
        image.texture_descriptor.format = format;
        image.texture_descriptor.size = Extent3d {
            width: 1024,
            height: 1024,
            depth_or_array_layers: layers,
        };
        image.texture_descriptor.mip_level_count = mips;
        let block_bytes = format.block_copy_size(None).unwrap();
        let bytes = (0..mips).map(|mip| {
            let size = image.texture_descriptor.mip_level_size(mip).unwrap();
            let size = size.physical_size(format);
            let (width, height) = format.block_dimensions();
            size.width / width * (size.height / height) * block_bytes
        });
        image.data = Some(vec![0; (bytes.sum::<u32>() * layers) as usize]);
        image
    }

    #[test]
    fn slices_cover_all_image_data_once() {
        for format in [TextureFormat::Rgba8Unorm, TextureFormat::Bc7RgbaUnorm] {
            for data_order in [TextureDataOrder::LayerMajor, TextureDataOrder::MipMajor] {
                let mut image = image(format, 3, 11);
                image.data_order = data_order;
                let slices = image_slices(&image).unwrap();

                assert_eq!(slices[0].data.start, 0);
                assert!(slices
                    .windows(2)
                    .all(|pair| pair[0].data.end == pair[1].data.start));
                assert!(slices
                    .iter()
                    .all(|slice| slice.data.len() <= MAX_SLICE_BYTES as usize));
                let height = |mip| -> u32 {
                    let slices = slices.iter();
                    slices
                        .filter(|slice| slice.origin.z == 1 && slice.mip == mip)
                        .map(|slice| slice.size.height)
                        .sum()
                };
                assert_eq!([height(0), height(1)], [1024, 512]);
            }
        }
    }

    #[test]
    fn large_image_is_uploaded_over_multiple_frames() {
        let (device, queue) = create_dummy_device();
        let image = image(TextureFormat::Rgba8Unorm, 1, 1);
        let slices = image_slices(&image).unwrap();
        let data = image.data.as_ref().unwrap();
        let mut uploads = PartialImageUploads::default();
        let mut limiter = RenderAssetBytesPerFrameLimiter {
            max_bytes: Some(1024 * 1024),
            ..Default::default()
        };

        let mut frames = 1;
        while uploads
            .upload(
                AssetId::default(),
                &image,
                data,
                &slices,
                &device,
                &queue,
                &limiter,
            )
            .is_none()
        {
            limiter.reset();
            frames += 1;
        }

        assert_eq!(frames, 4);
        assert!(uploads.0.is_empty());
    }
}
