//! Explicit process-local native image placement, not a portable codec.
//! Typed metadata and the expected file digest remain with the original
//! admitted owner; no pathname or untrusted disk metadata grants a hit.
use super::*;
use zerogravity_artifacts::local_image::{IO_WORKSPACE_BYTES, LocalImageExtent, LocalImageStore};

struct DiskPlane {
    layout: ResidentBufferLayout,
    active_elements: usize,
}
struct DiskDomain {
    slot: StateSlot,
    planes: Vec<DiskPlane>,
}
struct DiskImage {
    identity: ResidentTextStateIdentity,
    frontier: usize,
    domains: Vec<DiskDomain>,
    extent: LocalImageExtent,
    // The descriptor/typed metadata retain admitted RAM, not the native
    // host payload, original GPU root, or prepared model Arc.
    _host: WindowWorkspace,
}

/// An opaque owned local extent of the original validated host image.
/// No restart recovery, cross-process import or canonical-prefix authority.
#[derive(Clone)]
pub struct ResidentTextSsdImage(Arc<DiskImage>);

impl ResidentTextHostImage {
    /// Spill an existing immutable validated host image into an explicitly
    /// supplied local quota owner. The caller may discard the host image
    /// only after this returns; no cache policy or deletion is implied.
    pub fn store_on_ssd(
        &self,
        store: &LocalImageStore,
        cancel: Option<&AtomicBool>,
    ) -> Result<ResidentTextSsdImage> {
        cancelled(cancel)?;
        let image = &self.0;
        require_geometry(image.identity, image.frontier)?;
        let count = image.domains.iter().map(|d| d.planes.len()).sum();
        let source = image._host.source();
        let host = source.reserve_backend_workspace(metadata_bytes(count)?)?;
        let _io = source.reserve_backend_workspace(IO_WORKSPACE_BYTES as usize)?;
        let domains = image
            .domains
            .iter()
            .map(|d| DiskDomain {
                slot: d.slot,
                planes: d
                    .planes
                    .iter()
                    .map(|p| DiskPlane {
                        layout: p.layout,
                        active_elements: p.active_elements,
                    })
                    .collect(),
            })
            .collect();
        let extent = store.write(image.payload_bytes as u64, |writer| {
            for plane in image.domains.iter().flat_map(|d| &d.planes) {
                cancelled(cancel)?;
                writer.write_all(&plane.bytes)?;
            }
            cancelled(cancel)
        })?;
        cancelled(cancel)?;
        Ok(ResidentTextSsdImage(Arc::new(DiskImage {
            identity: image.identity,
            frontier: image.frontier,
            domains,
            extent,
            _host: host,
        })))
    }
}
impl ResidentTextSsdImage {
    pub fn frontier(&self) -> usize {
        self.0.frontier
    }
    pub fn state_identity(&self) -> ResidentTextStateIdentity {
        self.0.identity
    }
    pub fn payload_bytes(&self) -> u64 {
        self.0.extent.payload_bytes()
    }
    pub fn reserved_disk_bytes(&self) -> u64 {
        self.0.extent.reserved_bytes()
    }
    pub fn reserved_host_bytes(&self) -> usize {
        self.0._host.bytes()
    }
    pub fn allocated_disk_bytes(&self) -> Result<u64> {
        self.0.extent.allocated_bytes()
    }
    /// Advisory per-file hint, not a guarantee of cold media IO.
    pub fn advise_drop_cache(&self) -> Result<()> {
        self.0.extent.advise_drop_cache()
    }

    /// Materialize a fully admitted private host image, not a GPU root.
    /// Original host/image and GPU Ready paths remain sole restore owners.
    /// File digest is independently pinned; all typed extents and numeric
    /// values are validated before returning a usable host image.
    pub fn load_host_image(
        &self,
        model: &ResidentTextModel,
        cancel: Option<&AtomicBool>,
    ) -> Result<ResidentTextHostImage> {
        cancelled(cancel)?;
        let disk = &self.0;
        model.inner.service.ensure_usable()?;
        let identity = model.state_identity()?;
        require_geometry(identity, disk.frontier)?;
        if disk.identity != identity || disk.domains.len() != model.inner.states.len() {
            return Err(Error::State(
                "native SSD image original owner differs".into(),
            ));
        }
        let payload = usize::try_from(disk.extent.payload_bytes())
            .map_err(|_| Error::Limit("native SSD image extent".into()))?;
        let count = disk.domains.iter().map(|d| d.planes.len()).sum();
        let retained = payload
            .checked_add(metadata_bytes(count)?)
            .ok_or_else(|| Error::Limit("native SSD host image extent".into()))?;
        let source = model.prepared.model().source();
        let host = source.reserve_backend_workspace(retained)?;
        let _io = source.reserve_backend_workspace(IO_WORKSPACE_BYTES as usize)?;
        let domains = disk.extent.read(|reader, len| {
            if len != payload as u64 {
                return Err(Error::State("native SSD image payload differs".into()));
            }
            let mut remaining = payload;
            let mut domains = Vec::with_capacity(disk.domains.len());
            for domain in &disk.domains {
                let mut planes = Vec::with_capacity(domain.planes.len());
                for plane in &domain.planes {
                    cancelled(cancel)?;
                    let bytes = plane.layout.bytes()?;
                    remaining = remaining.checked_sub(bytes).ok_or_else(|| {
                        Error::Malformed("native SSD image plane extent differs".into())
                    })?;
                    let mut data = Vec::new();
                    data.try_reserve_exact(bytes)
                        .map_err(|_| Error::Limit("native SSD image backing allocation".into()))?;
                    data.resize(bytes, 0);
                    reader.read_exact(&mut data)?;
                    if !resident_plane_finite(&data, plane.layout)?
                        || !resident_plane_tail_zero(&data, plane.layout, plane.active_elements)?
                    {
                        return Err(Error::Malformed(
                            "native SSD image numeric plane differs".into(),
                        ));
                    }
                    planes.push(HostPlane {
                        layout: plane.layout,
                        active_elements: plane.active_elements,
                        bytes: Bytes::from_bytes_vec(data).shared(),
                    });
                }
                domains.push(HostDomain {
                    slot: domain.slot,
                    planes,
                });
            }
            if remaining != 0 {
                return Err(Error::Malformed("native SSD image coverage differs".into()));
            }
            cancelled(cancel)?;
            Ok(domains)
        })?;
        cancelled(cancel)?;
        model.inner.service.ensure_usable()?;
        Ok(ResidentTextHostImage(Arc::new(HostImage {
            identity,
            frontier: disk.frontier,
            domains,
            payload_bytes: payload,
            _host: host,
        })))
    }
}
