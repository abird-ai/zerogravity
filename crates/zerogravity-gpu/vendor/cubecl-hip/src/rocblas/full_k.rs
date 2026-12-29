//! Cold arithmetic capability for a known stock full-K gfx1151 selection.
//! No global override, diagnostic tracing, device allocation or hot-path query.
use super::{Provider, RocBlasGemm};
use sha2::{Digest, Sha256};
use std::{
    ffi::{CStr, CString, c_void},
    fs::File,
    io::Read,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
};

// rocBLAS 7.2.4: loaded ELF, lazy master, BBS TN matching table, its
// selected code object, and eagerly loaded helper. SHA256(length_le || bytes
// for each). Exact arithmetic/selection identity, not a version/path pin.
// For M=16/2048/4096/6144, K=2048, or M=2048, K=6144;
// or M=248320, K=2048, lda=K (contiguous tied head). N=1..8,
// other pitches lda=K+64, alpha=1 beta=0. Default Euclidean nonbatched
// BBS TN selects SU0/GSU1/SS1, wave32 MI16x16x16, DepthU32,
// WGM1/4/8 (workgroup permutation only). Aligned logical K, including
// the partial M=16 edge, uses consecutive K16 updates and RNE BF16.
// SS1 swaps input/weight operands. M512/K2048/lda2112 selects
// SU32/SUS256/SUM0 for N1..191; start K=(logical M tile &15)*128
// with cyclic K16 updates. For N192..512 the same table selects SU0.
// M16/K2048/lda2112 selects SU0 through N383, then SU32; its only
// logical M tile is zero, so the cyclic start is zero. M16/512,K1024,
// lda1088 selects SU0 at N1..512. M6144,K2048,lda2112 selects SU0
// at N1..64. These retain the same MI/DepthU/GSU/SS arithmetic;
// the caller selects only profitable ranges, and cyclic siblings
// retain independent accumulations.
// Original smaller projections N1..8: M1024/K2048/lda2112,
// M1024/K3584/lda3584 and M2048/K1024/lda1088 select SU0.
// M3584/4096/6144,K1024,lda1088 and M248320,K1024,lda1024
// select SU32/SUM0/SUS256, same SS1 and original K16 traversal.
// The eight available stagger offsets give start=(logical M tile &7)*128.
// Large original geometries N1..8: M48/1024,K5120,lda=K+64
// select SU0. M5120/K6144 or17408 and M6144/10240/12288/17408,
// K5120,lda=K+64; M248320,K5120,lda=K select SU32/SUM0/SUS256.
// MT128x128, DepthU32, GSU1/SS1 and 32 stagger offsets; cyclic
// start=(logical M tile &31)*128 with non-power-of-two K wrap.
const INSPECTED: [u8; 32] = [
    0xec, 0x6b, 0xcb, 0x62, 0x6e, 0x97, 0x59, 0x25, 0x47, 0xbd, 0xf7, 0x50, 0x95, 0x26, 0x4c, 0x10,
    0xa5, 0x39, 0xc7, 0x67, 0x08, 0xa6, 0x21, 0x40, 0x9b, 0xb1, 0x6a, 0x28, 0x53, 0xc1, 0x70, 0xb7,
];
const REINDEXED: [u8; 32] = [
    0xb0, 0xb9, 0x45, 0x4d, 0xff, 0x7c, 0xdf, 0xce, 0x07, 0x63, 0xe8, 0x67, 0x1e, 0xc6, 0x15, 0xb2,
    0x3f, 0x37, 0xcf, 0xad, 0x6c, 0x86, 0xad, 0x2b, 0xad, 0x50, 0xb7, 0x54, 0x60, 0x5a, 0xfc, 0x23,
];
const TABLE: &str = "TensileLibrary_Type_BB_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1151";

// Solution numbers are local to the Tensile catalogue, not the SONAME.
// The second build reorders pointer/strided batches. Only the latter
// supply explicit solutions; their kernels and within-family order match.
#[derive(Clone, Copy, Debug)]
pub(super) enum Solution {
    Linear,
    Cyclic,
    NarrowCyclic,
}

#[derive(Clone, Copy)]
pub(super) enum Catalogue {
    Original,
    Reindexed,
}

impl Catalogue {
    pub(super) fn index(self, solution: Solution) -> i32 {
        match (self, solution) {
            (Self::Original, Solution::Linear) => -1162084922,
            (Self::Original, Solution::Cyclic) => -1162084925,
            (Self::Original, Solution::NarrowCyclic) => -1162084928,
            (Self::Reindexed, Solution::Linear) => -1162085448,
            (Self::Reindexed, Solution::Cyclic) => -1162085451,
            (Self::Reindexed, Solution::NarrowCyclic) => -1162085454,
        }
    }
}

// Same authenticated BBS TN catalogue. These admitted wider products retain
// stock64 and its terminal tail's K16 accumulation (linear or cyclic,
// with the original logical output-column tile). Explicit solution avoids
// stock's N96 traversal switch. Other rows keep the original partition.
pub(super) fn reference64_solution(op: RocBlasGemm) -> Option<Solution> {
    if !op.bf16 {
        return None;
    }
    // Original 2B projection shapes: the same linear/cyclic K16 order
    // at larger physical widths; unlisted tails retain the original tiling.
    if matches!(op.requests, 65..=512 | 1024) {
        match (op.rows, op.columns, op.weight_pitch) {
            (2048 | 4096 | 6144, 2048, 2112) | (2048, 6144, 6208) => return Some(Solution::Linear),
            (512, 2048, 2112) => return Some(Solution::NarrowCyclic),
            _ => {}
        }
    }
    if !(65..=512).contains(&op.requests) {
        return None;
    }
    let solution = match (op.rows, op.columns, op.weight_pitch) {
        (1024, 2048, 2112) | (1024, 3584, 3584) | (2048, 1024, 1088) => Solution::Linear,
        (3584 | 4096 | 6144, 1024, 1088) => Solution::Cyclic,
        (5120, 6144, 6208) | (5120, 17408, 17472) | (6144 | 10240 | 12288 | 17408, 5120, 5184)
            if matches!(op.requests, 65..=128 | 256) =>
        {
            Solution::Cyclic
        }
        _ => return None,
    };
    Some(solution)
}

// Same linear K16 reduction as stock N512 on the authenticated closure.
// Retain stock for the large down projection, where this solution loses.
pub(super) fn stock_prefill_solution(op: RocBlasGemm) -> Option<Solution> {
    if !op.bf16 || op.requests != 512 || op.weight_pitch != op.columns + 64 {
        return None;
    }
    matches!(
        (op.rows, op.columns),
        (5120, 6144) | (6144 | 10240 | 12288 | 17408, 5120)
    )
    .then_some(Solution::Linear)
}

fn loaded() -> Vec<PathBuf> {
    unsafe extern "C" fn visit(
        info: *mut libc::dl_phdr_info,
        _: usize,
        data: *mut c_void,
    ) -> libc::c_int {
        // SAFETY: callback borrows the loader's pathname for this call, and
        // the caller's Vec is live until dl_iterate_phdr returns.
        let paths = unsafe { &mut *data.cast::<Vec<PathBuf>>() };
        let name = unsafe { (*info).dlpi_name };
        if !name.is_null() {
            let name = unsafe { CStr::from_ptr(name) }.to_bytes();
            // Match rocBLAS's own dl_iterate_phdr name predicate.
            if name.windows(b"rocblas.".len()).any(|x| x == b"rocblas.") {
                paths.push(PathBuf::from(std::ffi::OsStr::from_bytes(name)));
            }
        }
        0
    }
    let mut paths = Vec::new();
    unsafe { libc::dl_iterate_phdr(Some(visit), (&mut paths as *mut Vec<PathBuf>).cast()) };
    paths
}

pub(super) fn unloaded() -> bool {
    loaded().is_empty()
}

fn readable(path: &Path) -> bool {
    CString::new(path.as_os_str().as_bytes())
        .is_ok_and(|p| unsafe { libc::access(p.as_ptr(), libc::R_OK) } == 0)
}

fn catalogue(library: &Path) -> Option<PathBuf> {
    // Upstream tensile_host.cpp's default search, using the loader's
    // actual path, not the canonical path of a symlinked SONAME.
    let base = library.parent()?;
    let mut path = [
        "../../Tensile/library",
        "library",
        "../rocblas/library",
        "../Tensile/library",
    ]
    .into_iter()
    .map(|p| base.join(p))
    .find(|p| readable(p))
    .unwrap_or_else(|| base.join("rocblas/library"));
    let arch = path.join("gfx1151");
    if readable(&arch) {
        path = arch;
    }
    readable(&path).then_some(path)
}

// Stock strided FP32 NN/NT/TN, MT32x32x8, GSU1, FMA, SU32,
// SUM0/SUS256. For K64 the start is zero; K128 starts at
// (original output-column tile & 1)*64. Same source order in all heads.
const INSPECTED_F32: [u8; 32] = [
    0x02, 0x4c, 0x55, 0xe8, 0x9c, 0xb0, 0x56, 0xe7, 0x6d, 0xe1, 0x49, 0xd4, 0x4e, 0x51, 0xf2, 0x02,
    0x36, 0xcd, 0x7d, 0xaf, 0x5d, 0x65, 0x26, 0x86, 0x31, 0xf6, 0x7a, 0x61, 0x3f, 0xd0, 0x7a, 0x68,
];

const REINDEXED_F32: [u8; 32] = [
    0xca, 0xa1, 0xac, 0x58, 0x08, 0x63, 0x61, 0x29, 0x03, 0xae, 0x6b, 0x90, 0xe5, 0x3e, 0x66, 0x66,
    0x0a, 0x82, 0x90, 0x1b, 0x31, 0x97, 0xae, 0xe0, 0x87, 0xf9, 0x44, 0xa8, 0x68, 0x34, 0x23, 0xb7,
];

fn identity(library: &Path, catalogue: &Path, f32_products: bool) -> Option<[u8; 32]> {
    let mut digest = Sha256::new();
    let mut bytes = [0; 64 * 1024];
    let mut paths = vec![
        library.to_owned(),
        catalogue.join("TensileLibrary_lazy_gfx1151.dat"),
    ];
    if f32_products {
        paths.push(catalogue.join("Kernels.so-000-gfx1151.hsaco"));
        for layout in ["Ailk_Bjlk", "Ailk_Bljk", "Alik_Bljk"] {
            let table = format!("TensileLibrary_Type_SS_Contraction_l_{layout}_Cijk_Dijk");
            paths.extend([
                catalogue.join(format!("{table}_gfx1151.dat")),
                catalogue.join(format!("{table}_gfx1151.co")),
                catalogue.join(format!("{table}_fallback_gfx1151.hsaco")),
            ]);
        }
    } else {
        paths.extend([
            catalogue.join(format!("{TABLE}.dat")),
            catalogue.join(format!("{TABLE}.co")),
            catalogue.join("Kernels.so-000-gfx1151.hsaco"),
        ]);
    }
    for path in paths {
        let mut file = File::open(path).ok()?;
        let metadata = file.metadata().ok()?;
        // Trusted installed libraries only; keep optional cold inspection bounded.
        if !metadata.is_file() || metadata.len() > 128 * 1024 * 1024 {
            return None;
        }
        digest.update(metadata.len().to_le_bytes());
        let mut remaining = metadata.len();
        while remaining != 0 {
            let count = remaining.min(bytes.len() as u64) as usize;
            file.read_exact(&mut bytes[..count]).ok()?;
            digest.update(&bytes[..count]);
            remaining -= count as u64;
        }
        if file.read(&mut bytes[..1]).ok()? != 0 {
            return None;
        }
    }
    Some(digest.finalize().into())
}

fn same_architecture() -> bool {
    // The master library is process-global. All visible devices must share
    // its qualified architecture, regardless of which is initialized first.
    let mut count = 0;
    if crate::compute::status::checked("hipGetDeviceCount", unsafe {
        cubecl_hip_sys::hipGetDeviceCount(&mut count)
    })
    .is_err()
        || count <= 0
    {
        return false;
    }
    (0..count).all(|index| {
        let mut p = std::mem::MaybeUninit::<cubecl_hip_sys::hipDeviceProp_tR0600>::uninit();
        if crate::compute::status::checked("hipGetDevicePropertiesR0600", unsafe {
            cubecl_hip_sys::hipGetDevicePropertiesR0600(p.as_mut_ptr(), index)
        })
        .is_err()
        {
            return false;
        }
        let p = unsafe { p.assume_init() };
        unsafe { CStr::from_ptr(p.gcnArchName.as_ptr()) }.to_bytes() == b"gfx1151"
    })
}

pub(super) fn projections(provider: &Provider) -> Option<Catalogue> {
    match inspected_identity(provider, false)? {
        INSPECTED => Some(Catalogue::Original),
        REINDEXED => Some(Catalogue::Reindexed),
        _ => None,
    }
}

pub(super) fn matches_f32_products(provider: &Provider) -> bool {
    matches!(
        inspected_identity(provider, true),
        Some(INSPECTED_F32 | REINDEXED_F32)
    )
}

fn inspected_identity(provider: &Provider, f32_products: bool) -> Option<[u8; 32]> {
    // Do not bypass user-requested numeric checks, alternate selection,
    // architecture overrides, or any previous external provider initialization.
    if std::env::vars_os().any(|(key, value)| {
        let key = key.as_bytes();
        match key {
            b"ROCBLAS_USE_HIPBLASLT"
            | b"ROCBLAS_CHECK_NUMERICS"
            | b"ROCBLAS_LAYER"
            | b"TENSILE_DB"
            | b"TENSILE_DB2"
            | b"TENSILE_EXPERIMENTAL_SELECTION"
            | b"TENSILE_NAIVE_SEARCH"
            | b"TENSILE_TAM_SELECTION_ENABLE" => value != "0",
            b"TENSILE_SOLUTION_INDEX" => value != "-1",
            b"TENSILE_METRIC" => !value.is_empty(),
            _ => {
                key.starts_with(b"ROCBLAS_")
                    || key.starts_with(b"TENSILE_")
                    || key.starts_with(b"HSA_OVERRIDE_GFX_VERSION")
            }
        }
    }) {
        return None;
    }
    let paths = loaded();
    let [library] = paths.as_slice() else {
        return None;
    };
    // Verify the actual retained entry's object, not another same-name file.
    let mut info = std::mem::MaybeUninit::<libc::Dl_info>::uninit();
    if unsafe { libc::dladdr(provider.api.gemm as *const c_void, info.as_mut_ptr()) } == 0 {
        return None;
    }
    let info = unsafe { info.assume_init() };
    if info.dli_fname.is_null()
        || unsafe { CStr::from_ptr(info.dli_fname) }.to_bytes() != library.as_os_str().as_bytes()
    {
        return None;
    }
    let digest = identity(library, &catalogue(library)?, f32_products)?;
    same_architecture().then_some(digest)
}
