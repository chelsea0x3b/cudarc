use std::boxed::Box;
use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::sync::{Arc, Mutex, OnceLock};
use std::vec::Vec;

use crate::driver::{result, sys};

use super::{CudaStream, DeviceRepr, DriverError};

/// Address-stable heap allocation holding a deep copy of a host-to-device
/// memcpy source captured during CUDA stream capture.
struct OwnedHostBuffer {
    bytes: Box<[MaybeUninit<u8>]>,
}

impl OwnedHostBuffer {
    /// Deep-copy the raw byte representation of `src` into an owned,
    /// address-stable heap allocation.
    fn copy_from_slice<T: DeviceRepr>(src: &[T]) -> Self {
        let byte_len = std::mem::size_of_val(src);
        let mut buf = Vec::<MaybeUninit<u8>>::with_capacity(byte_len);
        // SAFETY: `src` is a valid, readable slice spanning `byte_len` bytes,
        // and `buf` is a freshly allocated, non-overlapping buffer of capacity
        // `byte_len`. Copying raw bytes into `MaybeUninit<u8>` is sound even
        // if `T` contains padding bytes. Moving the resulting boxed slice into
        // capture tracking and then into `CudaGraph` keeps its heap address
        // stable until after the graph executable and graph are destroyed.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr() as *const MaybeUninit<u8>,
                buf.as_mut_ptr(),
                byte_len,
            );
            buf.set_len(byte_len);
        }
        Self {
            bytes: buf.into_boxed_slice(),
        }
    }

    fn as_slice(&self) -> &[MaybeUninit<u8>] {
        &self.bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CaptureKey {
    cu_ctx: usize,
    cu_stream: usize,
}

impl CaptureKey {
    fn new(cu_ctx: sys::CUcontext, cu_stream: sys::CUstream) -> Self {
        Self {
            cu_ctx: cu_ctx as usize,
            cu_stream: cu_stream as usize,
        }
    }

    fn from_stream(stream: &CudaStream) -> Self {
        Self::new(stream.ctx.cu_ctx, stream.cu_stream)
    }
}

static CAPTURED_HOST_SOURCES: OnceLock<Mutex<HashMap<CaptureKey, Vec<OwnedHostBuffer>>>> =
    OnceLock::new();

fn captured_host_sources() -> &'static Mutex<HashMap<CaptureKey, Vec<OwnedHostBuffer>>> {
    CAPTURED_HOST_SOURCES.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn clear_captured_host_sources(cu_ctx: sys::CUcontext, cu_stream: sys::CUstream) {
    let mut map = captured_host_sources()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    map.remove(&CaptureKey::new(cu_ctx, cu_stream));
}

/// Enqueues an asynchronous host-to-device memcpy on `stream`, serialized with
/// stream capture transitions.
///
/// When `stream` is actively capturing, copies `src` into an owned,
/// address-stable heap buffer and retains it in the capture registry until
/// capture ends so the recorded graph node's host pointer remains valid across
/// replays.
///
/// # Safety
/// Caller must have bound `stream.ctx` to the current thread and ensured `dst`
/// is a valid device pointer for at least `std::mem::size_of_val(src)` bytes
/// synchronized with `stream`.
pub(crate) unsafe fn memcpy_htod_async<T: DeviceRepr>(
    stream: &CudaStream,
    dst: sys::CUdeviceptr,
    src: &[T],
) -> Result<(), DriverError> {
    let mut map = captured_host_sources()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let key = CaptureKey::from_stream(stream);
    if let Some(sources) = map.get_mut(&key) {
        match unsafe { result::stream::is_capturing(stream.cu_stream) } {
            Ok(sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE) => {
                if std::mem::size_of_val(src) == 0 {
                    return Ok(());
                }
                let owned = OwnedHostBuffer::copy_from_slice(src);
                // SAFETY: `owned` is backed by a heap-allocated `Box<[MaybeUninit<u8>]>`
                // whose address remains stable when moved into capture tracking and then
                // into `CudaGraph`, outliving `cu_graph_exec` and `cu_graph`. Retain it
                // even if `memcpy_htod_async` returns an error (e.g., a prior async error).
                let res =
                    unsafe { result::memcpy_htod_async(dst, owned.as_slice(), stream.cu_stream) };
                sources.push(owned);
                return res;
            }
            Ok(_) => {}
            Err(error) => return Err(error),
        }
    }
    unsafe { result::memcpy_htod_async(dst, src, stream.cu_stream) }
}

/// Represents a replay-able Cuda Graph. Create with [CudaStream::begin_capture()] and [CudaStream::end_capture()].
///
/// Once created you can replay with [CudaGraph::launch()].
///
/// # On Thread safety
///
/// This object is **NOT** thread safe.
///
/// From official docs:
///
/// > Graph objects (cudaGraph_t, CUgraph) are not internally synchronized and must not be accessed concurrently from multiple threads. API calls accessing the same graph object must be serialized externally.
/// >
/// > Note that this includes APIs which may appear to be read-only, such as cudaGraphClone() (cuGraphClone()) and cudaGraphInstantiate() (cuGraphInstantiate()). No API or pair of APIs is guaranteed to be safe to call on the same graph object from two different threads without serialization.
///
/// <https://docs.nvidia.com/cuda/cuda-driver-api/graphs-thread-safety.html#graphs-thread-safety>
pub struct CudaGraph {
    cu_graph: sys::CUgraph,
    cu_graph_exec: sys::CUgraphExec,
    stream: Arc<CudaStream>,
    /// Owned, address-stable host source buffers for `memcpy_htod` nodes
    /// captured into this graph. Dropped automatically after `Drop::drop`
    /// destroys `cu_graph_exec` and `cu_graph`.
    owned_host_sources: Vec<OwnedHostBuffer>,
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        let ctx = &self.stream.ctx;
        ctx.record_err(ctx.bind_to_thread());

        if !self.owned_host_sources.is_empty() {
            ctx.record_err(unsafe { result::stream::synchronize(self.stream.cu_stream) });
        }

        let cu_graph_exec = std::mem::replace(&mut self.cu_graph_exec, std::ptr::null_mut());
        if !cu_graph_exec.is_null() {
            ctx.record_err(unsafe { result::graph::exec_destroy(cu_graph_exec) });
        }

        let cu_graph = std::mem::replace(&mut self.cu_graph, std::ptr::null_mut());
        if !cu_graph.is_null() {
            ctx.record_err(unsafe { result::graph::destroy(cu_graph) });
        }
    }
}

impl CudaStream {
    /// See [cuda docs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g767167da0bbf07157dc20b6c258a2143)
    pub fn begin_capture(&self, mode: sys::CUstreamCaptureMode) -> Result<(), DriverError> {
        self.ctx.bind_to_thread()?;
        let mut map = captured_host_sources()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        unsafe { result::stream::begin_capture(self.cu_stream, mode) }?;
        map.insert(CaptureKey::from_stream(self), Vec::new());
        Ok(())
    }

    /// See [cuda docs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g03dab8b2ba76b00718955177a929970c)
    ///
    /// `flags` is passed to [cuGraphInstantiate](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1gb53b435e178cccfa37ac87285d2c3fa1)
    /// Pass `sys::CUgraphInstantiate_flags(0)` for default behavior, or combine flags with `|`.
    pub fn end_capture(
        self: &Arc<Self>,
        flags: sys::CUgraphInstantiate_flags,
    ) -> Result<Option<CudaGraph>, DriverError> {
        self.ctx.bind_to_thread()?;
        let (end_res, owned_host_sources) = {
            let mut map = captured_host_sources()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let end_res = unsafe { result::stream::end_capture(self.cu_stream) };
            let owned_host_sources = map
                .remove(&CaptureKey::from_stream(self))
                .unwrap_or_default();
            (end_res, owned_host_sources)
        };
        let cu_graph = end_res?;
        if cu_graph.is_null() {
            return Ok(None);
        }
        let cu_graph_exec = match unsafe { result::graph::instantiate(cu_graph, flags) } {
            Ok(exec) => exec,
            Err(error) => {
                self.ctx
                    .record_err(unsafe { result::graph::destroy(cu_graph) });
                return Err(error);
            }
        };
        Ok(Some(CudaGraph {
            cu_graph,
            cu_graph_exec,
            stream: self.clone(),
            owned_host_sources,
        }))
    }

    /// See [cuda docs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g37823c49206e3704ae23c7ad78560bca)
    pub fn capture_status(&self) -> Result<sys::CUstreamCaptureStatus, DriverError> {
        self.ctx.bind_to_thread()?;
        unsafe { result::stream::is_capturing(self.cu_stream) }
    }
}

impl CudaGraph {
    /// See [cuda docs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1g6b2dceb3901e71a390d2bd8b0491e471)
    pub fn launch(&self) -> Result<(), DriverError> {
        self.stream.ctx.bind_to_thread()?;
        unsafe { result::graph::launch(self.cu_graph_exec, self.stream.cu_stream) }
    }

    /// Pre-uploads the graph's resources to the device so that the
    /// first [CudaGraph::launch()] does not incur setup overhead.
    ///
    /// See [cuda docs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1gdb81438b083d42a26693f6f2bce150cd)
    pub fn upload(&self) -> Result<(), DriverError> {
        self.stream.ctx.bind_to_thread()?;
        unsafe { result::graph::upload(self.cu_graph_exec, self.stream.cu_stream) }
    }

    /// Returns the number of host-to-device memcpy source buffers owned by this
    /// graph to keep captured host pointers valid across replays.
    pub fn owned_host_memcpy_count(&self) -> usize {
        self.owned_host_sources.len()
    }

    /// Get the underlying [sys::CUgraph].
    ///
    /// # Safety
    /// While this function is marked as safe, actually using the
    /// returned object is unsafe.
    ///
    /// **You must not destroy the graph**, as it is still
    /// owned by the [CudaGraph].
    pub fn cu_graph(&self) -> sys::CUgraph {
        self.cu_graph
    }

    /// Get the underlying [sys::CUgraphExec].
    ///
    /// # Safety
    /// While this function is marked as safe, actually using the
    /// returned object is unsafe.
    ///
    /// **You must not destroy the graph exec**, as it is still
    /// owned by the [CudaGraph].
    pub fn cu_graph_exec(&self) -> sys::CUgraphExec {
        self.cu_graph_exec
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::{sys::CUgraphInstantiate_flags as Flags, CudaContext};

    #[test]
    fn test_end_capture_flags() {
        let ctx = CudaContext::new(0).unwrap();
        // All accesses use one stream; avoid waits on events recorded outside capture.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().unwrap();
        let flags = [
            Flags(0),
            Flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            #[cfg(not(any(
                feature = "cuda-11040",
                feature = "cuda-11050",
                feature = "cuda-11060"
            )))]
            {
                Flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
                    | Flags::CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
            },
        ];
        for flags in flags {
            let mut data = stream.clone_htod(&[1u32; 4]).unwrap();
            stream.synchronize().unwrap();
            stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .unwrap();
            stream.memset_zeros(&mut data).unwrap();
            let graph = stream.end_capture(flags).unwrap().unwrap();

            graph.launch().unwrap();
            assert_eq!(stream.clone_dtoh(&data).unwrap(), [0; 4]);
            stream.memcpy_htod(&[2u32; 4], &mut data).unwrap();
            graph.launch().unwrap();
            assert_eq!(stream.clone_dtoh(&data).unwrap(), [0; 4]);
        }
    }

    #[test]
    #[cfg(not(any(
        feature = "cuda-11040",
        feature = "cuda-11050",
        feature = "cuda-11060",
        feature = "cuda-11070",
        feature = "cuda-11080"
    )))]
    fn test_end_capture_invalid_flags() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.new_stream().unwrap();
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .unwrap();
        let flags = Flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
            | Flags::CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH;
        assert!(matches!(
            stream.end_capture(flags),
            Err(DriverError(sys::CUresult::CUDA_ERROR_INVALID_VALUE))
        ));

        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .unwrap();
        let graph = stream.end_capture(Flags(0)).unwrap().unwrap();
        graph.launch().unwrap();
        stream.synchronize().unwrap();
    }

    #[test]
    fn test_graph_capture_transient_host_memcpy() {
        let ctx = CudaContext::new(0).unwrap();
        // All accesses use one stream; avoid waits on events recorded outside capture.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().unwrap();

        let len = 256usize;
        let mut dst = stream.alloc_zeros::<u32>(len).unwrap();

        // Verify ordinary eager H2D copies work before capture.
        let eager_before: Vec<u32> = (0..len as u32).map(|i| i + 1000).collect();
        stream.memcpy_htod(&eager_before, &mut dst).unwrap();
        assert_eq!(stream.clone_dtoh(&dst).unwrap(), eager_before);
        stream.synchronize().unwrap();

        let expected: Vec<u32> = (0..len as u32)
            .map(|i| i.wrapping_mul(2654435761) ^ 0x5a5a_a5a5)
            .collect();

        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .unwrap();
        {
            let transient = expected.clone();
            stream.memcpy_htod(&transient, &mut dst).unwrap();
        }
        let graph = stream.end_capture(Flags(0)).unwrap().unwrap();
        assert_eq!(graph.owned_host_memcpy_count(), 1);

        // Churn host allocations to overwrite freed heap memory from `transient`.
        let mut churn: Vec<Vec<u32>> = (0..64).map(|k| std::vec![0xDEAD_BEEF ^ k; len]).collect();
        std::hint::black_box(&mut churn);
        drop(churn);

        // Launch multiple times, overwriting `dst` via eager H2D copies between replays.
        for iter in 0..3u32 {
            let overwrite = std::vec![0xCAFE_0000 + iter; len];
            stream.memcpy_htod(&overwrite, &mut dst).unwrap();
            assert_eq!(stream.clone_dtoh(&dst).unwrap(), overwrite);

            graph.launch().unwrap();
            assert_eq!(stream.clone_dtoh(&dst).unwrap(), expected);
        }

        drop(graph);
        stream.synchronize().unwrap();
    }

    #[test]
    fn test_capture_key_distinguishes_contexts_for_special_streams() {
        let ctx_a = 0x1000 as sys::CUcontext;
        let ctx_b = 0x2000 as sys::CUcontext;
        let legacy_default = std::ptr::null_mut();
        let per_thread = 0x2 as sys::CUstream;

        assert_ne!(
            CaptureKey::new(ctx_a, legacy_default),
            CaptureKey::new(ctx_b, legacy_default)
        );
        assert_ne!(
            CaptureKey::new(ctx_a, per_thread),
            CaptureKey::new(ctx_b, per_thread)
        );

        let key_a = CaptureKey::new(ctx_a, legacy_default);
        let key_b = CaptureKey::new(ctx_b, legacy_default);
        {
            let mut map = captured_host_sources()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            map.insert(key_a, std::vec![OwnedHostBuffer::copy_from_slice(&[1u32])]);
            map.insert(key_b, std::vec![OwnedHostBuffer::copy_from_slice(&[2u32])]);
        }

        clear_captured_host_sources(ctx_a, legacy_default);
        {
            let map = captured_host_sources()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            assert!(!map.contains_key(&key_a));
            assert_eq!(map.get(&key_b).map(Vec::len), Some(1));
        }
        clear_captured_host_sources(ctx_b, legacy_default);
    }

    #[test]
    fn test_graph_capture_borrowed_wrapper_drop_preserves_owned_sources() {
        let ctx = CudaContext::new(0).unwrap();
        // All accesses use one stream; avoid waits on events recorded outside capture.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().unwrap();

        let expected: Vec<u32> = (0..64u32).map(|i| i ^ 0x1234_5678).collect();
        let mut dst = stream.alloc_zeros::<u32>(expected.len()).unwrap();
        stream.synchronize().unwrap();

        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .unwrap();
        {
            let transient = expected.clone();
            stream.memcpy_htod(&transient, &mut dst).unwrap();
        }
        // Dropping a borrowed wrapper for the same stream must not discard
        // capture tracking for the active capture.
        {
            let borrowed = unsafe { ctx.wrap_borrowed_stream(stream.cu_stream()) };
            drop(borrowed);
        }
        let graph = stream.end_capture(Flags(0)).unwrap().unwrap();
        assert_eq!(graph.owned_host_memcpy_count(), 1);

        graph.launch().unwrap();
        assert_eq!(stream.clone_dtoh(&dst).unwrap(), expected);

        drop(graph);
        stream.synchronize().unwrap();
    }
}
