//! Bounded indirect reads on the original actor and stream.
use super::*;
use crate::prepared_native::failure;

impl HipServer {
    /// Actor-local indirect reads; no external pointer or new allocation
    /// authority. The normal write scope owns the table initialization.
    pub(crate) fn bind_read_addresses(
        &mut self,
        key: u64,
        stream: StreamId,
        pages: Vec<Handle>,
        page_bytes: usize,
        table: Handle,
    ) -> Result<Vec<cubecl_server::memory_management::PageGuard>, ServerError> {
        self.require_native(key)?;
        self.ctx.native.require_stream(stream)?;
        self.require_known_storage_retirement()?;
        let table_bytes = pages.len() * 8;
        let exact = |h: &Handle, bytes: usize, alignment: u64| {
            h.service == self.utilities.service
                && h.size()
                    .checked_sub(h.offset_start.unwrap_or(0))
                    .and_then(|n| n.checked_sub(h.offset_end.unwrap_or(0)))
                    == Some(bytes as u64)
                && h.offset_start.unwrap_or(0).is_multiple_of(alignment)
        };
        // 32768 tokens, at least 16 per page, two planes. The caller
        // separately prices the actual table/host binding extent.
        if pages.is_empty()
            || pages.len() > 4096
            || page_bytes == 0
            || !page_bytes.is_multiple_of(16)
            || !exact(&table, table_bytes, 8)
            || pages.iter().any(|h| !exact(h, page_bytes, 16))
        {
            return Err(failure("HIP indirect read binding extent/service"));
        }
        let pages: Vec<_> = pages.into_iter().map(Handle::binding).collect();
        let table = table.binding();
        self.streams.ensure_written(pages.iter())?;
        let mut written = self.write_set();
        written.push(table.clone());
        ExecuteScope::over(self, stream, written)
            .execute(move |server| {
                let mut command = server.command(stream, pages.iter().chain([&table]))?;
                if command.stream().capturing.is_recording() {
                    return Err(failure("HIP indirect read table during capture"));
                }
                let target = command.resource(table.clone())?;
                if target.size != table_bytes as u64 || !(target.ptr as usize).is_multiple_of(8) {
                    return Err(failure("HIP indirect read table physical extent"));
                }
                let mut data = command.reserve_cpu(table_bytes, None);
                let mut ranges = Vec::with_capacity(pages.len());
                let range = |start: usize, bytes: usize| {
                    start
                        .checked_add(bytes)
                        .filter(|_| start != 0)
                        .map(|end| (start, end))
                        .ok_or_else(|| failure("HIP indirect read physical range"))
                };
                let table_range = range(target.ptr as usize, table_bytes)?;
                // Resolve and guard on the same actor, before producing the
                // pointer. Keep the resolved bindings until all guards exist.
                let mut resources = Vec::with_capacity(pages.len());
                for (i, binding) in pages.iter().enumerate() {
                    let actual = command.resource(binding.clone())?;
                    let start = actual.ptr as usize;
                    if actual.size != page_bytes as u64 || !start.is_multiple_of(16) {
                        return Err(failure("HIP indirect read page physical extent"));
                    }
                    let page_range = range(start, page_bytes)?;
                    if table_range.0 < page_range.1 && page_range.0 < table_range.1 {
                        return Err(failure("HIP indirect read table aliases page"));
                    }
                    ranges.push((page_range, i));
                    data[i * 8..(i + 1) * 8].copy_from_slice(&(start as u64).to_ne_bytes());
                    resources.push(actual);
                }
                // Shared immutable prefix pages may occur in several logical
                // table slots. Allow only the same exact managed read binding;
                // distinct overlapping views and table writes remain forbidden.
                ranges.sort_unstable_by_key(|(range, _)| *range);
                if ranges.windows(2).any(|pair| {
                    let (left, i) = pair[0];
                    let (right, j) = pair[1];
                    left.1 > right.0
                        && (left != right
                            || pages[i].stream != pages[j].stream
                            || pages[i].claim_key() != pages[j].claim_key())
                }) {
                    return Err(failure("HIP indirect read bindings overlap"));
                }
                let touched: Vec<_> = pages
                    .iter()
                    .map(|b| cubecl_server::stream::TouchedPage {
                        stream: b.stream,
                        location: b.memory.descriptor().location(),
                    })
                    .collect();
                let guards = command.guard_pages(&touched);
                if guards.len() != pages.len() {
                    return Err(failure("HIP indirect read missing backing page"));
                }
                command.write_to_gpu(
                    CopyDescriptor::new(table, [table_bytes].into(), [1].into(), 1),
                    data,
                )?;
                Ok(guards)
            })
            .into_result()
    }
}
