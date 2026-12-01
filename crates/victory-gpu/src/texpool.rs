//! Memory for host textures only read by shaders: slots in shared heaps.
//! A texture of its own in a committed resource is a driver allocation of
//! 64 KiB at least, made and freed through the kernel; Grand Theft Auto VI
//! streams in tens of thousands, many of some bytes.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::*;

/// Textures larger than this have memory of their own.
const LARGEST: u64 = 8 << 20;

struct Slab {
    /// `None` once no slot was used.
    memory: Option<Memory>,
    free: Vec<u32>,
    slots: u32,
}

#[derive(Clone)]
enum Memory {
    Heap(ID3D12Heap),
    /// An upload buffer and where the CPU writes it.
    Upload(ID3D12Resource, usize),
}

// SAFETY: D3D12 heaps and resources are free-threaded; the CPU pointer is
// only metadata for the owning slab and is never dereferenced on drop.
unsafe impl Send for Memory {}

/// Index live slabs by free-slot count, then stable slab index. Full slabs
/// are absent; empty (retired) slabs have a separate index. Filling the
/// tightest live slab first reduces stranded space without moving resources.
/// Inspired by caiocpl/victory-low-end 738b5f9c (GPL-3.0); this branch uses
/// fixed-size slabs rather than variable-size holes.
#[derive(Default)]
struct SlotIndex {
    available: BTreeSet<(usize, usize)>,
    vacant: BTreeSet<usize>,
}

impl SlotIndex {
    fn select(&self) -> Option<usize> {
        self.available.first().map(|&(_, at)| at)
            .or_else(|| self.vacant.first().copied())
    }

    fn insert_live(&mut self, at: usize, free: usize) {
        self.vacant.remove(&at);
        if free != 0 {
            self.available.insert((free, at));
        }
    }

    fn remove_live(&mut self, at: usize, free: usize) {
        if free != 0 {
            self.available.remove(&(free, at));
        }
    }

    fn insert_vacant(&mut self, at: usize) {
        self.vacant.insert(at);
    }
}

#[derive(Default)]
struct SlabClass {
    slabs: Vec<Slab>,
    index: SlotIndex,
}

/// Slot size, and whether for staging, to slabs of such slots.
type Slabs = BTreeMap<(u64, bool), SlabClass>;
static SLABS: Mutex<Slabs> = Mutex::new(BTreeMap::new());

/// A texture's memory, free again when dropped.
pub(crate) struct Slot {
    size: (u64, bool),
    heap: usize,
    index: u32,
}

impl Drop for Slot {
    fn drop(&mut self) {
        let retired = {
            let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(of) = slabs.get_mut(&self.size)
                && let Some(s) = of.slabs.get_mut(self.heap)
            {
                of.index.remove_live(self.heap, s.free.len());
                s.free.push(self.index);
                if s.free.len() == s.slots as usize {
                    of.index.insert_vacant(self.heap);
                    s.memory.take()
                } else {
                    of.index.insert_live(self.heap, s.free.len());
                    None
                }
            } else {
                None
            }
        };
        if let Some(mem) = retired {
            crate::host::retire(mem);
        }
    }
}

/// The slot size for `bytes`: a multiple of 4 KiB, or of a quarter of its
/// power of two.
fn class(bytes: u64) -> u64 {
    if bytes <= 64 << 10 {
        return bytes.next_multiple_of(4 << 10);
    }
    let step = ((bytes.next_power_of_two() / 2) / 4).max(64 << 10);
    bytes.next_multiple_of(step)
}

/// A free slot and its slab's memory, which `make` makes more of.
fn slot(size: (u64, bool), make: impl FnOnce(u64) -> Option<Memory>) -> Option<(Slot, Memory)> {
    let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
    let of = slabs.entry(size).or_default();
    let bytes = (size.0 * 8).clamp(1 << 20, 16 << 20).next_multiple_of(64 << 10);
    let at = match of.index.select() {
        Some(at) => at,
        None => {
            let slots = (bytes / size.0) as u32;
            let at = of.slabs.len();
            of.slabs.push(Slab {
                memory: None,
                free: (0..slots).rev().collect(),
                slots,
            });
            of.index.insert_vacant(at);
            at
        }
    };
    let s = &mut of.slabs[at];
    // Failed allocation must leave the vacant slab discoverable for retry.
    if s.memory.is_none() {
        s.memory = Some(make(bytes)?);
    }
    of.index.remove_live(at, s.free.len());
    let index = s.free.pop().expect("indexed slab has a free slot");
    of.index.insert_live(at, s.free.len());
    debug_assert!(index < s.slots);
    Some((Slot { size, heap: at, index }, s.memory.clone()?))
}

/// Upload memory for `bytes`: a buffer, where the CPU writes it from its
/// start, the offset in it; `None` if it is to have a buffer of its own.
pub(crate) fn staging(
    host: &crate::host::Host,
    bytes: u64,
) -> Option<(ID3D12Resource, *mut u8, u64, Slot)> {
    if cfg!(test) || bytes > LARGEST {
        return None;
    }
    let size = class(bytes.max(1));
    let (slot, memory) = slot((size, true), |bytes| {
        let (buffer, data) = host.upload_buffer(bytes)?;
        Some(Memory::Upload(buffer, data as usize))
    })?;
    let Memory::Upload(buffer, data) = memory else {
        return None;
    };
    let offset = u64::from(slot.index) * size;
    Some((buffer, data as *mut u8, offset, slot))
}

/// A texture as `desc` says in `state`, in a slot; `None` if it is to have
/// memory of its own.
pub(crate) fn place(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<(ID3D12Resource, Slot)> {
    if cfg!(test) || desc.Flags.0 != 0 || desc.SampleDesc.Count > 1 {
        return None;
    }
    let mut desc = *desc;
    // Small textures may lie on multiples of 4 KiB.
    desc.Alignment = 4 << 10;
    // SAFETY: a whole description.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[desc]) };
    if info.Alignment != 4 << 10 || info.SizeInBytes == u64::MAX {
        desc.Alignment = 0;
        // SAFETY: as above.
        info = unsafe { device.GetResourceAllocationInfo(0, &[desc]) };
    }
    if info.SizeInBytes == 0 || info.SizeInBytes > LARGEST || info.Alignment > 64 << 10 {
        return None;
    }
    let size = class(info.SizeInBytes);
    let (slot, memory) = slot((size, false), |bytes| {
        let heap = D3D12_HEAP_DESC {
            SizeInBytes: bytes,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: 64 << 10,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
        };
        let mut made: Option<ID3D12Heap> = None;
        // SAFETY: a whole description.
        unsafe { device.CreateHeap(&heap, &mut made) }.ok()?;
        let heap = made?;
        crate::memstat::track(&heap, 4, bytes);
        Some(Memory::Heap(heap))
    })?;
    let Memory::Heap(heap) = memory else {
        return None;
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the slot is inside the heap and no other texture's.
    unsafe {
        device.CreatePlacedResource(
            &heap,
            u64::from(slot.index) * size,
            &desc,
            state,
            None,
            &mut texture,
        )
    }
    .ok()?;
    Some((texture?, slot))
}

/// Diagnostics: for textures and for staging, the bytes of the slabs that
/// have memory, the bytes of their slots in use, how many slabs, and the
/// size class that wastes most with its slab and used bytes.
#[cfg(feature = "diagnostics")]
pub(crate) type SlabCensus = (u64, u64, u64, (u64, u64, u64));

#[cfg(feature = "diagnostics")]
pub(crate) fn census() -> [SlabCensus; 2] {
    let slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = [(0, 0, 0, (0, 0, 0)); 2];
    for (&(size, staging), of) in slabs.iter() {
        let (mut held, mut used, mut count) = (0u64, 0u64, 0u64);
        for s in of.slabs.iter().filter(|s| s.memory.is_some()) {
            held += u64::from(s.slots) * size;
            used += (u64::from(s.slots) - s.free.len() as u64) * size;
            count += 1;
        }
        let o = &mut out[usize::from(staging)];
        (o.0, o.1, o.2) = (o.0 + held, o.1 + used, o.2 + count);
        if held - used > o.3.1 - o.3.2 {
            o.3 = (size, held, used);
        }
    }
    out
}


#[cfg(test)]
mod tests {
    use super::SlotIndex;

    #[test]
    fn slot_index_prefers_tightest_live_slab_then_vacant() {
        let mut index = SlotIndex::default();
        index.insert_vacant(0);
        index.insert_live(1, 5);
        index.insert_live(2, 2);
        index.insert_live(3, 2);
        assert_eq!(index.select(), Some(2));
        index.remove_live(2, 2);
        index.insert_live(2, 1);
        assert_eq!(index.select(), Some(2));
        index.remove_live(2, 1);
        index.insert_live(2, 0);
        assert_eq!(index.select(), Some(3));
        index.remove_live(3, 2);
        index.insert_vacant(3);
        index.remove_live(1, 5);
        index.insert_vacant(1);
        assert_eq!(index.select(), Some(0));
        // Selecting a vacant slab is non-destructive on failed allocation.
        assert_eq!(index.select(), Some(0));
        index.insert_live(0, 0);
        assert_eq!(index.select(), Some(1));
    }

    #[test]
    fn slot_index_matches_reference_scan_during_repeated_churn() {
        const SLOTS: usize = 8;
        let mut idx = SlotIndex::default();
        let mut slabs: Vec<Option<usize>> = Vec::new();
        let mut seed = 0xabcdef01u32;
        for _ in 0..20000 {
            let expected = slabs.iter().enumerate()
                .filter_map(|(at, free)| free.filter(|&n| n > 0).map(|n| (n, at)))
                .min().map(|(_, at)| at)
                .or_else(|| slabs.iter().position(Option::is_none));
            assert_eq!(idx.select(), expected);
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if seed & 3 == 0 || slabs.is_empty() {
                let at = idx.select().unwrap_or_else(|| {
                    let at = slabs.len();
                    slabs.push(None);
                    idx.insert_vacant(at);
                    at
                });
                let free = slabs[at].unwrap_or(SLOTS);
                idx.remove_live(at, free);
                slabs[at] = Some(free - 1);
                idx.insert_live(at, free - 1);
            } else {
                let at = (seed >> 8) as usize % slabs.len();
                if let Some(free) = slabs[at] {
                    idx.remove_live(at, free);
                    if free + 1 == SLOTS {
                        slabs[at] = None;
                        idx.insert_vacant(at);
                    } else {
                        slabs[at] = Some(free + 1);
                        idx.insert_live(at, free + 1);
                    }
                }
            }
        }
    }
}
