// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Counts the calls that a thread makes to the allocator.
//! With this count, a test can check that the code that the audio thread runs makes no call to the allocator (see `crate::mixer`).
//! This module is compiled only into the test build.
//! In the test build, this module takes the place of the system allocator and passes every call on to the system allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    /// The number of calls that this thread has made until now.
    /// The count includes allocations, reallocations and frees.
    /// The counter is initialized without an allocation, and has nothing to run when the thread ends.
    static CALLS: Cell<u64> = const { Cell::new(0) };
}

struct Counting;

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn count() {
    // A call is not counted while the storage of the thread is being destroyed.
    let _ = CALLS.try_with(|calls| calls.set(calls.get() + 1));
}

// SAFETY: every method gives its arguments, unchanged, to the method of the system allocator that has the same name, and returns what that method returns.
// The obligations of the caller and the guarantees of the allocator are the same as those of the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count();
        unsafe { System.dealloc(ptr, layout) }
    }
}

/// The number of times that `run` called the allocator on this thread, to allocate, to grow or to free.
pub fn allocator_calls(run: impl FnOnce()) -> u64 {
    let before = CALLS.get();
    run();
    CALLS.get() - before
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocations_and_frees_are_both_counted() {
        assert_eq!(allocator_calls(|| {}), 0);
        let mut kept = None;
        assert_eq!(allocator_calls(|| kept = Some(Box::new(7u64))), 1);
        assert_eq!(allocator_calls(|| drop(kept)), 1);
        assert!(allocator_calls(|| drop((0..1000).collect::<Vec<u32>>())) >= 2);
    }
}
