// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Memory that the audio thread works in.
//!
//! When a program asks for zeroed memory, the memory is not really there yet.
//! The system gives an address, and there is nothing behind the address.
//! The system finds each page of the memory, and clears the page, only the first time that something is written in the page.
//! This is a "page fault": a call into the kernel of the system.
//! A page fault takes a microsecond in a good case, and it can take any amount of time on a machine that is short of memory.
//! Two seconds of delay line are two hundred page faults.
//!
//! The audio thread must never be the thread that pays for the page faults (see `crate::mixer`).
//! So the thread that allocates the memory writes to the memory here, before the memory is sent to the audio thread.

/// `len` samples of silence, in memory that is really there.
pub(crate) fn silence(len: usize) -> Box<[f32]> {
    // The memory is written two times: first with a value that is not zero, which takes real memory, and then with the zeros that are wanted.
    // Writing only zeros is not enough.
    // When a compiler sees memory that is allocated and then zeroed, the compiler asks for zeroed memory instead, and nothing is written at all.
    // A compiler that saw the ones overwritten before anything read them could also leave the ones out.
    // This is the reason for the `black_box` between the two writes.
    // The compiler cannot know what `black_box` does with the ones, so the ones stay.
    let mut samples = vec![1.0f32; len].into_boxed_slice();
    std::hint::black_box(&mut samples[..]).fill(0.0);
    samples
}

/// A list with room for `capacity` items, in memory that is really there.
/// The list can be filled, up to `capacity` items, without asking the system for anything.
pub(crate) fn list<T>(capacity: usize) -> Vec<T> {
    let mut list = Vec::with_capacity(capacity);
    // The same as above, with the bytes of items that are not there yet.
    // Any bytes are good, and zeros are the bytes that can be written without knowing what a `T` is.
    for slot in std::hint::black_box(list.spare_capacity_mut()) {
        *slot = std::mem::MaybeUninit::zeroed();
    }
    list
}

/// The number of page faults that this thread has had until now, on systems that give this number (Linux does).
#[cfg(test)]
pub(crate) fn page_faults() -> Option<u64> {
    let stat = std::fs::read_to_string("/proc/thread-self/stat").ok()?;
    // The fields come after the name of the thread, which is in brackets and can contain anything.
    // The fields are: the state of the thread, six numbers, and then the count of the faults that needed nothing read from a disk.
    let after_name = &stat[stat.rfind(')')? + 1..];
    after_name.split_whitespace().nth(7)?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_is_silent_and_a_list_is_empty() {
        assert_eq!(silence(1000)[..], [0.0; 1000]);
        assert!(silence(0).is_empty());
        let list: Vec<String> = list(40);
        assert!(list.is_empty());
        assert!(list.capacity() >= 40);
    }

    #[test]
    fn using_the_memory_for_the_first_time_is_no_business_of_the_systems() {
        let Some(_) = page_faults() else {
            // This system has no place to read the count from.
            return;
        };
        // Each allocation is forty megabytes, which is ten thousand pages.
        // This is more than any allocator keeps ready to give out again.
        // Memory that was used before is really there for anyone who asks for it, and such memory would prove nothing.
        // The test reads the count one time before, so that the reading itself has already touched the memory that the reading needs.
        let mut samples = silence(10_000_000);
        let mut items: Vec<[u64; 16]> = list(320_000);
        page_faults();
        let before = page_faults().unwrap();
        for sample in samples.iter_mut() {
            *sample += 1.0;
        }
        for n in 0..320_000 {
            items.push([n; 16]);
        }
        let after = page_faults().unwrap();
        assert!(after - before <= 8, "{} page faults", after - before);
        assert_eq!(items.len(), 320_000);
    }
}
