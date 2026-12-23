// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A bounded queue between exactly two threads.
//! One thread only puts values in, and the other thread only takes values out.
//! Neither thread ever waits for the other thread.
//!
//! The audio callback talks to the rest of the program through this queue (see `crate::mixer`).
//! The audio callback has a few milliseconds to fill its buffer, and the system runs its thread before nearly every other thread.
//! If the audio callback shared a lock with an ordinary thread, the system could pause that ordinary thread while that thread holds the lock.
//! Then the audio callback would be late, and the listener hears this as a crackle.
//! Here the two ends share two counters and nothing else.
//! Putting a value in, or taking a value out, takes only a few instructions, whatever the other end is doing.
//! These two actions never call the system or the allocator, because every slot that the queue will ever use is allocated when the queue is made.
//!
//! The cost is a fixed size.
//! A full queue does not grow: it refuses the value and gives the value back.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

struct Shared<T> {
    /// The ring of slots.
    /// The number of slots is a power of two.
    /// Only one end touches a slot at a time, and the counters make sure of that.
    /// A slot is a `Mutex` only so that the compiler can check this.
    /// No thread ever waits on a slot (see `try_lock` below), so a slot costs one uncontended atomic exchange to open and one to close.
    slots: Box<[Mutex<Option<T>>]>,
    /// The number of values that were put in, and the number of values that were taken out, since the start.
    /// These counters wrap around.
    /// The slot of a value is its count modulo the size of the ring.
    put: AtomicUsize,
    taken: AtomicUsize,
}

impl<T> Shared<T> {
    fn slot(&self, count: usize) -> &Mutex<Option<T>> {
        &self.slots[count & (self.slots.len() - 1)]
    }
}

/// The end that puts values in.
pub struct Sender<T> {
    shared: Arc<Shared<T>>,
}

/// The end that takes values out.
pub struct Receiver<T> {
    shared: Arc<Shared<T>>,
}

/// A queue that holds up to `capacity` values, rounded up to a power of two.
pub fn channel<T>(capacity: usize) -> (Sender<T>, Receiver<T>) {
    let capacity = capacity.max(1).next_power_of_two();
    let shared = Arc::new(Shared {
        slots: (0..capacity).map(|_| Mutex::new(None)).collect(),
        put: AtomicUsize::new(0),
        taken: AtomicUsize::new(0),
    });
    (
        Sender {
            shared: shared.clone(),
        },
        Receiver { shared },
    )
}

impl<T> Sender<T> {
    /// The number of values that the queue still has room for.
    /// Only the receiver changes this number without this end knowing, and the receiver only makes the number larger.
    pub fn room(&self) -> usize {
        let put = self.shared.put.load(Ordering::Relaxed);
        let taken = self.shared.taken.load(Ordering::Acquire);
        self.shared.slots.len() - put.wrapping_sub(taken)
    }

    /// Puts `value` in the queue, or gives `value` back if the queue is full.
    pub fn push(&mut self, value: T) -> Result<(), T> {
        if self.room() == 0 {
            return Err(value);
        }
        let put = self.shared.put.load(Ordering::Relaxed);
        // The receiver has released this slot.
        // The receiver only opens the slots that are between the two counters.
        // The receiver closes a slot before it moves its own counter past that slot.
        let Ok(mut slot) = self.shared.slot(put).try_lock() else {
            return Err(value);
        };
        *slot = Some(value);
        drop(slot);
        // The receiver can see the value only from this point.
        self.shared
            .put
            .store(put.wrapping_add(1), Ordering::Release);
        Ok(())
    }
}

impl<T> Receiver<T> {
    /// The number of values that are waiting.
    #[cfg(test)]
    pub fn len(&self) -> usize {
        let taken = self.shared.taken.load(Ordering::Relaxed);
        self.shared.put.load(Ordering::Acquire).wrapping_sub(taken)
    }

    /// Takes the oldest value out, if there is one.
    pub fn pop(&mut self) -> Option<T> {
        self.pop_if(|_| true)
    }

    /// Takes the oldest value out, if there is one and if `wanted` accepts it.
    /// Otherwise the value stays where it is, and it is still the oldest value.
    pub fn pop_if(&mut self, wanted: impl FnOnce(&T) -> bool) -> Option<T> {
        let taken = self.shared.taken.load(Ordering::Relaxed);
        if taken == self.shared.put.load(Ordering::Acquire) {
            return None;
        }
        let mut slot = self.shared.slot(taken).try_lock().ok()?;
        if !slot.as_ref().is_some_and(wanted) {
            return None;
        }
        let value = slot.take();
        drop(slot);
        // The sender can use the slot again only from this point.
        self.shared
            .taken
            .store(taken.wrapping_add(1), Ordering::Release);
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn values_come_out_in_the_order_they_went_in() {
        let (mut sender, mut receiver) = channel(4);
        assert_eq!(receiver.pop(), None);
        for n in 0..3 {
            assert_eq!(sender.push(n), Ok(()));
        }
        assert_eq!(receiver.len(), 3);
        assert_eq!(receiver.pop(), Some(0));
        assert_eq!(receiver.pop(), Some(1));
        assert_eq!(receiver.pop(), Some(2));
        assert_eq!(receiver.pop(), None);
    }

    #[test]
    fn a_full_queue_hands_the_value_back() {
        let (mut sender, mut receiver) = channel(2);
        assert_eq!(sender.room(), 2);
        sender.push("a").unwrap();
        sender.push("b").unwrap();
        assert_eq!(sender.room(), 0);
        assert_eq!(sender.push("c"), Err("c"));

        // The queue has room again as soon as one value is taken out.
        assert_eq!(receiver.pop(), Some("a"));
        assert_eq!(sender.room(), 1);
        sender.push("c").unwrap();
        assert_eq!(receiver.pop(), Some("b"));
        assert_eq!(receiver.pop(), Some("c"));
    }

    #[test]
    fn the_capacity_is_rounded_up_to_a_power_of_two() {
        assert_eq!(channel::<u8>(0).0.room(), 1);
        assert_eq!(channel::<u8>(5).0.room(), 8);
        assert_eq!(channel::<u8>(8).0.room(), 8);
    }

    #[test]
    fn a_value_that_is_not_wanted_stays_the_oldest() {
        let (mut sender, mut receiver) = channel(4);
        sender.push(1).unwrap();
        sender.push(2).unwrap();
        assert_eq!(receiver.pop_if(|&n| n == 2), None);
        assert_eq!(receiver.len(), 2);
        assert_eq!(receiver.pop_if(|&n| n == 1), Some(1));
        assert_eq!(receiver.pop(), Some(2));
    }

    #[test]
    fn the_ring_goes_round_as_often_as_it_takes() {
        let (mut sender, mut receiver) = channel(4);
        for n in 0..1000 {
            sender.push(n).unwrap();
            sender.push(n + 1).unwrap();
            assert_eq!(receiver.pop(), Some(n));
            assert_eq!(receiver.pop(), Some(n + 1));
        }
    }

    #[test]
    fn values_left_in_the_queue_are_dropped_with_it() {
        let value = Arc::new(());
        let (mut sender, receiver) = channel(4);
        sender.push(value.clone()).unwrap();
        sender.push(value.clone()).unwrap();
        assert_eq!(Arc::strong_count(&value), 3);
        drop(sender);
        assert_eq!(
            Arc::strong_count(&value),
            3,
            "the receiver can still take them"
        );
        drop(receiver);
        assert_eq!(Arc::strong_count(&value), 1);
    }

    #[test]
    fn two_threads_lose_nothing_and_keep_the_order() {
        // The queue is much smaller than the number of values that go through it.
        // So each end is stopped by the other end again and again: the queue is full for one end, or empty for the other end, thousands of times.
        const COUNT: u32 = 200_000;
        let (mut sender, mut receiver) = channel(8);
        let producer = thread::spawn(move || {
            for n in 0..COUNT {
                let mut value = Box::new(n);
                while let Err(back) = sender.push(value) {
                    value = back;
                    thread::yield_now();
                }
            }
        });
        let mut expected = 0;
        while expected < COUNT {
            match receiver.pop() {
                Some(value) => {
                    assert_eq!(*value, expected);
                    expected += 1;
                }
                None => thread::yield_now(),
            }
        }
        producer.join().unwrap();
        assert_eq!(receiver.pop(), None);
    }
}
