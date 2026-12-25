// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Plays a sound that is produced while it plays, instead of a sound from a [`crate::Clip`] that is held whole in memory.
//! A long piece of music needs this, because five minutes of stereo is 100 MB as PCM.
//!
//! There are three parts:
//! - A [`FrameSource`] produces the audio, one run of frames at a time.
//!   A [`crate::vorbis::Decoder`] is one example.
//! - A *feeder* thread ([`spawn_feeder`]) pulls audio from the source.
//!   If the source has another sample rate than the output device, the feeder thread converts the audio to the sample rate of the output device.
//!   The feeder thread keeps about [`BUFFERED_SECONDS`] of audio ahead in a shared ring of samples.
//! - A [`StreamReader`], owned by the voice of the mixer, reads frames out of that ring from the audio callback.
//!
//! So the decoding and the rate conversion do not happen on the audio thread.
//! The audio thread must give its buffer back within milliseconds, whatever the cost to decode a packet.
//! The audio thread also never waits for the feeder, and never allocates.
//! The ring is allocated whole when the stream is made.
//! The two ends share the ring through atomic counters only, with no lock between them.
//! The reasons are the same as for `crate::spsc`, which does the same for the commands of the mixer.
//! If the feeder falls behind, the voice plays silence, and then continues from the place where it stopped.
//! Nothing is skipped.

use std::cell::Cell;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use crate::cue::{LoopRegion, frame_at};
use crate::downmix::{Gains, fold, stereo_gains};
use crate::error::AudioError;
use crate::resample::StreamResampler;

/// The amount of audio that the feeder keeps decoded ahead of the playhead.
/// This amount is small enough to cost nothing (half a megabyte for 44.1 kHz stereo).
/// This amount is large enough that the listener never hears a feeder thread that is held up for hundreds of milliseconds.
const BUFFERED_SECONDS: f64 = 1.0;

/// The smallest number of frames that a stream buffers, whatever its rate.
/// This is what the resampling kernel of the mixer reaches on each side of the playhead, with some extra room.
/// So a stream at a few hertz can still be read.
const MIN_BUFFERED_FRAMES: usize = 64;

/// The largest number of samples that a stream buffers, whatever its source declares.
/// The ring is allocated in advance, and a source that claims thousands of channels must not cost gigabytes for the ring.
const MAX_BUFFERED_SAMPLES: usize = 1 << 24;

/// The time that a feeder sleeps before it looks again, when its ring is full.
/// Nothing wakes the feeder, because waking a thread is a call into the system, and the audio thread does not make such a call.
/// This time is short compared with [`BUFFERED_SECONDS`], so the feeder fills the ring again long before the ring could become empty.
const FEEDER_POLL: Duration = Duration::from_millis(10);

/// Something that produces audio a part at a time.
pub trait FrameSource: Send + 'static {
    fn sample_rate(&self) -> u32;
    fn channels(&self) -> u16;
    /// The next run of interleaved frames (`channels` samples in each frame), or `None` at the end.
    /// A run can have any length, but a run must not be empty.
    fn next_frames(&mut self) -> Result<Option<Vec<f32>>, AudioError>;
    /// Goes back to the start, so that the next [`FrameSource::next_frames`] returns the first run again.
    /// A looping stream repeats in this way.
    fn rewind(&mut self);
    /// Goes to `frame`, counted from the start of the source, or to a place before it.
    /// Returns the number of the frame that the next [`FrameSource::next_frames`] starts with.
    /// The engine decodes the frames between the two and throws them away.
    /// If `frame` is past the end of the source, the source goes to its end and returns its length.
    ///
    /// A source that does not have this function goes back to its start each time, which is slow for a place that is far into a long sound.
    fn seek(&mut self, frame: u64) -> u64 {
        let _ = frame;
        self.rewind();
        0
    }
    /// The length of the whole source in frames, if the source knows it before it is decoded.
    /// The engine only uses it to say how long the sound is (see [`VoiceProgress`](crate::VoiceProgress)).
    /// If the source does not know it, the engine learns the length when it has decoded the source to its end.
    fn frame_count(&self) -> Option<u64> {
        None
    }
}

impl FrameSource for Box<dyn FrameSource> {
    fn sample_rate(&self) -> u32 {
        (**self).sample_rate()
    }

    fn channels(&self) -> u16 {
        (**self).channels()
    }

    fn next_frames(&mut self) -> Result<Option<Vec<f32>>, AudioError> {
        (**self).next_frames()
    }

    fn rewind(&mut self) {
        (**self).rewind()
    }

    fn seek(&mut self, frame: u64) -> u64 {
        (**self).seek(frame)
    }

    fn frame_count(&self) -> Option<u64> {
        (**self).frame_count()
    }
}

impl FrameSource for crate::vorbis::Decoder {
    fn sample_rate(&self) -> u32 {
        crate::vorbis::Decoder::sample_rate(self)
    }

    fn channels(&self) -> u16 {
        crate::vorbis::Decoder::channels(self)
    }

    fn next_frames(&mut self) -> Result<Option<Vec<f32>>, AudioError> {
        crate::vorbis::Decoder::next_frames(self)
    }

    fn rewind(&mut self) {
        crate::vorbis::Decoder::rewind(self)
    }

    fn seek(&mut self, frame: u64) -> u64 {
        crate::vorbis::Decoder::seek(self, frame)
    }

    fn frame_count(&self) -> Option<u64> {
        crate::vorbis::Decoder::frame_count(self)
    }
}

/// The data that the two ends of a stream share.
struct Shared {
    /// The samples, stored as the bits of `f32`s, in a ring whose length is a power of two.
    /// Sample number `n` of the stream is at the place `n` modulo that length, until the writer goes around the ring and uses the place again.
    samples: Box<[AtomicU32]>,
    /// The number of samples that the writer has written since the start.
    /// The samples before this count are ready to be read.
    written: AtomicU64,
    /// The number of samples that the reader has released.
    /// The writer can use again the places of the samples before this count.
    released: AtomicU64,
    /// The writer will add nothing more.
    ended: AtomicBool,
    /// The reader is done, and nothing will ever be read again.
    closed: AtomicBool,
    /// The length of the source in seconds, as the bits of an `f64`: what the source says of itself, and then what the feeder counted.
    /// 0 means that the length is not known.
    length: AtomicU64,
    /// The start and the end of the part that repeats, in the same form, for a stream that loops.
    /// The end is 0 until the feeder has come to it one time.
    lap_start: AtomicU64,
    lap_end: AtomicU64,
    /// The place in the source that the reader last asked for, in seconds, as the bits of an `f64`.
    asked_place: AtomicU64,
    /// The number of times that the reader asked for a place.
    asked: AtomicU64,
    /// The number of the last request that the writer has answered.
    answered: AtomicU64,
    /// The number of the first sample of that answer.
    /// The samples before it belong to the place that the reader has left.
    answer_starts: AtomicU64,
}

impl Shared {
    fn sample(&self, number: u64) -> &AtomicU32 {
        &self.samples[(number & (self.samples.len() as u64 - 1)) as usize]
    }
}

/// The producing end of a stream.
/// This is the handle of the feeder thread on the shared ring.
pub struct StreamWriter {
    shared: Arc<Shared>,
    /// The number of samples that can wait to be read at the same time.
    /// Beyond that number, the writer waits for the reader.
    capacity: usize,
    channels: u64,
    /// The number of the last request of the reader that the feeder has seen.
    seen: Cell<u64>,
}

/// What became of a run of frames that was given to [`StreamWriter::write_run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wrote {
    All,
    /// The reader asked for another place, so the rest of the run is not needed.
    AskedElsewhere,
    /// The reader is done with the stream.
    Closed,
}

/// The consuming end of a stream, owned by a voice of the mixer.
/// The reader reads the range of frames around the playhead directly from the ring.
pub struct StreamReader {
    shared: Arc<Shared>,
    sample_rate: u32,
    channels: usize,
    /// How a frame of `channels` samples is folded down to stereo.
    gains: &'static [Gains],
    /// The window.
    /// These are two stream positions, in frames from the start of the stream: the position of the first frame that is still held, and the position just after the last frame that can be read.
    window_start: u64,
    window_end: u64,
    /// The writer has finished, and everything that the writer wrote is in the window.
    /// So the frame after the last frame of the window is the end of the stream.
    complete: bool,
    /// The number of the request that the reader waits for, if it has asked for another place and the writer has not answered yet.
    waiting: Option<u64>,
}

/// A connected pair of a writer and a reader, for a stream of the given format.
pub fn channel(sample_rate: u32, channels: u16) -> (StreamWriter, StreamReader) {
    let frames = ((sample_rate as f64 * BUFFERED_SECONDS) as usize).max(MIN_BUFFERED_FRAMES);
    let capacity = frames
        .saturating_mul((channels as usize).max(1))
        .min(MAX_BUFFERED_SAMPLES);
    let shared = Arc::new(Shared {
        samples: (0..capacity.next_power_of_two())
            .map(|_| AtomicU32::new(0))
            .collect(),
        written: AtomicU64::new(0),
        released: AtomicU64::new(0),
        ended: AtomicBool::new(false),
        closed: AtomicBool::new(false),
        length: AtomicU64::new(0),
        lap_start: AtomicU64::new(0),
        lap_end: AtomicU64::new(0),
        asked_place: AtomicU64::new(0),
        asked: AtomicU64::new(0),
        answered: AtomicU64::new(0),
        answer_starts: AtomicU64::new(0),
    });
    let writer = StreamWriter {
        shared: shared.clone(),
        capacity,
        channels: u64::from(channels),
        seen: Cell::new(0),
    };
    let reader = StreamReader {
        shared,
        sample_rate,
        channels: channels as usize,
        gains: stereo_gains(channels as usize),
        window_start: 0,
        window_end: 0,
        complete: false,
        waiting: None,
    };
    (writer, reader)
}

impl StreamWriter {
    /// Appends a run of interleaved frames, one piece at a time, as the reader makes room for it.
    /// Returns `false` if the reader is done with the stream.
    /// In that case there is no reason to produce more.
    #[cfg(test)]
    pub fn write(&self, frames: &[f32]) -> bool {
        self.write_run(frames) == Wrote::All
    }

    /// Appends a run of interleaved frames, one piece at a time, as the reader makes room for it.
    /// Stops before the end of the run if the reader needs no more of it.
    fn write_run(&self, frames: &[f32]) -> Wrote {
        let shared = &*self.shared;
        let mut rest = frames;
        while !rest.is_empty() {
            if shared.closed.load(Ordering::Acquire) {
                return Wrote::Closed;
            }
            if self.is_asked_elsewhere() {
                return Wrote::AskedElsewhere;
            }
            let written = shared.written.load(Ordering::Relaxed);
            let waiting = (written - shared.released.load(Ordering::Acquire)) as usize;
            let room = self.capacity.saturating_sub(waiting);
            if room == 0 {
                thread::sleep(FEEDER_POLL);
                continue;
            }
            let (piece, later) = rest.split_at(room.min(rest.len()));
            for (number, sample) in (written..).zip(piece) {
                shared
                    .sample(number)
                    .store(sample.to_bits(), Ordering::Relaxed);
            }
            // The reader can see the samples only from this point.
            shared
                .written
                .store(written + piece.len() as u64, Ordering::Release);
            rest = later;
        }
        if shared.closed.load(Ordering::Acquire) {
            Wrote::Closed
        } else {
            Wrote::All
        }
    }

    /// Whether the reader is done with the stream.
    fn is_closed(&self) -> bool {
        self.shared.closed.load(Ordering::Acquire)
    }

    /// Whether the reader has asked for a place since the last [`StreamWriter::take_request`].
    fn is_asked_elsewhere(&self) -> bool {
        self.shared.asked.load(Ordering::Acquire) != self.seen.get()
    }

    /// Returns the place that the reader asks for, in seconds, if it has asked since the last call.
    fn take_request(&self) -> Option<f64> {
        let asked = self.shared.asked.load(Ordering::Acquire);
        if asked == self.seen.replace(asked) {
            return None;
        }
        // If the reader asks again at this moment, this can be the place of the later request.
        // The feeder then goes there two times, and the reader only waits for the second time.
        Some(f64::from_bits(
            self.shared.asked_place.load(Ordering::Relaxed),
        ))
    }

    /// Tells the reader that what is written from now on starts at the place of the last request.
    fn answer(&self) {
        let shared = &*self.shared;
        // A stream that had come to its end goes on.
        shared.ended.store(false, Ordering::Relaxed);
        // The last run may have been cut in the middle of a frame.
        // The rest of this frame is never read, so whatever is there can stay.
        let written = shared
            .written
            .load(Ordering::Relaxed)
            .next_multiple_of(self.channels.max(1));
        shared.written.store(written, Ordering::Release);
        shared.answer_starts.store(written, Ordering::Relaxed);
        shared.answered.store(self.seen.get(), Ordering::Release);
    }

    /// Says how long the source is, in seconds.
    fn set_length(&self, seconds: f64) {
        store_seconds(&self.shared.length, seconds);
    }

    /// Says where the part that repeats starts and ends, in seconds.
    /// The feeder says this before it writes the first frame of the second lap, so the reader is still in the first lap.
    fn set_lap(&self, start: f64, end: f64) {
        store_seconds(&self.shared.lap_start, start);
        store_seconds(&self.shared.lap_end, end);
    }

    /// Marks the stream as finished.
    /// When the reader has taken everything that was written, the voice of the reader ends.
    pub fn end(&self) {
        self.shared.ended.store(true, Ordering::Release);
    }
}

/// Writes a time that [`StreamTiming`] reads.
fn store_seconds(to: &AtomicU64, seconds: f64) {
    if seconds.is_finite() {
        to.store(seconds.to_bits(), Ordering::Relaxed);
    }
}

/// What is known about the length of a stream, for a thread that does not hold the reader.
pub struct StreamTiming {
    shared: Arc<Shared>,
}

impl StreamTiming {
    fn seconds(from: &AtomicU64) -> Option<f64> {
        Some(f64::from_bits(from.load(Ordering::Relaxed))).filter(|&seconds| seconds > 0.0)
    }

    /// The length of the source in seconds, if it is known.
    pub fn length(&self) -> Option<f64> {
        Self::seconds(&self.shared.length)
    }

    /// Where the part that repeats starts and ends, in seconds, if the stream loops and the feeder has come to the end of a lap.
    pub fn lap(&self) -> Option<(f64, f64)> {
        let end = Self::seconds(&self.shared.lap_end)?;
        let start = f64::from_bits(self.shared.lap_start.load(Ordering::Relaxed));
        (start < end).then_some((start, end))
    }
}

impl StreamReader {
    pub fn timing(&self) -> StreamTiming {
        StreamTiming {
            shared: self.shared.clone(),
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Extends the window up to the stream position `until` (exclusive), or up to the point that the writer has reached.
    /// This function is called once for each output buffer.
    /// The frames that are read after the call are the frames that were there at the time of the call.
    pub fn fetch(&mut self, until: u64) {
        if self.complete || self.channels == 0 || self.waiting.is_some() {
            return;
        }
        // The two values are read in this order for a reason.
        // If the writer had ended, then what the writer has written is all that there will ever be.
        let ended = self.shared.ended.load(Ordering::Acquire);
        let written = self.shared.written.load(Ordering::Acquire) / self.channels as u64;
        self.window_end = self.window_end.max(written.min(until));
        if ended && self.window_end == written {
            self.complete = true;
        }
    }

    /// Asks the writer to go on from the place `seconds` in the source.
    /// Everything that was written before is dropped, and there is nothing to read until the writer answers (see [`StreamReader::arrived`]).
    pub fn seek(&mut self, seconds: f64) {
        let shared = &*self.shared;
        shared
            .asked_place
            .store(seconds.to_bits(), Ordering::Relaxed);
        self.waiting = Some(shared.asked.fetch_add(1, Ordering::Release) + 1);
        self.complete = false;
        self.drop_all_before(shared.written.load(Ordering::Acquire));
    }

    /// Returns the stream position of the first frame of the place that was asked for, one time, when the writer has answered.
    pub fn arrived(&mut self) -> Option<u64> {
        // Only this reader asks, so a later answer cannot replace the answer that it waits for.
        let answered = self.shared.answered.load(Ordering::Acquire);
        if self.waiting != Some(answered) {
            return None;
        }
        self.waiting = None;
        let first = self.shared.answer_starts.load(Ordering::Relaxed);
        self.drop_all_before(first);
        Some(self.window_start)
    }

    /// Whether the reader can start to read: the first frames are there, or the stream has ended.
    /// These frames are longer than the time in which a voice comes up from silence, even when the voice plays four times faster.
    /// If a voice came up from silence before it had these frames, it would already be at its full gain when they come, and the listener would hear a click.
    pub fn is_ready(&self) -> bool {
        if self.waiting.is_some() {
            return false;
        }
        let shared = &*self.shared;
        let channels = self.channels.max(1);
        // The ring may be smaller than this time, and then a part of the ring is enough.
        let enough = (self.sample_rate as usize / 50).min(shared.samples.len() / channels / 4);
        let start = self.window_start * channels as u64;
        let there = shared.written.load(Ordering::Acquire).saturating_sub(start);
        there >= (enough.max(1) * channels) as u64 || shared.ended.load(Ordering::Acquire)
    }

    /// Releases every sample before `sample`, and continues the window from there.
    fn drop_all_before(&mut self, sample: u64) {
        self.window_start = sample.div_ceil(self.channels.max(1) as u64);
        self.window_end = self.window_start;
        self.shared.released.store(sample, Ordering::Release);
    }

    /// The stream position just after the last frame in the window.
    /// This is how far the stream can be read for now.
    pub fn window_end(&self) -> u64 {
        self.window_end
    }

    /// The total length of the stream in frames, when it is known.
    /// The length is known when the writer has ended and everything that the writer wrote was fetched.
    pub fn end(&self) -> Option<u64> {
        self.complete.then_some(self.window_end)
    }

    /// The stereo frame at the stream position `index`.
    /// A mono stream goes on both sides, and a wider stream is folded down (see `crate::downmix`).
    /// The result is silence outside the window: before the start of the stream, after the end of the stream, or before the point that [`StreamReader::discard_before`] released.
    pub fn frame(&self, index: i64) -> (f32, f32) {
        let Ok(index) = u64::try_from(index) else {
            return (0.0, 0.0);
        };
        if index < self.window_start || index >= self.window_end {
            return (0.0, 0.0);
        }
        let first = index * self.channels as u64;
        fold(
            self.gains,
            (first..first + self.channels as u64)
                .map(|number| f32::from_bits(self.shared.sample(number).load(Ordering::Relaxed))),
        )
    }

    /// Releases every frame before the stream position `index`.
    /// The playhead has moved on and does not need these frames any more, so the writer can use their room.
    pub fn discard_before(&mut self, index: u64) {
        let index = index.min(self.window_end);
        if index > self.window_start {
            self.window_start = index;
            self.shared
                .released
                .store(index * self.channels as u64, Ordering::Release);
        }
    }

    /// Tells the writer that nothing more will be read, so that the thread of the writer can stop.
    /// Dropping the reader tells the writer the same thing, but the audio thread does not drop a reader (see `crate::mixer`).
    /// The audio thread tells the writer here, at the moment when the voice is over.
    pub fn close(&self) {
        self.shared.closed.store(true, Ordering::Release);
    }
}

impl Drop for StreamReader {
    fn drop(&mut self) {
        self.close();
    }
}

/// What a stream plays of its source.
#[derive(Debug, Clone, Copy, Default)]
pub struct Route {
    /// The place that the stream starts from, in seconds.
    pub start: f64,
    /// Whether the stream loops, and then which part of the source repeats.
    /// `Some(None)` is a loop of the whole source.
    pub looping: Option<Option<LoopRegion>>,
}

/// Sends a source into the writer of a stream.
struct Feeder<S> {
    source: S,
    writer: StreamWriter,
    /// The part that repeats, in frames of the source, if the stream loops.
    /// The end is `None` for the end of the source.
    region: Option<(u64, Option<u64>)>,
    /// Converts the audio on the way, if the source is not at the rate that the stream was declared at.
    ///
    /// The resampler is placed after the looping, not before the looping.
    /// So the resampler sees one lap follow the other lap as one single signal, which is how the laps are played.
    /// The resampler interpolates the seam of a loop like any other point.
    /// Otherwise the seam would be two ends that each fade into silence.
    resampler: Option<StreamResampler>,
    /// The rate that the resampler converts to.
    output_rate: u32,
    /// The number of the frame that comes next out of the source.
    at: u64,
    /// The place that the feeder goes to: the frames before it are thrown away.
    from: u64,
    /// The feeder has just started a new lap, and the source gave no frame since then.
    /// This protects against a loop that never ends, on a source that gives nothing any more.
    empty_lap: bool,
}

/// What the feeder does next.
enum Next {
    Continue,
    /// The source has nothing more to give, and the stream does not loop.
    End,
    /// The reader is done with the stream.
    Stop,
}

impl<S: FrameSource> Feeder<S> {
    fn seconds(&self, frame: u64) -> f64 {
        frame as f64 / f64::from(self.source.sample_rate())
    }

    fn go_to(&mut self, frame: u64) {
        self.at = self.source.seek(frame).min(frame);
        self.from = frame;
        self.empty_lap = false;
    }

    /// Runs until the reader is done with the stream.
    fn run(&mut self) {
        if self.from > 0 {
            self.go_to(self.from);
        }
        // The feeder can go through the source for a long time without writing anything, on its way to a place.
        // So it looks here whether the reader is still there, and not only when it writes.
        while !self.writer.is_closed() {
            if let Some(seconds) = self.writer.take_request() {
                self.go_to(frame_at(seconds, self.source.sample_rate()));
                // The two places have nothing to do with each other, so nothing is interpolated between them.
                self.resampler = self.new_resampler();
                self.writer.answer();
            }
            let next = match self.source.next_frames() {
                Ok(Some(frames)) => self.take(&frames),
                Ok(None) => {
                    let length = self.seconds(self.at);
                    if self.region.is_none() {
                        self.writer.set_length(length);
                    }
                    self.end_of_lap(self.at)
                }
                Err(err) => {
                    crate::warning::warn(format_args!("audio stream stopped: {err}"));
                    Next::End
                }
            };
            match next {
                Next::Continue => {}
                Next::Stop => return,
                Next::End => {
                    if !self.wait_at_the_end() {
                        return;
                    }
                }
            }
        }
    }

    fn new_resampler(&self) -> Option<StreamResampler> {
        StreamResampler::between(
            self.source.sample_rate(),
            self.output_rate,
            self.source.channels() as usize,
        )
    }

    /// Sends a run of frames of the source, without what is before the place that the feeder goes to, and without what is after the end of the lap.
    fn take(&mut self, frames: &[f32]) -> Next {
        let channels = usize::from(self.source.channels()).max(1);
        let count = (frames.len() / channels) as u64;
        self.empty_lap &= count == 0;
        let start = self.at;
        self.at += count;
        let lap_end = match self.region {
            Some((_, Some(end))) if end <= self.at => Some(end),
            _ => None,
        };
        let first = (self.from.max(start) - start).min(count) as usize;
        let last = (lap_end.unwrap_or(self.at).max(start) - start) as usize;
        if first < last {
            let run = &frames[first * channels..last * channels];
            let wrote = match &mut self.resampler {
                Some(resampler) => self.writer.write_run(&resampler.push(run)),
                None => self.writer.write_run(run),
            };
            match wrote {
                Wrote::All => {}
                // The loop of `run` sees the request.
                Wrote::AskedElsewhere => return Next::Continue,
                Wrote::Closed => return Next::Stop,
            }
        }
        match lap_end {
            Some(end) => self.end_of_lap(end),
            None => Next::Continue,
        }
    }

    /// Goes back to the start of the part that repeats, if the stream loops.
    /// The source has come to frame `end`, which is the end of this part.
    fn end_of_lap(&mut self, end: u64) -> Next {
        let Some((start, _)) = self.region else {
            return Next::End;
        };
        if self.empty_lap || end == 0 {
            return Next::End;
        }
        // A part that starts after the end of the source is not there, so the whole source repeats.
        let start = if start < end { start } else { 0 };
        self.writer.set_lap(self.seconds(start), self.seconds(end));
        // The place that the feeder goes to can be past the end: it is then a place in a later lap.
        let past = self.from.saturating_sub(end);
        self.go_to(start + past % (end - start));
        self.empty_lap = true;
        Next::Continue
    }

    /// Ends the stream, and waits until the reader has read it to its end or asks for another place.
    /// Returns `false` when the reader is done with the stream.
    fn wait_at_the_end(&mut self) -> bool {
        // The last output frames were waiting for source frames that will not come.
        if let Some(tail) = self.resampler.as_mut().map(StreamResampler::finish) {
            match self.writer.write_run(&tail) {
                Wrote::All => {}
                Wrote::AskedElsewhere => return true,
                Wrote::Closed => return false,
            }
        }
        self.writer.end();
        while !self.writer.is_asked_elsewhere() {
            if self.writer.is_closed() {
                return false;
            }
            thread::sleep(FEEDER_POLL);
        }
        true
    }
}

/// Starts the thread that decodes `source` ahead of playback, and returns the reader to give to the mixer.
/// The thread ends by itself when the reader has read the stream to its end, or when the reader is dropped.
///
/// The stream of the reader is at `output_rate`, which is the rate of the device.
/// A source at another rate is converted on that same thread (see [`crate::resample`]), so that the mixer only has to copy the audio out.
pub fn spawn_feeder(
    source: impl FrameSource,
    route: Route,
    output_rate: u32,
) -> io::Result<StreamReader> {
    let rate = source.sample_rate();
    let resampler = StreamResampler::between(rate, output_rate, source.channels() as usize);
    // No resampler means that there is nothing to convert, or that nothing can be converted (a rate of zero).
    // In both cases the stream stays at the rate that its source declares.
    let stream_rate = match resampler {
        Some(_) => output_rate,
        None => rate,
    };
    let (writer, reader) = channel(stream_rate, source.channels());
    let region = route.looping.map(|region| {
        let region = region.unwrap_or_default();
        let start = frame_at(region.start, rate);
        // A region that holds nothing is no region.
        let end = region.end.map(|end| frame_at(end, rate));
        match end {
            Some(end) if end <= start => (0, None),
            end => (start, end),
        }
    });
    let lap_end = region.and_then(|(_, end)| end);
    let frames = source.frame_count().map(|frames| match lap_end {
        Some(end) => frames.min(end),
        None => frames,
    });
    if let Some(frames) = frames {
        writer.set_length(frames as f64 / f64::from(rate));
    }
    // The ends of a lap are known now if something says where the lap ends.
    // The feeder says it again when it comes to this end, in case the source is shorter than it says.
    if let (Some((start, _)), Some(end)) = (region, frames.or(lap_end)) {
        let start = if start < end { start } else { 0 };
        writer.set_lap(start as f64 / f64::from(rate), end as f64 / f64::from(rate));
    }
    let mut feeder = Feeder {
        source,
        writer,
        region,
        resampler,
        output_rate,
        at: 0,
        from: frame_at(route.start, rate),
        empty_lap: false,
    };
    thread::Builder::new()
        .name("audio-stream".into())
        .spawn(move || feeder.run())?;
    Ok(reader)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// From the start to the end, one time.
    const ONCE: Route = Route {
        start: 0.0,
        looping: None,
    };
    /// From the start to the end, again and again.
    const ROUND: Route = Route {
        start: 0.0,
        looping: Some(None),
    };
    use std::time::Instant;

    /// A mono source that counts up from 0 in runs of `run` frames, for `total` frames.
    /// So every frame shows its own position.
    struct Counter {
        next: usize,
        total: usize,
        run: usize,
    }

    impl FrameSource for Counter {
        fn sample_rate(&self) -> u32 {
            100
        }
        fn channels(&self) -> u16 {
            1
        }
        fn next_frames(&mut self) -> Result<Option<Vec<f32>>, AudioError> {
            if self.next >= self.total {
                return Ok(None);
            }
            let end = (self.next + self.run).min(self.total);
            let frames = (self.next..end).map(|n| n as f32).collect();
            self.next = end;
            Ok(Some(frames))
        }
        fn rewind(&mut self) {
            self.next = 0;
        }
    }

    /// Fetches until the window of the reader reaches `until` or the stream is complete.
    /// This gives the feeder thread time to produce.
    fn fetch_blocking(reader: &mut StreamReader, until: u64) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while reader.window_end() < until && reader.end().is_none() {
            assert!(Instant::now() < deadline, "feeder produced nothing in 5 s");
            reader.fetch(until);
            thread::yield_now();
        }
    }

    #[test]
    fn frames_come_out_in_the_order_they_went_in() {
        let (writer, mut reader) = channel(100, 2);
        assert!(writer.write(&[1.0, -1.0, 2.0, -2.0, 3.0, -3.0]));
        reader.fetch(3);
        assert_eq!(reader.window_end(), 3);
        assert_eq!(reader.frame(0), (1.0, -1.0));
        assert_eq!(reader.frame(2), (3.0, -3.0));
    }

    #[test]
    fn a_frame_outside_the_window_is_silence() {
        let (writer, mut reader) = channel(100, 1);
        writer.write(&[5.0, 6.0, 7.0]);
        reader.fetch(3);
        assert_eq!(reader.frame(-1), (0.0, 0.0));
        assert_eq!(reader.frame(3), (0.0, 0.0));
        reader.discard_before(2);
        assert_eq!(reader.frame(1), (0.0, 0.0));
        assert_eq!(reader.frame(2), (7.0, 7.0), "mono feeds both sides");
    }

    #[test]
    fn fetch_takes_no_more_than_it_was_asked_for() {
        let (writer, mut reader) = channel(100, 1);
        writer.write(&[1.0, 2.0, 3.0, 4.0]);
        reader.fetch(2);
        assert_eq!(reader.window_end(), 2);
        reader.fetch(10);
        assert_eq!(reader.window_end(), 4, "only what exists");
    }

    #[test]
    fn the_end_is_known_only_once_everything_written_was_fetched() {
        let (writer, mut reader) = channel(100, 1);
        writer.write(&[1.0, 2.0, 3.0]);
        writer.end();
        reader.fetch(2);
        assert_eq!(reader.end(), None);
        reader.fetch(10);
        assert_eq!(reader.end(), Some(3));
    }

    #[test]
    fn writing_fails_once_the_reader_is_gone() {
        let (writer, reader) = channel(100, 1);
        drop(reader);
        assert!(!writer.write(&[1.0]));
    }

    #[test]
    fn a_feeder_delivers_its_whole_source_then_ends_the_stream() {
        let source = Counter {
            next: 0,
            total: 1000,
            run: 64,
        };
        // This is ten times what the stream holds at one time.
        // So the reader must release what it has read, or the feeder cannot continue.
        let mut reader = spawn_feeder(source, ONCE, 100).unwrap();
        for n in 0..1000u64 {
            fetch_blocking(&mut reader, n + 1);
            assert_eq!(reader.frame(n as i64).0, n as f32);
            reader.discard_before(n + 1);
        }
        fetch_blocking(&mut reader, u64::MAX);
        assert_eq!(reader.end(), Some(1000));
    }

    #[test]
    fn a_writer_with_no_room_waits_for_the_reader_and_loses_nothing() {
        // There are 100 samples of room, and 1000 samples to write in one call.
        // So the writer goes around its ring many times, one piece at a time.
        let (writer, mut reader) = channel(100, 2);
        let feeder = thread::spawn(move || {
            let samples: Vec<f32> = (0..1000).map(|n| n as f32).collect();
            let written = writer.write(&samples);
            writer.end();
            written
        });
        for n in 0..500u64 {
            fetch_blocking(&mut reader, n + 1);
            assert_eq!(
                reader.frame(n as i64),
                ((2 * n) as f32, (2 * n + 1) as f32),
                "frame {n}"
            );
            // The reader never holds more than the 100 frames of the stream.
            assert!(reader.window_end() - n <= 100);
            reader.discard_before(n + 1);
        }
        assert!(feeder.join().unwrap());
        fetch_blocking(&mut reader, u64::MAX);
        assert_eq!(reader.end(), Some(500));
    }

    #[test]
    fn a_writer_waiting_for_room_gives_up_when_the_reader_is_done() {
        for close_only in [false, true] {
            let (writer, reader) = channel(100, 1);
            let feeder = thread::spawn(move || writer.write(&[0.5; 1000]));
            thread::sleep(Duration::from_millis(30));
            assert!(!feeder.is_finished(), "nobody reads: it waits");
            // The mixer closes a stream when its voice is over.
            // Dropping the reader happens later and in another place, and it closes the stream in the same way.
            if close_only {
                reader.close();
            } else {
                drop(reader);
            }
            assert!(!feeder.join().unwrap());
        }
    }

    #[test]
    fn a_frame_is_only_there_once_all_of_it_was_written() {
        let (writer, mut reader) = channel(100, 2);
        writer.write(&[1.0, -1.0, 2.0]);
        reader.fetch(10);
        assert_eq!(reader.window_end(), 1);
        assert_eq!(reader.frame(1), (0.0, 0.0));
        writer.write(&[-2.0]);
        reader.fetch(10);
        assert_eq!(reader.frame(1), (2.0, -2.0));
    }

    #[test]
    fn what_a_stream_buffers_is_bounded_whatever_its_format() {
        // The stream holds one second of audio...
        assert_eq!(channel(48_000, 2).0.capacity, 96_000);
        // ...but the stream never holds so little that the kernel of the mixer cannot read around the playhead...
        assert_eq!(channel(8, 1).0.capacity, MIN_BUFFERED_FRAMES);
        assert_eq!(channel(0, 0).0.capacity, MIN_BUFFERED_FRAMES);
        // ...and the stream never holds as much as any source claims, because the ring is allocated in advance: this source would have needed a terabyte.
        let (writer, _reader) = channel(u32::MAX, u16::MAX);
        assert_eq!(writer.capacity, MAX_BUFFERED_SAMPLES);
        assert_eq!(writer.shared.samples.len(), MAX_BUFFERED_SAMPLES);
    }

    #[test]
    fn a_looping_feeder_goes_round_without_a_gap() {
        // Each lap has 250 frames, and the test reads 600 frames: two full laps and the start of a third lap.
        // This is more than the 100 frames that the stream holds at one time, so the feeder also has to wait for room.
        let source = Counter {
            next: 0,
            total: 250,
            run: 64,
        };
        let mut reader = spawn_feeder(source, ROUND, 100).unwrap();
        for n in 0..600u64 {
            fetch_blocking(&mut reader, n + 1);
            assert_eq!(reader.frame(n as i64).0, (n % 250) as f32, "frame {n}");
            reader.discard_before(n);
        }
        assert_eq!(reader.end(), None, "a loop has no end");
    }

    #[test]
    fn a_looping_vorbis_stream_is_the_whole_decode_end_to_start_repeated() {
        // This tests the real parts from end to end, except the mixer: a real file, and the real decoder on its feeder thread, for two and a half laps.
        // At the seam, the last frame of the file must be followed directly by the first frame of the file.
        // Nothing may be dropped, doubled, or inserted.
        let ogg = include_bytes!("../tests/fixtures/stereo_22k_libvorbis_q4.ogg");
        let whole = crate::parse_ogg_vorbis(ogg).unwrap();
        let lap = whole.frame_count() as u64;
        assert!(lap > 1000, "fixture is only {lap} frames");

        let decoder = crate::open_ogg_vorbis(ogg).unwrap();
        let mut reader = spawn_feeder(decoder, ROUND, whole.sample_rate).unwrap();
        let mut position = 0u64;
        while position < lap * 5 / 2 {
            let until = position + 512;
            fetch_blocking(&mut reader, until);
            for n in position..until {
                let expected = (n % lap) as usize * 2;
                assert_eq!(
                    reader.frame(n as i64),
                    (whole.samples[expected], whole.samples[expected + 1]),
                    "frame {n} (lap length {lap})"
                );
            }
            reader.discard_before(until);
            position = until;
        }
    }

    /// A mono source at 44.1 kHz: `total` frames of a 10 kHz tone, in runs of 200.
    /// The tone is centered on 0.5, so that no frame of the tone is zero.
    struct Tone {
        next: usize,
        total: usize,
    }

    fn tone_at(seconds: f64) -> f32 {
        0.5 + 0.25 * (std::f64::consts::TAU * 10_000.0 * seconds).sin() as f32
    }

    impl FrameSource for Tone {
        fn sample_rate(&self) -> u32 {
            44_100
        }
        fn channels(&self) -> u16 {
            1
        }
        fn next_frames(&mut self) -> Result<Option<Vec<f32>>, AudioError> {
            if self.next >= self.total {
                return Ok(None);
            }
            let end = (self.next + 200).min(self.total);
            let frames = (self.next..end)
                .map(|n| tone_at(n as f64 / 44_100.0))
                .collect();
            self.next = end;
            Ok(Some(frames))
        }
        fn rewind(&mut self) {
            self.next = 0;
        }
    }

    fn assert_on_the_tone(reader: &StreamReader, frames: std::ops::Range<u64>) {
        for n in frames {
            let (left, right) = reader.frame(n as i64);
            let error = (left - tone_at(n as f64 / 48_000.0)).abs();
            assert!(error < 1e-4, "frame {n}: off by {error}");
            assert_eq!(left, right);
        }
    }

    #[test]
    fn a_feeder_delivers_a_source_at_another_rate_already_converted() {
        let source = Tone {
            next: 0,
            total: 4410,
        };
        let mut reader = spawn_feeder(source, ONCE, 48_000).unwrap();
        assert_eq!(reader.sample_rate(), 48_000, "the mixer has only to copy");
        fetch_blocking(&mut reader, u64::MAX);
        // A tenth of a second went in, and a tenth of a second comes out.
        assert_eq!(reader.end(), Some(4800));
        // The check stays away from the two ends, where the tone meets silence.
        assert_on_the_tone(&reader, 100..4700);
    }

    #[test]
    fn a_looping_feeder_converts_straight_across_the_seam() {
        // A lap of 441 frames is a whole number of periods of the tone, so the looped source is one unbroken tone.
        // The looped source must still be one unbroken tone at 48 kHz, where a lap is 480 frames.
        // Nothing at frames 480, 960, ... may show where the source went around.
        let source = Tone {
            next: 0,
            total: 441,
        };
        let mut reader = spawn_feeder(source, ROUND, 48_000).unwrap();
        fetch_blocking(&mut reader, 2000);
        assert_on_the_tone(&reader, 100..2000);
        assert_eq!(reader.end(), None, "a loop has no end");
    }

    #[test]
    fn a_source_with_no_usable_rate_is_passed_on_as_it_is() {
        // Nothing can be converted from 0 Hz or to 0 Hz.
        // The mixer drops a voice at that rate by itself.
        let source = Counter {
            next: 0,
            total: 10,
            run: 64,
        };
        let mut reader = spawn_feeder(source, ONCE, 0).unwrap();
        assert_eq!(reader.sample_rate(), 100);
        fetch_blocking(&mut reader, u64::MAX);
        assert_eq!(reader.end(), Some(10));
    }

    #[test]
    fn a_feeder_stops_when_its_reader_is_dropped() {
        let (writer, reader) = channel(100, 1);
        let source = Counter {
            next: 0,
            total: usize::MAX,
            run: 64,
        };
        let mut feeder = Feeder {
            source,
            writer,
            region: Some((0, None)),
            resampler: None,
            output_rate: 100,
            at: 0,
            from: 0,
            empty_lap: false,
        };
        let feeder = thread::spawn(move || feeder.run());
        drop(reader);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !feeder.is_finished() {
            assert!(Instant::now() < deadline, "feeder still running after 5 s");
            thread::yield_now();
        }
    }

    #[test]
    fn a_reader_that_goes_elsewhere_reads_nothing_of_the_old_place() {
        let (writer, mut reader) = channel(100, 2);
        // The stream has come to its end, and it was written up to the middle of a frame.
        writer.write(&[1.0, 1.0, 2.0, 2.0, 3.0]);
        writer.end();
        reader.fetch(10);
        assert_eq!(reader.end(), Some(2));
        reader.seek(1.5);
        assert_eq!(reader.end(), None);
        assert_eq!(reader.frame(0), (0.0, 0.0));
        // Until the writer answers, there is nothing to read, whatever is still written.
        assert_eq!(reader.arrived(), None);
        reader.fetch(10);
        assert_eq!(reader.window_end(), 2 + 1);
        assert!(!writer.write(&[9.0, 9.0]), "the writer must first go there");
        assert_eq!(writer.take_request(), Some(1.5));
        assert_eq!(writer.take_request(), None);
        writer.answer();
        let first = reader.arrived().expect("the writer has answered");
        assert_eq!((first, reader.arrived()), (3, None));
        // The new frames are whole frames, and the stream has not ended.
        writer.write(&[4.0, 5.0]);
        reader.fetch(10);
        assert_eq!(reader.end(), None);
        assert_eq!(reader.frame(3), (4.0, 5.0));
        assert_eq!(reader.frame(2), (0.0, 0.0));
        // Of two requests, only the last one counts.
        reader.seek(2.5);
        assert_eq!(writer.take_request(), Some(2.5));
        reader.seek(3.5);
        writer.answer();
        assert_eq!(reader.arrived(), None);
        assert_eq!(writer.take_request(), Some(3.5));
        writer.answer();
        assert_eq!(reader.arrived(), Some(4));
    }

    /// Reads `count` frames from the stream position `first`.
    fn read_from(reader: &mut StreamReader, first: u64, count: u64) -> Vec<f32> {
        fetch_blocking(reader, first + count);
        (first..first + count)
            .map(|n| reader.frame(n as i64).0)
            .collect()
    }

    #[test]
    fn a_place_sounds_the_same_whether_the_stream_starts_there_or_goes_there() {
        // At another rate, so that every frame is made from the frames around it.
        let source = || Tone {
            next: 0,
            total: 44_100,
        };
        let start = 0.3;
        let there = Route { start, ..ONCE };
        let mut started = spawn_feeder(source(), there, 48_000).unwrap();
        let mut went = spawn_feeder(source(), ONCE, 48_000).unwrap();
        fetch_blocking(&mut went, 1000);
        went.seek(start);
        let deadline = Instant::now() + Duration::from_secs(20);
        let first = loop {
            if let Some(first) = went.arrived() {
                break first;
            }
            assert!(Instant::now() < deadline, "the feeder never came there");
            thread::yield_now();
        };
        let expected = read_from(&mut started, 0, 2000);
        assert!(read_from(&mut went, first, 2000) == expected);
    }

    #[test]
    fn a_feeder_on_its_way_to_a_place_stops_when_its_reader_is_dropped() {
        // The place is never reached, because the source never ends.
        let (writer, reader) = channel(100, 1);
        let mut feeder = Feeder {
            source: Counter {
                next: 0,
                total: usize::MAX,
                run: 64,
            },
            writer,
            region: None,
            resampler: None,
            output_rate: 100,
            at: 0,
            from: u64::MAX,
            empty_lap: false,
        };
        let feeder = thread::spawn(move || feeder.run());
        thread::sleep(Duration::from_millis(5));
        drop(reader);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !feeder.is_finished() {
            assert!(Instant::now() < deadline, "feeder still running after 5 s");
            thread::yield_now();
        }
    }
}
